"""
MoE Model - Mixture of Experts for Instruction Generation
MoE模型主类

整合路由器和专家，提供统一的指令生成接口

Date: 2026-02-03
"""

from typing import Dict, List, Optional, Union
from pathlib import Path
import json

from .expert_router import ExpertRouter, RoutingResult


class MoEModel:
    """
    Req2Inst Multi-Expert LoRA 指令生成模型（论文 Section 3.3.2 & Section 4.4.6）。

    支持论文中的四种路由与推理策略：
      - `top2_weighted`（Output Ensemble，论文主方法）：由 Router MLP 选择 Top-2 专家，
        归一化概率权重后在输出空间执行逐 token Logit 加权融合（z'_t = sum_i alpha_i z_{i,t}）；
      - `top2_equal`：由 Router MLP 选择 Top-2 专家并以等权重 (0.5, 0.5) 执行输出级 Logit 融合；
      - `top1`（Learned Router）：由 Router MLP 选择最高概率单专家生成；
      - `hard`（Hard Routing）：基于输入类型的规则硬路由（无 router checkpoint 时的默认回退）。
    """

    ROUTING_STRATEGIES = ('hard', 'top1', 'top2_equal', 'top2_weighted')

    def __init__(
            self,
            lora_weights_dir: str = "checkpoints/lora_moe",
            base_models_dir: str = "base_models",
            routing_strategy: Optional[str] = None,
            router_checkpoint: Optional[str] = None,
            base_model_path: Optional[str] = None,
            fusion_mode: str = "logit",
    ):
        """
        初始化 Req2Inst Multi-Expert LoRA 模型

        Args:
            lora_weights_dir: LoRA 专家权重目录（含 text_expert/image_expert/flowchart_expert/general_expert）
            base_models_dir: 基础模型目录
            routing_strategy: 'top2_weighted' | 'top2_equal' | 'top1' | 'hard'
                              （None 时若提供 router_checkpoint 则默认 'top2_weighted'，否则 'hard'）
            router_checkpoint: 训练好的 MLP Router 检查点路径（.pt）
            base_model_path: Qwen3-8B 基础模型路径（None 时从配置自动读取）
            fusion_mode: 输出融合空间，默认 'logit'（论文 Eq. 5 输出级 Logit 融合）
        """
        self.lora_weights_dir = Path(lora_weights_dir)
        self.base_models_dir = Path(base_models_dir)
        self.router_checkpoint = Path(router_checkpoint) if router_checkpoint else None
        self.base_model_path = Path(base_model_path) if base_model_path else None
        self.fusion_mode = fusion_mode

        if routing_strategy is None:
            self.routing_strategy = 'top2_weighted' if self.router_checkpoint is not None else 'hard'
        else:
            if routing_strategy not in self.ROUTING_STRATEGIES:
                raise ValueError(
                    f"Unsupported routing_strategy={routing_strategy!r}; "
                    f"expected one of {self.ROUTING_STRATEGIES}"
                )
            self.routing_strategy = routing_strategy

        self.router = ExpertRouter(str(self.lora_weights_dir))
        self._loaded_experts = {}
        self._mlp_router = None
        self._weighted_decoder = None
        self._mlp_stats = {
            'total_routings': 0,
            'expert_usage_count': {'text': 0, 'image': 0, 'flowchart': 0, 'general': 0},
        }

    def _build_modality_prompt(self, formatted_input: dict) -> str:
        from models.prompt_templates import (
            FlowChartInstructionTemplate,
            GeneralInstructionTemplate,
            ImageInstructionTemplate,
            TextInstructionTemplate,
        )

        itype = str(formatted_input.get('type', 'text')).lower()
        content = formatted_input.get('content', '')
        if itype == 'text':
            return TextInstructionTemplate.build_prompt(content)
        if itype == 'image':
            return ImageInstructionTemplate.build_prompt(content)
        if itype in ('flowchart', 'uml'):
            return FlowChartInstructionTemplate.build_prompt(content)
        return GeneralInstructionTemplate.build_prompt(content)

    def _ensure_mlp_decoder(self):
        """惰性初始化 MLP Router 与 WeightedOutputDecoder（FP16 输出级 Logit 融合）。"""
        if self._mlp_router is not None and self._weighted_decoder is not None:
            return self._mlp_router, self._weighted_decoder

        if self.router_checkpoint is None or not self.router_checkpoint.is_file():
            raise FileNotFoundError(
                f"routing_strategy={self.routing_strategy!r} requires a valid MLP router checkpoint "
                f"(got {self.router_checkpoint}). Pass --router-checkpoint or use --routing-strategy hard."
            )

        import torch
        from config.settings import get_path_config
        from src.routing.learned_router import RouterMLP
        from src.routing.weighted_output import WeightedOutputDecoder

        path_cfg = get_path_config()
        base_path = self.base_model_path or path_cfg.get_text_model_path()
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        dtype = torch.float16 if device == 'cuda' else torch.float32

        adapter_paths = {}
        for exp in ('text', 'image', 'flowchart', 'general'):
            candidates = [
                self.lora_weights_dir / f'{exp}_expert',
                self.lora_weights_dir / exp,
            ]
            if exp == 'flowchart':
                candidates.extend([self.lora_weights_dir / 'uml_expert', self.lora_weights_dir / 'uml'])
            found = next((p for p in candidates if (p / 'adapter_config.json').is_file()), None)
            if found is None:
                raise FileNotFoundError(f"Adapter for expert '{exp}' not found under {self.lora_weights_dir}")
            adapter_paths[exp] = found

        decoder = WeightedOutputDecoder.from_pretrained(
            base_path,
            adapter_paths,
            device=device,
            dtype=dtype,
        )
        router = RouterMLP(input_dim=int(decoder.model.config.hidden_size), device=device)
        if not router.load(self.router_checkpoint):
            raise RuntimeError(f"Failed to load MLP router checkpoint: {self.router_checkpoint}")

        self._mlp_router = router
        self._weighted_decoder = decoder
        return router, decoder

    def _generate_via_mlp_routing(self, formatted_input: dict, **generation_kwargs) -> Dict:
        """论文 Section 3.3.2 & 4.4.6：样本级 MLP Router 路由 + Top-1 / Top-2 输出级 Logit 融合。"""
        import numpy as np

        router, decoder = self._ensure_mlp_decoder()
        prompt = self._build_modality_prompt(formatted_input)
        features = decoder.extract_features([prompt])
        probs = router.predict_proba(features)[0]
        expert_names = ['text', 'image', 'flowchart', 'general']
        order = np.argsort(probs)[::-1]

        if self.routing_strategy == 'top1':
            selected = [(expert_names[int(order[0])], 1.0)]
        elif self.routing_strategy == 'top2_equal':
            selected = [(expert_names[int(order[0])], 0.5), (expert_names[int(order[1])], 0.5)]
        else:  # top2_weighted (Output Ensemble)
            w1, w2 = float(probs[int(order[0])]), float(probs[int(order[1])])
            total = w1 + w2
            selected = [
                (expert_names[int(order[0])], w1 / total if total > 0 else 0.5),
                (expert_names[int(order[1])], w2 / total if total > 0 else 0.5),
            ]

        max_new_tokens = int(generation_kwargs.get('max_new_tokens', 450))
        output = decoder.generate(
            prompt,
            selected,
            mode=self.fusion_mode,
            max_new_tokens=max_new_tokens,
        )
        primary = selected[0][0]
        self._mlp_stats['total_routings'] += 1
        self._mlp_stats['expert_usage_count'][primary] += 1

        route_desc = ', '.join(f'{e}:{w:.3f}' for e, w in selected)
        return {
            'instruction': output.text,
            'expert_used': '+'.join(e for e, _ in selected),
            'expert_type': primary,
            'routing_strategy': self.routing_strategy,
            'selected_experts': [{'expert': e, 'weight': round(float(w), 4)} for e, w in selected],
            'router_probabilities': {e: round(float(p), 4) for e, p in zip(expert_names, probs)},
            'reasoning': f'MLP Router ({self.routing_strategy}, {self.fusion_mode} fusion): {route_desc}',
        }

    def generate_instruction(
            self,
            input_data: Union[str, dict],
            expert_variant: Optional[str] = None,
            **generation_kwargs
    ) -> Dict:
        """
        生成众包指令

        Args:
            input_data: 输入数据（str 文本需求或包含 'type'/'content' 的字典）
            expert_variant: 指定专家变体（对比实验用）
            **generation_kwargs: 生成参数（max_new_tokens 等）
        """
        formatted_input = self._format_input(input_data)

        if self.routing_strategy in ('top1', 'top2_equal', 'top2_weighted') and expert_variant is None:
            return self._generate_via_mlp_routing(formatted_input, **generation_kwargs)

        routing_result = self.router.route(
            formatted_input,
            expert_variant=expert_variant
        )

        expert = self._get_or_load_expert(routing_result)

        instruction = expert.generate_instruction(
            formatted_input['content'],
            **generation_kwargs
        )

        return {
            'instruction': instruction,
            'expert_used': routing_result.expert_name,
            'expert_type': routing_result.expert_type,
            'routing_strategy': 'hard',
            'reasoning': routing_result.reasoning
        }

    def _format_input(self, input_data: Union[str, dict]) -> dict:
        """
        格式化输入数据

        Args:
            input_data: 原始输入

        Returns:
            标准化的输入字典
        """
        if isinstance(input_data, str):
            return {
                'type': 'text',
                'content': input_data
            }
        elif isinstance(input_data, dict):
            if 'type' not in input_data or 'content' not in input_data:
                raise ValueError("Input dict must contain 'type' and 'content' fields")
            return input_data
        else:
            raise TypeError(f"Unsupported input type: {type(input_data)}")

    def _get_or_load_expert(self, routing_result: RoutingResult):
        """
        获取或加载专家模型

        Args:
            routing_result: 路由结果

        Returns:
            加载的专家实例
        """
        expert_name = routing_result.expert_name

        if expert_name not in self._loaded_experts:
            self._loaded_experts[expert_name] = self._load_expert(routing_result)

        return self._loaded_experts[expert_name]

    def _load_expert(self, routing_result: RoutingResult):
        """
        加载专家模型

        Args:
            routing_result: 路由结果

        Returns:
            专家实例

        Note:
            根据简化的框架：
            - Text Expert: 1个，无需额外参数
            - Image Expert: 1个，无需额外参数
            - FlowChart Expert: 1个，无需额外参数
            - General Expert: 1个，无需额外参数
        """
        from src.experts import TextExpert, ImageExpert, FlowChartExpert, GeneralExpert

        expert_type = routing_result.expert_type
        expert_path = routing_result.expert_path

        if expert_type == 'text':
            return TextExpert(lora_path=expert_path)

        elif expert_type == 'image':
            return ImageExpert(lora_path=expert_path)

        elif expert_type == 'flowchart':
            return FlowChartExpert(lora_path=expert_path)

        elif expert_type == 'general':
            return GeneralExpert(lora_path=expert_path)

        else:
            raise ValueError(f"Unknown expert type: {expert_type}")

    def batch_generate(
            self,
            input_list: List[Union[str, dict]],
            expert_variant: Optional[str] = None,
            **generation_kwargs
    ) -> List[Dict]:
        """
        批量生成指令

        Args:
            input_list: 输入列表
            expert_variant: 指定专家变体
            **generation_kwargs: 生成参数

        Returns:
            结果列表
        """
        results = []
        for input_data in input_list:
            result = self.generate_instruction(
                input_data,
                expert_variant=expert_variant,
                **generation_kwargs
            )
            results.append(result)
        return results

    def get_router_statistics(self) -> Dict:
        """获取路由统计信息"""
        if self.routing_strategy in ('top1', 'top2_equal', 'top2_weighted'):
            total = self._mlp_stats['total_routings']
            pct = {
                k: (v / total * 100.0 if total > 0 else 0.0)
                for k, v in self._mlp_stats['expert_usage_count'].items()
            }
            return {
                'routing_strategy': self.routing_strategy,
                'total_routings': total,
                'expert_usage_count': dict(self._mlp_stats['expert_usage_count']),
                'expert_usage_percentage': pct,
            }
        return self.router.get_routing_statistics()

    def reset_router_statistics(self):
        """重置路由统计"""
        self._mlp_stats = {
            'total_routings': 0,
            'expert_usage_count': {'text': 0, 'image': 0, 'flowchart': 0, 'general': 0},
        }
        self.router.reset_statistics()

    def list_available_experts(
            self,
            expert_type: Optional[str] = None
    ) -> List[str]:
        """
        列出可用的专家

        Args:
            expert_type: 专家类型筛选

        Returns:
            专家名称列表
        """
        if expert_type:
            return self.router.get_available_variants(expert_type)
        else:
            all_experts = []
            for etype in ['text', 'image', 'flowchart', 'general']:
                all_experts.extend(self.router.get_available_variants(etype))
            return all_experts
