from typing import Dict, List, Optional, Union
from pathlib import Path
import json

from .expert_router import ExpertRouter, RoutingResult


class MoEModel:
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
        if itype == 'flowchart':
            return FlowChartInstructionTemplate.build_prompt(content)
        return GeneralInstructionTemplate.build_prompt(content)

    def _ensure_mlp_decoder(self):
        if self._mlp_router is not None and self._weighted_decoder is not None:
            return self._mlp_router, self._weighted_decoder

        if self.router_checkpoint is None or not self.router_checkpoint.is_file():
            raise FileNotFoundError(
                f"routing_strategy={self.routing_strategy!r} requires a valid MLP router checkpoint "
                f"(got {self.router_checkpoint}). Pass --router-checkpoint or use --routing-strategy hard."
            )

        from config.settings import get_path_config
        from src.experiments.ensemble import runtime

        router, decoder = runtime(self.base_model_path or get_path_config().get_text_model_path(),
                                  self.lora_weights_dir, self.router_checkpoint)
        self._mlp_router = router
        self._weighted_decoder = decoder
        return router, decoder

    def _generate_via_mlp_routing(self, formatted_input: dict, **generation_kwargs) -> Dict:
        from copy import copy
        from src.experiments.ensemble import EXPERTS, route

        router, decoder = self._ensure_mlp_decoder()
        prompt = self._build_modality_prompt(formatted_input)
        scores, routes = route([prompt], router, decoder, 1, self.routing_strategy)
        selected, probs, expert_names = routes[0], scores[0], EXPERTS
        if 'max_new_tokens' in generation_kwargs:
            decoder = copy(decoder)
            decoder.max_new_tokens = int(generation_kwargs['max_new_tokens'])
            if decoder.max_new_tokens < 1:
                raise ValueError('max_new_tokens must be positive')
        output = decoder.generate([prompt], routes, batch_size=1, mode=self.fusion_mode)[0]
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
        expert_name = routing_result.expert_name

        if expert_name not in self._loaded_experts:
            self._loaded_experts[expert_name] = self._load_expert(routing_result)

        return self._loaded_experts[expert_name]

    def _load_expert(self, routing_result: RoutingResult):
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
        self._mlp_stats = {
            'total_routings': 0,
            'expert_usage_count': {'text': 0, 'image': 0, 'flowchart': 0, 'general': 0},
        }
        self.router.reset_statistics()

    def list_available_experts(
            self,
            expert_type: Optional[str] = None
    ) -> List[str]:
        if expert_type:
            return self.router.get_available_variants(expert_type)
        else:
            all_experts = []
            for etype in ['text', 'image', 'flowchart', 'general']:
                all_experts.extend(self.router.get_available_variants(etype))
            return all_experts
