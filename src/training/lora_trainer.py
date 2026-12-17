"""
LoRA训练器 - LoRA-MoE方法的训练实现

功能：
  - 支持四种专家类型（text, image, flowchart, general）
  - BF16 训练
  - LoRA微调配置
  - 自动选择target_modules

作者：Training System
日期：2025-02-15
"""

import torch
from pathlib import Path
from typing import List, Optional
from peft import (
    LoraConfig,
    get_peft_model,
    TaskType
)

from config.settings import get_lora_config
from src.training.base_trainer import BaseTrainer
from src.utils.logger import get_logger

logger = get_logger('training.lora_trainer')


class LoRATrainer(BaseTrainer):
    """
    LoRA训练器 - 实现LoRA-MoE方法

    继承BaseTrainer，添加LoRA特有的：
    - BF16 配置
    - LoRA参数配置（默认使用exp4搜索得到的最优值：rank=64, alpha=128）
    - target_modules自动选择
    - LoRA权重保存
    """

    def __init__(self,
                 expert_type: str,
                 method_name: str = 'lora_moe',
                 base_model_path: Optional[str] = None,
                 output_dir: Optional[str] = None,
                 use_4bit: bool = False,
                 use_rtx5090_optimization: bool = True,
                 debug_samples: bool = False,
                 lora_rank: Optional[int] = None,
                 lora_alpha: Optional[int] = None,
                 lora_dropout: Optional[float] = None,
                 target_modules: Optional[List[str]] = None,
                 lora_preset: Optional[str] = None,
                 effective_batch_size: Optional[int] = None,
                 use_domain_templates: bool = False):
        """
        初始化LoRA训练器（默认参数读取自 config/settings.py，严格对齐论文 Table 1：
        r=64, alpha=128（FlowChart r=96, alpha=192）, dropout=0.05, 全线性层, 有效 batch=16, BF16+TF32, max_epochs=10）。
        """
        super().__init__(
            expert_type=expert_type,
            method_name=method_name,
            base_model_path=base_model_path,
            output_dir=output_dir,
            use_rtx5090_optimization=use_rtx5090_optimization,
            debug_samples=debug_samples,
            use_domain_templates=use_domain_templates
        )

        self.use_4bit = use_4bit
        self.lora_cfg = get_lora_config(lora_preset or ('flowchart' if expert_type == 'flowchart' else 'conservative'))

        # LoRA超参数：优先使用显式参数，否则从 LoRAConfig 真实透传
        self.lora_rank = int(lora_rank) if lora_rank is not None else self.lora_cfg.rank
        self.lora_alpha = int(lora_alpha) if lora_alpha is not None else self.lora_cfg.alpha
        self.lora_dropout = float(lora_dropout) if lora_dropout is not None else self.lora_cfg.dropout
        self.target_modules = list(target_modules) if target_modules is not None else list(self.lora_cfg.target_modules)
        self.effective_batch_size = (
            int(effective_batch_size)
            if effective_batch_size is not None
            else self.train_cfg.batch_size * self.train_cfg.gradient_accumulation_steps
        )

        logger.info("BF16 training with TF32 enabled")
        logger.info(f"LoRA配置: rank={self.lora_rank}, alpha={self.lora_alpha}, dropout={self.lora_dropout}")
        logger.info(f"Target modules: {self.target_modules}")
        logger.info("训练稳定性配置:")
        logger.info(f"  - 梯度裁剪: max_grad_norm={self.train_cfg.max_grad_norm}")
        logger.info(f"  - Warmup比例: {self.train_cfg.warmup_ratio * 100:.0f}%")
        logger.info("  - NaN-aware早停: 自动忽略NaN验证损失")

        self._print_training_config()

    def _get_batch_config(self):
        """
        返回 (micro_batch_size, gradient_accumulation_steps)，严格保证乘积等于
        TrainingConfig 的有效 batch size（论文 Table 1 默认有效 batch=16）。
        """
        eff = max(1, int(self.effective_batch_size))
        if self.expert_type in ['flowchart', 'general']:
            micro = 1
        else:
            micro = min(self.train_cfg.batch_size, eff)
            while micro > 1 and eff % micro != 0:
                micro -= 1
        grad_accum = max(1, eff // micro)
        return micro, grad_accum

    def _get_target_modules(self) -> list:
        """返回生效的 LoRA target_modules（直接透传自 LoRAConfig 或构造函数覆写）。"""
        return list(self.target_modules)

    def setup_model(self) -> bool:
        """
        设置模型和LoRA配置

        Returns:
            bool: 是否成功
        """
        try:
            if not self._load_base_model(self.use_4bit):
                return False

            # 配置LoRA
            logger.info("配置LoRA...")
            lora_config = LoraConfig(
                task_type=TaskType.CAUSAL_LM,
                r=self.lora_rank,
                lora_alpha=self.lora_alpha,
                lora_dropout=self.lora_dropout,
                target_modules=self.target_modules,
                bias="none",
            )

            self.model = get_peft_model(self.model, lora_config)

            trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
            total_params = sum(p.numel() for p in self.model.parameters())
            trainable_ratio = 100 * trainable_params / total_params

            logger.info("=" * 80)
            logger.info("LoRA配置完成")
            logger.info("=" * 80)
            logger.info(f"可训练参数: {trainable_params:,} ({trainable_ratio:.2f}%)")
            logger.info(f"总参数: {total_params:,}")
            logger.info(f"LoRA Rank: {self.lora_rank}")
            logger.info(f"LoRA Alpha: {self.lora_alpha}")
            logger.info(f"LoRA Dropout: {self.lora_dropout}")
            logger.info(f"Target Modules: {self.target_modules}")
            logger.info("=" * 80)

            return True

        except Exception as e:
            logger.error(f"模型设置失败: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return False