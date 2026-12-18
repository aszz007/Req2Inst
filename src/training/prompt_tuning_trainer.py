import torch
from typing import Optional
from peft import (
    PromptTuningConfig,
    PromptTuningInit,
    get_peft_model,
    TaskType,
)

from src.training.base_trainer import BaseTrainer
from src.utils.logger import get_logger

logger = get_logger('training.prompt_tuning_trainer')


class PromptTuningTrainer(BaseTrainer):
    def __init__(self,
                 expert_type: str,
                 base_model_path: Optional[str] = None,
                 output_dir: Optional[str] = None,
                 use_4bit: bool = False,
                 use_rtx5090_optimization: bool = True,
                 debug_samples: bool = False):
        super().__init__(
            expert_type=expert_type,
            method_name='prompt_tuning',
            base_model_path=base_model_path,
            output_dir=output_dir,
            use_rtx5090_optimization=use_rtx5090_optimization,
            debug_samples=debug_samples
        )

        self.use_4bit = use_4bit

        self.num_virtual_tokens = 10

        self.disable_load_best_model = True

        logger.info("BF16 training with TF32 enabled")
        logger.info(f"Prompt Tuning配置: virtual_tokens={self.num_virtual_tokens}, "
                    f"init=RANDOM")

        self._print_training_config()

    def _get_batch_config(self):
        return 1, 16

    def setup_model(self) -> bool:
        try:
            if not self._load_base_model(self.use_4bit):
                return False

            logger.info("配置Prompt Tuning...")
            peft_config = PromptTuningConfig(
                task_type=TaskType.CAUSAL_LM,
                num_virtual_tokens=self.num_virtual_tokens,
                prompt_tuning_init=PromptTuningInit.RANDOM,
                tokenizer_name_or_path=str(self.base_model_path)
            )

            self.model = get_peft_model(self.model, peft_config)

            trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
            total_params = sum(p.numel() for p in self.model.parameters())
            trainable_ratio = 100 * trainable_params / total_params

            logger.info("=" * 80)
            logger.info("Prompt Tuning配置完成")
            logger.info("=" * 80)
            logger.info(f"可训练参数: {trainable_params:,} ({trainable_ratio:.4f}%)")
            logger.info(f"总参数: {total_params:,}")
            logger.info(f"Virtual Tokens: {self.num_virtual_tokens}")
            logger.info(f"初始化方式: RANDOM")
            logger.info("=" * 80)

            if self.expert_type in ['flowchart', 'general']:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    logger.info(f"已清理GPU缓存（{self.expert_type}专家长序列优化）")

            return True

        except Exception as e:
            logger.error(f"模型设置失败: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return False
