import torch
import torch.utils.checkpoint
from typing import Optional
from peft import (
    PrefixTuningConfig,
    get_peft_model,
    TaskType,
)

from src.training.base_trainer import BaseTrainer
from src.utils.logger import get_logger

logger = get_logger('training.p_tuning_trainer')


class PTuningTrainer(BaseTrainer):
    def __init__(self,
                 expert_type: str,
                 base_model_path: Optional[str] = None,
                 output_dir: Optional[str] = None,
                 use_4bit: bool = False,
                 use_rtx5090_optimization: bool = True,
                 debug_samples: bool = False):
        super().__init__(
            expert_type=expert_type,
            method_name='p_tuning',
            base_model_path=base_model_path,
            output_dir=output_dir,
            use_rtx5090_optimization=use_rtx5090_optimization,
            debug_samples=debug_samples
        )

        self.use_4bit = use_4bit

        self.num_virtual_tokens = 20
        self.encoder_hidden_size = 128
        self.prefix_projection = True

        self.disable_gradient_checkpointing = True

        self.disable_load_best_model = True

        self.train_cfg.max_seq_length = self._get_max_seq_length()
        logger.info(f"Max序列长度: {self.train_cfg.max_seq_length} (由base_trainer统一管理)")

        self.reduced_workers = True

        logger.info("BF16 training with TF32 enabled")
        logger.info(f"P-Tuning v2配置: virtual_tokens={self.num_virtual_tokens}, "
                    f"encoder_hidden_size={self.encoder_hidden_size}, "
                    f"prefix_projection={self.prefix_projection}")
        logger.info(f"Max序列长度: {self.train_cfg.max_seq_length}")
        logger.info("显存优化策略:")
        logger.info("  1. encoder_hidden_size=128 (平衡性能和稳定性)")
        logger.info("  2. 序列长度: 统一2048 (base_trainer管理)")
        logger.info("  3. 启用expandable_segments (减少碎片)")
        logger.info("  4. batch_size=1 + 梯度累积=16")
        logger.info(f"  5. 学习率={self.train_cfg.learning_rate}")
        logger.info("  6. SDPA内存高效注意力 (base_trainer加载模型时启用)")
        logger.info("  7. MLP-level activation checkpointing (setup_model中启用)")
        logger.info("注意: P-Tuning v2不支持layer-level gradient checkpointing，已禁用")

        self._print_training_config()

    def _get_batch_config(self):
        return 1, 16

    def _enable_mlp_activation_checkpointing(self):
        try:
            base_model = self.model.get_base_model()
            if not (hasattr(base_model, 'model') and hasattr(base_model.model, 'layers')):
                logger.warning("无法访问decoder层列表，MLP activation checkpointing未启用")
                return

            num_layers = len(base_model.model.layers)
            patched = 0
            for layer in base_model.model.layers:
                if not hasattr(layer, 'mlp'):
                    continue

                original_forward = layer.mlp.forward

                def make_ckpt_forward(fwd):
                    def checkpointed_mlp_forward(hidden_states):
                        return torch.utils.checkpoint.checkpoint(
                            fwd, hidden_states, use_reentrant=False
                        )
                    return checkpointed_mlp_forward

                layer.mlp.forward = make_ckpt_forward(original_forward)
                patched += 1

            logger.info(f"MLP activation checkpointing已启用: {patched}/{num_layers}个decoder层")
            logger.info("效果: 不保存MLP中间激活（约节省4GB显存），backward时重新计算")

        except Exception as e:
            logger.warning(f"MLP activation checkpointing启用失败，将在不使用的情况下继续: {e}")
            import traceback
            logger.warning(traceback.format_exc())

    def setup_model(self) -> bool:
        try:
            import os
            os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
            logger.info("已设置PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True（减少内存碎片）")

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                logger.info("已清空GPU缓存")

            if not self._load_base_model(self.use_4bit):
                return False

            logger.info("配置P-Tuning v2...")

            if hasattr(self.model, 'config') and hasattr(self.model.config, 'use_cache'):
                self.model.config.use_cache = False
                logger.info("已禁用use_cache（训练时禁止以节省显存）")

            peft_config = PrefixTuningConfig(
                task_type=TaskType.CAUSAL_LM,
                num_virtual_tokens=self.num_virtual_tokens,
                encoder_hidden_size=self.encoder_hidden_size,
                prefix_projection=self.prefix_projection
            )

            self.model = get_peft_model(self.model, peft_config)

            model_dtype = torch.bfloat16
            if hasattr(self.model, 'prompt_encoder'):
                self.model.prompt_encoder.to(model_dtype)
                logger.info(f"Prefix encoder已转换为{model_dtype}，与基础模型dtype保持一致")

            self._enable_mlp_activation_checkpointing()

            logger.info("=" * 80)
            logger.info("模型Dtype诊断")
            logger.info("=" * 80)

            if hasattr(self.model, 'prompt_encoder'):
                for name, param in self.model.prompt_encoder.named_parameters():
                    logger.info(f"  prompt_encoder.{name}: dtype={param.dtype}, shape={param.shape}")

            base_model = self.model.get_base_model()
            if hasattr(base_model, 'model'):
                if hasattr(base_model.model, 'layers') and len(base_model.model.layers) > 0:
                    first_layer = base_model.model.layers[0]
                    if hasattr(first_layer, 'self_attn'):
                        attn = first_layer.self_attn
                        if hasattr(attn, 'q_proj'):
                            logger.info(f"  base_model.layers[0].self_attn.q_proj.weight: dtype={attn.q_proj.weight.dtype}")

            logger.info(f"  目标dtype: {model_dtype}")
            logger.info("=" * 80)

            trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
            total_params = sum(p.numel() for p in self.model.parameters())
            trainable_ratio = 100 * trainable_params / total_params

            logger.info("=" * 80)
            logger.info("P-Tuning v2配置完成")
            logger.info("=" * 80)
            logger.info(f"可训练参数: {trainable_params:,} ({trainable_ratio:.4f}%)")
            logger.info(f"总参数: {total_params:,}")
            logger.info(f"Virtual Tokens: {self.num_virtual_tokens}")
            logger.info(f"Encoder Hidden Size: {self.encoder_hidden_size}")
            logger.info(f"Prefix Projection: {self.prefix_projection}")
            logger.info("=" * 80)

            return True

        except Exception as e:
            logger.error(f"模型设置失败: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return False
