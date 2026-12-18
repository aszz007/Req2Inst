import sys
import argparse
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.training.lora_trainer import LoRATrainer
from config.settings import get_path_config, get_training_config, get_lora_config
from src.utils.logger import get_logger

logger = get_logger('training.train_flowchart_expert')


def print_header():
    print("=" * 80)
    print(" " * 30 + "FlowChart专家训练 (FlowChart Expert Training)")
    print("=" * 80)
    print()


def print_config(use_4bit: bool, use_rtx5090: bool):
    path_cfg = get_path_config()
    train_cfg = get_training_config()
    lora_cfg = get_lora_config('flowchart')

    print("训练配置信息:")
    print("-" * 80)
    print(f"专家类型: FlowChart Expert")
    print(f"数据集: flowchart_dataset.csv（1500条数据）")
    print(f"基础模型: {path_cfg.QWEN_7B_CHAT_PATH}")
    print(f"输出目录: checkpoints/lora_moe/flowchart_expert/")
    print()

    print(f"LoRA配置:")
    print(f"  - Rank: {lora_cfg.rank}")
    print(f"  - Alpha: {lora_cfg.alpha}")
    print(f"  - Dropout: {lora_cfg.dropout}")
    print(f"  - Target Modules: {lora_cfg.target_modules}")
    print()

    if use_rtx5090:
        print(f"训练参数 (RTX 5090优化):")
        print(f"  - Batch Size: 8 (优化后)")
        print(f"  - Gradient Accumulation: 2 (优化后)")
        print(f"  - 有效Batch Size: 16")
        print(f"  - Epochs: {train_cfg.num_epochs}")
        print(f"  - Learning Rate: {train_cfg.learning_rate}")
        print(f"  - Max Seq Length: {train_cfg.max_seq_length}")
        print("  - BF16 + TF32")
        print(f"  - BF16混合精度: True")
        print(f"  - TF32加速: True")
        print(f"  - Fused优化器: True")
        print(f"  - 数据加载器工作进程: 8")
    else:
        print(f"训练参数:")
        print(f"  - Batch Size: {train_cfg.batch_size}")
        print(f"  - Gradient Accumulation: {train_cfg.gradient_accumulation_steps}")
        print(f"  - 有效Batch Size: {train_cfg.batch_size * train_cfg.gradient_accumulation_steps}")
        print(f"  - Epochs: {train_cfg.num_epochs}")
        print(f"  - Learning Rate: {train_cfg.learning_rate}")
        print(f"  - Max Seq Length: {train_cfg.max_seq_length}")
        print("  - BF16 + TF32")

    print("-" * 80)
    print()


def validate_environment():
    print("验证运行环境...")
    print("-" * 80)

    try:
        import transformers
        tf_version = transformers.__version__

        print(f"Transformers版本: {tf_version}")

        try:
            v_parts = tf_version.split('.')
            major, minor = int(v_parts[0]), int(v_parts[1])
            if not (major > 4 or (major == 4 and minor >= 51)):
                logger.warning(f"警告：当前transformers版本为{tf_version}，推荐使用>=4.51.0")
                logger.warning("请确认是否在instruction_generator环境中运行")
        except (ValueError, IndexError):
            logger.warning(f"无法解析transformers版本: {tf_version}")

    except ImportError:
        logger.error("未安装transformers库")
        return False

    try:
        import peft
        print(f"PEFT版本: {peft.__version__}")
    except ImportError:
        logger.error("未安装PEFT库，请运行: pip install peft --break-system-packages")
        return False

    try:
        import torch
        print(f"PyTorch版本: {torch.__version__}")
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1024 ** 3
            print(f"CUDA可用: {gpu_name}")
            print(f"显存: {gpu_memory:.2f}GB")

            is_rtx5090 = 'RTX 5090' in gpu_name
            if is_rtx5090:
                print(f"检测到RTX 5090，将启用优化配置")

        else:
            logger.warning("CUDA不可用，将使用CPU训练（速度极慢）")
    except ImportError:
        logger.error("未安装PyTorch库")
        return False

    print("-" * 80)
    print()
    return True


def detect_rtx5090() -> bool:
    try:
        import torch
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            return 'RTX 5090' in gpu_name
    except:
        pass
    return False


def main():
    parser = argparse.ArgumentParser(description='训练FlowChart专家（BF16+TF32, r=96, 全线性层, 有效batch=16, max 10轮）')
    parser.add_argument('--no_rtx5090_opt', action='store_true',
                        help='禁用RTX 5090优化（默认：自动检测）')
    parser.add_argument('--lora-preset', choices=('conservative', 'flowchart', 'budget_matched', 'modality_id'),
                        default='flowchart',
                        help='LoRA 配置预设（conservative: Table 1 r=64 全线性层；默认 flowchart: Table 9 r=96 全线性层）')
    parser.add_argument('--effective-batch-size', type=int, default=16,
                        help='有效训练 batch size（默认: 16）')
    args = parser.parse_args()

    is_rtx5090 = detect_rtx5090()
    use_rtx5090_opt = is_rtx5090 and not args.no_rtx5090_opt

    if is_rtx5090:
        if use_rtx5090_opt:
            logger.info("检测到RTX 5090，启用优化配置")
        else:
            logger.info("检测到RTX 5090，但优化已禁用")

    print_header()

    if not validate_environment():
        logger.error("环境验证失败，请检查依赖库")
        return 1

    logger.info(f"创建FlowChart专家训练器...")
    try:
        trainer = LoRATrainer(
            expert_type='flowchart',
            use_4bit=False,
            use_rtx5090_optimization=use_rtx5090_opt,
            lora_preset=args.lora_preset,
            effective_batch_size=args.effective_batch_size,
        )
    except Exception as e:
        logger.error(f"创建训练器失败: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return 1

    logger.info("设置模型和LoRA配置...")
    if not trainer.setup_model():
        logger.error("模型设置失败")
        return 1

    logger.info("准备训练数据...")
    if not trainer.prepare_data():
        logger.error("数据准备失败")
        return 1

    status = trainer.get_training_status()
    print(f"数据统计:")
    print(f"  - 训练样本: {status['train_samples']}")
    print(f"  - 验证样本: {status['val_samples']}")
    print(f"  - 数据集: flowchart_dataset.csv（1500条）")
    print()
    print("注意：1500条数据使用标准80:10:10划分策略")
    print()

    logger.info("开始训练...")
    print("=" * 80)
    print("训练开始 - 这可能需要较长时间，请耐心等待...")
    print("=" * 80)
    print()

    success = trainer.train()

    if success:
        print()
        print("=" * 80)
        print(" " * 25 + "训练成功完成！")
        print("=" * 80)
        print()

        path_cfg = get_path_config()
        output_path = path_cfg.PROJECT_ROOT / 'checkpoints' / 'lora_moe' / 'flowchart_expert'
        print(f"LoRA权重已保存至: {output_path}")
        print(f"检查点目录: {output_path / 'training_checkpoints'}")
        print()
        print("下一步:")
        print("  1. 可以使用该权重进行推理测试")
        print("  2. 继续训练General Expert")
        print()

        return 0
    else:
        print()
        print("=" * 80)
        print(" " * 28 + "训练失败")
        print("=" * 80)
        print()
        logger.error("训练过程中出现错误，请查看日志")
        return 1


if __name__ == "__main__":
    sys.exit(main())
