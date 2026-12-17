"""
项目配置中心
功能：统一管理所有路径、超参数、训练配置
环境：instruction_generator（单一Conda环境，transformers==4.57.0）
"""

import torch
from pathlib import Path
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

ALL_LINEAR_TARGET_MODULES: Tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)
# Archived Release v1.0.0 adapters (RevisionV4 NF4, Round 1 BF16, Legacy Exp2)
# were trained with these 4 attention projections; kept explicitly separate from
# the official framework default (ALL_LINEAR_TARGET_MODULES).
ATTENTION_TARGET_MODULES: Tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
)

@dataclass
class ModelConfig:
    """文本模型配置（用于Expert训练和推理）"""

    # 统一使用Qwen3-8B，所有Expert均基于此模型
    version: str = "qwen3_8b"

    def get_model_name(self) -> str:
        """获取完整模型名称"""
        return "Qwen3-8B"

    def get_model_size(self) -> str:
        """获取模型大小描述"""
        return "8B"


@dataclass
class VisionModelConfig:
    """视觉模型配置（论文 Table 1：Qwen3-VL-8B 用于 UI 设计截图与 FlowChart，BLIP-2 用于 MS COCO 图像）"""

    # 主视觉语言模型：Qwen3-VL-8B-Instruct；开放域图像描述模型：BLIP-2
    version: str = "qwen3"
    blip2_model_id: str = "Salesforce/blip2-opt-2.7b"

    # 支持的视觉后端列表
    SUPPORTED_VERSIONS: List[str] = None

    def __post_init__(self):
        """初始化支持的视觉模型列表"""
        if self.SUPPORTED_VERSIONS is None:
            self.SUPPORTED_VERSIONS = ["qwen3", "blip2"]

        # 验证版本
        if self.version not in self.SUPPORTED_VERSIONS:
            raise ValueError(
                f"不支持的视觉模型版本: {self.version}，"
                f"支持的版本: {self.SUPPORTED_VERSIONS}"
            )

    def get_model_name(self) -> str:
        """获取完整模型名称"""
        if self.version == "blip2":
            return "BLIP-2 (Salesforce/blip2-opt-2.7b)"
        return "Qwen3-VL-8B-Instruct"

    def get_model_size(self) -> str:
        """获取模型大小描述"""
        return "2.7B" if self.version == "blip2" else "8B"

class PathConfig:
    """路径配置类 - 管理所有项目路径"""

    def __init__(self):
        """初始化路径配置"""
        # ==================== 项目根目录 ====================
        self.PROJECT_ROOT = Path(__file__).parent.parent.resolve()

        # ==================== 基础模型路径 ====================
        self.BASE_MODELS_DIR = self.PROJECT_ROOT / "base_models"

        # Qwen3-8B模型路径（默认文本模型，所有Expert统一使用）
        self.QWEN3_8B_PATH = (
            self.BASE_MODELS_DIR / "qwen3-8B" / "Qwen" / "Qwen3-8B"
        )

        # 文本模型路径映射
        self.TEXT_MODEL_PATHS = {
            'qwen3_8b': self.QWEN3_8B_PATH,
        }

        # Qwen3-VL-8B模型路径（用于 UI 设计截图与 FlowChart 离线结构化识别）
        self.QWEN_VL_3_PATH = (
                self.BASE_MODELS_DIR / "qwen3-VL-8B" / "qwen" / "Qwen3-VL-8B-Instruct"
        )

        # BLIP-2模型路径（论文 Section 3.1.2 / Table 1：用于 MS COCO 开放域图像离线视觉实体提取）
        self.BLIP2_MODEL_PATH = (
                self.BASE_MODELS_DIR / "blip2-opt-2.7b"
        )

        # 视觉模型路径映射
        self.VISION_MODEL_PATHS = {
            'qwen3': self.QWEN_VL_3_PATH,
            'blip2': self.BLIP2_MODEL_PATH,
        }

        # ==================== 数据相关路径 ====================
        self.DATA_DIR = self.PROJECT_ROOT / "data"
        self.RAW_DATA_DIR = self.DATA_DIR / "raw"
        self.INTERIM_DATA_DIR = self.DATA_DIR / "interim"

        # 原始数据子目录
        self.RAW_IMAGE_DIR = self.RAW_DATA_DIR / "image"
        self.RAW_TEXT_DIR = self.RAW_DATA_DIR / "text"
        self.RAW_FLOWCHART_DIR = self.RAW_DATA_DIR / "flowchart"

        # 原始数据默认测试目录（用于批量识别脚本）
        self.COCO_1K_DIR = self.RAW_IMAGE_DIR / "coco_1k"
        self.COCO_500_DIR = self.RAW_IMAGE_DIR / "coco_500"
        self.DESIGN2CODE_DIR = self.RAW_IMAGE_DIR / "design2code_500"
        self.ROBOFLOW_FLOWCHART_DIR = self.RAW_FLOWCHART_DIR / "roboflow_flowchart"
        self.MDPI_FLOWCHART_DIR = self.RAW_FLOWCHART_DIR / "mdpi_flowchart"
        self.FLOWCHART_IMAGES_DIR = self.RAW_FLOWCHART_DIR / "diagrams"

        # 中间处理结果子目录
        self.INTERIM_IMAGE_DIR = self.INTERIM_DATA_DIR / "image"
        self.INTERIM_TEXT_DIR = self.INTERIM_DATA_DIR / "text"
        self.INTERIM_FLOWCHART_DIR = self.INTERIM_DATA_DIR / "flowchart"

        # ==================== 数据集路径 ====================
        # 最终训练数据集位于 data/dataset/ 下（与 raw/ 和 interim/ 同级）
        self.DATASET_DIR = self.DATA_DIR / "dataset"
        self.TEXT_DATASET_DIR = self.DATASET_DIR / "text"
        self.IMAGE_DATASET_DIR = self.DATASET_DIR / "image"
        self.FLOWCHART_DATASET_DIR = self.DATASET_DIR / "flowchart"
        self.GENERAL_DATASET_DIR = self.DATASET_DIR / "general"

        # 具体数据集文件
        self.IMAGE_DATASET_CSV = self.IMAGE_DATASET_DIR / "image_dataset.csv"

        # FlowChart数据集（单一版本 - 1500条数据）
        self.FLOWCHART_DATASET_CSV = self.FLOWCHART_DATASET_DIR / "flowchart_dataset.csv"

        # General数据集（不需要单独文件，动态加载text+image+flowchart）
        # self.GENERAL_DATASET_CSV - 已移除，General专家直接从三个数据源加载

        # 文本数据集（多个文件）
        self.TEXT_DATASET_FILES = {
            'CCHIT': self.TEXT_DATASET_DIR / "CCHIT_dataset.csv",
            'CM1': self.TEXT_DATASET_DIR / "CM1_dataset.csv",
            'GANNT': self.TEXT_DATASET_DIR / "GANNT_dataset.csv",
            'InfusionPump': self.TEXT_DATASET_DIR / "InfusionPump_dataset.csv",
            'Modis': self.TEXT_DATASET_DIR / "Modis_dataset.csv",
            'WARC': self.TEXT_DATASET_DIR / "WARC_dataset.csv"
        }

        # ==================== 推理输入路径 ====================
        self.INPUTS_DIR = self.PROJECT_ROOT / "inputs"
        self.INPUT_TEXT_DIR = self.INPUTS_DIR / "text"
        self.INPUT_IMAGE_DIR = self.INPUTS_DIR / "image"
        self.INPUT_FLOWCHART_DIR = self.INPUTS_DIR / "flowchart"

        # ==================== LoRA权重路径 ====================
        self.LORA_WEIGHTS_DIR = self.PROJECT_ROOT / "lora_weights"
        self.EXPERTS_DIR = self.LORA_WEIGHTS_DIR / "experts"

        # 各专家权重路径
        self.TEXT_EXPERT_WEIGHTS = self.EXPERTS_DIR / "text_expert"

        # Image Expert只有1个版本（数据集只有1个版本）
        self.IMAGE_EXPERT_WEIGHTS = self.EXPERTS_DIR / "image_expert"

        # FlowChart Expert（单一版本，使用qwen3_v3数据集）
        self.FLOWCHART_EXPERT_WEIGHTS = self.EXPERTS_DIR / "flowchart_expert"

        # General Expert（单一版本）
        self.GENERAL_EXPERT_WEIGHTS = self.EXPERTS_DIR / "general_expert"

        # ==================== Checkpoint路径 ====================
        self.CHECKPOINTS_DIR = self.PROJECT_ROOT / "checkpoints"

        # LoRA-MoE方法（主要方法）
        # 所有专家均使用exp4超参数搜索得到的最优配置 (r64, alpha128, dropout0.05)
        self.LORA_MOE_CKPTS = {
            'text': self.CHECKPOINTS_DIR / "lora_moe" / "text_expert",
            'image': self.CHECKPOINTS_DIR / "lora_moe" / "image_expert",
            'flowchart': self.CHECKPOINTS_DIR / "lora_moe" / "flowchart_expert",
            'general': self.CHECKPOINTS_DIR / "lora_moe" / "general_expert",
        }

        # LoRA-Single方法（对比基线）
        self.LORA_SINGLE_CKPT = self.CHECKPOINTS_DIR / "lora_single" / "unified_expert"

        # P-Tuning v2方法（对比基线）
        self.PTUNING_CKPTS = {
            'text': self.CHECKPOINTS_DIR / "p_tuning" / "text_expert",
            'image': self.CHECKPOINTS_DIR / "p_tuning" / "image_expert",
            'flowchart': self.CHECKPOINTS_DIR / "p_tuning" / "flowchart_expert",
            'general': self.CHECKPOINTS_DIR / "p_tuning" / "general_expert",
        }

        # Prompt Tuning方法（对比基线）
        self.PROMPT_TUNING_CKPTS = {
            'text': self.CHECKPOINTS_DIR / "prompt_tuning" / "text_expert",
            'image': self.CHECKPOINTS_DIR / "prompt_tuning" / "image_expert",
            'flowchart': self.CHECKPOINTS_DIR / "prompt_tuning" / "flowchart_expert",
            'general': self.CHECKPOINTS_DIR / "prompt_tuning" / "general_expert",
        }

        # Full Fine-tuning方法（最强基线）
        self.FULL_FINETUNING_CKPTS = {
            'text': self.CHECKPOINTS_DIR / "full_finetuning" / "text_expert",
            'image': self.CHECKPOINTS_DIR / "full_finetuning" / "image_expert",
            'flowchart': self.CHECKPOINTS_DIR / "full_finetuning" / "flowchart_expert",
            'general': self.CHECKPOINTS_DIR / "full_finetuning" / "general_expert",
        }

        # 专家LoRA权重映射（集中配置）
        # 指向 checkpoints/lora_moe/ 作为默认加载路径，与 LORA_MOE_CKPTS 保持一致
        self.EXPERT_LORA_PATHS = {
            # Text Expert
            'text': self.LORA_MOE_CKPTS['text'],
            'text_expert': self.LORA_MOE_CKPTS['text'],

            # Image Expert
            'image': self.LORA_MOE_CKPTS['image'],
            'image_expert': self.LORA_MOE_CKPTS['image'],

            # FlowChart Expert
            'flowchart': self.LORA_MOE_CKPTS['flowchart'],
            'flowchart_expert': self.LORA_MOE_CKPTS['flowchart'],

            # General Expert
            'general': self.LORA_MOE_CKPTS['general'],
            'general_expert': self.LORA_MOE_CKPTS['general'],
        }

        # 兼容旧版路径
        self.TEXT_EXPERT_CKPT = self.LORA_MOE_CKPTS['text']
        self.IMAGE_EXPERT_CKPT = self.LORA_MOE_CKPTS['image']
        self.FLOWCHART_EXPERT_CKPT = self.LORA_MOE_CKPTS['flowchart']

        # ==================== 输出路径 ====================
        self.OUTPUTS_DIR = self.PROJECT_ROOT / "outputs"
        self.GENERATED_INSTRUCTIONS_DIR = self.OUTPUTS_DIR / "generated_instructions"
        self.RECOGNITION_RESULTS_DIR = self.OUTPUTS_DIR / "recognition_results"  # 识别结果输出目录
        self.IMAGE_RECOGNITION_DIR = self.RECOGNITION_RESULTS_DIR / "image"
        self.FLOWCHART_RECOGNITION_DIR = self.RECOGNITION_RESULTS_DIR / "flowchart"
        self.EVALUATIONS_DIR = self.OUTPUTS_DIR / "evaluations"
        self.METRICS_DIR = self.EVALUATIONS_DIR / "metrics"
        self.COMPARISONS_DIR = self.EVALUATIONS_DIR / "comparisons"
        self.REPORTS_DIR = self.OUTPUTS_DIR / "reports"

        # ==================== 日志路径 ====================
        self.LOGS_DIR = self.PROJECT_ROOT / "logs"
        self.TRAINING_LOGS_DIR = self.LOGS_DIR / "training"
        self.INFERENCE_LOGS_DIR = self.LOGS_DIR / "inference"
        self.PREPROCESSING_LOGS_DIR = self.LOGS_DIR / "preprocessing"

    def get_text_model_path(self, version: str = None) -> Path:
        """
        获取文本模型路径

        Args:
            version: 模型版本（当前仅支持 'qwen3_8b'），None则使用默认版本

        Returns:
            Path: 模型路径
        """
        if version is None:
            model_cfg = get_model_config()
            version = model_cfg.version

        if version not in self.TEXT_MODEL_PATHS:
            raise ValueError(
                f"不支持的文本模型版本: {version}，"
                f"支持的版本: {list(self.TEXT_MODEL_PATHS.keys())}"
            )

        return self.TEXT_MODEL_PATHS[version]

    def get_vision_model_path(self, version: str = None) -> Path:
        """
        获取视觉模型路径

        Args:
            version: 模型版本（当前仅支持 'qwen3'），None则使用默认版本

        Returns:
            Path: 模型路径
        """
        if version is None:
            vision_cfg = get_vision_model_config()
            version = vision_cfg.version

        if version not in self.VISION_MODEL_PATHS:
            raise ValueError(
                f"不支持的视觉模型版本: {version}，"
                f"支持的版本: {list(self.VISION_MODEL_PATHS.keys())}"
            )

        return self.VISION_MODEL_PATHS[version]

    def get_expert_weight_path(self, expert_name: str, method: str = 'lora_moe') -> Path:
        """
        获取专家权重路径

        Args:
            expert_name: 专家名称（'text', 'image', 'flowchart', 'general'）
            method: 微调方法（'lora_moe', 'lora_single', 'p_tuning',
                    'prompt_tuning', 'full_finetuning'），默认使用 lora_moe

        Returns:
            Path: 权重路径
        """
        # 移除可能的_expert后缀，统一处理
        base_name = expert_name.replace('_expert', '')

        method_map = {
            'lora_moe': self.LORA_MOE_CKPTS,
            'p_tuning': self.PTUNING_CKPTS,
            'prompt_tuning': self.PROMPT_TUNING_CKPTS,
            'full_finetuning': self.FULL_FINETUNING_CKPTS,
        }

        if method == 'lora_single':
            return self.LORA_SINGLE_CKPT

        if method in method_map and base_name in method_map[method]:
            return method_map[method][base_name]

        # 兜底：使用 EXPERT_LORA_PATHS（指向 checkpoints/lora_moe/）
        if base_name in self.EXPERT_LORA_PATHS:
            return self.EXPERT_LORA_PATHS[base_name]

        return self.CHECKPOINTS_DIR / 'lora_moe' / f'{base_name}_expert'

    def get_checkpoint_path(self, expert_name: str) -> Path:
        """获取专家训练检查点路径"""
        return self.CHECKPOINTS_DIR / f"{expert_name}_training"

    def create_directories(self):
        """创建所有必要的目录"""
        dirs = [
            # LoRA和检查点
            self.LORA_WEIGHTS_DIR,
            self.EXPERTS_DIR,
            self.CHECKPOINTS_DIR,
            # 数据集目录
            self.TEXT_DATASET_DIR,
            self.IMAGE_DATASET_DIR,
            self.FLOWCHART_DATASET_DIR,
            self.GENERAL_DATASET_DIR,
            # 中间数据
            self.INTERIM_IMAGE_DIR,
            self.INTERIM_TEXT_DIR,
            self.INTERIM_FLOWCHART_DIR,
            # 推理输入
            self.INPUT_TEXT_DIR,
            self.INPUT_IMAGE_DIR,
            self.INPUT_FLOWCHART_DIR,
            # 输出
            self.GENERATED_INSTRUCTIONS_DIR,
            self.IMAGE_RECOGNITION_DIR,
            self.FLOWCHART_RECOGNITION_DIR,
            self.METRICS_DIR,
            self.COMPARISONS_DIR,
            self.REPORTS_DIR,
            # 日志
            self.TRAINING_LOGS_DIR,
            self.INFERENCE_LOGS_DIR,
            self.PREPROCESSING_LOGS_DIR,
        ]

        for directory in dirs:
            directory.mkdir(parents=True, exist_ok=True)

        print(f"✓ 已创建 {len(dirs)} 个必要目录")


@dataclass
class LoRAConfig:
    """LoRA超参数配置"""

    # LoRA rank (秩)
    rank: int = 64

    # LoRA alpha (缩放因子)
    alpha: int = 128

    # Dropout概率
    dropout: float = 0.05

    # 目标模块（应用LoRA的层）
    target_modules: List[str] = None

    # 任务类型
    task_type: str = "CAUSAL_LM"

    # 是否训练偏置
    bias: str = "none"

    def __post_init__(self):
        """
        设置默认目标模块（论文正文配置：Qwen3-8B 全线性层）。
        注：已发布历史权重（Release v1.0.0）实际仅注入 ATTENTION_TARGET_MODULES
        （q/k/v/o_proj），切勿将已有历史权重标注为全线性层训练。
        """
        if self.target_modules is None:
            self.target_modules = list(ALL_LINEAR_TARGET_MODULES)

    @classmethod
    def get_conservative_config(cls):
        """正文标准 Multi-Expert LoRA 配置（r=64, alpha=128, dropout=0.05, 全线性层）"""
        return cls(rank=64, alpha=128, dropout=0.05, target_modules=list(ALL_LINEAR_TARGET_MODULES))

    @classmethod
    def get_budget_matched_config(cls):
        """Budget-Matched 单 LoRA 配置（r=256, alpha=512, dropout=0.05, 全线性层）"""
        return cls(rank=256, alpha=512, dropout=0.05, target_modules=list(ALL_LINEAR_TARGET_MODULES))

    @classmethod
    def get_modality_id_config(cls):
        """Modality-ID 单 LoRA 配置（r=64, alpha=128, dropout=0.05, 全线性层）"""
        return cls(rank=64, alpha=128, dropout=0.05, target_modules=list(ALL_LINEAR_TARGET_MODULES))

    @classmethod
    def get_attention_only_config(cls, rank: int = 64, alpha: int = 128, dropout: float = 0.05):
        """4 注意力投影层配置（q_proj/k_proj/v_proj/o_proj；对应论文 Section 3.3.2 及归档权重）"""
        return cls(rank=rank, alpha=alpha, dropout=dropout, target_modules=list(ATTENTION_TARGET_MODULES))

    @classmethod
    def get_flowchart_config(cls, rank: int = 96, alpha: int = 192, dropout: float = 0.05):
        """FlowChart 高秩配置（对应论文 Section 4.2 / Table 9 的更高秩适配选项，默认 r=96, alpha=192）"""
        return cls(rank=rank, alpha=alpha, dropout=dropout, target_modules=list(ALL_LINEAR_TARGET_MODULES))

    @classmethod
    def get_aggressive_config(cls):
        """小秩实验配置（r=16, alpha=32, dropout=0.1）"""
        return cls(rank=16, alpha=32, dropout=0.1, target_modules=list(ALL_LINEAR_TARGET_MODULES))


@dataclass
class RouterConfig:
    """正文 MLP Router 训练与路由配置（AdamW, lr=5e-4, Top-2 输出级 Logit 融合）"""

    optimizer: str = "adamw"
    learning_rate: float = 5e-4
    weight_decay: float = 1e-2
    hidden_dims: Tuple[int, int] = (512, 256)
    num_experts: int = 4
    top_k: int = 2
    fusion_mode: str = "logit"


@dataclass
class TrainingConfig:
    """训练配置（默认严格遵循论文 Table 1 正式框架设置）"""

    # ==================== 基础配置（有效 batch = 16）====================
    batch_size: int = 2
    gradient_accumulation_steps: int = 8
    num_epochs: int = 10
    learning_rate: float = 2e-4

    # ==================== 优化器配置 ====================
    optimizer: str = "adamw_torch_fused"
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1

    # ==================== 学习率调度 ====================
    lr_scheduler_type: str = "cosine"

    # ==================== 早停耐心（按领域）====================
    early_stopping_patience_by_expert: Dict[str, int] = field(
        default_factory=lambda: {
            "text": 3,
            "general": 3,
            "image": 4,
            "flowchart": 4,
        }
    )

    # ==================== 日志与保存 ====================
    logging_steps: int = 10
    save_steps: int = 100
    save_total_limit: int = 3

    # ==================== 评估配置 ====================
    evaluation_strategy: str = "steps"
    eval_steps: int = 100

    # ==================== 精度配置（BF16+TF32 训练，FP16 推理）====================
    bf16: bool = True
    tf32: bool = True
    fp16: bool = False
    inference_dtype: str = "float16"
    max_grad_norm: float = 1.0
    seed: int = 42
    max_seq_length: int = 2048  # 支持长文本样本（FlowChart和Text数据集包含1000+ tokens的样本）

    # ==================== 数据集划分比例 ====================
    # 文本数据集（2472条）
    text_train_ratio: float = 0.8
    text_val_ratio: float = 0.1
    text_test_ratio: float = 0.1

    # 图像数据集（1000条）
    image_train_ratio: float = 0.8
    image_val_ratio: float = 0.1
    image_test_ratio: float = 0.1

    # FlowChart数据集（1500条）- 使用标准80:10:10划分
    flowchart_train_ratio: float = 0.8
    flowchart_val_ratio: float = 0.1
    flowchart_test_ratio: float = 0.1

@dataclass
class TrainingConfig4090:
    """针对RTX 4090优化的训练配置（保持与论文 Table 1 一致）"""

    # ===== 基础训练参数（4090优化，有效batch=16）=====
    batch_size = 8  # 从4提升到8（4090显存充足）
    gradient_accumulation_steps = 2  # 从4降到2（保持有效batch=16）
    num_epochs = 10
    learning_rate = 2e-4
    weight_decay = 0.01
    warmup_ratio = 0.1
    lr_scheduler_type = "cosine"
    max_seq_length = 2048  # 支持长文本（FlowChart和Text数据集包含长样本）

    # ===== 4090专属优化 =====
    use_flash_attention = True  # 启用Flash Attention 2（提速30%）
    bf16 = True  # 使用BF16（4090支持，比FP16更稳定）
    tf32 = True  # 启用TF32（4090特有，免费提速）

    # ===== 数据加载优化 =====
    dataloader_num_workers = 8  # 从2提升到8（充分利用CPU）
    dataloader_pin_memory = True
    dataloader_prefetch_factor = 4  # 预加载4个batch

    # ===== 梯度优化 =====
    gradient_checkpointing = False  # 4090显存足够，关闭以提速
    max_grad_norm = 1.0

    # ===== 保存策略 =====
    save_strategy = "epoch"
    save_total_limit = 2  # 只保留最好的2个检查点（节省空间）
    evaluation_strategy = "epoch"
    logging_steps = 5  # 从10降到5（更频繁的日志）

    # ===== 优化器配置 =====
    optimizer_type = "adamw_torch_fused"  # 融合优化器（4090提速15%）
    adam_beta1 = 0.9
    adam_beta2 = 0.999
    adam_epsilon = 1e-8


@dataclass
class PTuningV2Config:
    """P-Tuning v2配置（用于对比实验）"""

    # Prefix长度（virtual tokens数量）
    num_virtual_tokens: int = 20  # 根据论文推荐，适合中等任务

    # Encoder配置（针对24GB显存优化）
    encoder_hidden_size: int = 64  # 从128降至64，显存减半，质量影响<5%
    encoder_num_layers: int = 2  # MLP encoder的层数
    encoder_dropout: float = 0.1  # Dropout率

    # 任务类型
    task_type: str = "CAUSAL_LM"

    # Prefix投影（是否使用MLP重参数化）
    prefix_projection: bool = True

    @classmethod
    def get_default_config(cls):
        """默认配置（显存优化版）"""
        return cls(num_virtual_tokens=20, encoder_hidden_size=64)

    @classmethod
    def get_large_config(cls):
        """更大的配置（适合复杂任务且显存充足时）"""
        return cls(num_virtual_tokens=30, encoder_hidden_size=128)

    @classmethod
    def get_emergency_config(cls):
        """紧急显存优化配置（严重OOM时使用，质量损失10-15%）"""
        return cls(num_virtual_tokens=15, encoder_hidden_size=32)


@dataclass
class PromptTuningConfig:
    """Prompt Tuning配置（用于对比实验）"""

    # Soft prompt长度（virtual tokens数量）
    num_virtual_tokens: int = 10  # 更轻量的配置

    # Prompt初始化方式
    prompt_tuning_init: str = "RANDOM"  # RANDOM或TEXT
    prompt_tuning_init_text: Optional[str] = None  # 如果使用TEXT初始化

    # 任务类型
    task_type: str = "CAUSAL_LM"

    # Token嵌入维度（自动从模型获取）
    token_dim: Optional[int] = None

    @classmethod
    def get_default_config(cls):
        """默认配置"""
        return cls(num_virtual_tokens=10, prompt_tuning_init="RANDOM")

    @classmethod
    def get_large_config(cls):
        """更大的配置"""
        return cls(num_virtual_tokens=20, prompt_tuning_init="RANDOM")


@dataclass
class FullFineTuningConfig:
    """[历史高秩 LoRA 近似配置 / 非论文 Table 3 主基线]

    说明：尽管类名与历史脚本路径保留为 FullFineTuning 以兼容旧缓存，但实际采用的是
    高秩 LoRA（r=64, alpha=128, 4 注意力层）近似，并非真实全参数微调；论文最新版 Table 3
    已不包含 Full Fine-Tuning 基线。
    """

    # 使用高rank LoRA（保守高质量配置）
    use_high_rank_lora: bool = True
    lora_rank: int = 64  # exp4搜索最优值（与lora_moe保持一致）
    lora_alpha: int = 128  # 2倍rank
    lora_dropout: float = 0.05

    # 目标模块（仅attention层以节省显存）
    target_modules: List[str] = None

    # 训练配置（保守配置）
    learning_rate: float = 1e-4  # 比LoRA更小的学习率
    num_epochs: int = 3  # 适中的epochs
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1

    # 梯度裁剪（防止梯度爆炸）
    max_grad_norm: float = 0.5

    # 批次大小（保守配置）
    batch_size: int = 1  # 最保守batch size
    gradient_accumulation_steps: int = 16  # 有效batch=16

    # 序列长度（保守高质量配置）
    max_seq_length: int = 2048  # 覆盖90% Text + 70% FlowChart

    def __post_init__(self):
        """初始化target_modules"""
        if self.target_modules is None:
            # 仅覆盖注意力层（移除FFN以节省显存）
            self.target_modules = [
                "q_proj", "k_proj", "v_proj", "o_proj",  # 注意力层
            ]

    @classmethod
    def get_default_config(cls):
        """默认配置（保守高质量策略）"""
        return cls(
            lora_rank=64,
            lora_alpha=128,
            max_seq_length=2048,
            gradient_accumulation_steps=16,
            num_epochs=3
        )

    @classmethod
    def get_memory_efficient_config(cls):
        """显存高效配置（如果发生OOM时降级使用）

        相比默认配置：
        - rank保持16（质量优先）
        - max_seq_length降至1536（覆盖Text短样本+部分长样本）
        - 显存占用降低约10-15%
        """
        return cls(
            lora_rank=64,
            lora_alpha=128,
            max_seq_length=1536,
            gradient_accumulation_steps=16,
            num_epochs=3
        )

    @classmethod
    def get_balanced_config(cls):
        """平衡配置（质量与覆盖率平衡）"""
        return cls(
            lora_rank=12,
            lora_alpha=24,
            max_seq_length=1536,
            gradient_accumulation_steps=16,
            num_epochs=3
        )

    @classmethod
    def get_max_quality_config(cls):
        """最高质量配置（需要较大显存）

        警告：可能OOM，仅在有充足显存余量时使用
        """
        return cls(
            lora_rank=32,
            lora_alpha=64,
            max_seq_length=1536,
            gradient_accumulation_steps=8,
            num_epochs=3
        )

@dataclass
class InferenceConfig:
    """专家推理生成参数配置 - 统一管理所有专家的推理生成参数"""

    # 温度参数（0.3适合指令生成：稳定输出同时保留必要多样性）
    temperature: float = 0.3

    # Nucleus sampling
    top_p: float = 0.85

    # Top-k sampling
    top_k: int = 40

    # 重复惩罚
    repetition_penalty: float = 1.15

    # 最大生成token数（三段式指令通常不超过200 token，512为安全上限）
    max_new_tokens: int = 512


@dataclass
class DeviceConfig:
    """设备配置"""

    device: Optional[str] = None
    gpu_name: Optional[str] = None
    gpu_memory_gb: Optional[float] = None
    is_high_end_gpu: bool = False
    enable_streaming: bool = False  # 是否启用流式输出（默认关闭）

    def __post_init__(self):
        """自动检测设备和GPU型号"""
        if self.device is None:
            if torch.cuda.is_available():
                self.device = "cuda"
                self.gpu_name = torch.cuda.get_device_name(0)
                self.gpu_memory_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3

                # 检测是否为高端GPU（支持高效fp16推理）
                self.is_high_end_gpu = self._detect_high_end_gpu()

                print(f"[设备] 使用GPU: {self.gpu_name}")
                print(f"[设备] 显存: {self.gpu_memory_gb:.2f}GB")
                print(f"[设备] 高端GPU模式: {'是' if self.is_high_end_gpu else '否'}")
            else:
                self.device = "cpu"
                print("[设备] 使用CPU")

    def _detect_high_end_gpu(self) -> bool:
        """
        检测是否为高端GPU

        高端GPU定义（支持高效fp16，显存>=20GB）：
        - RTX 4090 (24GB)
        - RTX 4080 (16GB)
        - A100 (40GB/80GB)
        - H100 (80GB)
        - V100 (16GB/32GB)
        - A6000 (48GB)

        Returns:
            bool: 是否为高端GPU
        """
        if not self.gpu_name:
            return False

        gpu_lower = self.gpu_name.lower()

        # 高端GPU列表
        high_end_keywords = [
            '4090', '4080',  # RTX 40系高端
            'a100', 'h100', 'a6000',  # 数据中心GPU
            'v100',  # 上一代数据中心GPU
        ]

        # 检查关键词
        for keyword in high_end_keywords:
            if keyword in gpu_lower:
                return True

        # 备用判断：显存>=20GB也视为高端GPU
        if self.gpu_memory_gb and self.gpu_memory_gb >= 20.0:
            return True

        return False

    def get_device(self) -> str:
        """获取设备名称"""
        return self.device

    def get_gpu_info(self) -> dict:
        """
        获取GPU详细信息

        Returns:
            dict: GPU信息
        """
        return {
            'device': self.device,
            'gpu_name': self.gpu_name,
            'gpu_memory_gb': self.gpu_memory_gb,
            'is_high_end_gpu': self.is_high_end_gpu
        }

    def should_use_quantization(self) -> bool:
        """Keep inference precision independent of GPU tier."""
        return False

    def get_gpu_tier(self) -> str:
        """
        获取GPU性能分级

        Returns:
            str: GPU性能级别 ('low' / 'mid' / 'high')
        """
        if not torch.cuda.is_available():
            return 'low'

        # 高端GPU (>16GB 或在高端列表中)
        if self.is_high_end_gpu:
            return 'high'

        # 中端GPU (7.5-16GB, 包括8GB显卡如RTX 4060)
        if self.gpu_memory_gb and 7.5 <= self.gpu_memory_gb <= 16.0:
            return 'mid'

        # 低端GPU (<7.5GB)
        return 'low'

    def get_generation_config(self, task_type: str = 'flowchart') -> dict:
        """
        根据GPU性能获取生成配置参数

        Args:
            task_type: 任务类型 ('flowchart' 或 'image')

        Returns:
            dict: 生成配置参数
        """
        tier = self.get_gpu_tier()

        # FlowChart识别生成参数配置
        flowchart_configs = {
            'high': {
                'max_new_tokens': 4096,
                'batch_size': 4,
                'temperature': 0.3,
                'top_p': 0.85,
                'use_cache': True,
            },
            'mid': {
                'max_new_tokens': 2048,
                'batch_size': 2,
                'temperature': 0.5,
                'top_p': 0.9,
                'use_cache': True,
            },
            'low': {
                'max_new_tokens': 1024,
                'batch_size': 1,
                'temperature': 0.6,
                'top_p': 0.95,
                'use_cache': True,
            }
        }

        # 图像识别生成参数配置
        image_configs = {
            'high': {
                'max_new_tokens': 512,
                'batch_size': 4,
                'temperature': 0.3,
                'top_p': 0.85,
                'use_cache': True,
            },
            'mid': {
                'max_new_tokens': 200,
                'batch_size': 2,
                'temperature': 0.5,
                'top_p': 0.9,
                'use_cache': True,
            },
            'low': {
                'max_new_tokens': 150,
                'batch_size': 1,
                'temperature': 0.6,
                'top_p': 0.95,
                'use_cache': True,
            }
        }

        if task_type == 'flowchart':
            return flowchart_configs.get(tier, flowchart_configs['mid'])
        elif task_type == 'image':
            return image_configs.get(tier, image_configs['mid'])
        else:
            return flowchart_configs.get(tier, flowchart_configs['mid'])

# ==================== 全局配置实例 ====================
_path_config = None
_lora_config = None
_training_config = None
_inference_config = None
_device_config = None
_model_config = None  # 文本模型选择
_vision_model_config = None  # 视觉模型选择
_ptuning_config = None  # P-Tuning v2配置
_prompt_tuning_config = None  # Prompt Tuning配置
_full_finetuning_config = None  # Full Fine-tuning配置


def get_path_config() -> PathConfig:
    """获取路径配置单例"""
    global _path_config
    if _path_config is None:
        _path_config = PathConfig()
    return _path_config


def get_lora_config(config_type: str = "conservative") -> LoRAConfig:
    """
    获取LoRA配置

    Args:
        config_type: 'conservative' (默认正文 r=64 全线性层), 'budget_matched' (r=256),
                     'modality_id' (r=64), 'attention_only' (历史权重 q/k/v/o_proj), 'aggressive' (r=16)
    """
    key = (config_type or "conservative").strip().lower()
    if key == "budget_matched":
        return LoRAConfig.get_budget_matched_config()
    if key == "modality_id":
        return LoRAConfig.get_modality_id_config()
    if key == "attention_only":
        return LoRAConfig.get_attention_only_config()
    if key == "flowchart":
        return LoRAConfig.get_flowchart_config()
    if key == "aggressive":
        return LoRAConfig.get_aggressive_config()
    return LoRAConfig.get_conservative_config()


def get_router_config() -> RouterConfig:
    """获取 MLP Router 默认配置（AdamW, lr=5e-4, Top-2 输出级 Logit 融合）"""
    return RouterConfig()


def get_training_config() -> TrainingConfig:
    """获取训练配置（每次返回独立实例，避免全局状态相互污染）"""
    return TrainingConfig()


def get_ptuning_config(config_type: str = "default") -> PTuningV2Config:
    """
    获取P-Tuning v2配置

    Args:
        config_type: 'default' 或 'large'
    """
    global _ptuning_config
    if _ptuning_config is None:
        if config_type == "large":
            _ptuning_config = PTuningV2Config.get_large_config()
        else:
            _ptuning_config = PTuningV2Config.get_default_config()
    return _ptuning_config


def get_prompt_tuning_config(config_type: str = "default") -> PromptTuningConfig:
    """
    获取Prompt Tuning配置

    Args:
        config_type: 'default' 或 'large'
    """
    global _prompt_tuning_config
    if _prompt_tuning_config is None:
        if config_type == "large":
            _prompt_tuning_config = PromptTuningConfig.get_large_config()
        else:
            _prompt_tuning_config = PromptTuningConfig.get_default_config()
    return _prompt_tuning_config


def get_full_finetuning_config(config_type: str = "default") -> FullFineTuningConfig:
    """
    获取Full Fine-tuning配置单例

    Args:
        config_type: 配置类型
            - 'default': 默认配置（rank=64，接近全参数微调）
            - 'memory_efficient': 显存优化配置（rank=32，显存占用更低）
    """
    global _full_finetuning_config
    if _full_finetuning_config is None:
        if config_type == "memory_efficient":
            _full_finetuning_config = FullFineTuningConfig.get_memory_efficient_config()
        else:
            _full_finetuning_config = FullFineTuningConfig.get_default_config()
    return _full_finetuning_config


def get_inference_config() -> InferenceConfig:
    """获取推理生成参数配置单例"""
    global _inference_config
    if _inference_config is None:
        _inference_config = InferenceConfig()
    return _inference_config


def get_device_config() -> DeviceConfig:
    """获取设备配置单例"""
    global _device_config
    if _device_config is None:
        _device_config = DeviceConfig()
    return _device_config


def set_streaming_mode(enable: bool):
    """
    设置流式输出模式

    Args:
        enable: True启用流式输出，False禁用
    """
    global _device_config
    if _device_config is None:
        _device_config = DeviceConfig()
    _device_config.enable_streaming = enable
    print(f"流式输出模式: {'启用' if enable else '禁用'}")


def get_model_config(version: str = None) -> ModelConfig:
    """
    获取文本模型配置（始终返回Qwen3-8B配置）

    Args:
        version: 保留参数以维持接口兼容性，实际忽略（固定使用qwen3_8b）
    """
    global _model_config
    if _model_config is None:
        _model_config = ModelConfig()
    return _model_config





def get_vision_model_config(version: str = None) -> VisionModelConfig:
    """
    获取视觉模型配置（论文 Table 1：'qwen3' 为 Qwen3-VL-8B-Instruct，'blip2' 为 BLIP-2）

    Args:
        version: 'qwen3'（默认，用于 UI 截图与 FlowChart）或 'blip2'（用于 MS COCO 图像）
    """
    global _vision_model_config
    if version is not None:
        return VisionModelConfig(version=version)
    if _vision_model_config is None:
        _vision_model_config = VisionModelConfig()
    return _vision_model_config


def set_vision_model_version(version: str):
    """
    切换视觉模型版本

    Args:
        version: 支持 'qwen3' (Qwen3-VL-8B-Instruct) 或 'blip2' (BLIP-2)
    """
    global _vision_model_config
    _vision_model_config = VisionModelConfig(version=version)
    print(f"✓ 已切换视觉模型版本: {version}")
    print(f"  模型: {_vision_model_config.get_model_name()}")


def validate_config() -> tuple:
    """
    验证所有配置

    Returns:
        tuple: (是否通过验证, 错误/警告信息列表)
    """
    messages = []
    is_valid = True

    print("\n" + "=" * 60)
    print("配置验证中...")
    print("=" * 60)

    # 1. 验证路径
    path_cfg = get_path_config()

    print("\n[1/5] 检查基础模型路径...")

    # 检查默认文本模型（Qwen3-8B）
    qwen3_8b_path = path_cfg.QWEN3_8B_PATH
    if not qwen3_8b_path.exists():
        messages.append(f"❌ Qwen3-8B模型未找到: {qwen3_8b_path}")
        is_valid = False
    else:
        print(f"✓ Qwen3-8B模型路径正确")

    # 检查视觉模型（Qwen3-VL-8B）
    vision_path = path_cfg.get_vision_model_path('qwen3')
    if not vision_path.exists():
        messages.append(f"⚠ Qwen3-VL-8B 模型未找到: {vision_path}")
        print(f"⚠ Qwen3-VL-8B 模型未找到（如暂未下载可忽略）")
    else:
        print(f"✓ Qwen3-VL-8B 视觉模型路径正确")

    # 2. 验证数据集
    print("\n[2/5] 检查数据集...")
    if path_cfg.IMAGE_DATASET_CSV.exists():
        print(f"✓ 图像数据集存在")
    else:
        messages.append(f"⚠ 图像数据集未找到: {path_cfg.IMAGE_DATASET_CSV}")

    text_dataset_count = sum(1 for f in path_cfg.TEXT_DATASET_FILES.values() if f.exists())
    print(f"✓ 找到 {text_dataset_count}/{len(path_cfg.TEXT_DATASET_FILES)} 个文本数据集文件")

    if not path_cfg.FLOWCHART_DATASET_CSV.exists():
        messages.append(f"⚠ FlowChart数据集未找到（可能尚未创建）: {path_cfg.FLOWCHART_DATASET_CSV}")

    # 3. 验证CUDA环境
    print("\n[3/5] 检查CUDA环境...")
    device_cfg = get_device_config()

    if device_cfg.device != "cuda":
        messages.append("⚠ CUDA不可用，将使用CPU模式（速度极慢）")
    else:
        print(f"✓ CUDA可用")

    # 4. 验证必要依赖
    print("\n[4/5] 检查依赖库...")
    required_packages = {
        'transformers': '模型加载',
        'torch': 'PyTorch框架',
        'peft': 'LoRA训练',
    }

    for package, description in required_packages.items():
        try:
            __import__(package)
            print(f"✓ {package} ({description})")
        except ImportError:
            messages.append(f"❌ 缺少依赖: {package} - {description}")
            is_valid = False

    # 5. 创建必要目录
    print("\n[5/5] 创建必要目录...")
    try:
        path_cfg.create_directories()
    except Exception as e:
        messages.append(f"❌ 创建目录失败: {str(e)}")
        is_valid = False

    # 输出验证结果
    print("\n" + "=" * 60)
    print("验证结果")
    print("=" * 60)

    if is_valid:
        print("✓ 配置验证通过")
    else:
        print("✗ 配置验证失败，请修复以下问题：")

    for msg in messages:
        print(f"  {msg}")

    print("=" * 60 + "\n")

    return is_valid, messages