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
@dataclass
class ModelConfig:
    version: str = "qwen3_8b"

    def get_model_name(self) -> str:
        return "Qwen3-8B"

    def get_model_size(self) -> str:
        return "8B"


@dataclass
class VisionModelConfig:
    version: str = "qwen3"
    blip2_model_id: str = "Salesforce/blip2-opt-2.7b"

    SUPPORTED_VERSIONS: List[str] = None

    def __post_init__(self):
        if self.SUPPORTED_VERSIONS is None:
            self.SUPPORTED_VERSIONS = ["qwen3", "blip2"]

        if self.version not in self.SUPPORTED_VERSIONS:
            raise ValueError(
                f"不支持的视觉模型版本: {self.version}，"
                f"支持的版本: {self.SUPPORTED_VERSIONS}"
            )

    def get_model_name(self) -> str:
        if self.version == "blip2":
            return "BLIP-2 (Salesforce/blip2-opt-2.7b)"
        return "Qwen3-VL-8B-Instruct"

    def get_model_size(self) -> str:
        return "2.7B" if self.version == "blip2" else "8B"

class PathConfig:
    def __init__(self):
        self.PROJECT_ROOT = Path(__file__).parent.parent.resolve()

        self.BASE_MODELS_DIR = self.PROJECT_ROOT / "base_models"

        self.QWEN3_8B_PATH = (
            self.BASE_MODELS_DIR / "qwen3-8B" / "Qwen" / "Qwen3-8B"
        )

        self.TEXT_MODEL_PATHS = {
            'qwen3_8b': self.QWEN3_8B_PATH,
        }

        self.QWEN_VL_3_PATH = (
                self.BASE_MODELS_DIR / "qwen3-VL-8B" / "qwen" / "Qwen3-VL-8B-Instruct"
        )

        self.BLIP2_MODEL_PATH = (
                self.BASE_MODELS_DIR / "blip2-opt-2.7b"
        )

        self.VISION_MODEL_PATHS = {
            'qwen3': self.QWEN_VL_3_PATH,
            'blip2': self.BLIP2_MODEL_PATH,
        }

        self.DATA_DIR = self.PROJECT_ROOT / "data"
        self.RAW_DATA_DIR = self.DATA_DIR / "raw"
        self.INTERIM_DATA_DIR = self.DATA_DIR / "interim"

        self.RAW_IMAGE_DIR = self.RAW_DATA_DIR / "image"
        self.RAW_TEXT_DIR = self.RAW_DATA_DIR / "text"
        self.RAW_FLOWCHART_DIR = self.RAW_DATA_DIR / "flowchart"

        self.COCO_1K_DIR = self.RAW_IMAGE_DIR / "coco_1k"
        self.COCO_500_DIR = self.RAW_IMAGE_DIR / "coco_500"
        self.DESIGN2CODE_DIR = self.RAW_IMAGE_DIR / "design2code_500"
        self.ROBOFLOW_FLOWCHART_DIR = self.RAW_FLOWCHART_DIR / "roboflow_flowchart"
        self.MDPI_FLOWCHART_DIR = self.RAW_FLOWCHART_DIR / "mdpi_flowchart"
        self.FLOWCHART_IMAGES_DIR = self.RAW_FLOWCHART_DIR / "diagrams"

        self.INTERIM_IMAGE_DIR = self.INTERIM_DATA_DIR / "image"
        self.INTERIM_TEXT_DIR = self.INTERIM_DATA_DIR / "text"
        self.INTERIM_FLOWCHART_DIR = self.INTERIM_DATA_DIR / "flowchart"

        self.DATASET_DIR = self.DATA_DIR / "dataset"
        self.TEXT_DATASET_DIR = self.DATASET_DIR / "text"
        self.IMAGE_DATASET_DIR = self.DATASET_DIR / "image"
        self.FLOWCHART_DATASET_DIR = self.DATASET_DIR / "flowchart"
        self.GENERAL_DATASET_DIR = self.DATASET_DIR / "general"

        self.IMAGE_DATASET_CSV = self.IMAGE_DATASET_DIR / "image_dataset.csv"

        self.FLOWCHART_DATASET_CSV = self.FLOWCHART_DATASET_DIR / "flowchart_dataset.csv"

        self.TEXT_DATASET_FILES = {
            'CCHIT': self.TEXT_DATASET_DIR / "CCHIT_dataset.csv",
            'CM1': self.TEXT_DATASET_DIR / "CM1_dataset.csv",
            'GANNT': self.TEXT_DATASET_DIR / "GANNT_dataset.csv",
            'InfusionPump': self.TEXT_DATASET_DIR / "InfusionPump_dataset.csv",
            'Modis': self.TEXT_DATASET_DIR / "Modis_dataset.csv",
            'WARC': self.TEXT_DATASET_DIR / "WARC_dataset.csv"
        }

        self.INPUTS_DIR = self.PROJECT_ROOT / "inputs"
        self.INPUT_TEXT_DIR = self.INPUTS_DIR / "text"
        self.INPUT_IMAGE_DIR = self.INPUTS_DIR / "image"
        self.INPUT_FLOWCHART_DIR = self.INPUTS_DIR / "flowchart"

        self.LORA_WEIGHTS_DIR = self.PROJECT_ROOT / "lora_weights"
        self.EXPERTS_DIR = self.LORA_WEIGHTS_DIR / "experts"

        self.TEXT_EXPERT_WEIGHTS = self.EXPERTS_DIR / "text_expert"

        self.IMAGE_EXPERT_WEIGHTS = self.EXPERTS_DIR / "image_expert"

        self.FLOWCHART_EXPERT_WEIGHTS = self.EXPERTS_DIR / "flowchart_expert"

        self.GENERAL_EXPERT_WEIGHTS = self.EXPERTS_DIR / "general_expert"

        self.CHECKPOINTS_DIR = self.PROJECT_ROOT / "checkpoints"

        self.LORA_MOE_CKPTS = {
            'text': self.CHECKPOINTS_DIR / "lora_moe" / "text_expert",
            'image': self.CHECKPOINTS_DIR / "lora_moe" / "image_expert",
            'flowchart': self.CHECKPOINTS_DIR / "lora_moe" / "flowchart_expert",
            'general': self.CHECKPOINTS_DIR / "lora_moe" / "general_expert",
        }

        self.LORA_SINGLE_CKPT = self.CHECKPOINTS_DIR / "lora_single" / "unified_expert"

        self.PTUNING_CKPTS = {
            'text': self.CHECKPOINTS_DIR / "p_tuning" / "text_expert",
            'image': self.CHECKPOINTS_DIR / "p_tuning" / "image_expert",
            'flowchart': self.CHECKPOINTS_DIR / "p_tuning" / "flowchart_expert",
            'general': self.CHECKPOINTS_DIR / "p_tuning" / "general_expert",
        }

        self.PROMPT_TUNING_CKPTS = {
            'text': self.CHECKPOINTS_DIR / "prompt_tuning" / "text_expert",
            'image': self.CHECKPOINTS_DIR / "prompt_tuning" / "image_expert",
            'flowchart': self.CHECKPOINTS_DIR / "prompt_tuning" / "flowchart_expert",
            'general': self.CHECKPOINTS_DIR / "prompt_tuning" / "general_expert",
        }

        self.EXPERT_LORA_PATHS = {
            'text': self.LORA_MOE_CKPTS['text'],
            'text_expert': self.LORA_MOE_CKPTS['text'],

            'image': self.LORA_MOE_CKPTS['image'],
            'image_expert': self.LORA_MOE_CKPTS['image'],

            'flowchart': self.LORA_MOE_CKPTS['flowchart'],
            'flowchart_expert': self.LORA_MOE_CKPTS['flowchart'],

            'general': self.LORA_MOE_CKPTS['general'],
            'general_expert': self.LORA_MOE_CKPTS['general'],
        }

        self.TEXT_EXPERT_CKPT = self.LORA_MOE_CKPTS['text']
        self.IMAGE_EXPERT_CKPT = self.LORA_MOE_CKPTS['image']
        self.FLOWCHART_EXPERT_CKPT = self.LORA_MOE_CKPTS['flowchart']

        self.OUTPUTS_DIR = self.PROJECT_ROOT / "outputs"
        self.GENERATED_INSTRUCTIONS_DIR = self.OUTPUTS_DIR / "generated_instructions"
        self.RECOGNITION_RESULTS_DIR = self.OUTPUTS_DIR / "recognition_results"
        self.IMAGE_RECOGNITION_DIR = self.RECOGNITION_RESULTS_DIR / "image"
        self.FLOWCHART_RECOGNITION_DIR = self.RECOGNITION_RESULTS_DIR / "flowchart"
        self.EVALUATIONS_DIR = self.OUTPUTS_DIR / "evaluations"
        self.METRICS_DIR = self.EVALUATIONS_DIR / "metrics"
        self.COMPARISONS_DIR = self.EVALUATIONS_DIR / "comparisons"
        self.REPORTS_DIR = self.OUTPUTS_DIR / "reports"

        self.LOGS_DIR = self.PROJECT_ROOT / "logs"
        self.TRAINING_LOGS_DIR = self.LOGS_DIR / "training"
        self.INFERENCE_LOGS_DIR = self.LOGS_DIR / "inference"
        self.PREPROCESSING_LOGS_DIR = self.LOGS_DIR / "preprocessing"

    def get_text_model_path(self, version: str = None) -> Path:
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
        base_name = expert_name.replace('_expert', '')

        method_map = {
            'lora_moe': self.LORA_MOE_CKPTS,
            'p_tuning': self.PTUNING_CKPTS,
            'prompt_tuning': self.PROMPT_TUNING_CKPTS,
        }

        if method == 'lora_single':
            return self.LORA_SINGLE_CKPT

        if method in method_map and base_name in method_map[method]:
            return method_map[method][base_name]

        if base_name in self.EXPERT_LORA_PATHS:
            return self.EXPERT_LORA_PATHS[base_name]

        return self.CHECKPOINTS_DIR / 'lora_moe' / f'{base_name}_expert'

    def get_checkpoint_path(self, expert_name: str) -> Path:
        return self.CHECKPOINTS_DIR / f"{expert_name}_training"

    def create_directories(self):
        dirs = [
            self.LORA_WEIGHTS_DIR,
            self.EXPERTS_DIR,
            self.CHECKPOINTS_DIR,
            self.TEXT_DATASET_DIR,
            self.IMAGE_DATASET_DIR,
            self.FLOWCHART_DATASET_DIR,
            self.GENERAL_DATASET_DIR,
            self.INTERIM_IMAGE_DIR,
            self.INTERIM_TEXT_DIR,
            self.INTERIM_FLOWCHART_DIR,
            self.INPUT_TEXT_DIR,
            self.INPUT_IMAGE_DIR,
            self.INPUT_FLOWCHART_DIR,
            self.GENERATED_INSTRUCTIONS_DIR,
            self.IMAGE_RECOGNITION_DIR,
            self.FLOWCHART_RECOGNITION_DIR,
            self.METRICS_DIR,
            self.COMPARISONS_DIR,
            self.REPORTS_DIR,
            self.TRAINING_LOGS_DIR,
            self.INFERENCE_LOGS_DIR,
            self.PREPROCESSING_LOGS_DIR,
        ]

        for directory in dirs:
            directory.mkdir(parents=True, exist_ok=True)

        print(f"✓ 已创建 {len(dirs)} 个必要目录")


@dataclass
class LoRAConfig:
    rank: int = 64

    alpha: int = 128

    dropout: float = 0.05

    target_modules: List[str] = None

    task_type: str = "CAUSAL_LM"

    bias: str = "none"

    def __post_init__(self):
        if self.target_modules is None:
            self.target_modules = list(ALL_LINEAR_TARGET_MODULES)

    @classmethod
    def get_conservative_config(cls):
        return cls(rank=64, alpha=128, dropout=0.05, target_modules=list(ALL_LINEAR_TARGET_MODULES))

    @classmethod
    def get_budget_matched_config(cls):
        return cls(rank=256, alpha=512, dropout=0.05, target_modules=list(ALL_LINEAR_TARGET_MODULES))

    @classmethod
    def get_modality_id_config(cls):
        return cls(rank=64, alpha=128, dropout=0.05, target_modules=list(ALL_LINEAR_TARGET_MODULES))

    @classmethod
    def get_flowchart_config(cls, rank: int = 96, alpha: int = 192, dropout: float = 0.05):
        return cls(rank=rank, alpha=alpha, dropout=dropout, target_modules=list(ALL_LINEAR_TARGET_MODULES))

    @classmethod
    def get_aggressive_config(cls):
        return cls(rank=16, alpha=32, dropout=0.1, target_modules=list(ALL_LINEAR_TARGET_MODULES))


@dataclass
class RouterConfig:
    optimizer: str = "adamw"
    learning_rate: float = 5e-4
    weight_decay: float = 1e-2
    hidden_dims: Tuple[int, int] = (512, 256)
    num_experts: int = 4
    top_k: int = 2
    fusion_mode: str = "logit"


@dataclass
class TrainingConfig:
    batch_size: int = 2
    gradient_accumulation_steps: int = 8
    num_epochs: int = 10
    learning_rate: float = 2e-4

    optimizer: str = "adamw_torch_fused"
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1

    lr_scheduler_type: str = "cosine"

    early_stopping_patience_by_expert: Dict[str, int] = field(
        default_factory=lambda: {
            "text": 3,
            "general": 3,
            "image": 4,
            "flowchart": 4,
        }
    )

    logging_steps: int = 10
    save_steps: int = 100
    save_total_limit: int = 3

    evaluation_strategy: str = "steps"
    eval_steps: int = 100

    bf16: bool = True
    tf32: bool = True
    fp16: bool = False
    inference_dtype: str = "float16"
    max_grad_norm: float = 1.0
    seed: int = 42
    max_seq_length: int = 2048

    text_train_ratio: float = 0.8
    text_val_ratio: float = 0.1
    text_test_ratio: float = 0.1

    image_train_ratio: float = 0.8
    image_val_ratio: float = 0.1
    image_test_ratio: float = 0.1

    flowchart_train_ratio: float = 0.8
    flowchart_val_ratio: float = 0.1
    flowchart_test_ratio: float = 0.1

@dataclass
class TrainingConfig5090:
    batch_size = 8
    gradient_accumulation_steps = 2
    num_epochs = 10
    learning_rate = 2e-4
    weight_decay = 0.01
    warmup_ratio = 0.1
    lr_scheduler_type = "cosine"
    max_seq_length = 2048

    use_flash_attention = True
    bf16 = True
    tf32 = True

    dataloader_num_workers = 8
    dataloader_pin_memory = True
    dataloader_prefetch_factor = 4

    gradient_checkpointing = False
    max_grad_norm = 1.0

    save_strategy = "epoch"
    save_total_limit = 2
    evaluation_strategy = "epoch"
    logging_steps = 5

    optimizer_type = "adamw_torch_fused"
    adam_beta1 = 0.9
    adam_beta2 = 0.999
    adam_epsilon = 1e-8


@dataclass
class PTuningV2Config:
    num_virtual_tokens: int = 20

    encoder_hidden_size: int = 64
    encoder_num_layers: int = 2
    encoder_dropout: float = 0.1

    task_type: str = "CAUSAL_LM"

    prefix_projection: bool = True

    @classmethod
    def get_default_config(cls):
        return cls(num_virtual_tokens=20, encoder_hidden_size=64)

    @classmethod
    def get_large_config(cls):
        return cls(num_virtual_tokens=30, encoder_hidden_size=128)

    @classmethod
    def get_emergency_config(cls):
        return cls(num_virtual_tokens=15, encoder_hidden_size=32)


@dataclass
class PromptTuningConfig:
    num_virtual_tokens: int = 10

    prompt_tuning_init: str = "RANDOM"
    prompt_tuning_init_text: Optional[str] = None

    task_type: str = "CAUSAL_LM"

    token_dim: Optional[int] = None

    @classmethod
    def get_default_config(cls):
        return cls(num_virtual_tokens=10, prompt_tuning_init="RANDOM")

    @classmethod
    def get_large_config(cls):
        return cls(num_virtual_tokens=20, prompt_tuning_init="RANDOM")


@dataclass
class InferenceConfig:
    temperature: float = 0.3

    top_p: float = 0.85

    top_k: int = 40

    repetition_penalty: float = 1.15

    max_new_tokens: int = 512


@dataclass
class DeviceConfig:
    device: Optional[str] = None
    gpu_name: Optional[str] = None
    gpu_memory_gb: Optional[float] = None
    is_high_end_gpu: bool = False
    enable_streaming: bool = False

    def __post_init__(self):
        if self.device is None:
            if torch.cuda.is_available():
                self.device = "cuda"
                self.gpu_name = torch.cuda.get_device_name(0)
                self.gpu_memory_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3

                self.is_high_end_gpu = self._detect_high_end_gpu()

                print(f"[设备] 使用GPU: {self.gpu_name}")
                print(f"[设备] 显存: {self.gpu_memory_gb:.2f}GB")
                print(f"[设备] 高端GPU模式: {'是' if self.is_high_end_gpu else '否'}")
            else:
                self.device = "cpu"
                print("[设备] 使用CPU")

    def _detect_high_end_gpu(self) -> bool:
        if not self.gpu_name:
            return False

        gpu_lower = self.gpu_name.lower()

        high_end_keywords = [
            '5090', '5080', '4080',
            'a100', 'h100', 'a6000',
            'v100',
        ]

        for keyword in high_end_keywords:
            if keyword in gpu_lower:
                return True

        if self.gpu_memory_gb and self.gpu_memory_gb >= 20.0:
            return True

        return False

    def get_device(self) -> str:
        return self.device

    def get_gpu_info(self) -> dict:
        return {
            'device': self.device,
            'gpu_name': self.gpu_name,
            'gpu_memory_gb': self.gpu_memory_gb,
            'is_high_end_gpu': self.is_high_end_gpu
        }

    def should_use_quantization(self) -> bool:
        return False

    def get_gpu_tier(self) -> str:
        if not torch.cuda.is_available():
            return 'low'

        if self.is_high_end_gpu:
            return 'high'

        if self.gpu_memory_gb and 7.5 <= self.gpu_memory_gb <= 16.0:
            return 'mid'

        return 'low'

    def get_generation_config(self, task_type: str = 'flowchart') -> dict:
        tier = self.get_gpu_tier()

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

_path_config = None
_lora_config = None
_training_config = None
_inference_config = None
_device_config = None
_model_config = None
_vision_model_config = None
_ptuning_config = None
_prompt_tuning_config = None


def get_path_config() -> PathConfig:
    global _path_config
    if _path_config is None:
        _path_config = PathConfig()
    return _path_config


def get_lora_config(config_type: str = "conservative") -> LoRAConfig:
    key = (config_type or "conservative").strip().lower()
    if key == "budget_matched":
        return LoRAConfig.get_budget_matched_config()
    if key == "modality_id":
        return LoRAConfig.get_modality_id_config()
    if key == "flowchart":
        return LoRAConfig.get_flowchart_config()
    if key == "aggressive":
        return LoRAConfig.get_aggressive_config()
    return LoRAConfig.get_conservative_config()


def get_router_config() -> RouterConfig:
    return RouterConfig()


def get_training_config() -> TrainingConfig:
    return TrainingConfig()


def get_ptuning_config(config_type: str = "default") -> PTuningV2Config:
    global _ptuning_config
    if _ptuning_config is None:
        if config_type == "large":
            _ptuning_config = PTuningV2Config.get_large_config()
        else:
            _ptuning_config = PTuningV2Config.get_default_config()
    return _ptuning_config


def get_prompt_tuning_config(config_type: str = "default") -> PromptTuningConfig:
    global _prompt_tuning_config
    if _prompt_tuning_config is None:
        if config_type == "large":
            _prompt_tuning_config = PromptTuningConfig.get_large_config()
        else:
            _prompt_tuning_config = PromptTuningConfig.get_default_config()
    return _prompt_tuning_config


def get_inference_config() -> InferenceConfig:
    global _inference_config
    if _inference_config is None:
        _inference_config = InferenceConfig()
    return _inference_config


def get_device_config() -> DeviceConfig:
    global _device_config
    if _device_config is None:
        _device_config = DeviceConfig()
    return _device_config


def set_streaming_mode(enable: bool):
    global _device_config
    if _device_config is None:
        _device_config = DeviceConfig()
    _device_config.enable_streaming = enable
    print(f"流式输出模式: {'启用' if enable else '禁用'}")


def get_model_config(version: str = None) -> ModelConfig:
    global _model_config
    if _model_config is None:
        _model_config = ModelConfig()
    return _model_config





def get_vision_model_config(version: str = None) -> VisionModelConfig:
    global _vision_model_config
    if version is not None:
        return VisionModelConfig(version=version)
    if _vision_model_config is None:
        _vision_model_config = VisionModelConfig()
    return _vision_model_config


def set_vision_model_version(version: str):
    global _vision_model_config
    _vision_model_config = VisionModelConfig(version=version)
    print(f"✓ 已切换视觉模型版本: {version}")
    print(f"  模型: {_vision_model_config.get_model_name()}")


def validate_config() -> tuple:
    messages = []
    is_valid = True

    print("\n" + "=" * 60)
    print("配置验证中...")
    print("=" * 60)

    path_cfg = get_path_config()

    print("\n[1/5] 检查基础模型路径...")

    qwen3_8b_path = path_cfg.QWEN3_8B_PATH
    if not qwen3_8b_path.exists():
        messages.append(f"❌ Qwen3-8B模型未找到: {qwen3_8b_path}")
        is_valid = False
    else:
        print(f"✓ Qwen3-8B模型路径正确")

    vision_path = path_cfg.get_vision_model_path('qwen3')
    if not vision_path.exists():
        messages.append(f"⚠ Qwen3-VL-8B 模型未找到: {vision_path}")
        print(f"⚠ Qwen3-VL-8B 模型未找到（如暂未下载可忽略）")
    else:
        print(f"✓ Qwen3-VL-8B 视觉模型路径正确")

    print("\n[2/5] 检查数据集...")
    if path_cfg.IMAGE_DATASET_CSV.exists():
        print(f"✓ 图像数据集存在")
    else:
        messages.append(f"⚠ 图像数据集未找到: {path_cfg.IMAGE_DATASET_CSV}")

    text_dataset_count = sum(1 for f in path_cfg.TEXT_DATASET_FILES.values() if f.exists())
    print(f"✓ 找到 {text_dataset_count}/{len(path_cfg.TEXT_DATASET_FILES)} 个文本数据集文件")

    if not path_cfg.FLOWCHART_DATASET_CSV.exists():
        messages.append(f"⚠ FlowChart数据集未找到（可能尚未创建）: {path_cfg.FLOWCHART_DATASET_CSV}")

    print("\n[3/5] 检查CUDA环境...")
    device_cfg = get_device_config()

    if device_cfg.device != "cuda":
        messages.append("⚠ CUDA不可用，将使用CPU模式（速度极慢）")
    else:
        print(f"✓ CUDA可用")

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

    print("\n[5/5] 创建必要目录...")
    try:
        path_cfg.create_directories()
    except Exception as e:
        messages.append(f"❌ 创建目录失败: {str(e)}")
        is_valid = False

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
