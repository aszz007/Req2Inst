import json
from pathlib import Path
from typing import Optional, Union

from src.experts.base_expert import BaseExpert
from models.prompt_templates.flowchart_template import FlowChartInstructionTemplate
from models.prompt_templates.text_template import TextInstructionTemplate
from models.prompt_templates.image_template import ImageInstructionTemplate
from config.settings import get_path_config, get_inference_config
from src.utils.logger import get_logger

logger = get_logger('experts.flowchart')



def _build_prompt_for_domain(input_data):
    if isinstance(input_data, dict):
        data = input_data
        text_fallback = str(input_data)
    elif isinstance(input_data, str):
        try:
            data = json.loads(input_data)
            text_fallback = input_data
        except json.JSONDecodeError:
            return TextInstructionTemplate.build_prompt(input_data), 'text'
    else:
        return TextInstructionTemplate.build_prompt(str(input_data)), 'text'

    if isinstance(data, dict):
        if 'nodes' in data and 'edges' in data:
            return FlowChartInstructionTemplate.build_prompt(input_data), 'flowchart'
        details = data.get('details', {})
        if 'description' in data and isinstance(details, dict) and (
            'objects' in details or 'scene' in details or 'page_modules' in details or 'ui_components' in details
        ):
            return ImageInstructionTemplate.build_prompt(input_data), 'image'

    return TextInstructionTemplate.build_prompt(text_fallback), 'text'


class FlowChartExpert(BaseExpert):
    def __init__(self,
                 lora_path: Optional[str] = None,
                 use_4bit: bool = False):
        path_cfg = get_path_config()

        expert_name = 'flowchart_expert'

        if lora_path is None:
            lora_weight_path = path_cfg.EXPERT_LORA_PATHS.get(expert_name)
            if lora_weight_path is None:
                logger.warning(f"配置中未找到{expert_name}的LoRA权重路径,将使用基础模型")
                lora_path = None
            else:
                lora_path_obj = Path(lora_weight_path)
                if not lora_path_obj.exists():
                    logger.warning(f"LoRA权重路径不存在: {lora_path_obj},将使用基础模型")
                    lora_path = None
                elif not lora_path_obj.is_dir():
                    logger.warning(f"LoRA权重路径不是目录: {lora_path_obj},将使用基础模型")
                    lora_path = None
                else:
                    lora_path = str(lora_path_obj)
                    logger.info(f"找到LoRA权重路径: {lora_path}")

        super().__init__(
            expert_name=expert_name,
            base_model_path=str(path_cfg.get_text_model_path()),
            lora_path=lora_path,
            use_4bit=use_4bit
        )

        logger.info("FlowChart专家初始化完成")

    def generate_instruction(self, input_data: Union[str, dict], sample_index: int = None) -> str:
        if not self.is_model_loaded:
            logger.warning("模型未加载,尝试加载模型...")
            if not self.load_model():
                logger.error("模型加载失败")
                return ""

        try:
            show_debug = sample_index is None or sample_index < 3

            if show_debug:
                logger.info("=" * 80)
                logger.info("[FlowChart Expert 调试] 接收到的原始输入数据:")
                logger.info("-" * 80)
                logger.info(f"数据类型: {type(input_data).__name__}")

                if isinstance(input_data, dict):
                    logger.info("数据内容（dict格式）:")
                    logger.info(json.dumps(input_data, indent=2, ensure_ascii=False))
                elif isinstance(input_data, str):
                    logger.info(f"数据内容（str格式，前500字符）:")
                    logger.info(input_data[:500])
                    try:
                        parsed = json.loads(input_data)
                        logger.info("\n可以解析为JSON:")
                        logger.info(json.dumps(parsed, indent=2, ensure_ascii=False))
                    except json.JSONDecodeError:
                        logger.info("\n无法解析为JSON")
                else:
                    logger.info(f"未知数据类型: {input_data}")
                logger.info("=" * 80)

            prompt, detected_domain = _build_prompt_for_domain(input_data)
            if detected_domain == 'flowchart':
                flowchart_data = json.loads(input_data) if isinstance(input_data, str) else input_data
                if show_debug:
                    elements = FlowChartInstructionTemplate.extract_key_elements(flowchart_data)
                    logger.debug(
                        f"生成指令 - Actors: {elements['actors']}, Actions: {len(elements['actions'])}个, Nodes: {len(elements['nodes'])}个"
                    )
            else:
                logger.warning(
                    f"输入数据检测为{detected_domain}类型，使用对应模板（跨域评估场景）"
                )
                flowchart_data = {}

            infer_cfg = get_inference_config()
            instruction = self._generate_with_model(
                prompt=prompt,
                max_new_tokens=infer_cfg.max_new_tokens,
                temperature=infer_cfg.temperature,
                top_p=infer_cfg.top_p,
                top_k=infer_cfg.top_k,
                repetition_penalty=infer_cfg.repetition_penalty,
                sample_index=sample_index,
                verbose=show_debug
            )

            instruction = self._normalize_instruction(instruction)

            if show_debug:
                logger.info("=" * 80)
                logger.info("模型原始输出:")
                logger.info("-" * 80)
                logger.info(instruction)
                logger.info("=" * 80)

            if self.validate_output(instruction):
                logger.info("指令生成成功,格式验证通过")
            else:
                if show_debug:
                    logger.warning("指令格式验证失败，直接返回模型输出")
                    logger.warning(f"验证未通过的指令内容：\n{instruction}")
            return instruction

        except Exception as e:
            logger.error(f"指令生成失败: {e}")
            return ""

    def batch_generate_instruction(self, input_data_list: list, batch_size: int = 8) -> list:
        if not self.is_model_loaded:
            logger.warning("模型未加载,尝试加载模型...")
            if not self.load_model():
                logger.error("模型加载失败")
                return [""] * len(input_data_list)

        try:
            logger.info(f"批量生成指令 - 共{len(input_data_list)}个样本，batch_size={batch_size}")

            parsed_data_list = [{}] * len(input_data_list)
            valid_indices = []
            valid_prompts = []

            for idx, data in enumerate(input_data_list):
                _prompt, _domain = _build_prompt_for_domain(data)
                if _domain == 'flowchart':
                    parsed_data_list[idx] = (
                        json.loads(data) if isinstance(data, str) else data
                    )
                else:
                    if idx < 3:
                        logger.warning(
                            f"样本{idx}输入检测为{_domain}类型，使用对应模板（跨域评估场景）"
                        )
                    parsed_data_list[idx] = {}
                valid_indices.append(idx)
                valid_prompts.append(_prompt)

            raw_instructions = [""] * len(input_data_list)
            if valid_prompts:
                infer_cfg = get_inference_config()
                generated = self._generate_batch_with_model(
                    prompts=valid_prompts,
                    max_new_tokens=infer_cfg.max_new_tokens,
                    temperature=infer_cfg.temperature,
                    top_p=infer_cfg.top_p,
                    top_k=infer_cfg.top_k,
                    repetition_penalty=infer_cfg.repetition_penalty,
                    batch_size=batch_size,
                    start_index=0,
                    verbose=True
                )
                for orig_idx, instruction in zip(valid_indices, generated):
                    raw_instructions[orig_idx] = instruction

            instructions = raw_instructions

            shown = 0
            for i in range(len(instructions)):
                if shown >= 3:
                    break
                if i in valid_indices:
                    logger.info("=" * 80)
                    logger.info(f"[样本 {i+1}/{len(input_data_list)}] 生成的指令:")
                    logger.info("-" * 80)
                    logger.info(instructions[i])
                    logger.info("=" * 80)
                    shown += 1

            validated_instructions = []
            for i, instruction in enumerate(instructions):
                instruction = self._normalize_instruction(instruction)
                if not self.validate_output(instruction):
                    if i < 3:
                        logger.warning(f"样本{i+1}格式验证失败，直接使用模型输出")
                validated_instructions.append(instruction)

            return validated_instructions

        except Exception as e:
            logger.error(f"批量生成失败: {e}")
            return [""] * len(input_data_list)

    def validate_output(self, instruction: str) -> bool:
        if not instruction or len(instruction.strip()) < 50:
            logger.debug("指令内容过短")
            return False

        result = FlowChartInstructionTemplate.validate_instruction(instruction)

        if not result['is_valid']:
            logger.debug(f"格式验证失败: {result['errors']}")
            return False

        if not result['has_business_logic']:
            logger.debug("缺少业务逻辑实现要求")
            return False

        return True

    def _fallback_generation(self, flowchart_data: dict) -> str:
        logger.info("使用回退方案生成指令")

        fallback_instruction = """Definition: In this task, implement the system workflow with specified actors performing the depicted actions.
Emphasis & Caution: Ensure all mandatory steps and conditional branches are properly implemented.
Things to Avoid: Do not focus on UI positioning or visual layout. Avoid implementing frontend styling."""

        return fallback_instruction
