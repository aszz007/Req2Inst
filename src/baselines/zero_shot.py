import sys
from pathlib import Path
from typing import Dict, List, Optional

project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from config.settings import get_path_config, get_inference_config
from src.utils.logger import get_logger

logger = get_logger('baselines.zero_shot')

_BASELINE_MAX_NEW_TOKENS = 200


def _build_few_shot_prompt(
    input_text: str,
    input_type: str,
    n_shots: int,
    examples: List[Dict]
) -> str:
    type_desc = {
        'text': 'software requirements to crowdsourcing instruction',
        'image': 'image description to crowdsourcing annotation instruction',
        'flowchart': 'FlowChart description to crowdsourcing instruction',
    }.get(input_type, 'requirements to crowdsourcing instruction')

    system_content = (
        f'You are a crowdsourcing task design expert. Based on the input {type_desc}, '
        'write an English task instruction for crowdsourcing workers.\n\n'
        'Core Principles:\n'
        '1. Extreme Conciseness: Crowdsourcing workers value time. Use the most concise language possible.\n'
        '2. Structured Format: Strictly follow the three-part format defined below.\n'
        '3. English Output: Output must be in English regardless of input language.\n\n'
        'Output Format Requirements:\n\n'
        'Definition: Use a clear imperative sentence to describe the main objective. Must start with "In this task,".\n'
        'Emphasis & Caution: Only highlight conditions most prone to error or that must be met. Use "-" if nothing specific to emphasize.\n'
        'Things to Avoid: Only list prohibited operations. Use "-" if nothing specific to avoid.\n\n'
        'CRITICAL RULES:\n'
        '- Each section must be on a separate line\n'
        '- Each line must start with the section label (Definition: / Emphasis & Caution: / Things to Avoid:)\n'
        '- Keep all sections concise\n'
        '- Output ONLY these three lines, nothing else'
    )

    user_parts = []
    used_examples = examples[:n_shots] if examples else []
    for i, ex in enumerate(used_examples):
        user_parts.append(
            f'[Example {i + 1}]\nInput: {ex["input"].strip()}\nOutput:\n{ex["output"].strip()}'
        )
    user_parts.append(f'[Query]\nInput: {input_text.strip()}\nOutput:')
    user_content = '\n\n'.join(user_parts)

    return (
        f'<|im_start|>system\n{system_content}<|im_end|>\n'
        f'<|im_start|>user\n{user_content}<|im_end|>\n'
        f'<|im_start|>assistant\n<think>\n\n</think>\n\n'
    )


class ZeroShotGenerator:
    def __init__(
        self,
        base_model_path: str = None,
        use_4bit: bool = False,
        max_new_tokens: Optional[int] = None
    ):
        path_cfg = get_path_config()
        if base_model_path is None:
            base_model_path = str(path_cfg.get_text_model_path())
        self.base_model_path = base_model_path
        self.use_4bit = use_4bit
        self.max_new_tokens = max_new_tokens if max_new_tokens is not None else _BASELINE_MAX_NEW_TOKENS
        self._lm = None
        self.is_model_loaded = False

    def load_model(self) -> bool:
        try:
            from models.language_model import LanguageModel

            logger.info(f'正在加载基础模型: {self.base_model_path}')
            self._lm = LanguageModel(
                model_path=self.base_model_path,
                use_4bit=self.use_4bit
            )
            self.is_model_loaded = True
            logger.info('基础模型加载成功')
            return True
        except Exception as e:
            logger.error(f'基础模型加载失败: {e}')
            import traceback
            logger.error(traceback.format_exc())
            return False

    def unload_model(self) -> bool:
        try:
            if self._lm is not None:
                del self._lm
                self._lm = None
            import gc
            import torch
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            self.is_model_loaded = False
            logger.info('基础模型已卸载')
            return True
        except Exception as e:
            logger.error(f'模型卸载失败: {e}')
            return False

    def generate(
        self,
        input_text: str,
        input_type: str = 'text',
        n_shots: int = 0,
        examples: Optional[List[Dict]] = None
    ) -> str:
        if not self.is_model_loaded:
            logger.warning('模型未加载，尝试加载...')
            if not self.load_model():
                return ''

        if n_shots > 0 and not examples:
            logger.warning('n_shots > 0 但未提供示例，退回到零样本模式')
            n_shots = 0

        if n_shots == 0 and input_type == 'text':
            from models.prompt_templates.text_template import TextInstructionTemplate
            prompt = TextInstructionTemplate.build_prompt(input_text)
        else:
            prompt = _build_few_shot_prompt(input_text, input_type, n_shots, examples or [])

        infer_cfg = get_inference_config()
        try:
            result = self._lm.generate(
                prompt,
                max_new_tokens=self.max_new_tokens,
                temperature=infer_cfg.temperature,
                top_p=infer_cfg.top_p,
                top_k=infer_cfg.top_k,
                repetition_penalty=infer_cfg.repetition_penalty,
            )
            return result
        except Exception as e:
            logger.error(f'生成失败: {e}')
            return ''

    def batch_generate(
        self,
        inputs: List[str],
        input_type: str = 'text',
        n_shots: int = 0,
        examples: Optional[List[Dict]] = None,
        batch_size: int = 8
    ) -> List[str]:
        if not self.is_model_loaded:
            logger.warning('模型未加载，尝试加载...')
            if not self.load_model():
                return [''] * len(inputs)

        if n_shots > 0 and not examples:
            logger.warning('n_shots > 0 但未提供示例，退回到零样本模式')
            n_shots = 0

        if n_shots == 0 and input_type == 'text':
            from models.prompt_templates.text_template import TextInstructionTemplate
            prompts = [TextInstructionTemplate.build_prompt(inp) for inp in inputs]
        else:
            prompts = [
                _build_few_shot_prompt(inp, input_type, n_shots, examples or [])
                for inp in inputs
            ]

        infer_cfg = get_inference_config()
        results = self._lm.generate_batch(
            prompts,
            max_new_tokens=self.max_new_tokens,
            temperature=infer_cfg.temperature,
            top_p=infer_cfg.top_p,
            top_k=infer_cfg.top_k,
            repetition_penalty=infer_cfg.repetition_penalty,
            batch_size=batch_size,
        )

        logger.info(f'批量生成完成: {len(results)}个样本')
        return results


class APIZeroShotGenerator:
    MANUSCRIPT_API_MODELS: Dict[str, str] = {
        'zeroshot_gemini_3_0': 'gemini-3.0',
        'zeroshot_gpt_5_3': 'gpt-5.3',
        'zeroshot_deepseek_v3': 'deepseek-v3',
        'zeroshot_claude_4_5_sonnet': 'claude-4.5-sonnet',
    }

    def __init__(
        self,
        model_name: str,
        *,
        max_new_tokens: int = _BASELINE_MAX_NEW_TOKENS,
        temperature: float = 0.0,
    ):
        self.model_name = model_name
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature

    @staticmethod
    def build_messages(input_text: str, input_type: str = 'text') -> Dict[str, str]:
        type_desc = {
            'text': 'software requirement',
            'image': 'structured image description',
            'flowchart': 'structured FlowChart description',
        }.get(input_type, 'requirement')
        system_prompt = (
            f'You are a crowdsourcing task design expert. Based on the input {type_desc}, '
            'write a concise English task instruction using strictly the three-part structure:\n'
            'Definition: ...\nEmphasis & Caution: ...\nThings to Avoid: ...\n'
            'Use "-" for Emphasis & Caution or Things to Avoid if none apply. Output ONLY these three lines.'
        )
        user_prompt = f'Input Requirement:\n{input_text.strip()}'
        return {'system_prompt': system_prompt, 'user_prompt': user_prompt}

    def generate(self, input_text: str, input_type: str = 'text', *, dry_run: bool = False) -> str:
        msgs = self.build_messages(input_text, input_type=input_type)
        if dry_run:
            return (
                'Definition: In this task, [DRY-RUN placeholder for '
                f'{self.model_name}].\nEmphasis & Caution: -\nThings to Avoid: -'
            )
        from scripts.preprocessing.build_final_dataset.api_client import call_chat_completion

        return call_chat_completion(
            msgs['user_prompt'],
            model=self.model_name,
            system_prompt=msgs['system_prompt'],
            temperature=self.temperature,
            max_tokens=self.max_new_tokens,
        )

    def batch_generate(self, inputs: List[str], input_type: str = 'text', *, dry_run: bool = False) -> List[str]:
        return [self.generate(inp, input_type=input_type, dry_run=dry_run) for inp in inputs]
