"""
Qwen视觉模型封装（Qwen3-VL-8B + GPU性能优化）
功能：
  - 图像识别和FlowChart识别（数据准备阶段）
  - 支持LoRA动态加载（推理阶段）
  - 通用generate接口
  - FP16 inference
  - 置信度计算，优化的生成参数
环境：instruction_generator（单一Conda环境，transformers==4.57.0）
支持模型：Qwen3-VL-8B-Instruct
版本: 4.1
"""

import torch
import torch.nn.functional as F
from transformers import (
    AutoModelForVision2Seq,
    AutoProcessor,
    TextIteratorStreamer
)
from peft import PeftModel, PeftConfig
import json
import re
import gc
import threading
from typing import Dict, Optional, Tuple
from pathlib import Path
from threading import Thread

from config.settings import get_path_config, get_device_config, get_vision_model_config
from models.prompt_templates.image_template import ImageInstructionTemplate
from models.prompt_templates.flowchart_template import FlowChartInstructionTemplate
from src.utils.logger import get_logger

logger = get_logger(__name__)


class VisionModel:
    """Qwen视觉模型封装类 - 支持多版本LoRA和通用生成"""

    def __init__(self, model_path: Optional[str] = None, version: str = None):
        """
        初始化模型

        Args:
            model_path: 模型路径（None则使用配置）
            version: 保留参数以维持接口兼容性，当前固定使用 'qwen3'
        """
        # 获取配置
        path_cfg = get_path_config()
        device_cfg = get_device_config()

        # 固定使用Qwen3-VL-8B
        self.version = "qwen3"
        if model_path is None:
            self.model_path = str(path_cfg.get_vision_model_path('qwen3'))
        else:
            self.model_path = model_path
        self.model_name = "Qwen3-VL-8B-Instruct"

        self.device = device_cfg.get_device()
        self.device_cfg = device_cfg
        self.model = None
        self.processor = None
        self.current_lora_path = None  # 当前加载的LoRA路径
        self.is_lora_loaded = False    # LoRA加载状态

        # 根据GPU型号决定量化策略
        self.use_quantization = device_cfg.should_use_quantization()

        # 获取GPU性能分级和生成配置
        self.gpu_tier = device_cfg.get_gpu_tier()
        self.flowchart_gen_config = device_cfg.get_generation_config('flowchart')
        self.image_gen_config = device_cfg.get_generation_config('image')

        # 获取streaming配置
        self.enable_streaming = device_cfg.enable_streaming

        logger.info(f"初始化视觉模型: {self.model_name}")
        logger.info(f"模型版本: {self.version}")
        logger.info(f"模型路径: {self.model_path}")
        logger.info(f"设备: {self.device}")
        logger.info(f"GPU信息: {device_cfg.get_gpu_info()}")
        logger.info("FP16 inference")
        logger.info(f"GPU配置: {self.gpu_tier.upper()}端GPU模式")
        logger.info(f"FlowChart生成tokens: {self.flowchart_gen_config['max_new_tokens']}, 图像生成tokens: {self.image_gen_config['max_new_tokens']}")
        logger.info(f"流式输出: {'启用' if self.enable_streaming else '禁用'}")

        # 清理内存
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            logger.info(f"GPU显存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f}GB")

        self._load_base_model()

    def get_model_info(self) -> dict:
        """
        获取模型信息

        Returns:
            dict: 模型详细信息
        """
        return {
            'version': self.version,
            'model_name': self.model_name,
            'model_path': self.model_path,
            'lora_loaded': self.is_lora_loaded,
            'lora_path': self.current_lora_path,
            'device': self.device
        }

    def _load_base_model(self):
        """加载基础模型（支持动态精度选择）"""
        try:
            # 加载processor
            self.processor = AutoProcessor.from_pretrained(
                self.model_path,
                trust_remote_code=True
            )

            # 修复Qwen tokenizer的pad_token问题
            if self.processor.tokenizer.pad_token is None:
                logger.info("检测到tokenizer没有pad_token，设置为eos_token")
                self.processor.tokenizer.pad_token = self.processor.tokenizer.eos_token
                self.processor.tokenizer.pad_token_id = self.processor.tokenizer.eos_token_id

            # 确保padding方向正确（Qwen模型通常使用left padding）
            if not hasattr(self.processor.tokenizer, 'padding_side'):
                self.processor.tokenizer.padding_side = 'left'

            self.model = AutoModelForVision2Seq.from_pretrained(
                self.model_path,
                torch_dtype=torch.float16,
                device_map="auto",
                trust_remote_code=True,
                low_cpu_mem_usage=True,
            )

            self.model.eval()
            for param in self.model.parameters():
                param.requires_grad = False

            logger.info("模型加载成功")

            if torch.cuda.is_available():
                memory_allocated = torch.cuda.memory_allocated() / 1024**3
                memory_reserved = torch.cuda.memory_reserved() / 1024**3
                logger.info(f"已分配显存: {memory_allocated:.2f}GB")
                logger.info(f"已预留显存: {memory_reserved:.2f}GB")

        except Exception as e:
            logger.error(f"模型加载失败: {e}")
            raise

    # ==================== 复用工具方法 ====================

    def _build_messages(self, prompt: str, image_path: Optional[str] = None) -> list:
        """
        构建统一的消息结构（复用方法，避免generate/recognize_image/recognize_flowchart中重复构建）

        Args:
            prompt: 文本提示词
            image_path: 图像路径（可选）

        Returns:
            list: messages列表
        """
        content = []
        if image_path:
            content.append({"type": "image", "image": image_path})
        content.append({"type": "text", "text": prompt})
        return [{"role": "user", "content": content}]

    def _prepare_inputs(self, messages: list):
        """
        从messages构建模型输入（apply_chat_template + to device）

        Args:
            messages: 消息列表

        Returns:
            模型输入张量
        """
        inputs = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt"
        )
        if torch.cuda.is_available():
            inputs = inputs.to("cuda")
        return inputs

    def _model_generate_vision(self, inputs, gen_kwargs: dict):
        """
        执行模型生成

        Args:
            inputs: 模型输入
            gen_kwargs: 生成参数字典

        Returns:
            生成的输出张量
        """
        with torch.no_grad():
            return self.model.generate(**inputs, **gen_kwargs)

    def _decode_output(self, inputs, generated_ids) -> str:
        """
        解码生成输出（trim input + batch_decode，复用方法）

        Args:
            inputs: 原始输入（用于获取input_ids长度）
            generated_ids: 生成的token ids

        Returns:
            str: 解码后的文本
        """
        generated_ids_trimmed = [
            out_ids[len(in_ids):]
            for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        response = self.processor.batch_decode(
            generated_ids_trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False
        )[0]
        return response

    def _cleanup_gpu(self, *tensors):
        """
        清理GPU显存（复用方法）

        Args:
            *tensors: 需要删除的张量对象
        """
        for t in tensors:
            del t
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()

    def _build_gen_kwargs(self, gen_config: dict, extra_kwargs: dict = None) -> dict:
        """
        构建生成参数字典（复用方法，避免_generate_standard/_generate_streaming等重复构建）

        Args:
            gen_config: 来自DeviceConfig的生成配置（max_new_tokens, temperature等）
            extra_kwargs: 额外参数（如return_dict_in_generate, output_scores等）

        Returns:
            dict: 完整的生成参数字典
        """
        eos_token_id = self.processor.tokenizer.eos_token_id
        kwargs = {
            'max_new_tokens': gen_config['max_new_tokens'],
            'min_new_tokens': 1,
            'temperature': gen_config['temperature'],
            'do_sample': True,
            'top_p': gen_config['top_p'],
            'use_cache': gen_config['use_cache'],
            'num_beams': 1,
            'pad_token_id': self.processor.tokenizer.pad_token_id,
            'eos_token_id': eos_token_id,
        }
        if extra_kwargs:
            kwargs.update(extra_kwargs)
        return kwargs

    def _extract_json(self, response: str) -> Optional[str]:
        """
        从响应文本中提取JSON字符串（复用方法，避免_parse_image_response/_parse_flowchart_response重复提取）

        Args:
            response: 模型响应文本

        Returns:
            Optional[str]: 提取到的JSON字符串，未找到则返回None
        """
        # 优先匹配 ```json ... ``` 格式
        json_match = re.search(r'```json\s*(\{.*?\})\s*```', response, re.DOTALL)
        if json_match:
            return json_match.group(1)
        # 其次匹配裸JSON
        json_match = re.search(r'\{.*\}', response, re.DOTALL)
        if json_match:
            return json_match.group(0)
        return None

    def load_lora_from_path(self, lora_path: str) -> bool:
        """
        从路径动态加载LoRA权重

        Args:
            lora_path: LoRA权重路径

        Returns:
            bool: 是否加载成功
        """
        try:
            lora_path = Path(lora_path)

            if not lora_path.exists():
                logger.error(f"LoRA路径不存在: {lora_path}")
                return False

            # 如果已加载相同的LoRA，跳过
            if self.current_lora_path == str(lora_path):
                logger.info(f"LoRA已加载: {lora_path}")
                return True

            # 如果已加载其他LoRA，先卸载
            if self.is_lora_loaded:
                logger.info("卸载旧的LoRA权重...")
                self.unload_lora()

            logger.info(f"加载LoRA权重: {lora_path}")

            # 使用PEFT加载LoRA
            self.model = PeftModel.from_pretrained(
                self.model,
                str(lora_path),
                is_trainable=False
            )

            self.current_lora_path = str(lora_path)
            self.is_lora_loaded = True

            logger.info("LoRA加载成功")
            return True

        except Exception as e:
            logger.error(f"LoRA加载失败: {e}")
            return False

    def unload_lora(self) -> bool:
        """
        卸载当前的LoRA权重

        Returns:
            bool: 是否卸载成功
        """
        try:
            if not self.is_lora_loaded:
                logger.info("没有已加载的LoRA")
                return True

            logger.info("卸载LoRA权重...")

            # 获取基础模型
            self.model = self.model.unload()

            self.current_lora_path = None
            self.is_lora_loaded = False

            logger.info("LoRA卸载成功")
            return True

        except Exception as e:
            logger.error(f"LoRA卸载失败: {e}")
            return False

    def generate(self, prompt: str, image_path: Optional[str] = None,
                 max_new_tokens: int = 1024, temperature: float = 0.3,
                 top_p: float = 0.8, do_sample: bool = True) -> str:
        """
        通用生成接口（支持自定义prompt）

        Args:
            prompt: 文本提示词
            image_path: 图像路径（可选）
            max_new_tokens: 最大生成token数
            temperature: 温度参数（降低以提高稳定性）
            top_p: nucleus sampling（降低以提高稳定性）
            do_sample: 是否采样

        Returns:
            str: 生成的文本
        """
        try:
            messages = self._build_messages(prompt, image_path)
            inputs = self._prepare_inputs(messages)

            # 构建生成参数
            gen_kwargs = self._build_gen_kwargs(
                {
                    'max_new_tokens': max_new_tokens,
                    'temperature': temperature if do_sample else 1.0,
                    'top_p': top_p if do_sample else 1.0,
                    'use_cache': True,
                },
                extra_kwargs={'do_sample': do_sample}
            )

            generated_ids = self._model_generate_vision(inputs, gen_kwargs)
            response = self._decode_output(inputs, generated_ids)

            # 清理
            self._cleanup_gpu(inputs, generated_ids)

            return response

        except Exception as e:
            logger.error(f"生成失败: {e}")
            return ""

    def recognize_image(self, image_path: str, prompt: Optional[str] = None) -> Dict:
        """
        识别图像内容（用于一般图像预处理）

        Args:
            image_path: 图像路径
            prompt: 自定义提示词（默认使用统一模板）

        Returns:
            dict: 包含description、details、confidence等字段
        """
        if prompt is None:
            prompt = ImageInstructionTemplate.get_recognition_prompt()

        logger.info(f"识别图像: {Path(image_path).name}")

        try:
            messages = self._build_messages(prompt, image_path)
            inputs = self._prepare_inputs(messages)

            # 生成并计算置信度
            response, confidence = self._generate_with_confidence(inputs)

            # 清理显存
            self._cleanup_gpu(inputs)

            # 解析响应
            result = self._parse_image_response(response, image_path)
            result["confidence"] = confidence
            result["recognition_status"] = "success"

            logger.info(f"识别成功, 置信度: {confidence:.3f}")
            return result

        except Exception as e:
            logger.error(f"识别失败: {e}")
            return {
                "description": "",
                "details": {
                    "objects": [],
                    "scene": "unknown",
                    "spatial_info": ""
                },
                "confidence": 0.0,
                "recognition_status": "failed",
                "error": str(e)
            }

    def recognize_ui_screenshot(self, image_path: str, prompt: Optional[str] = None) -> Dict:
        """
        识别 UI 设计截图（Design2Code / 网页截图，论文 Section 3.1.2 & 4.2 使用 Qwen3-VL-8B 提取页面模块与核心 UI 组件）
        """
        if prompt is None:
            prompt = ImageInstructionTemplate.get_recognition_prompt("ui_screenshot")
        result = self.recognize_image(image_path, prompt=prompt)
        result["image_source"] = "ui_screenshot"
        result["vision_backend"] = "qwen3_vl"
        return result

    def recognize_flowchart(self, flowchart_path: str, max_retries: int = 2, prompt: Optional[str] = None,
                      streaming: Optional[bool] = None) -> Dict:
        """
        识别FlowChart（专用于预处理）

        Args:
            flowchart_path: FlowChart路径
            max_retries: 最大重试次数
            prompt: 自定义提示词（默认使用统一模板）
            streaming: 是否使用流式输出（None则使用配置默认值）

        Returns:
            dict: FlowChart识别结果
        """
        if prompt is None:
            prompt = FlowChartInstructionTemplate.get_recognition_prompt()

        # 确定是否使用streaming（参数 > 配置）
        use_streaming = streaming if streaming is not None else self.enable_streaming

        logger.info(f"识别FlowChart: {Path(flowchart_path).name}")
        logger.info(f"使用生成配置: max_tokens={self.flowchart_gen_config['max_new_tokens']}, temp={self.flowchart_gen_config['temperature']}")
        logger.info(f"流式输出: {'启用' if use_streaming else '禁用'}")

        config = self.flowchart_gen_config
        for attempt in range(max_retries):
            try:
                messages = self._build_messages(prompt, flowchart_path)
                inputs = self._prepare_inputs(messages)

                # 根据配置选择生成模式
                if use_streaming:
                    response = self._generate_streaming(inputs, task_type='flowchart', gen_config=config)
                else:
                    response = self._generate_standard(inputs, task_type='flowchart', gen_config=config)

                # 清理
                self._cleanup_gpu(inputs)

                # 解析
                result = self._parse_flowchart_response(response, flowchart_path)
                if not result["success"] and config["max_new_tokens"] < 2048:
                    # Only the retry gets a larger budget. Do not mutate shared settings.
                    config = dict(config, max_new_tokens=2048)

                if result['success'] or attempt == max_retries - 1:
                    if result['success']:
                        logger.info(f"FlowChart识别成功")
                    else:
                        logger.warning(f"FlowChart识别失败，但已达到最大重试次数")
                    return result
                else:
                    logger.warning(f"第{attempt + 1}次尝试失败，重试中...")
                    continue

            except Exception as e:
                if attempt == max_retries - 1:
                    logger.error(f"FlowChart识别失败: {e}")
                    return {
                        'description': f"Recognition failed: {str(e)}",
                        'success': False,
                        'error': str(e)
                    }
                else:
                    logger.warning(f"第{attempt + 1}次尝试出错: {e}，重试中...")
                    continue

    def _generate_standard(self, inputs, task_type: str = 'flowchart', gen_config=None) -> str:
        """
        标准生成模式（非流式）

        Args:
            inputs: 模型输入
            task_type: 任务类型 ('flowchart' 或 'image')

        Returns:
            str: 生成的文本
        """
        if gen_config is None:
            gen_config = self.flowchart_gen_config if task_type == 'flowchart' else self.image_gen_config

        logger.info(f"[标准生成] pad_token_id: {self.processor.tokenizer.pad_token_id}")
        logger.info(f"[标准生成] 模型eval模式: {not self.model.training}")
        logger.info(f"[标准生成] 输入input_ids长度: {inputs.input_ids.shape[1]}")
        logger.info(f"[标准生成] max_new_tokens: {gen_config['max_new_tokens']}")
        logger.info(f"[标准生成] 使用量化: {self.use_quantization}")

        gen_kwargs = self._build_gen_kwargs(gen_config)

        logger.info("[标准生成] 开始调用model.generate()...")
        generated_ids = self._model_generate_vision(inputs, gen_kwargs)
        logger.info("[标准生成] model.generate()调用完成")

        logger.info(f"[标准生成] 生成完成，generated_ids shape: {generated_ids.shape}")
        logger.info(f"[标准生成] 输入长度: {inputs.input_ids.shape[1]}, 输出长度: {generated_ids.shape[1]}")
        logger.info(f"[标准生成] 新生成的token数: {generated_ids.shape[1] - inputs.input_ids.shape[1]}")

        # 解码
        response = self._decode_output(inputs, generated_ids)

        logger.info(f"[标准生成] 解码完成，生成文本长度: {len(response)}")
        if len(response) > 0:
            logger.info(f"[标准生成] 生成文本预览: {response[:100]}...")
        else:
            logger.error("[标准生成] 生成的文本为空！")

        # 清理
        del generated_ids
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return response

    def _generate_streaming(self, inputs, task_type: str = 'flowchart', gen_config=None) -> str:
        """
        流式生成模式（采用transformers官方推荐方式，增强诊断日志）

        Args:
            inputs: 模型输入
            task_type: 任务类型 ('flowchart' 或 'image')

        Returns:
            str: 生成的文本

        参考：transformers.TextIteratorStreamer官方用法
        """
        import time
        import queue

        if gen_config is None:
            gen_config = self.flowchart_gen_config if task_type == 'flowchart' else self.image_gen_config

        # 用于捕获线程内异常
        thread_error = {'error': None}

        try:
            # 创建流式输出器
            streamer = TextIteratorStreamer(
                self.processor.tokenizer,
                skip_prompt=True,
                skip_special_tokens=True,
                timeout=5.0
            )

            # 构建生成参数（复用_build_gen_kwargs，添加streamer）
            gen_kwargs = self._build_gen_kwargs(gen_config, extra_kwargs={'streamer': streamer})
            generation_kwargs = {**inputs, **gen_kwargs}

            # 定义线程包装函数以捕获异常
            def generate_with_error_capture():
                try:
                    with torch.no_grad():
                        result = self.model.generate(**generation_kwargs)
                except Exception as e:
                    import traceback
                    error_msg = f"线程内异常: {str(e)}\n{traceback.format_exc()}"
                    logger.error(f"[流式生成-线程] {error_msg}")
                    thread_error['error'] = error_msg

            # 使用Thread + 包装函数
            thread = Thread(target=generate_with_error_capture)
            thread.daemon = False
            thread.start()

            # 短暂等待确保线程开始执行
            time.sleep(0.5)

            # 实时打印生成的文本
            print("\n" + "="*80)
            print("实时生成内容：")
            print("="*80)
            print("", flush=True)

            generated_text = ""
            last_output_time = time.time()
            chunk_count = 0
            iteration_count = 0

            # 从streamer读取生成的内容
            try:
                for new_text in streamer:
                    iteration_count += 1
                    logger.debug(f"[流式生成-迭代] 第{iteration_count}次迭代，获得文本长度: {len(new_text) if new_text else 0}")

                    if new_text:
                        print(new_text, end='', flush=True)
                        generated_text += new_text
                        last_output_time = time.time()
                        chunk_count += 1

            except queue.Empty as e:
                logger.error(f"[流式生成] Streamer超时异常: {str(e)}")
                logger.error(f"[流式生成] 已迭代次数: {iteration_count}, 已生成字符数: {len(generated_text)}")
                logger.error(f"[流式生成] 线程存活状态: {thread.is_alive()}")

                # 检查线程是否有错误
                if thread_error['error']:
                    logger.error(f"[流式生成] 检测到线程内异常:\n{thread_error['error']}")

                raise

            print("\n" + "="*80)

            # 等待线程结束
            thread.join(timeout=10.0)

            # 检查线程错误
            if thread_error['error']:
                logger.error(f"[流式生成] 线程执行时发生错误:\n{thread_error['error']}")
                raise RuntimeError(thread_error['error'])

            # 检查是否成功生成了内容
            if not generated_text.strip():
                logger.error("[流式生成] 未生成任何内容")
                raise ValueError("流式生成未产生任何输出")

            return generated_text

        except queue.Empty:
            logger.error("[流式生成] Streamer超时")
            logger.info("[流式生成] 降级到标准生成模式")
            return self._generate_standard(inputs, task_type, gen_config)

        except Exception as e:
            import traceback
            logger.error(f"[流式生成] 失败: {str(e)}")
            logger.error(f"[流式生成] 异常详情:\n{traceback.format_exc()}")
            logger.info("[流式生成] 降级到标准生成模式")

            # 降级到标准模式
            try:
                return self._generate_standard(inputs, task_type, gen_config)
            except Exception as fallback_error:
                logger.error(f"[标准生成] 降级失败: {str(fallback_error)}")
                raise RuntimeError(f"流式生成和标准生成均失败: 流式={str(e)}, 标准={str(fallback_error)}")

    def _generate_with_confidence(self, inputs) -> Tuple[str, float]:
        """生成文本并计算置信度（基于熵，使用动态配置）"""
        gen_kwargs = self._build_gen_kwargs(
            self.image_gen_config,
            extra_kwargs={'return_dict_in_generate': True, 'output_scores': True}
        )

        outputs = self._model_generate_vision(inputs, gen_kwargs)

        # 计算置信度
        scores = outputs.scores
        entropies = []

        for score in scores:
            probs = F.softmax(score[0], dim=-1)
            entropy = -(probs * torch.log(probs + 1e-10)).sum().item()
            normalized_entropy = min(entropy / 10.0, 1.0)
            entropies.append(normalized_entropy)

        avg_entropy = sum(entropies) / len(entropies) if entropies else 0.5
        confidence = 1.0 - avg_entropy

        # 解码
        response = self._decode_output(inputs, outputs.sequences)

        return response, float(confidence)

    def _parse_image_response(self, response: str, image_path: str) -> Dict:
        """解析图像识别响应"""
        try:
            json_str = self._extract_json(response) or response
            result = json.loads(json_str)

            # 确保必需字段
            if 'description' not in result:
                result['description'] = response[:200]

            if 'details' not in result:
                result['details'] = {
                    "objects": [],
                    "scene": "unknown scene",
                    "spatial_info": ""
                }

            return result

        except json.JSONDecodeError:
            logger.warning("JSON解析失败，使用备用方案")
            return {
                "description": response[:200] if response else "",
                "details": {
                    "objects": [],
                    "scene": "unknown",
                    "spatial_info": ""
                }
            }

    @staticmethod
    def _fix_truncated_json(json_str: str) -> str:
        """Close an unfinished suffix without guessing missing graph elements."""
        text = json_str.strip()
        stack = []
        quoted = escaped = False
        for ch in text:
            if quoted:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == '"':
                    quoted = False
            elif ch == '"':
                quoted = True
            elif ch in "[{":
                stack.append("]" if ch == "[" else "}")
            elif ch in "]}":
                if not stack or stack.pop() != ch:
                    raise ValueError("Mismatched JSON delimiter")
        if quoted:
            # Only a trailing summary may be shortened. Never complete a node or edge value.
            match = re.search(r',\s*"overall_description"\s*:\s*"(?:[^"\\]|\\.)*\\?$', text)
            if not match or stack != ["}"]:
                raise ValueError("Truncated graph value")
            text = text[:match.start()]
        return text.removesuffix(",") + "".join(reversed(stack))

    @staticmethod
    def _derive_flowchart_semantics(parsed: Dict) -> Dict:
        """Recover FlowChart by following the graph, independent of node and edge array order."""
        aux = "System (Auxiliary)"
        nodes = {n["id"]: n for n in parsed["nodes"]}
        incoming = {key: [] for key in nodes}
        outgoing = {key: [] for key in nodes}
        for edge in parsed["edges"]:
            incoming[edge["to"]].append(edge)
            outgoing[edge["from"]].append(edge)

        # On a merge the closest action common to all incoming paths owns the
        # continuation. This also handles several nested "no" edges ending at
        # one node. Dominators are independent of the order of the input lists.
        dom = {key: {key} if n["type"] == "start" else set(nodes)
               for key, n in nodes.items()}
        changed = True
        while changed:
            changed = False
            for key, links in incoming.items():
                if not links or nodes[key]["type"] == "start":
                    continue
                common = set.intersection(*(dom[e["from"]] for e in links)) | {key}
                if common != dom[key]:
                    dom[key] = common
                    changed = True

        def parent(key):
            candidates = (k for k in dom[key] - {key}
                          if nodes[k]["type"] == "action" and not nodes[k].get("is_ref"))
            nearest = max(candidates, key=lambda k: len(dom[k]), default=None)
            return nodes[nearest]["label"] if nearest is not None else None

        cases, relations = {}, {}

        def add(kind, source, target):
            if not source or not target:
                return
            verb = {"association": "participates in", "include": "requires",
                    "extend": "optionally extends"}[kind]
            relations[kind, source, target] = {
                "type": kind, "from": source, "to": target,
                "description": f"{source} {verb} {target}."
            }

        for key, node in nodes.items():
            actor = node["actor"]
            if node["type"] == "decision" and actor != aux:
                yes = next(e["to"] for e in outgoing[key] if e.get("condition") == "yes")
                opt = nodes[yes]
                if opt["type"] == "action" and opt.get("kind") == "optional" and opt["actor"] != aux:
                    add("extend", opt["label"], parent(key))
            if node["type"] != "action":
                continue
            label = node["label"]
            kind = node.get("kind", "auxiliary" if actor == aux else "primary")
            if kind == "required":
                add("include", parent(key), label)
            if node.get("is_ref"):
                continue
            co = node.get("co_actors", [])
            cases.setdefault(label, {
                "name": label, "description": f"{actor} performs the {kind} action {label}.",
                "actor": actor, "co_actors": co, "kind": kind,
            })
            if actor != aux and kind != "auxiliary":
                for participant in [actor, *co]:
                    if participant != aux:
                        add("association", participant, label)
        return {"use_cases": list(cases.values()), "relationships": list(relations.values())}

    @staticmethod
    def _normalize_flowchart(data: Dict) -> Dict:
        aux = "System (Auxiliary)"

        def text(value):
            if not isinstance(value, str) or not value.strip():
                raise ValueError("Expected a non-empty string")
            return value.strip()

        boundary = data.get("system_boundary") or data.get("title") or {}
        if isinstance(boundary, str):
            boundary = {"name": boundary}
        title = re.sub(r"\s*\([^()]+_(?:simple|medium|complex)_\d+(?:\.png)?\)$",
                       "", boundary.get("name", "").strip())
        present = boundary.get("is_present", bool(title))
        if not isinstance(present, bool):
            raise ValueError("Invalid boundary visibility")
        actors = []
        if not isinstance(data.get("actors", []), list):
            raise ValueError("Expected a list of actors")
        for actor in data.get("actors", []):
            if isinstance(actor, str):
                actor = {"name": actor}
            name = text(actor["name"])
            if name == aux:
                continue
            status = actor.get("role_status", "active")
            if status not in ("active", "co_actor_only", "unlinked"):
                raise ValueError("Invalid role_status")
            actors.append({"name": name, "role_status": status})

        nodes, edges = data["nodes"], data["edges"]
        if not all(isinstance(v, list) and v for v in (nodes, edges)):
            raise ValueError("Missing flowchart nodes or edges")
        by_id = {}
        for node in nodes:
            if not isinstance(node, dict):
                raise ValueError("Invalid node")
            n = dict(node)
            key, actor, label = text(n["id"]), text(n["actor"]), text(n["label"])
            if key in by_id:
                raise ValueError(f"Duplicate node ID {key}")
            action = n["type"] == "action"
            if action:
                # Some decoders retain the printed suffixes despite the prompt.
                tag = re.search(r"\s*(?:<<|«)(required|optional)(?:>>|»)\s*$", label)
                if tag:
                    label = label[:tag.start()].rstrip()
                    n["kind"] = tag[1]
                if label.endswith("(ref)"):
                    label = label[:-5].rstrip()
                    n["is_ref"] = True
                co_tag = re.search(r"\s*\(co-actors:\s*([^)]+)\)$", label)
                if co_tag:
                    label = label[:co_tag.start()].rstrip()
                    n["co_actors"] = co_tag[1].split(",")
                label = text(label)
            if action and label in ("Co-actor only", "No linked use case"):
                raise ValueError("Lane placeholder is not an action")
            kind = n.get("kind", "auxiliary" if action and actor == aux else "primary")
            ref, co = n.get("is_ref", False), n.get("co_actors", [])
            if kind not in ("primary", "required", "optional", "auxiliary") or not isinstance(ref, bool):
                raise ValueError("Invalid action attributes")
            if not action and (ref or co or kind != "primary"):
                raise ValueError("Action attributes on non-action node")
            if not isinstance(co, list):
                raise ValueError("Invalid co_actors")
            by_id[key] = {"id": key, "type": n["type"], "actor": actor, "label": label,
                          "kind": kind, "is_ref": ref}
            if co:
                by_id[key]["co_actors"] = list(dict.fromkeys(text(c) for c in co))
        types = {n["type"] for n in by_id.values()}
        if not {"start", "end", "action"} <= types <= {"start", "end", "action", "decision"}:
            raise ValueError("Invalid flowchart node types")

        links = []
        exits = {key: [] for key in by_id}
        reverse = {key: [] for key in by_id}
        for e in edges:
            a, b = text(e["from"]), text(e["to"])
            if a not in by_id or b not in by_id:
                raise ValueError("Unknown flowchart edge endpoint")
            edge = {"from": a, "to": b}
            if "condition" in e:
                edge.update(condition=text(e["condition"]).lower(), type="branch")
            else:
                edge["type"] = "sequence" if by_id[a]["actor"] == by_id[b]["actor"] else "handoff"
            exits[a].append(edge)
            reverse[b].append(a)
            links.append(edge)
        for key, n in by_id.items():
            if n["type"] == "decision":
                if sorted(e.get("condition", "") for e in exits[key]) != ["no", "yes"]:
                    raise ValueError("Expected exactly yes/no exits for each decision")

        # Closing brackets cannot restore a missing path after truncation.
        def reachable(initial, adjacency):
            pending, seen = list(initial), set()
            while pending:
                key = pending.pop()
                if key not in seen:
                    seen.add(key)
                    pending.extend(adjacency[key])
            return seen

        forward = {k: [e["to"] for e in group] for k, group in exits.items()}
        for typ, adjacency in (("start", forward), ("end", reverse)):
            roots = [k for k, n in by_id.items() if n["type"] == typ]
            if reachable(roots, adjacency) != set(by_id):
                raise ValueError("Incomplete flowchart path")
        return {"system_boundary": {"name": title, "is_present": present}, "actors": actors,
                "nodes": list(by_id.values()), "edges": links,
                "overall_description": text(data["overall_description"]) if data.get("overall_description") else ""}

    def _parse_flowchart_response(self, response: str, flowchart_path: str = "") -> Dict:
        try:
            start = response.find("{")
            if start < 0:
                raise ValueError("Missing JSON object")
            raw = response[start:].strip().removesuffix("```").rstrip()
            repaired = False
            try:
                data, _ = json.JSONDecoder().raw_decode(raw)
            except json.JSONDecodeError:
                data = json.loads(self._fix_truncated_json(raw))
                repaired = True
            graph = self._normalize_flowchart(data)
            semantic = self._derive_flowchart_semantics(graph)
            result = {"system_boundary": graph["system_boundary"], "actors": graph["actors"],
                      **semantic, "nodes": graph["nodes"], "edges": graph["edges"],
                      "overall_description": graph["overall_description"]}
            return {"description": json.dumps(result, ensure_ascii=False, separators=(",", ":")),
                    "success": True, "repaired": repaired}
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            return {"description": str(response)[:500], "success": False, "error": str(exc)}

    def get_lora_status(self) -> dict:
        """
        获取LoRA状态信息

        Returns:
            dict: LoRA状态
        """
        return {
            'is_loaded': self.is_lora_loaded,
            'current_path': self.current_lora_path,
            'base_model': self.model_path
        }


class Blip2VisionModel:
    """BLIP-2 离线视觉预处理封装（论文 Section 3.1.2 / Section 4.2 / Table 1）。

    用于对 MS COCO 开放域图像执行离线视觉实体与场景属性提取，并输出与
    `ImageInstructionTemplate` 兼容的结构化 JSON 描述（不参与后续 LLM 训练或推理）。
    """

    def __init__(self, model_path: Optional[str] = None, device: Optional[str] = None):
        path_cfg = get_path_config()
        vision_cfg = get_vision_model_config("blip2")
        device_cfg = get_device_config()

        if model_path is not None:
            self.model_path = str(model_path)
        elif path_cfg.BLIP2_MODEL_PATH.exists():
            self.model_path = str(path_cfg.BLIP2_MODEL_PATH)
        else:
            self.model_path = vision_cfg.blip2_model_id

        self.model_name = "BLIP-2"
        self.version = "blip2"
        self.device = device or device_cfg.get_device()
        self.processor = None
        self.model = None
        self._load_base_model()

    def get_model_info(self) -> dict:
        return {
            "version": self.version,
            "model_name": self.model_name,
            "model_path": self.model_path,
            "device": self.device,
        }

    def _load_base_model(self) -> None:
        from transformers import Blip2ForConditionalGeneration, Blip2Processor

        dtype = torch.float16 if str(self.device).startswith("cuda") else torch.float32
        self.processor = Blip2Processor.from_pretrained(self.model_path)
        self.model = Blip2ForConditionalGeneration.from_pretrained(
            self.model_path,
            torch_dtype=dtype,
            low_cpu_mem_usage=True,
        )
        self.model.to(self.device)
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad = False
        logger.info(f"BLIP-2 模型加载成功: {self.model_path} ({dtype})")

    def _ask(self, image, prompt: Optional[str] = None, max_new_tokens: int = 80) -> str:
        inputs = (
            self.processor(images=image, text=prompt, return_tensors="pt")
            if prompt
            else self.processor(images=image, return_tensors="pt")
        )
        dtype = torch.float16 if str(self.device).startswith("cuda") else torch.float32
        inputs = {
            k: (v.to(self.device, dtype=dtype) if v.is_floating_point() else v.to(self.device))
            for k, v in inputs.items()
        }
        with torch.no_grad():
            generated_ids = self.model.generate(**inputs, max_new_tokens=max_new_tokens)
        return self.processor.batch_decode(generated_ids, skip_special_tokens=True)[0].strip()

    def recognize_image(self, image_path: str) -> Dict:
        """使用 BLIP-2 提取 MS COCO 图像的描述、主要目标实体、场景类型与空间关系。"""
        from PIL import Image

        try:
            image = Image.open(image_path).convert("RGB")
            description = self._ask(image, prompt=None, max_new_tokens=64)
            objects_raw = self._ask(
                image,
                prompt="Question: List the main visible objects in this image separated by commas. Answer:",
                max_new_tokens=64,
            )
            scene = self._ask(
                image,
                prompt="Question: What type of scene or setting is shown in this image? Answer:",
                max_new_tokens=32,
            )
            spatial = self._ask(
                image,
                prompt="Question: Describe the spatial arrangement of the main objects in this image. Answer:",
                max_new_tokens=64,
            )
            objects = [obj.strip(" .") for obj in re.split(r"[,;/]+", objects_raw) if obj.strip(" .")]
            return {
                "description": description,
                "details": {
                    "objects": list(dict.fromkeys(objects)),
                    "scene": scene or "general scene",
                    "spatial_info": spatial,
                },
                "image_source": "coco",
                "vision_backend": "blip2",
                "confidence": 1.0,
                "recognition_status": "success",
            }
        except Exception as exc:
            logger.error(f"BLIP-2 图像识别失败: {exc}")
            return {
                "description": "",
                "details": {"objects": [], "scene": "unknown", "spatial_info": ""},
                "image_source": "coco",
                "vision_backend": "blip2",
                "confidence": 0.0,
                "recognition_status": "failed",
                "error": str(exc),
            }
