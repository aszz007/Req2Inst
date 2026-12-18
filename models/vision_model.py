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
    def __init__(self, model_path: Optional[str] = None, version: str = None):
        path_cfg = get_path_config()
        device_cfg = get_device_config()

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
        self.current_lora_path = None
        self.is_lora_loaded = False

        self.use_quantization = device_cfg.should_use_quantization()

        self.gpu_tier = device_cfg.get_gpu_tier()
        self.flowchart_gen_config = device_cfg.get_generation_config('flowchart')
        self.image_gen_config = device_cfg.get_generation_config('image')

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

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            logger.info(f"GPU显存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f}GB")

        self._load_base_model()

    def get_model_info(self) -> dict:
        return {
            'version': self.version,
            'model_name': self.model_name,
            'model_path': self.model_path,
            'lora_loaded': self.is_lora_loaded,
            'lora_path': self.current_lora_path,
            'device': self.device
        }

    def _load_base_model(self):
        try:
            self.processor = AutoProcessor.from_pretrained(
                self.model_path,
                trust_remote_code=True
            )

            if self.processor.tokenizer.pad_token is None:
                logger.info("检测到tokenizer没有pad_token，设置为eos_token")
                self.processor.tokenizer.pad_token = self.processor.tokenizer.eos_token
                self.processor.tokenizer.pad_token_id = self.processor.tokenizer.eos_token_id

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

    def _build_messages(self, prompt: str, image_path: Optional[str] = None) -> list:
        content = []
        if image_path:
            content.append({"type": "image", "image": image_path})
        content.append({"type": "text", "text": prompt})
        return [{"role": "user", "content": content}]

    def _prepare_inputs(self, messages: list):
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
        with torch.no_grad():
            return self.model.generate(**inputs, **gen_kwargs)

    def _decode_output(self, inputs, generated_ids) -> str:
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
        for t in tensors:
            del t
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()

    def _build_gen_kwargs(self, gen_config: dict, extra_kwargs: dict = None) -> dict:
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
        json_match = re.search(r'```json\s*(\{.*?\})\s*```', response, re.DOTALL)
        if json_match:
            return json_match.group(1)
        json_match = re.search(r'\{.*\}', response, re.DOTALL)
        if json_match:
            return json_match.group(0)
        return None

    def load_lora_from_path(self, lora_path: str) -> bool:
        try:
            lora_path = Path(lora_path)

            if not lora_path.exists():
                logger.error(f"LoRA路径不存在: {lora_path}")
                return False

            if self.current_lora_path == str(lora_path):
                logger.info(f"LoRA已加载: {lora_path}")
                return True

            if self.is_lora_loaded:
                logger.info("卸载旧的LoRA权重...")
                self.unload_lora()

            logger.info(f"加载LoRA权重: {lora_path}")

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
        try:
            if not self.is_lora_loaded:
                logger.info("没有已加载的LoRA")
                return True

            logger.info("卸载LoRA权重...")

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
        try:
            messages = self._build_messages(prompt, image_path)
            inputs = self._prepare_inputs(messages)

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

            self._cleanup_gpu(inputs, generated_ids)

            return response

        except Exception as e:
            logger.error(f"生成失败: {e}")
            return ""

    def recognize_image(self, image_path: str, prompt: Optional[str] = None) -> Dict:
        if prompt is None:
            prompt = ImageInstructionTemplate.get_recognition_prompt()

        logger.info(f"识别图像: {Path(image_path).name}")

        try:
            messages = self._build_messages(prompt, image_path)
            inputs = self._prepare_inputs(messages)

            response, confidence = self._generate_with_confidence(inputs)

            self._cleanup_gpu(inputs)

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
        if prompt is None:
            prompt = ImageInstructionTemplate.get_recognition_prompt("ui_screenshot")
        result = self.recognize_image(image_path, prompt=prompt)
        result["image_source"] = "ui_screenshot"
        result["vision_backend"] = "qwen3_vl"
        return result

    def recognize_flowchart(self, flowchart_path: str, max_retries: int = 2, prompt: Optional[str] = None,
                      streaming: Optional[bool] = None) -> Dict:
        if prompt is None:
            prompt = FlowChartInstructionTemplate.get_recognition_prompt()

        use_streaming = streaming if streaming is not None else self.enable_streaming

        logger.info(f"识别FlowChart: {Path(flowchart_path).name}")
        logger.info(f"使用生成配置: max_tokens={self.flowchart_gen_config['max_new_tokens']}, temp={self.flowchart_gen_config['temperature']}")
        logger.info(f"流式输出: {'启用' if use_streaming else '禁用'}")

        config = self.flowchart_gen_config
        for attempt in range(max_retries):
            try:
                messages = self._build_messages(prompt, flowchart_path)
                inputs = self._prepare_inputs(messages)

                if use_streaming:
                    response = self._generate_streaming(inputs, task_type='flowchart', gen_config=config)
                else:
                    response = self._generate_standard(inputs, task_type='flowchart', gen_config=config)

                self._cleanup_gpu(inputs)

                result = self._parse_flowchart_response(response, flowchart_path)
                if not result["success"] and config["max_new_tokens"] < 2048:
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

        response = self._decode_output(inputs, generated_ids)

        logger.info(f"[标准生成] 解码完成，生成文本长度: {len(response)}")
        if len(response) > 0:
            logger.info(f"[标准生成] 生成文本预览: {response[:100]}...")
        else:
            logger.error("[标准生成] 生成的文本为空！")

        del generated_ids
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return response

    def _generate_streaming(self, inputs, task_type: str = 'flowchart', gen_config=None) -> str:
        import time
        import queue

        if gen_config is None:
            gen_config = self.flowchart_gen_config if task_type == 'flowchart' else self.image_gen_config

        thread_error = {'error': None}

        try:
            streamer = TextIteratorStreamer(
                self.processor.tokenizer,
                skip_prompt=True,
                skip_special_tokens=True,
                timeout=5.0
            )

            gen_kwargs = self._build_gen_kwargs(gen_config, extra_kwargs={'streamer': streamer})
            generation_kwargs = {**inputs, **gen_kwargs}

            def generate_with_error_capture():
                try:
                    with torch.no_grad():
                        result = self.model.generate(**generation_kwargs)
                except Exception as e:
                    import traceback
                    error_msg = f"线程内异常: {str(e)}\n{traceback.format_exc()}"
                    logger.error(f"[流式生成-线程] {error_msg}")
                    thread_error['error'] = error_msg

            thread = Thread(target=generate_with_error_capture)
            thread.daemon = False
            thread.start()

            time.sleep(0.5)

            print("\n" + "="*80)
            print("实时生成内容：")
            print("="*80)
            print("", flush=True)

            generated_text = ""
            last_output_time = time.time()
            chunk_count = 0
            iteration_count = 0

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

                if thread_error['error']:
                    logger.error(f"[流式生成] 检测到线程内异常:\n{thread_error['error']}")

                raise

            print("\n" + "="*80)

            thread.join(timeout=10.0)

            if thread_error['error']:
                logger.error(f"[流式生成] 线程执行时发生错误:\n{thread_error['error']}")
                raise RuntimeError(thread_error['error'])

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

            try:
                return self._generate_standard(inputs, task_type, gen_config)
            except Exception as fallback_error:
                logger.error(f"[标准生成] 降级失败: {str(fallback_error)}")
                raise RuntimeError(f"流式生成和标准生成均失败: 流式={str(e)}, 标准={str(fallback_error)}")

    def _generate_with_confidence(self, inputs) -> Tuple[str, float]:
        gen_kwargs = self._build_gen_kwargs(
            self.image_gen_config,
            extra_kwargs={'return_dict_in_generate': True, 'output_scores': True}
        )

        outputs = self._model_generate_vision(inputs, gen_kwargs)

        scores = outputs.scores
        entropies = []

        for score in scores:
            probs = F.softmax(score[0], dim=-1)
            entropy = -(probs * torch.log(probs + 1e-10)).sum().item()
            normalized_entropy = min(entropy / 10.0, 1.0)
            entropies.append(normalized_entropy)

        avg_entropy = sum(entropies) / len(entropies) if entropies else 0.5
        confidence = 1.0 - avg_entropy

        response = self._decode_output(inputs, outputs.sequences)

        return response, float(confidence)

    def _parse_image_response(self, response: str, image_path: str) -> Dict:
        try:
            json_str = self._extract_json(response) or response
            result = json.loads(json_str)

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
            match = re.search(r',\s*"overall_description"\s*:\s*"(?:[^"\\]|\\.)*\\?$', text)
            if not match or stack != ["}"]:
                raise ValueError("Truncated graph value")
            text = text[:match.start()]
        return text.removesuffix(",") + "".join(reversed(stack))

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
            if action and (label == "Co-actor only" or label.startswith("No linked ")):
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
            return {"description": json.dumps(graph, ensure_ascii=False, separators=(",", ":")),
                    "success": True, "repaired": repaired}
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            return {"description": str(response)[:500], "success": False, "error": str(exc)}

    def get_lora_status(self) -> dict:
        return {
            'is_loaded': self.is_lora_loaded,
            'current_path': self.current_lora_path,
            'base_model': self.model_path
        }


class Blip2VisionModel:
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
