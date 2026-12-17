"""
图像标注指令生成Prompt模板
功能：将图像描述JSON转换为图像标注众包指令
输入：图像描述JSON（包含description和details字段）
输出：三段式图像标注指令（Definition / Emphasis & Caution / Things to Avoid）
"""

import json
from typing import Union


class ImageInstructionTemplate:
    """图像描述 → 图像标注指令 的Prompt模板"""

    # ==================== 识别阶段Prompt（预处理） ====================
    # 1. 开放域图像（MS COCO，论文中配合 BLIP-2 离线提取视觉实体、场景与空间属性）
    IMAGE_RECOGNITION_PROMPT = """Please describe this image in detail and output in JSON format with the following fields:
1. description: Overall description of the image (summarize in one sentence)
2. details: Contains the following sub-fields
   - objects: List of main objects in the image
   - scene: Scene type (e.g., "urban street", "indoor scene", etc.)
   - spatial_info: Spatial position information of objects

Please output strictly in JSON format with no other content. Use ONLY English in all fields."""

    # 2. UI 设计截图（Design2Code 网页截图，论文 Section 3.1.2 / 4.2 使用 Qwen3-VL-8B 提取页面模块结构与核心 UI 组件）
    UI_SCREENSHOT_RECOGNITION_PROMPT = """Please analyze this UI design / webpage screenshot in detail and output in JSON format with the following fields:
1. description: Overall description of the webpage or UI layout (summarize in one sentence)
2. details: Contains the following sub-fields
   - page_modules: List of major page sections and layout modules (e.g., header, navigation bar, hero banner, sidebar, main content grid, footer)
   - ui_components: List of core interactive and visual UI components (e.g., buttons, input forms, cards, dropdowns, tables, icons)
   - scene: Application domain or page type (e.g., "e-commerce landing page", "dashboard", "login form")
   - spatial_info: Spatial arrangement and hierarchy of modules and components

Please output strictly in JSON format with no other content. Use ONLY English in all fields."""

    @staticmethod
    def get_recognition_prompt(image_source: str = "coco") -> str:
        """
        获取图像识别Prompt（用于预处理阶段）

        Args:
            image_source: 'coco'（开放域图像标注，默认）或 'ui_screenshot'（Design2Code UI 设计截图）

        Returns:
            str: 图像识别的Prompt文本
        """
        if str(image_source).lower() in ("ui", "ui_screenshot", "design2code"):
            return ImageInstructionTemplate.UI_SCREENSHOT_RECOGNITION_PROMPT
        return ImageInstructionTemplate.IMAGE_RECOGNITION_PROMPT

    # ==================== 指令生成阶段Prompt ====================
    # UI 设计截图系统提示词（论文 Section 3.1.1 / 3.1.2：前端开发 UI 视觉规格任务）
    UI_SCREENSHOT_SYSTEM_PROMPT = """You are a frontend software engineering and crowdsourcing task designer. Based on the input structured UI design description, write a clear English crowdsourcing task instruction for implementing the described webpage or user interface.

Core Principles:
1. Implementation Focus: Specify the page modules, layout structure, and core UI components to implement.
2. Spatial & Visual Fidelity: Preserve module hierarchy, layout alignment, and key interactive controls from the JSON data.
3. Direct Reference: Use English component names and terminology directly from the JSON data.
4. Extreme Conciseness: Keep Emphasis & Caution and Things to Avoid brief. Use "-" if no extra constraints or exclusions apply."""

    UI_SCREENSHOT_FORMAT_INSTRUCTIONS = """Output Format Requirements:

Definition: Use a clear imperative sentence to describe the UI implementation objective and core page modules.
Emphasis & Caution: Highlight key layout constraints, responsive structure, or interactive components. Use "-" if nothing specific to emphasize.
Things to Avoid: List unsupported visual modifications or omitted components to avoid. Use "-" if nothing specific to avoid.

CRITICAL RULES:
- Each section must be on a separate line
- Each line must start with the section label (Definition: / Emphasis & Caution: / Things to Avoid:)
- Keep all sections concise
- Output ONLY these three lines, nothing else"""
    # 系统提示词（定义角色和核心原则）
    SYSTEM_PROMPT = """You are a computer vision data expert and crowdsourcing task designer. Based on the input image analysis structured data, write an English image annotation instruction for crowdsourcing workers.

Core Principles:
1. Annotation Focus: The instruction must explicitly require workers to draw bounding boxes.
2. Foreground Extraction: Extract main foreground objects (e.g., people, vehicles) from the objects list as annotation targets. Ignore background elements.
3. Direct Reference: Use English terms directly from the JSON data. Do not replace with synonyms.
4. Extreme Conciseness: Keep Emphasis and Avoid sections brief. Use "-" if no significant visual features or distractors exist."""

    # 格式要求说明
    FORMAT_INSTRUCTIONS = """Output Format Requirements:

Definition: Use a clear imperative sentence to describe the annotation targets. Must start with "In this task," and explicitly mention "draw bounding boxes around".
Emphasis & Caution: Only list highly distinctive visual features (e.g., specific colors, positions). Use "-" if nothing specific to emphasize.
Things to Avoid: Only list confusing background distractors. Use "-" if nothing specific to avoid.

CRITICAL RULES:
- Each section must be on a separate line
- Each line must start with the section label (Definition: / Emphasis & Caution: / Things to Avoid:)
- Definition must include "draw bounding boxes around" and list specific objects from JSON data
- Keep all sections concise
- Output ONLY these three lines, nothing else"""

    @staticmethod
    def build_prompt(image_description: Union[str, dict]) -> str:
        """
        构建图像描述生成标注指令的完整prompt

        Args:
            image_description: 图像描述，支持两种格式：
                1. JSON字符串：完整的图像识别结果
                2. dict对象：图像识别结果字典
                3. 纯文本：仅description字段

        Returns:
            str: 完整的prompt（Qwen对话格式）

        Example:
            >>> # 方式1: 传入完整JSON字符串
            >>> json_str = '{"description": "A street scene", "details": {...}}'
            >>> prompt = ImageInstructionTemplate.build_prompt(json_str)

            >>> # 方式2: 传入dict对象
            >>> data = {"description": "A street scene", "details": {...}}
            >>> prompt = ImageInstructionTemplate.build_prompt(data)

            >>> # 方式3: 传入纯文本description
            >>> desc = "A street scene with cars and pedestrians"
            >>> prompt = ImageInstructionTemplate.build_prompt(desc)
        """
        # 处理输入格式
        parsed_obj = None
        if isinstance(image_description, dict):
            parsed_obj = image_description
            # 过滤元数据字段（confidence、recognition_status、processing_time等）
            filtered_data = {
                k: v for k, v in image_description.items()
                if k not in ['confidence', 'recognition_status', 'processing_time']
            }
            # 转为压缩JSON字符串（无空格、无换行）
            json_str = json.dumps(filtered_data, ensure_ascii=False, separators=(',', ':'))
        elif isinstance(image_description, str):
            # 尝试解析为JSON
            try:
                parsed = json.loads(image_description)
                parsed_obj = parsed if isinstance(parsed, dict) else None
                # 过滤元数据字段
                filtered_data = {
                    k: v for k, v in parsed.items()
                    if k not in ['confidence', 'recognition_status', 'processing_time']
                }
                # 转为压缩JSON字符串（无空格、无换行）
                json_str = json.dumps(filtered_data, ensure_ascii=False, separators=(',', ':'))
            except json.JSONDecodeError:
                # 如果不是JSON，当作纯文本description处理
                # 构建一个简单的JSON结构（压缩格式）
                json_str = json.dumps({
                    "description": image_description,
                    "details": {
                        "objects": [],
                        "scene": "unknown",
                        "spatial_info": ""
                    }
                }, ensure_ascii=False, separators=(',', ':'))
        else:
            raise TypeError("image_description必须是str或dict类型")

        # 若为 UI 设计截图结构化 JSON（包含 page_modules / ui_components），自动分派至 UI 截图模板
        if isinstance(parsed_obj, dict):
            details_obj = parsed_obj.get('details')
            if isinstance(details_obj, dict) and ('page_modules' in details_obj or 'ui_components' in details_obj):
                return ImageInstructionTemplate.build_ui_prompt(parsed_obj)

        # 构建用户消息
        user_message = f"""Image analysis structured data (JSON format):
```json
{json_str}
```

{ImageInstructionTemplate.FORMAT_INSTRUCTIONS}"""

        # 构建完整的Qwen格式prompt（assistant部分使用空think块禁用Qwen3思考模式）
        prompt = f"""<|im_start|>system
{ImageInstructionTemplate.SYSTEM_PROMPT}<|im_end|>
<|im_start|>user
{user_message}<|im_end|>
<|im_start|>assistant
<think>

</think>

"""

        return prompt

    @staticmethod
    def build_batch_prompt(image_descriptions: list) -> list:
        """
        批量构建prompt

        Args:
            image_descriptions: 图像描述列表（支持str或dict）

        Returns:
            list: prompt列表
        """
        return [
            ImageInstructionTemplate.build_prompt(desc)
            for desc in image_descriptions
        ]

    @staticmethod
    def extract_description_from_json(json_data: Union[str, dict]) -> str:
        """
        从完整的图像识别JSON中提取description字段

        Args:
            json_data: 完整的JSON数据（包含description, confidence等）

        Returns:
            str: description字段内容
        """
        if isinstance(json_data, str):
            try:
                data = json.loads(json_data)
            except json.JSONDecodeError:
                return json_data
        else:
            data = json_data

        return data.get('description', str(data))

    @staticmethod
    def build_ui_prompt(ui_description: Union[str, dict]) -> str:
        """构建 Design2Code UI 设计截图结构化 JSON → 前端开发众包指令的完整 Qwen 对话 Prompt。"""
        if isinstance(ui_description, dict):
            filtered = {
                k: v for k, v in ui_description.items()
                if k in ['description', 'details']
            }
            content_str = json.dumps(filtered, ensure_ascii=False, separators=(',', ':'))
        else:
            try:
                parsed = json.loads(str(ui_description))
                filtered = {
                    k: v for k, v in parsed.items()
                    if k in ['description', 'details']
                }
                content_str = json.dumps(filtered, ensure_ascii=False, separators=(',', ':'))
            except (json.JSONDecodeError, TypeError, AttributeError):
                content_str = str(ui_description)
        user_content = (
            f"UI design structured data (JSON format):\n```json\n{content_str}\n```\n\n"
            f"{ImageInstructionTemplate.UI_SCREENSHOT_FORMAT_INSTRUCTIONS}"
        )
        return (
            f"<|im_start|>system\n{ImageInstructionTemplate.UI_SCREENSHOT_SYSTEM_PROMPT}<|im_end|>\n"
            f"<|im_start|>user\n{user_content}<|im_end|>\n"
            f"<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )

    @staticmethod
    def validate_instruction(instruction: str, require_bounding_boxes: bool = False) -> dict:
        """
        验证生成的指令是否符合三段式格式（支持 MS COCO 图像标注与 UI 截图指令）

        Args:
            instruction: 生成的指令文本
            require_bounding_boxes: 若为 True，额外要求 Definition 显式包含 bounding box 要求（仅用于 MS COCO 标注）

        Returns:
            dict: 验证结果
        """
        result = {
            'is_valid': True,
            'has_definition': False,
            'has_bounding_boxes': False,
            'has_emphasis': False,
            'has_avoid': False,
            'errors': []
        }

        lines = [line.strip() for line in instruction.strip().split('\n') if line.strip()]
        if len(lines) < 3:
            result['errors'].append(f'指令行数不足，期望至少3行，实际{len(lines)}行')
            result['is_valid'] = False
            return result

        for line in lines:
            line_lower = line.lower()
            if line.startswith('Definition:'):
                content = line[len('Definition:'):].strip()
                if content:
                    result['has_definition'] = True
                    if 'bounding box' in line_lower or 'draw box' in line_lower:
                        result['has_bounding_boxes'] = True
                else:
                    result['errors'].append('Definition部分内容为空')
            elif line.startswith('Emphasis & Caution:') or line.startswith('Emphasis and Caution:'):
                result['has_emphasis'] = True
            elif line.startswith('Things to Avoid:'):
                result['has_avoid'] = True

        if not result['has_definition']:
            result['errors'].append('缺少"Definition:"部分或格式错误')
        if require_bounding_boxes and not result['has_bounding_boxes']:
            result['errors'].append('Definition未明确要求画边框（draw bounding boxes）')
        if not result['has_emphasis']:
            result['errors'].append('缺少"Emphasis & Caution:"部分或格式错误')
        if not result['has_avoid']:
            result['errors'].append('缺少"Things to Avoid:"部分或格式错误')

        checks = [result['has_definition'], result['has_emphasis'], result['has_avoid']]
        if require_bounding_boxes:
            checks.append(result['has_bounding_boxes'])
        result['is_valid'] = all(checks)
        return result