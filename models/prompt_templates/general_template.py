"""
通用专家指令生成Prompt模板
功能:将多种类型的输入(文本需求/图像描述/FlowChart描述)转换为众包指令
输入:自动检测输入类型,可以是文本、图像JSON或FlowChart JSON
输出:三段式众包指令(Definition / Emphasis & Caution / Things to Avoid)

通用专家作为兜底专家,需要处理所有类型的输入
"""

import json
from typing import Union


class GeneralInstructionTemplate:
    """通用专家Prompt模板 - 自动检测输入类型并调用对应子模板"""

    # 系统提示词(通用版本)
    SYSTEM_PROMPT = """You are an expert crowdsourcing task designer. Based on the input (which may be a text requirement, image description, or FlowChart description), write an English task instruction for crowdsourcing workers.

Core Principles:
1. Adapt to Input Type: Recognize whether the input is a text requirement, image annotation task, or FlowChart task, and generate appropriate instructions.
2. Extreme Conciseness: Keep all sections brief and focused.
3. Structured Format: Strictly follow the three-part format.
4. English Output: Always output in English."""

    # 格式要求说明(通用版本)
    FORMAT_INSTRUCTIONS = """Output Format Requirements:

Definition: Use a clear imperative sentence to describe the main task. Must start with "In this task,".
Emphasis & Caution: Highlight key requirements or common errors. Use "-" if nothing specific to emphasize.
Things to Avoid: List prohibited operations or confusing elements. Use "-" if nothing specific to avoid.

CRITICAL RULES:
- Each section must be on a separate line
- Each line must start with the section label (Definition: / Emphasis & Caution: / Things to Avoid:)
- For image annotation tasks, explicitly mention "draw bounding boxes" in Definition; for UI screenshot tasks, specify target page modules and UI components
- For FlowChart tasks, describe the workflow and participating roles in Definition
- Keep all sections concise
- Output ONLY these three lines, nothing else"""

    @staticmethod
    def detect_input_type(input_data: Union[str, dict]) -> str:
        """
        检测输入数据的类型

        Args:
            input_data: 输入数据(str或dict)

        Returns:
            str: 'text', 'image', 或 'flowchart'
        """
        # 如果是字典,先转为字符串再检测
        if isinstance(input_data, dict):
            input_str = json.dumps(input_data)
        else:
            input_str = str(input_data)

        # 尝试解析JSON
        try:
            parsed = json.loads(input_str)
            if isinstance(parsed, dict):
                # 检查是否为图像描述JSON（MS COCO 开放域图像或 UI 设计截图）
                if 'description' in parsed and 'details' in parsed:
                    details = parsed.get('details', {})
                    if isinstance(details, dict):
                        if ('objects' in details and 'scene' in details) or (
                            'page_modules' in details or 'ui_components' in details
                        ):
                            return 'image'
                        # FlowChart特征:有diagram_type
                        if 'diagram_type' in details:
                            return 'flowchart'

                # 检查是否为FlowChart描述JSON
                if ('diagram_type' in parsed or {'nodes', 'edges'} <= parsed.keys()
                        or {'actors', 'use_cases'} <= parsed.keys()):
                    return 'flowchart'

                # 有description但不是image/flowchart,当作文本
                if 'description' in parsed:
                    return 'text'

        except (json.JSONDecodeError, TypeError):
            # 不是JSON,当作纯文本
            pass

        # 默认当作文本需求
        return 'text'

    @staticmethod
    def build_prompt(input_data: Union[str, dict], force_type: str = None) -> str:
        """
        构建通用专家的完整prompt

        自动检测输入类型并生成相应的prompt
        支持强制指定类型以提高可控性

        Args:
            input_data: 输入数据(文本/图像JSON/FlowChart JSON)
            force_type: 强制指定类型('text'/'image'/'flowchart'),None则自动检测

        Returns:
            str: 完整的prompt(Qwen对话格式)

        Example:
            >>> # 自动检测
            >>> prompt = GeneralInstructionTemplate.build_prompt("测试登录功能")
            >>> # 强制指定类型
            >>> prompt = GeneralInstructionTemplate.build_prompt(image_json, force_type='image')
        """
        # 确定输入类型
        if force_type:
            input_type = force_type
        else:
            input_type = GeneralInstructionTemplate.detect_input_type(input_data)

        # 处理输入数据格式
        if isinstance(input_data, dict):
            # 如果是FlowChart类型，过滤actor中的position字段
            if input_type == 'flowchart' and 'actors' in input_data:
                import copy
                input_data_copy = copy.deepcopy(input_data)
                if isinstance(input_data_copy['actors'], list):
                    filtered_actors = []
                    for actor in input_data_copy['actors']:
                        if isinstance(actor, dict):
                            # 移除position字段
                            filtered_actor = {k: v for k, v in actor.items() if k != 'position'}
                            filtered_actors.append(filtered_actor)
                        else:
                            filtered_actors.append(actor)
                    input_data_copy['actors'] = filtered_actors
                input_data = input_data_copy

            # 转为压缩JSON字符串（无空格、无换行）
            input_str = json.dumps(input_data, ensure_ascii=False, separators=(',', ':'))
        elif isinstance(input_data, str):
            try:
                # 尝试解析并转为压缩JSON（无空格、无换行）
                parsed = json.loads(input_data)
                # 如果是FlowChart类型，过滤actor中的position字段
                if input_type == 'flowchart' and 'actors' in parsed:
                    import copy
                    parsed_copy = copy.deepcopy(parsed)
                    if isinstance(parsed_copy['actors'], list):
                        filtered_actors = []
                        for actor in parsed_copy['actors']:
                            if isinstance(actor, dict):
                                # 移除position字段
                                filtered_actor = {k: v for k, v in actor.items() if k != 'position'}
                                filtered_actors.append(filtered_actor)
                            else:
                                filtered_actors.append(actor)
                        parsed_copy['actors'] = filtered_actors
                    parsed = parsed_copy

                input_str = json.dumps(parsed, ensure_ascii=False, separators=(',', ':'))
            except json.JSONDecodeError:
                # 纯文本
                input_str = input_data
        else:
            input_str = str(input_data)

        # 根据类型构建不同的用户消息
        if input_type == 'image':
            is_ui = False
            try:
                _parsed_img = json.loads(input_str)
                if isinstance(_parsed_img, dict) and isinstance(_parsed_img.get('details'), dict):
                    is_ui = (
                        'page_modules' in _parsed_img['details']
                        or 'ui_components' in _parsed_img['details']
                    )
            except (json.JSONDecodeError, TypeError):
                pass
            if is_ui:
                user_message = f"""UI design description (JSON format):
```json
{input_str}
```

Task: Generate a frontend UI implementation instruction for crowdsourcing workers specifying the page modules and core UI components.

{GeneralInstructionTemplate.FORMAT_INSTRUCTIONS}"""
            else:
                user_message = f"""Image description (JSON format):
```json
{input_str}
```

Task: Generate an image annotation instruction for crowdsourcing workers to draw bounding boxes around objects.

{GeneralInstructionTemplate.FORMAT_INSTRUCTIONS}"""

        elif input_type == 'flowchart':
            user_message = f"""FlowChart description (JSON format):
```json
{input_str}
```

Task: Generate a FlowChart analysis instruction for crowdsourcing workers.

{GeneralInstructionTemplate.FORMAT_INSTRUCTIONS}"""

        else:  # text
            user_message = f"""Requirement text:
{input_str}

{GeneralInstructionTemplate.FORMAT_INSTRUCTIONS}"""

        # 构建完整的Qwen格式prompt（assistant部分使用空think块禁用Qwen3思考模式）
        prompt = f"""<|im_start|>system
{GeneralInstructionTemplate.SYSTEM_PROMPT}<|im_end|>
<|im_start|>user
{user_message}<|im_end|>
<|im_start|>assistant
<think>

</think>

"""

        return prompt

    @staticmethod
    def build_batch_prompt(input_data_list: list) -> list:
        """
        批量构建prompt

        Args:
            input_data_list: 输入数据列表

        Returns:
            list: prompt列表
        """
        return [
            GeneralInstructionTemplate.build_prompt(data)
            for data in input_data_list
        ]

    @staticmethod
    def validate_instruction(instruction: str) -> dict:
        """
        验证生成的指令是否符合三段式格式

        Args:
            instruction: 生成的指令文本

        Returns:
            dict: 验证结果
        """
        result = {
            'is_valid': True,
            'has_definition': False,
            'has_emphasis': False,
            'has_avoid': False,
            'errors': []
        }

        # 按行分割
        lines = [line.strip() for line in instruction.strip().split('\n') if line.strip()]

        # 至少要有3行
        if len(lines) < 3:
            result['errors'].append(f'指令行数不足,期望至少3行,实际{len(lines)}行')
            result['is_valid'] = False
            return result

        # 检查每一行的格式
        for line in lines:
            # 检查Definition行
            if line.startswith('Definition:'):
                content = line[len('Definition:'):].strip()
                if content:
                    result['has_definition'] = True
                else:
                    result['errors'].append('Definition部分内容为空')

            # 检查Emphasis & Caution行
            elif line.startswith('Emphasis & Caution:') or line.startswith('Emphasis and Caution:'):
                result['has_emphasis'] = True

            # 检查Things to Avoid行
            elif line.startswith('Things to Avoid:'):
                result['has_avoid'] = True

        # 检查缺失的部分
        if not result['has_definition']:
            result['errors'].append('缺少"Definition:"部分或格式错误')

        if not result['has_emphasis']:
            result['errors'].append('缺少"Emphasis & Caution:"部分或格式错误')

        if not result['has_avoid']:
            result['errors'].append('缺少"Things to Avoid:"部分或格式错误')

        # 综合判断
        result['is_valid'] = all([
            result['has_definition'],
            result['has_emphasis'],
            result['has_avoid']
        ])

        return result