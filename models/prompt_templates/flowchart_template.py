"""
FlowChart业务逻辑指令生成Prompt模板
功能：将泳道式FlowChart结构化JSON转换为业务逻辑实现指令
输入：FlowChart JSON（包含system_boundary, actors, nodes, edges, overall_description）
输出：三段式业务逻辑实现指令（Definition / Emphasis & Caution / Things to Avoid）
"""

import json
from typing import Union


class FlowChartInstructionTemplate:
    """FlowChart JSON → 业务逻辑实现指令 的Prompt模板"""

    # ==================== 识别阶段Prompt（预处理） ====================
    FLOWCHART_RECOGNITION_PROMPT = """Read this serial swimlane activity diagram. Return only one compact
English JSON object with exactly five fields in this order. No Markdown, coordinates,
invented steps, use_cases or relationships.
1. system_boundary: {"name":"printed title without the trailing (filename)","is_present":true}.
2. actors: all business lanes from left to right as {"name":"User","role_status":"active"}.
Use co_actor_only for a pale blue "Co-actor only" box and unlinked for "No linked use case".
Skip these boxes as actions. Exclude the special lane "System (Auxiliary)" from actors.
3. nodes: one per start, action, decision question and end, each with a unique short id,
type (start/action/decision/end), actor (exact lane name) and nonempty label (Start, End,
question or clean action name). Strip (co-actors: A, B), (ref), <<required>>, <<optional>>
and their guillemet equivalents. Encode these separately as co_actors (array of names),
is_ref:true, and kind required or optional. Preserve each reference as a separate node.
Use kind auxiliary for unmarked actions in System (Auxiliary). Omit primary and other defaults.
4. edges: follow every arrow using from and to IDs. Bypass placeholders and unlabeled
merge diamonds, connecting both paths to their continuation. Give each decision exactly
two exits with condition yes and no. Keep optional branches separate even after a merge. For a retry loop, connect yes to the first repeated action and no to the next step.
5. overall_description: briefly summarize the system, roles, ordered steps, required
and optional actions and auxiliary operations in English.
Example:
{"system_boundary":{"name":"Orders","is_present":true},"actors":[{"name":"Buyer","role_status":"active"}],"nodes":[{"id":"N0","type":"start","actor":"Buyer","label":"Start"},{"id":"N1","type":"action","actor":"Buyer","label":"Order"},{"id":"N2","type":"end","actor":"Buyer","label":"End"}],"edges":[{"from":"N0","to":"N1"},{"from":"N1","to":"N2"}],"overall_description":"The buyer places an order."}"""

    @staticmethod
    def get_recognition_prompt() -> str:
        """
        获取FlowChart识别Prompt（用于预处理阶段）

        Returns:
            str: FlowChart识别的Prompt文本
        """
        return FlowChartInstructionTemplate.FLOWCHART_RECOGNITION_PROMPT

    # ==================== 指令生成阶段Prompt ====================
    # 系统提示词（定义角色和核心原则）
    SYSTEM_PROMPT = """You are a software architecture and crowdsourcing task design expert. Based on the input FlowChart structured data (JSON format), write an English task instruction for crowdsourcing workers.

Core Principles:
1. Data-Driven: Actor names, action labels, and decision conditions in the instruction must strictly reference the original names from the FlowChart JSON. Do not omit, abbreviate, or rewrite.
2. Logic Priority, Visuals Secondary: Focus on workflow order, role handoffs, mandatory steps, and conditional branches defined by nodes and edges rather than visual diagram styling.
3. Workflow Semantics Translation:
   - kind="required" -> Translate to "Mandatory step" or "Required prerequisite"
   - kind="optional" / decision branches (yes/no) -> Translate to "Conditional flow" or "Optional"
   - sequence / handoff edges -> Translate to ordered execution and cross-role collaboration
4. Structured Format: Strictly follow the three-part format defined below."""

    # 格式要求说明
    FORMAT_INSTRUCTIONS = """Output Format Requirements:

Definition: Use a clear imperative sentence to describe the core workflow objective, participating roles, and primary steps. Must start with "In this task,".
Emphasis & Caution: Highlight mandatory steps (required), cross-actor handoffs, and conditional branches (optional/decision). Use "-" if none.
Things to Avoid: List prohibited operations (e.g., skipping required steps, inventing links for unlinked roles, or implementing visual diagram styling). Use "-" if nothing specific.

CRITICAL RULES:
- Each section must be on a separate line
- Each line must start with the section label (Definition: / Emphasis & Caution: / Things to Avoid:)
- Definition must start with "In this task," and explicitly reference participating actors and key actions from the FlowChart JSON
- Preserve sequential order, required prerequisites, and optional branch conditions
- Keep all sections concise
- Output ONLY these three lines, nothing else"""

    @staticmethod
    def build_prompt(flowchart_json: Union[str, dict]) -> str:
        """
        构建FlowChart JSON生成业务逻辑指令的完整prompt

        Args:
            flowchart_json: FlowChart数据，支持两种格式：
                1. JSON字符串：完整的FlowChart识别结果
                2. dict对象：FlowChart识别结果字典

        Returns:
            str: 完整的prompt（Qwen对话格式）

        Example:
            >>> # 方式1: 传入JSON字符串
            >>> json_str = '{"actors": [...], "use_cases": [...], "relationships": [...]}'
            >>> prompt = FlowChartInstructionTemplate.build_prompt(json_str)

            >>> # 方式2: 传入dict对象
            >>> flowchart_data = {
            ...     "actors": [{"name": "User", "position": "left"}],
            ...     "use_cases": [{"name": "Login", "description": "User login"}],
            ...     "relationships": [{"type": "association", "from": "User", "to": "Login"}]
            ... }
            >>> prompt = FlowChartInstructionTemplate.build_prompt(flowchart_data)
        """
        if not isinstance(flowchart_json, (dict, str)):
            raise TypeError("Expected a JSON string or dictionary")
        try:
            data = json.loads(flowchart_json) if isinstance(flowchart_json, str) else flowchart_json
        except json.JSONDecodeError:
            data = None
        json_str = flowchart_json
        guidance = ""
        if isinstance(data, dict):
            filtered = {k: v for k, v in data.items()
                        if k not in ("confidence", "recognition_status", "processing_time")}
            if "actors" in filtered:
                filtered["actors"] = [
                    {k: v for k, v in actor.items() if k != "position"}
                    if isinstance(actor, dict) else actor for actor in data["actors"]
                ]
            json_str = json.dumps(filtered, ensure_ascii=False, separators=(",", ":"))
            if "nodes" in data:
                guidance = ("Use nodes and edges for flow and handoffs. References reuse existing "
                            "actions. Do not invent links for unlinked roles or treat the auxiliary "
                            "lane as a business actor.\n")

        user_message = f"""{guidance}FlowChart structured data (JSON format):
```json
{json_str}
```

{FlowChartInstructionTemplate.FORMAT_INSTRUCTIONS}"""

        # 构建完整的Qwen格式prompt（assistant部分使用空think块禁用Qwen3思考模式）
        prompt = f"""<|im_start|>system
{FlowChartInstructionTemplate.SYSTEM_PROMPT}<|im_end|>
<|im_start|>user
{user_message}<|im_end|>
<|im_start|>assistant
<think>

</think>

"""

        return prompt

    @staticmethod
    def build_batch_prompt(flowchart_jsons: list) -> list:
        """
        批量构建prompt

        Args:
            flowchart_jsons: FlowChart JSON列表（支持str或dict）

        Returns:
            list: prompt列表
        """
        return [
            FlowChartInstructionTemplate.build_prompt(flowchart)
            for flowchart in flowchart_jsons
        ]

    @staticmethod
    def extract_key_elements(flowchart_data: Union[str, dict]) -> dict:
        """
        从FlowChart JSON中提取关键业务元素（忽略视觉信息）

        Args:
            flowchart_data: FlowChart JSON数据

        Returns:
            dict: 提取的关键元素
                {
                    'actors': list,
                    'use_cases': list,
                    'include_relations': list,
                    'extend_relations': list,
                    'associations': list
                }
        """
        if isinstance(flowchart_data, str):
            try:
                data = json.loads(flowchart_data)
            except json.JSONDecodeError:
                data = {}
        else:
            data = flowchart_data

        # 提取actors（仅名称，忽略position）
        actors = [
            actor.get('name', actor) if isinstance(actor, dict) else actor
            for actor in data.get('actors', [])
        ]

        # 提取动作节点与关联关系（优先使用FlowChart nodes/edges，兼容历史字段）
        nodes = data.get('nodes', [])
        edges = data.get('edges', [])
        use_cases = []
        for uc in data.get('use_cases', []):
            if isinstance(uc, dict):
                use_cases.append({
                    'name': uc.get('name', ''),
                    'description': uc.get('description', '')
                })
            else:
                use_cases.append({'name': str(uc), 'description': ''})

        if not use_cases and isinstance(nodes, list):
            seen_actions = set()
            for node in nodes:
                if isinstance(node, dict) and node.get('type') == 'action' and not node.get('is_ref'):
                    lbl = node.get('label', '')
                    if lbl and lbl not in seen_actions:
                        seen_actions.add(lbl)
                        use_cases.append({
                            'name': lbl,
                            'description': f"{node.get('actor', '')} performs {lbl}".strip()
                        })

        # 按类型分类relationships / 节点流转语义
        relationships = data.get('relationships', [])
        include_relations = []
        extend_relations = []
        associations = []

        for rel in relationships:
            if isinstance(rel, dict):
                rel_type = rel.get('type', '').lower()
                relation_info = {
                    'from': rel.get('from', ''),
                    'to': rel.get('to', ''),
                    'description': rel.get('description', '')
                }

                if 'include' in rel_type:
                    include_relations.append(relation_info)
                elif 'extend' in rel_type:
                    extend_relations.append(relation_info)
                elif 'association' in rel_type:
                    associations.append(relation_info)

        if not associations and isinstance(nodes, list):
            for node in nodes:
                if not isinstance(node, dict) or node.get('type') != 'action' or node.get('is_ref'):
                    continue
                actor_name = node.get('actor', '')
                lbl = node.get('label', '')
                kind = node.get('kind', 'primary')
                if actor_name and actor_name != 'System (Auxiliary)' and kind != 'auxiliary':
                    for participant in [actor_name, *node.get('co_actors', [])]:
                        if participant and participant != 'System (Auxiliary)':
                            associations.append({
                                'from': participant,
                                'to': lbl,
                                'description': f"{participant} performs {lbl}."
                            })

        return {
            'actors': actors,
            'actions': [u['name'] for u in use_cases],
            'use_cases': use_cases,
            'include_relations': include_relations,
            'extend_relations': extend_relations,
            'associations': associations,
            'relationships': relationships,
            'system_boundary': data.get('system_boundary', data.get('title', '')),
            'nodes': nodes,
            'edges': edges,
            'overall_description': data.get('overall_description', '')
        }

    @staticmethod
    def validate_instruction(instruction: str) -> dict:
        """
        验证生成的指令是否符合FlowChart业务逻辑三段式格式

        修复：检查结构而非仅关键词存在性

        Args:
            instruction: 生成的指令文本

        Returns:
            dict: 验证结果
        """
        result = {
            'is_valid': True,
            'has_definition': False,
            'has_business_logic': False,
            'has_emphasis': False,
            'has_avoid': False,
            'errors': []
        }

        # 按行分割
        lines = [line.strip() for line in instruction.strip().split('\n') if line.strip()]

        # 至少要有3行
        if len(lines) < 3:
            result['errors'].append(f'指令行数不足，期望至少3行，实际{len(lines)}行')
            result['is_valid'] = False
            return result

        # 检查每一行的格式
        for line in lines:
            line_lower = line.lower()

            # 检查Definition行
            if line.startswith('Definition:'):
                content = line[len('Definition:'):].strip()
                if content:
                    result['has_definition'] = True
                    # 检查是否包含业务逻辑关键词（FlowChart任务的核心）
                    # 注意：使用子串匹配，需包含模型实际生成的动词变体
                    # interact/interacts/interacting 均不含 interaction，需单独列出
                    business_keywords = [
                        'implement', 'functionality', 'workflow', 'process',
                        'interaction', 'interact', 'trigger', 'system',
                        'analyze', 'manage', 'execute', 'perform'
                    ]
                    if any(keyword in line_lower for keyword in business_keywords):
                        result['has_business_logic'] = True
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

        if not result['has_business_logic']:
            result['errors'].append('Definition未体现业务逻辑实现要求')

        if not result['has_emphasis']:
            result['errors'].append('缺少"Emphasis & Caution:"部分或格式错误')

        if not result['has_avoid']:
            result['errors'].append('缺少"Things to Avoid:"部分或格式错误')

        # 综合判断
        result['is_valid'] = all([
            result['has_definition'],
            result['has_business_logic'],
            result['has_emphasis'],
            result['has_avoid']
        ])

        return result