import json
from typing import Union


class FlowChartInstructionTemplate:
    FLOWCHART_RECOGNITION_PROMPT = """Read this swimlane activity diagram. Return only one compact
English JSON object with exactly five fields in this order. No Markdown, coordinates,
invented steps or extra fields.
1. system_boundary: {"name":"printed title without the trailing (filename)","is_present":true}.
2. actors: all business lanes from left to right as {"name":"User","role_status":"active"}.
Use co_actor_only for a pale blue "Co-actor only" box and unlinked for lanes marked as having no linked action.
Skip these boxes as actions. Exclude the special lane "System (Auxiliary)" from actors.
3. nodes: one per start, action, decision question and end, each with a unique short id,
type (start/action/decision/end), actor (exact lane name) and nonempty label (Start, End,
question or clean action name). Strip (co-actors: A, B), (ref), <<required>>, <<optional>>
and their guillemet equivalents. Encode these separately as co_actors (array of names),
is_ref:true, and kind required or optional. Preserve each reference as a separate node.
Use kind auxiliary for unmarked actions in System (Auxiliary). Omit primary and other defaults.
4. edges: follow every arrow using from and to IDs. Bypass placeholders and unlabeled
merge diamonds, connecting both paths to their continuation. Give each decision exactly
two exits with condition yes and no. Keep optional branches separate even after a merge.
For a retry loop, connect the retry branch back to the existing action ID.
5. overall_description: briefly summarize the system, roles, ordered steps, required
and optional actions and auxiliary operations in English.
Example:
{"system_boundary":{"name":"Orders","is_present":true},"actors":[{"name":"Buyer","role_status":"active"}],"nodes":[{"id":"N0","type":"start","actor":"Buyer","label":"Start"},{"id":"N1","type":"action","actor":"Buyer","label":"Order"},{"id":"N2","type":"end","actor":"Buyer","label":"End"}],"edges":[{"from":"N0","to":"N1"},{"from":"N1","to":"N2"}],"overall_description":"The buyer places an order."}"""

    @staticmethod
    def get_recognition_prompt() -> str:
        return FlowChartInstructionTemplate.FLOWCHART_RECOGNITION_PROMPT

    SYSTEM_PROMPT = """You are a software architecture and crowdsourcing task design expert. Based on the input FlowChart structured data (JSON format), write an English task instruction for crowdsourcing workers.

Core Principles:
1. Data-Driven: Actor names, action labels, and decision conditions in the instruction must strictly reference the original names from the FlowChart JSON. Do not omit, abbreviate, or rewrite.
2. Logic Priority, Visuals Secondary: Focus on workflow order, role handoffs, mandatory steps, and conditional branches defined by nodes and edges rather than visual diagram styling.
3. Workflow Semantics Translation:
   - kind="required" -> Translate to "Mandatory step" or "Required prerequisite"
   - kind="optional" / decision branches (yes/no) -> Translate to "Conditional flow" or "Optional"
   - sequence / handoff edges -> Translate to ordered execution and cross-role collaboration
4. Structured Format: Strictly follow the three-part format defined below."""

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
        return [
            FlowChartInstructionTemplate.build_prompt(flowchart)
            for flowchart in flowchart_jsons
        ]

    @staticmethod
    def extract_key_elements(flowchart_data: Union[str, dict]) -> dict:
        data = json.loads(flowchart_data) if isinstance(flowchart_data, str) else flowchart_data
        nodes = data["nodes"]
        return {
            "actors": [a["name"] if isinstance(a, dict) else a for a in data.get("actors", [])],
            "actions": [n["label"] for n in nodes if n["type"] == "action" and not n.get("is_ref")],
            "nodes": nodes,
            "edges": data["edges"],
            "system_boundary": data.get("system_boundary", {}),
            "overall_description": data.get("overall_description", ""),
        }

    @staticmethod
    def validate_instruction(instruction: str) -> dict:
        result = {
            'is_valid': True,
            'has_definition': False,
            'has_business_logic': False,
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
                    business_keywords = [
                        'implement', 'functionality', 'workflow', 'process',
                        'interaction', 'interact', 'trigger', 'system',
                        'analyze', 'manage', 'execute', 'perform'
                    ]
                    if any(keyword in line_lower for keyword in business_keywords):
                        result['has_business_logic'] = True
                else:
                    result['errors'].append('Definition部分内容为空')

            elif line.startswith('Emphasis & Caution:') or line.startswith('Emphasis and Caution:'):
                result['has_emphasis'] = True

            elif line.startswith('Things to Avoid:'):
                result['has_avoid'] = True

        if not result['has_definition']:
            result['errors'].append('缺少"Definition:"部分或格式错误')

        if not result['has_business_logic']:
            result['errors'].append('Definition未体现业务逻辑实现要求')

        if not result['has_emphasis']:
            result['errors'].append('缺少"Emphasis & Caution:"部分或格式错误')

        if not result['has_avoid']:
            result['errors'].append('缺少"Things to Avoid:"部分或格式错误')

        result['is_valid'] = all([
            result['has_definition'],
            result['has_business_logic'],
            result['has_emphasis'],
            result['has_avoid']
        ])

        return result
