import json
import os

input_path = "outputs/recognition_results/flowchart/flowchart_recognition_qwen3_20260210_052354.json"
output_path = "outputs/recognition_results/flowchart/flowchart_recognition_qwen3_20260210_052354_fixed.json"

os.makedirs(os.path.dirname(output_path), exist_ok=True)

with open(input_path, 'r', encoding='utf-8') as f:
    data = json.load(f)

if isinstance(data, list):
    for item in data:
        if 'description' in item and isinstance(item['description'], str):
            try:
                item['description'] = json.loads(item['description'])
            except json.JSONDecodeError as e:
                print(f"无法解析 description 字段（保留原字符串）: {item.get('image_name', 'unknown')} - 错误: {e}")
elif isinstance(data, dict):
    if 'description' in data and isinstance(data['description'], str):
        try:
            data['description'] = json.loads(data['description'])
        except json.JSONDecodeError as e:
            print(f"无法解析顶层 description: {e}")
else:
    raise ValueError("未知的 JSON 结构：既不是列表也不是字典")

with open(output_path, 'w', encoding='utf-8') as f:
    json.dump(data, f, ensure_ascii=False, indent=4)

print(f"修复完成，已保存到: {output_path}")
