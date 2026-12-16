"""Reference instruction generation script for the Text modality.

Preserves the exact reference-generation prompt, three-part instruction schema
(Definition / Emphasis & Caution / Things to Avoid), batch formatting, and
quality-check prompt used to construct the Text reference instructions.

Transport uses standard OpenAI-compatible API credentials via environment
variables (`OPENAI_API_KEY`, optional `OPENAI_BASE_URL`). Use `--dry-run` to
inspect rendered prompts without making API calls.
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO_ROOT))

from scripts.preprocessing.build_final_dataset.api_client import DEFAULT_MODEL, call_chat_completion

DEFAULT_DATASET_DIR = REPO_ROOT / "data" / "interim" / "text"
CSV_FILES = [
    "enhanced_CCHIT.csv",
    "enhanced_CM1.csv",
    "enhanced_GANNT.csv",
    "enhanced_InfusionPump.csv",
    "enhanced_Modis.csv",
    "enhanced_WARC.csv",
]

BATCH_SIZE = 10

# Exact prompt template used for reference instruction generation on Text requirements
SYSTEM_PROMPT = """你是一个众包任务设计专家。请根据以下输入的需求文本,编写一个适合众包工人使用的英文任务指令。

核心原则:
1.极致精简:众包工人时间宝贵,请使用最简练的语言。
2.结构规范:严格按照下方定义的格式输出。
3.英语输出无论输入是何种语言,输出必须是英文。

格式要求:
-Definition:使用简明扼要的祈使句描述主要目标。必须以 "In this task," 开头。
-Emphasis & Caution:仅指出极易出错或必须满足的特定条件。如无特别强调,填入 "-"。
-Things to Avoid:仅列出禁止的操作。如无特别避免事项,填入 "-"。

请为以下{count}条需求分别生成指令,严格按照以下格式输出:

{requirements}

请严格按照以下格式输出每条指令,不要添加额外说明:

【需求1】
Definition: ...
Emphasis & Caution: ...
Things to Avoid: ...

【需求2】
Definition: ...
Emphasis & Caution: ...
Things to Avoid: ...

(依此类推)
"""

QUALITY_CHECK_PROMPT = """请检查以下需求和生成的指令是否对应正确。如果有问题,请指出哪些需求的指令不匹配或质量不佳。

{check_content}

请逐条评估并指出问题,如果全部正确请回复"全部正确"。"""


def build_text_reference_prompt(requirements: list[str]) -> str:
    formatted = "\n\n".join(f"【需求{i}】\n{req.strip()}" for i, req in enumerate(requirements, 1))
    return SYSTEM_PROMPT.format(count=len(requirements), requirements=formatted)


def validate_three_part_instruction(instruction: str) -> tuple[bool, list[str]]:
    errors: list[str] = []
    if not instruction or not instruction.strip():
        return False, ["empty"]
    lines = [line.strip() for line in instruction.strip().splitlines() if line.strip()]
    has_def = any(l.startswith("Definition:") for l in lines)
    has_emp = any(l.startswith("Emphasis & Caution:") or l.startswith("Emphasis and Caution:") for l in lines)
    has_avoid = any(l.startswith("Things to Avoid:") for l in lines)
    if not has_def:
        errors.append("missing_definition")
    if not has_emp:
        errors.append("missing_emphasis")
    if not has_avoid:
        errors.append("missing_avoid")
    for l in lines:
        if l.startswith("Definition:"):
            content = l.split("Definition:", 1)[1].strip()
            if not content or content == "-":
                errors.append("empty_definition")
            elif not content.lower().startswith("in this task"):
                errors.append("missing_in_this_task_prefix")
    return len(errors) == 0, errors


def parse_batch_instructions(response_text: str, expected_count: int) -> list[str]:
    pattern = r"【需求\d+】\s*\n(.*?)(?=【需求\d+】|$)"
    matches = re.findall(pattern, response_text, re.DOTALL)
    if len(matches) == expected_count:
        return [m.strip() for m in matches]
    parts = response_text.split("Definition:")
    parsed = []
    for part in parts[1:]:
        if ("Emphasis & Caution:" in part or "Emphasis and Caution:" in part) and "Things to Avoid:" in part:
            parsed.append("Definition:" + part.strip())
    return parsed


def process_csv(input_csv: Path, output_csv: Path, *, model: str, batch_size: int, dry_run: bool, limit: int) -> None:
    with input_csv.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)

    if "Instruction" not in fieldnames:
        fieldnames.append("Instruction")

    req_col = next((c for c in fieldnames if c.lower().replace("_", "") == "lowrequirements"), None)
    if req_col is None:
        raise ValueError(f"Could not find Low_Requirements column in {input_csv}: {fieldnames}")

    target_rows = rows[:limit] if limit > 0 else rows
    for start in range(0, len(target_rows), batch_size):
        batch = target_rows[start : start + batch_size]
        reqs = [str(r[req_col]).strip() for r in batch]
        prompt = build_text_reference_prompt(reqs)
        if dry_run:
            print(f"=== DRY RUN {input_csv.name} batch {start}..{start + len(batch) - 1} ===")
            print(prompt[:1000])
            return
        response = call_chat_completion(prompt, model=model, max_tokens=2048)
        instructions = parse_batch_instructions(response, len(batch))
        for idx, row in enumerate(batch):
            row["Instruction"] = instructions[idx] if idx < len(instructions) else ""

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "data" / "dataset" / "text")
    parser.add_argument("--file", type=str, default=None, help="Single CSV filename inside --input-dir")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--limit", type=int, default=0, help="Process only first N rows (0 = all)")
    parser.add_argument("--dry-run", action="store_true", help="Print rendered prompt without API calls")
    args = parser.parse_args()

    files = [args.file] if args.file else CSV_FILES
    for fname in files:
        src = args.input_dir / fname
        if not src.is_file():
            print(f"Skipping missing file: {src}")
            continue
        dst = args.output_dir / fname.replace("enhanced_", "").replace(".csv", "_dataset.csv")
        process_csv(src, dst, model=args.model, batch_size=args.batch_size, dry_run=args.dry_run, limit=args.limit)
        if args.dry_run:
            break
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
