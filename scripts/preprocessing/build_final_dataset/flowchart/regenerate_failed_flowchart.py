"""Repair script for failed or malformed FlowChart reference instructions."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO_ROOT))

from scripts.preprocessing.build_final_dataset.api_client import DEFAULT_MODEL, call_chat_completion
from scripts.preprocessing.build_final_dataset.flowchart.generate_instructions_flowchart import (
    DEFAULT_OUTPUT_CSV,
    build_flowchart_reference_prompt,
    normalize_three_part_format,
)


def is_valid_flowchart_instruction(text: str) -> bool:
    if not text or "ERROR:" in text:
        return False
    norm = normalize_three_part_format(text)
    lines = [l.strip() for l in norm.splitlines() if l.strip()]
    if len(lines) < 3:
        return False
    return (
        lines[0].startswith("Definition:")
        and "in this task," in lines[0].lower()
        and any(l.startswith("Emphasis & Caution:") for l in lines)
        and any(l.startswith("Things to Avoid:") for l in lines)
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=DEFAULT_OUTPUT_CSV)
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()

    with args.csv.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)

    failed = [i for i, r in enumerate(rows) if not is_valid_flowchart_instruction(str(r.get("Instruction", "") or ""))]
    print(f"Found {len(failed)}/{len(rows)} FlowChart rows requiring repair in {args.csv.name}")
    if args.audit_only or not failed:
        return 0

    for idx in failed:
        prompt = build_flowchart_reference_prompt(rows[idx]["Header"], rows[idx]["Description"])
        raw = call_chat_completion(prompt, model=args.model, max_tokens=512)
        rows[idx]["Instruction"] = normalize_three_part_format(raw)

    with args.csv.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
