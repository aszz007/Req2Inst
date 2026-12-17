"""Repair script for failed or malformed Image reference instructions."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO_ROOT))

from scripts.preprocessing.build_final_dataset.api_client import DEFAULT_MODEL, call_chat_completion
from scripts.preprocessing.build_final_dataset.image.generate_instructions import (
    DEFAULT_OUTPUT_CSV,
    build_image_reference_prompt,
    is_ui_screenshot_json,
    parse_image_instruction,
)


def is_valid_image_instruction(text: str, description: str = "") -> bool:
    if not text or "ERROR:" in text:
        return False
    parsed = parse_image_instruction(text)
    if not parsed:
        return False
    first_line = parsed.splitlines()[0].lower()
    if "in this task," not in first_line:
        return False
    if is_ui_screenshot_json(description):
        return True
    return "bounding box" in first_line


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

    failed = [
        i for i, r in enumerate(rows)
        if not is_valid_image_instruction(str(r.get("Instruction", "") or ""), str(r.get("Description", "") or ""))
    ]
    print(f"Found {len(failed)}/{len(rows)} image rows requiring repair in {args.csv.name}")
    if args.audit_only or not failed:
        return 0

    for idx in failed:
        prompt = build_image_reference_prompt(rows[idx]["Description"])
        raw = call_chat_completion(prompt, model=args.model, max_tokens=512)
        rows[idx]["Instruction"] = parse_image_instruction(raw) or raw

    with args.csv.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
