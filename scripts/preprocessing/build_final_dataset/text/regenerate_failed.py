"""Repair script for failed or malformed Text reference instructions.

Audits a Text dataset CSV for missing or malformed three-part instructions
(`Definition`, `Emphasis & Caution`, `Things to Avoid`) and regenerates only
the affected batches using the exact prompt in `generate_instructions.py`.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO_ROOT))

from scripts.preprocessing.build_final_dataset.api_client import DEFAULT_MODEL, call_chat_completion
from scripts.preprocessing.build_final_dataset.text.generate_instructions import (
    BATCH_SIZE,
    build_text_reference_prompt,
    parse_batch_instructions,
    validate_three_part_instruction,
)


def find_failed_indices(rows: list[dict]) -> list[int]:
    failed = []
    for idx, row in enumerate(rows):
        inst = str(row.get("Instruction", "") or "")
        if "ERROR:" in inst or not validate_three_part_instruction(inst)[0]:
            failed.append(idx)
    return failed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True, help="Dataset CSV to audit/repair")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--audit-only", action="store_true", help="Only report invalid rows")
    args = parser.parse_args()

    with args.csv.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)

    req_col = next((c for c in fieldnames if c.lower().replace("_", "") == "lowrequirements"), None)
    if req_col is None:
        raise ValueError(f"Low_Requirements column not found in {args.csv}")

    failed = find_failed_indices(rows)
    print(f"Found {len(failed)}/{len(rows)} rows requiring repair in {args.csv.name}")
    if args.audit_only or not failed:
        return 0

    for start in range(0, len(failed), args.batch_size):
        batch_indices = failed[start : start + args.batch_size]
        reqs = [str(rows[i][req_col]).strip() for i in batch_indices]
        prompt = build_text_reference_prompt(reqs)
        response = call_chat_completion(prompt, model=args.model, max_tokens=2048)
        instructions = parse_batch_instructions(response, len(batch_indices))
        for offset, row_idx in enumerate(batch_indices):
            if offset < len(instructions):
                rows[row_idx]["Instruction"] = instructions[offset]

    with args.csv.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
