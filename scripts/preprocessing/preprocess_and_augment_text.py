#!/usr/bin/env python3
"""CLI for Section 3.1.2 text requirement preprocessing, Algorithm 1 augmentation, and quality filtering."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing.text_preprocessing import (
    AugmentationQualityFilter,
    DependencyParser,
    TextDataAugmenter,
    TextRankExtractor,
    preprocess_requirement_text,
)


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_pre = sub.add_parser("preprocess", help="Run TextRank extraction and dependency parsing on text requirements")
    p_pre.add_argument("--input-csv", type=Path, required=True)
    p_pre.add_argument("--output-json", type=Path, required=True)
    p_pre.add_argument("--text-column", default="Low_Requirements")
    p_pre.add_argument("--top-k", type=int, default=3)

    p_aug = sub.add_parser("augment", help="Run Algorithm 1 text data augmentation (RSR, BT, RWS)")
    p_aug.add_argument("--input-csv", type=Path, required=True)
    p_aug.add_argument("--output-csv", type=Path, required=True)
    p_aug.add_argument("--review-sheet", type=Path, default=None, help="Optional manual quality rubric CSV path")
    p_aug.add_argument("--target-size", type=int, required=True)
    p_aug.add_argument("--ratio", type=float, default=0.15, help="Word-level perturbation ratio r in (0, 1)")
    p_aug.add_argument("--methods", nargs="+", choices=("RSR", "BT", "RWS"), default=["RSR", "BT", "RWS"])
    p_aug.add_argument("--allow-bt-fallback", action="store_true", help="Fallback to RSR if MT model is unavailable")
    p_aug.add_argument("--text-column", default="Low_Requirements")
    p_aug.add_argument("--seed", type=int, default=42)

    p_flt = sub.add_parser("filter", help="Apply manual S_total = S_sem + S_ling + S_rel >= 5 quality filter")
    p_flt.add_argument("--reviewed-csv", type=Path, required=True)
    p_flt.add_argument("--output-csv", type=Path, required=True)
    p_flt.add_argument("--threshold", type=int, default=5)

    args = parser.parse_args()

    if args.command == "preprocess":
        rows = _read_csv(args.input_csv)
        extractor = TextRankExtractor()
        dep_parser = DependencyParser()
        results = [
            {
                "row_index": i,
                "source_id": row.get("source_id", str(i)),
                **preprocess_requirement_text(
                    row.get(args.text_column, ""),
                    top_k_sentences=args.top_k,
                    extractor=extractor,
                    parser=dep_parser,
                ),
            }
            for i, row in enumerate(rows)
        ]
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Preprocessed {len(results)} text requirements -> {args.output_json}")
        return 0

    if args.command == "augment":
        rows = _read_csv(args.input_csv)
        augmenter = TextDataAugmenter(
            perturbation_ratio=args.ratio,
            seed=args.seed,
            allow_bt_fallback_to_rsr=args.allow_bt_fallback,
        )
        augmented = augmenter.augment_dataset(
            rows,
            target_size=args.target_size,
            text_field=args.text_column,
            methods=args.methods,
        )
        _write_csv(args.output_csv, augmented)
        print(f"Generated {len(augmented)} total rows ({len(augmented) - len(rows)} augmented) -> {args.output_csv}")
        if args.review_sheet:
            n_review = AugmentationQualityFilter.export_review_sheet(augmented, args.review_sheet)
            print(f"Exported {n_review} candidates for manual S_sem/S_ling/S_rel scoring -> {args.review_sheet}")
        return 0

    if args.command == "filter":
        reviewed = _read_csv(args.reviewed_csv)
        retained, discarded = AugmentationQualityFilter.filter_reviewed_rows(reviewed, threshold=args.threshold)
        _write_csv(args.output_csv, retained)
        print(
            f"Quality filter (S_total >= {args.threshold}): "
            f"retained {len(retained)}, discarded {len(discarded)} -> {args.output_csv}"
        )
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
