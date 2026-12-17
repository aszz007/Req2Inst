"""Prepare local Req2Inst datasets and build the pooled General partitions.

Extracts the packaged structured datasets for Text (2,472), Image (1,000), and
FlowChart (1,500) into `data/dataset/` and constructs the General dataset
(4,972 = 3,978 Train / 497 Val / 497 Test) strictly by merging the matching
partitions from `datasets/splits.csv`, preserving `row_id`, `source_id`,
`group_id`, and `domain`.
"""

from __future__ import annotations

import argparse
import csv
import json
import zipfile
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DATASETS_DIR = REPO_ROOT / "datasets"
DATA_DIR = REPO_ROOT / "data" / "dataset"


def _load_splits(splits_csv: Path) -> dict[str, dict[str, str]]:
    with splits_csv.open(encoding="utf-8-sig", newline="") as handle:
        return {row["row_id"]: row for row in csv.DictReader(handle)}


def extract_modality_datasets(datasets_dir: Path, data_dir: Path) -> None:
    text_dir = data_dir / "text"
    image_dir = data_dir / "image"
    flowchart_dir = data_dir / "flowchart"
    for target in (text_dir, image_dir, flowchart_dir):
        target.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(datasets_dir / "text.zip") as archive:
        for info in archive.infolist():
            if info.is_dir() or not info.filename.lower().endswith(".csv"):
                continue
            stem = Path(info.filename).stem
            target_name = f"{stem}_dataset.csv" if not stem.endswith("_dataset") else f"{stem}.csv"
            (text_dir / target_name).write_bytes(archive.read(info.filename))

    with zipfile.ZipFile(datasets_dir / "image" / "image_dataset.zip") as archive:
        (image_dir / "image_dataset.csv").write_bytes(archive.read("image_dataset.csv"))

    with zipfile.ZipFile(datasets_dir / "flowcharts" / "flowchart_dataset.zip") as archive:
        (flowchart_dir / "flowchart_dataset.csv").write_bytes(archive.read("flowchart_dataset.csv"))


def _read_text_rows(datasets_dir: Path) -> list[dict]:
    rows = []
    with zipfile.ZipFile(datasets_dir / "text.zip") as archive:
        for name in sorted(archive.namelist()):
            if not name.lower().endswith(".csv"):
                continue
            corpus = Path(name).stem
            with archive.open(name) as handle:
                reader = csv.DictReader(line.decode("utf-8-sig") for line in handle)
                for rec in reader:
                    row_id = f"text:{corpus}:{rec['id'].strip()}"
                    rows.append(
                        {
                            "row_id": row_id,
                            "domain": "text",
                            "corpus": corpus,
                            "original_source_id": rec["source_id"].strip(),
                            "high_requirement": (rec.get("High_Requirements") or "").strip(),
                            "input": (rec.get("Low_Requirements") or "").strip(),
                            "instruction": (rec.get("Instruction") or "").strip(),
                        }
                    )
    return rows


def _read_image_rows(datasets_dir: Path) -> list[dict]:
    manifest_by_row: dict[str, dict[str, str]] = {}
    manifest_csv = datasets_dir / "image" / "manifest.csv"
    if manifest_csv.is_file():
        with manifest_csv.open(encoding="utf-8-sig", newline="") as handle:
            for mrow in csv.DictReader(handle):
                manifest_by_row[mrow["row_id"].strip()] = mrow

    rows = []
    with zipfile.ZipFile(datasets_dir / "image" / "image_dataset.zip") as archive:
        with archive.open("image_dataset.csv") as handle:
            reader = csv.DictReader(line.decode("utf-8-sig") for line in handle)
            for rec in reader:
                header = rec["Header"].strip()
                row_id = f"image:{header}"
                meta = manifest_by_row.get(row_id, {})
                source_type = (meta.get("source_type") or "").strip().lower()
                if not source_type:
                    if header.startswith("design2code_"):
                        source_type = "design2code"
                    elif header.startswith("webpage_"):
                        source_type = "webpage_capture"
                    else:
                        source_type = "coco"
                default_source_id = (
                    f"design2code:{header[len('design2code_'):]}"
                    if header.startswith("design2code_")
                    else f"webpage:{header[len('webpage_'):]}"
                    if header.startswith("webpage_")
                    else f"coco:{header}"
                )
                rows.append(
                    {
                        "row_id": row_id,
                        "domain": "image",
                        "corpus": source_type,
                        "original_source_id": (meta.get("source_id") or default_source_id).strip(),
                        "input": (rec.get("Description") or "").strip(),
                        "instruction": (rec.get("Instruction") or "").strip(),
                    }
                )
    return rows


def _read_flowchart_rows(datasets_dir: Path) -> list[dict]:
    rows = []
    with zipfile.ZipFile(datasets_dir / "flowcharts" / "flowchart_dataset.zip") as archive:
        with archive.open("flowchart_dataset.csv") as handle:
            reader = csv.DictReader(line.decode("utf-8-sig") for line in handle)
            for rec in reader:
                header = rec["Header"].strip()
                rows.append(
                    {
                        "row_id": f"flowchart:{header}",
                        "domain": "flowchart",
                        "corpus": "plantuml",
                        "original_source_id": f"plantuml:{header}",
                        "input": (rec.get("Description") or "").strip(),
                        "instruction": (rec.get("Instruction") or "").strip(),
                    }
                )
    return rows


def build_general_partitions(datasets_dir: Path, data_dir: Path) -> dict:
    splits = _load_splits(datasets_dir / "splits.csv")
    all_rows = _read_text_rows(datasets_dir) + _read_image_rows(datasets_dir) + _read_flowchart_rows(datasets_dir)

    by_split: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    counts: Counter[tuple[str, str]] = Counter()

    for rec in all_rows:
        row_id = rec["row_id"]
        if row_id not in splits:
            raise KeyError(f"Row missing from splits.csv: {row_id}")
        sp = splits[row_id]
        if sp["domain"] != rec["domain"]:
            raise ValueError(f"Domain mismatch for {row_id}: {sp['domain']} vs {rec['domain']}")
        merged = {
            "row_id": row_id,
            "domain": rec["domain"],
            "source_id": sp["source_id"],
            "group_id": sp["group_id"],
            "split": sp["split"],
            "input": rec["input"],
            "instruction": rec["instruction"],
        }
        by_split[sp["split"]].append(merged)
        counts[(rec["domain"], sp["split"])] += 1

    general_dir = data_dir / "general"
    general_dir.mkdir(parents=True, exist_ok=True)
    for split_name, items in by_split.items():
        items.sort(key=lambda r: r["row_id"])
        out_path = general_dir / f"{split_name}.jsonl"
        with out_path.open("w", encoding="utf-8") as handle:
            for item in items:
                handle.write(json.dumps(item, ensure_ascii=False) + "\n")

    summary = {
        "total_rows": len(all_rows),
        "general": {k: len(v) for k, v in by_split.items()},
        "by_domain": {
            domain: {part: counts[(domain, part)] for part in ("train", "val", "test")}
            for domain in ("text", "image", "flowchart")
        },
    }
    (general_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets-dir", type=Path, default=DATASETS_DIR, help="Path to repository datasets/ directory")
    parser.add_argument("--output-dir", type=Path, default=DATA_DIR, help="Target data/dataset/ directory")
    parser.add_argument("--skip-extract", action="store_true", help="Skip extracting per-modality CSVs")
    args = parser.parse_args()

    if not args.skip_extract:
        extract_modality_datasets(args.datasets_dir, args.output_dir)
    summary = build_general_partitions(args.datasets_dir, args.output_dir)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
