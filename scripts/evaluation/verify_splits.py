"""Independent integrity and zero-leakage verification for Req2Inst datasets and splits."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
import unicodedata
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

EXPECTED_COUNTS = {
    "text": {"train": 1978, "val": 247, "test": 247},
    "image": {"train": 800, "val": 100, "test": 100},
    "flowchart": {"train": 1200, "val": 150, "test": 150},
    "general": {"train": 3978, "val": 497, "test": 497},
}


def _norm(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def _digest(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=True).encode()).hexdigest()


def verify_all(datasets_dir: Path) -> dict:
    if not __debug__:
        raise RuntimeError("Dataset verification requires Python assertions")
    from models.prompt_templates import (TextInstructionTemplate, ImageInstructionTemplate,
                                         FlowChartInstructionTemplate, GeneralInstructionTemplate)
    templates = dict(text=TextInstructionTemplate, image=ImageInstructionTemplate, flowchart=FlowChartInstructionTemplate)
    splits_csv = datasets_dir / "splits.csv"
    with splits_csv.open(encoding="utf-8-sig", newline="") as handle:
        split_rows = list(csv.DictReader(handle))

    assert len(split_rows) == 4972, f"Expected 4972 rows in splits.csv, found {len(split_rows)}"
    by_row = {r["row_id"]: r for r in split_rows}
    assert len(by_row) == 4972, "Duplicate row_id detected in splits.csv"

    # 1. Exact per-domain and General partition counts
    domain_split = Counter((r["domain"], r["split"]) for r in split_rows)
    split_totals = Counter(r["split"] for r in split_rows)
    for dom in ("text", "image", "flowchart"):
        for part, expected in EXPECTED_COUNTS[dom].items():
            actual = domain_split[(dom, part)]
            assert actual == expected, f"{dom}/{part}: expected {expected}, got {actual}"
    for part, expected in EXPECTED_COUNTS["general"].items():
        actual = split_totals[part]
        assert actual == expected, f"general/{part}: expected {expected}, got {actual}"

    # 2. Verify zero cross-split overlap on source_id and group_id
    for field in ("source_id", "group_id"):
        memberships: dict[str, set[str]] = defaultdict(set)
        for r in split_rows:
            memberships[r[field]].add(r["split"])
        leaks = [k for k, v in memberships.items() if len(v) > 1]
        assert not leaks, f"Cross-split leakage on {field}: {leaks[:5]}"

    # 3. Verify Text dataset (6 CSVs, 2,472 rows, 931 source_ids)
    text_rows = {}
    text_sources = set()
    with zipfile.ZipFile(datasets_dir / "text.zip") as zf:
        csv_names = sorted(n for n in zf.namelist() if n.lower().endswith(".csv"))
        assert len(csv_names) == 6, f"Expected 6 text CSVs, got {len(csv_names)}"
        for name in csv_names:
            corpus = Path(name).stem
            with zf.open(name) as handle:
                for rec in csv.DictReader(line.decode("utf-8-sig") for line in handle):
                    rid = f"text:{corpus}:{rec['id'].strip()}"
                    src = f"text:{corpus}:{rec['source_id'].strip()}"
                    assert by_row[rid]["source_id"] == src, f"Text source_id mismatch on {rid}"
                    text_rows[rid] = (rec["Low_Requirements"].strip(), rec["Instruction"].strip())
                    text_sources.add(src)
    assert len(text_rows) == 2472, f"Expected 2472 text rows, got {len(text_rows)}"
    assert len(text_sources) == 931, f"Expected 931 text sources, got {len(text_sources)}"

    # 4. Verify Image dataset (1,000 rows: 484 Design2Code + 16 captured webpages + 500 MS COCO)
    image_rows = {}
    with zipfile.ZipFile(datasets_dir / "image" / "image_dataset.zip") as zf:
        with zf.open("image_dataset.csv") as handle:
            for rec in csv.DictReader(line.decode("utf-8-sig") for line in handle):
                cid = rec["Header"].strip()
                rid = f"image:{cid}"
                assert rid in by_row and by_row[rid]["domain"] == "image"
                image_rows[rid] = (rec["Description"].strip(), rec["Instruction"].strip())
    assert len(image_rows) == 1000, f"Expected 1000 image rows, got {len(image_rows)}"

    with (datasets_dir / "image" / "manifest.csv").open(encoding="utf-8-sig", newline="") as handle:
        img_manifest = list(csv.DictReader(handle))
    assert len(img_manifest) == 1000
    assert {r["row_id"] for r in img_manifest} == set(image_rows.keys())
    img_source_counts = Counter((r.get("source_type") or "").strip().lower() for r in img_manifest)
    assert img_source_counts == {"design2code": 484, "webpage_capture": 16, "coco": 500}, (
        f"Expected 484 design2code + 16 webpage_capture + 500 coco, got {dict(img_source_counts)}"
    )
    for rec in img_manifest:
        sp_row = by_row[rec["row_id"]]
        assert rec["source_id"] == sp_row["source_id"], f"Image manifest source_id mismatch on {rec['row_id']}"
        assert rec["group_id"] == sp_row["group_id"], f"Image manifest group_id mismatch on {rec['row_id']}"
        assert rec["split"] == sp_row["split"], f"Image manifest split mismatch on {rec['row_id']}"

    webpage_zip = datasets_dir / "image" / "webpage_captures.zip"
    assert webpage_zip.is_file(), f"Missing supplemental webpage screenshots archive: {webpage_zip}"
    with zipfile.ZipFile(webpage_zip) as wzf:
        for rec in img_manifest:
            if rec["source_type"] == "webpage_capture":
                png_member = f"png/{rec['filename']}"
                raw_png = wzf.read(png_member)
                assert hashlib.sha256(raw_png).hexdigest() == rec["sha256"], (
                    f"Webpage capture SHA-256 mismatch for {rec['filename']}"
                )

    # 5. Verify FlowChart dataset (1,500 rows, 10 topics x 75/60/15, canonical 5-field FlowChart JSON)
    fc_rows = {}
    expected_fc_keys = ("system_boundary", "actors", "nodes", "edges", "overall_description")
    with zipfile.ZipFile(datasets_dir / "flowcharts" / "flowchart_dataset.zip") as zf:
        with zf.open("flowchart_dataset.csv") as handle:
            for rec in csv.DictReader(line.decode("utf-8-sig") for line in handle):
                stem = rec["Header"].strip()
                rid = f"flowchart:{stem}"
                assert rid in by_row and by_row[rid]["domain"] == "flowchart"
                desc_str = rec["Description"].strip()
                parsed_fc = json.loads(desc_str)
                assert tuple(parsed_fc.keys()) == expected_fc_keys, (
                    f"FlowChart row {rid} schema mismatch: {list(parsed_fc.keys())}"
                )
                fc_rows[rid] = (desc_str, rec["Instruction"].strip())
    assert len(fc_rows) == 1500, f"Expected 1500 flowchart rows, got {len(fc_rows)}"

    with (datasets_dir / "flowcharts" / "manifest.csv").open(encoding="utf-8-sig", newline="") as handle:
        fc_manifest = list(csv.DictReader(handle))
    assert len(fc_manifest) == 1500
    tc = Counter((r["topic"], r["complexity"]) for r in fc_manifest)
    assert len(tc) == 30, f"Expected 30 topic x complexity cells, got {len(tc)}"
    for (topic, comp), cnt in tc.items():
        expected_c = {"simple": 75, "medium": 60, "complex": 15}[comp]
        assert cnt == expected_c, f"{topic}/{comp}: expected {expected_c}, got {cnt}"

    # Verify normalized input & topic-complexity isolation keys across splits
    isolation_memberships: dict[tuple[str, str], set[str]] = defaultdict(set)
    for rid, r in by_row.items():
        part = r["split"]
        isolation_memberships[("source", r["source_id"])].add(part)
        isolation_memberships[("group", r["group_id"])].add(part)
        if r["domain"] == "text":
            raw_in = text_rows[rid][0]
            isolation_memberships[("canonical-input", _digest(raw_in))].add(part)
            isolation_memberships[("normalized-input", _digest(_norm(raw_in)))].add(part)
        elif r["domain"] == "image":
            raw_in = image_rows[rid][0]
            isolation_memberships[("normalized-input", _digest(_norm(raw_in)))].add(part)
            isolation_memberships[("canonical-input", _digest(json.loads(raw_in)))].add(part)
        else:
            raw_in = fc_rows[rid][0]
            stem = rid.split(":", 1)[1]
            m = re.fullmatch(r"(.+)_([a-z]+)_\d+", stem)
            assert m is not None
            isolation_memberships[("topic-complexity", f"{m.group(1)}:{m.group(2)}")].add(part)
            isolation_memberships[("normalized-input", _digest(_norm(raw_in)))].add(part)
            isolation_memberships[("canonical-input", _digest(json.loads(raw_in)))].add(part)

        domain = r["domain"]
        specific = templates[domain].build_prompt(raw_in)
        general = GeneralInstructionTemplate.build_prompt(
            json.loads(raw_in) if domain == "flowchart" else raw_in, force_type=domain)
        for prompt in (specific, general):
            isolation_memberships[("rendered-prompt", _digest(_norm(prompt)))].add(part)

    with zipfile.ZipFile(datasets_dir / "activity-diagrams.zip") as zf:
        sources = {Path(k).stem: k for k in zf.namelist() if k.endswith(".puml")}
        assert len(sources) == 1500
        assert {r["row_id"] for r in fc_manifest} == set(fc_rows)
        for rec in fc_manifest:
            rid = rec["row_id"]
            assert rec["split"] == by_row[rid]["split"], rid
            source = zf.read(sources[rid.split(":", 1)[1]])
            assert hashlib.sha256(source).hexdigest() == rec["source_sha256"], rid
            key = _digest(_norm(source.decode("utf-8-sig")))
            isolation_memberships[("normalized-plantuml", key)].add(rec["split"])

    # Also check image asset sha256 & flowchart puml/png sha256 isolation
    for rec in img_manifest:
        isolation_memberships[("image-asset-sha256", rec["sha256"])].add(rec["split"])
    for rec in fc_manifest:
        isolation_memberships[("flowchart-png-sha256", rec["png_sha256"])].add(rec["split"])
        isolation_memberships[("flowchart-puml-sha256", rec["source_sha256"])].add(rec["split"])

    key_leaks = [k for k, v in isolation_memberships.items() if len(v) > 1]
    assert not key_leaks, f"Isolation key leaks detected: {key_leaks[:5]}"

    return {
        "status": "PASS",
        "total_rows": len(split_rows),
        "unique_sources": len({r["source_id"] for r in split_rows}),
        "unique_groups": len({r["group_id"] for r in split_rows}),
        "text_sources": len(text_sources),
        "image_sources": dict(img_source_counts),
        "checked_isolation_keys": len(isolation_memberships),
        "cross_split_leaks": len(key_leaks),
        "counts": {
            dom: {p: domain_split[(dom, p)] for p in ("train", "val", "test")}
            for dom in ("text", "image", "flowchart")
        }
        | {"general": {p: split_totals[p] for p in ("train", "val", "test")}},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets-dir", type=Path, default=REPO_ROOT / "datasets")
    args = parser.parse_args()
    report = verify_all(args.datasets_dir)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
