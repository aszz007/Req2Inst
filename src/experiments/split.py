"""Build source components, assign exact per-domain counts and verify global separation."""

from typing import Dict, List, Sequence, Tuple

import numpy as np
import csv
import io
import json
import re
import shutil
import unicodedata
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

from .data import DATA, EXPERTS, PARTS, ROOT, atomic, digest, read, signature
from .prompts import TEMPLATES, GeneralInstructionTemplate

TARGET = {"text": (1978, 247, 247), "image": (800, 100, 100), "uml": (1200, 150, 150)}


def normalized(value):
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def source_asset(row, assets_root):
    path = assets_root / row["asset_path"]
    if not path.resolve().is_relative_to(assets_root.resolve()):
        raise ValueError("Asset outside root")
    if row["domain"] == "image" and not path.exists():
        return path.with_name(path.stem.zfill(12) + path.suffix)
    return path


def prepare_keys(row, assets_root):
    domain = row["domain"]
    old_id = row["row_id"]
    keys = {(k, v) for k, v in row.get("source_keys", []) if k != "source"}
    if domain == "text":
        corpus = old_id.split(":")[1]
        source = f"text:{corpus}:{row['source_id']}"
        if not row["source_id"].strip():
            raise ValueError(f"Missing Text lineage {old_id}")
    else:
        stem = old_id.split(":", 1)[1]
        if domain == "image":
            if stem.startswith("design2code_"):
                source = f"design2code:{stem[len('design2code_'):]}"
            elif stem.startswith("webpage_"):
                source = f"webpage:{stem[len('webpage_'):]}"
            else:
                source = f"coco:{stem}"
        else:
            source = f"plantuml:{stem}"
        path = source_asset(row, assets_root)
        actual = signature(path)
        keys.add(("asset", actual))
        if actual != row["asset_sha256"]:
            raise ValueError(f"Asset drift {path}")
        if domain == "uml":
            family = re.fullmatch(r"(.+)_([a-z]+)_\d+", old_id.split(":", 1)[1])
            if not family or not row["diagram_source"]:
                raise ValueError(f"Missing UML provenance {old_id}")
            keys.add(("topic-complexity", ":".join(family.groups())))
            keys.add(("normalized-plantuml", digest(normalized(row["diagram_source"]))))
    raw = row["input"]
    canonical = json.loads(raw) if domain != "text" else raw
    row.setdefault("canonical_input_sha256", digest(canonical))
    row.setdefault("input_sha256", digest(raw))
    specific = TEMPLATES[domain].build_prompt(raw)
    general = GeneralInstructionTemplate.build_prompt(
        json.loads(raw) if domain == "uml" else raw, force_type="flowchart" if domain == "uml" else domain
    )
    row.setdefault("prompt_sha256", digest(specific))
    keys.update({("actual-rendered-prompt", digest(normalized(p))) for p in (specific, general)})
    keys.update(
        {
            ("source", source),
            ("normalized-input", digest(normalized(row["input"]))),
            ("canonical-input", row["canonical_input_sha256"]),
            ("rendered-prompt", row["prompt_sha256"]),
        }
    )
    return source, keys


def components(rows, assets_root):
    parent = list(range(len(rows)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    first = {}
    for i, row in enumerate(rows):
        source, keys = prepare_keys(row, assets_root)
        row["source_id"] = source
        row["isolation_keys"] = sorted(keys)
        for key in keys:
            parent[root(i)] = root(first.setdefault(key, i))
    buckets = defaultdict(list)
    for i, row in enumerate(rows):
        buckets[root(i)].append(row)
    groups = {}
    for members in buckets.values():
        key = digest(sorted(r["row_id"] for r in members))
        for member in members:
            member["group_id"] = key
        groups[key] = members
    return groups


def dataset_signature(datasets_dir, assets_root=None):
    root = Path(datasets_dir)
    inputs = ("text.zip", "image/image_dataset.zip", "flowcharts/flowchart_dataset.zip",
              "image/manifest.csv", "flowcharts/manifest.csv", "splits.csv",
              "activity-diagrams.zip", "split_audit.json")
    hashes = {name: signature(root / name) for name in inputs}
    templates = Path(__file__).resolve().parents[2] / "models/prompt_templates"
    hashes.update({p.name: signature(p) for p in templates.glob("*.py")})
    if assets_root:
        raw = Path(assets_root) / "data/raw"
        for folder in ("image/coco_500", "image/design2code_484", "image/webpage_captures", "flowchart/diagrams"):
            for p in (raw / folder).rglob("*"):
                if p.suffix.lower() in (".jpg", ".png", ".jpeg"):
                    hashes[str(p.relative_to(raw))] = signature(p)
    return digest(hashes)


def require_current(datasets_dir, assets_root):
    if read(DATA / "SplitAudit.json").get("dataset_signature") != dataset_signature(datasets_dir, assets_root):
        raise ValueError("Dataset, assets or prompts changed. Use prepare with a fresh --work directory.")


def prepare_from_datasets(datasets_dir: Path, assets_root: Path | None = None):
    """Populate work/Data from the tracked datasets/ archives and exact datasets/splits.csv."""
    datasets_dir = Path(datasets_dir)
    if (DATA / "SplitAudit.json").exists():
        require_current(datasets_dir, assets_root)
        print(f"Data directory already prepared at {DATA}; reusing existing partitions.")
        return

    from scripts.evaluation.verify_splits import verify_all
    verified = verify_all(datasets_dir)
    splits_by_row: dict[str, dict[str, str]] = {}
    with (datasets_dir / "splits.csv").open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            splits_by_row[row["row_id"]] = row

    records: list[dict] = []

    # 1. Text
    with zipfile.ZipFile(datasets_dir / "text.zip") as zf:
        for name in sorted(zf.namelist()):
            if not name.endswith(".csv"):
                continue
            corpus = Path(name).stem
            with io.TextIOWrapper(zf.open(name), encoding="utf-8-sig", newline="") as f:
                for r in csv.DictReader(f):
                    rid = f"text:{corpus}:{r['id']}"
                    meta = splits_by_row[rid]
                    records.append(
                        {
                            "row_id": rid,
                            "domain": "text",
                            "split": meta["split"],
                            "source_id": meta["source_id"],
                            "group_id": meta["group_id"],
                            "input": (r.get("Low_Requirements") or "").replace("\r\n", "\n").strip(),
                            "reference": (r.get("Instruction") or "").replace("\r\n", "\n").strip(),
                        }
                    )

    # 2. Image
    with zipfile.ZipFile(datasets_dir / "image" / "image_dataset.zip") as zf:
        with io.TextIOWrapper(zf.open("image_dataset.csv"), encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                rid = f"image:{r['Header']}"
                meta = splits_by_row[rid]
                records.append(
                    {
                        "row_id": rid,
                        "domain": "image",
                        "split": meta["split"],
                        "source_id": meta["source_id"],
                        "group_id": meta["group_id"],
                        "input": (r.get("Description") or "").replace("\r\n", "\n").strip(),
                        "reference": (r.get("Instruction") or "").replace("\r\n", "\n").strip(),
                    }
                )

    # 3. FlowChart (mapped to internal expert key 'uml' for checkpoint/cache parity)
    with zipfile.ZipFile(datasets_dir / "flowcharts" / "flowchart_dataset.zip") as zf:
        with io.TextIOWrapper(zf.open("flowchart_dataset.csv"), encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                stem = r["Header"]
                meta = splits_by_row[f"flowchart:{stem}"]
                records.append(
                    {
                        "row_id": f"uml:{stem}",
                        "domain": "uml",
                        "split": meta["split"],
                        "source_id": meta["source_id"],
                        "group_id": meta["group_id"],
                        "input": (r.get("Description") or "").replace("\r\n", "\n").strip(),
                        "reference": (r.get("Instruction") or "").replace("\r\n", "\n").strip(),
                    }
                )

    if len(records) != 4972:
        raise ValueError(f"Expected 4972 total records from datasets/, found {len(records)}")

    by_part: dict[str, list[dict]] = {p: [] for p in PARTS}
    for rec in records:
        raw = rec["input"]
        if rec["domain"] != "text":
            canonical = json.loads(raw)
            if rec["domain"] == "uml" and isinstance(canonical, dict) and isinstance(canonical.get("actors"), list):
                canonical["actors"] = [
                    {k: v for k, v in a.items() if k != "position"} if isinstance(a, dict) else a
                    for a in canonical["actors"]
                ]
            raw = json.dumps(canonical, ensure_ascii=False, separators=(",", ":"))
            rec["input"] = raw
        else:
            canonical = raw
        rec["input_sha256"] = digest(raw)
        rec["canonical_input_sha256"] = digest(canonical)
        rec["prompt_sha256"] = digest(TEMPLATES[rec["domain"]].build_prompt(raw))
        by_part[rec["split"]].append(rec)

    keys = (
        "row_id",
        "domain",
        "input",
        "source_id",
        "group_id",
        "input_sha256",
        "canonical_input_sha256",
        "prompt_sha256",
    )
    for part in PARTS:
        items = sorted(by_part[part], key=lambda x: x["row_id"])
        atomic(DATA / part / "Inputs.json", [{k: r[k] for k in keys} for r in items])
        atomic(DATA / part / "References.json", {r["row_id"]: r["reference"] for r in items})

    split_map = {r["source_id"]: r["split"] for r in records}
    atomic(DATA / "SplitMap.json", split_map)

    expected = {}
    for folder, key in (("image", "sha256"), ("flowcharts", "png_sha256")):
        with (datasets_dir / folder / "manifest.csv").open(encoding="utf-8-sig") as stream:
            for item in csv.DictReader(stream):
                expected[item["row_id"].replace("flowchart:", "uml:", 1)] = item[key]

    def stage(path, row):
        h = signature(path)
        if h != expected[row["row_id"]]:
            raise ValueError(f"Visual input does not match manifest: {path}")
        dest = ROOT / "VisualAssets" / h
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists() or signature(dest) != h:
            shutil.copyfile(path, dest)
        visual_rows.append({"row_id": row["row_id"], "domain": row["domain"], "sha256": h})

    # Stage available Test assets for the direct visual baseline.
    visual_rows = []
    if assets_root is not None:
        assets_root = Path(assets_root)
        coco_dirs = (
            assets_root / "data" / "raw" / "image" / "coco_500",
        )
        d2c_dir = assets_root / "data" / "raw" / "image" / "design2code_484"
        web_dirs = (
            assets_root / "data" / "raw" / "image" / "webpage_captures" / "png",
            assets_root / "data" / "raw" / "image" / "webpage_captures",
        )
        fc_dir = assets_root / "data" / "raw" / "flowchart" / "diagrams"
        for rec in sorted(by_part["test"], key=lambda x: x["row_id"]):
            if rec["domain"] == "image":
                cid = rec["row_id"].split(":", 1)[1]
                candidates = []
                if cid.startswith("design2code_"):
                    candidates.append(d2c_dir / f"{cid}.png")
                elif cid.startswith("webpage_"):
                    candidates.extend(d / f"{cid}.png" for d in web_dirs)
                else:
                    for cdir in coco_dirs:
                        candidates.append(cdir / f"{cid.zfill(12)}.jpg")
                        candidates.append(cdir / f"{cid}.jpg")
                cand = next((p for p in candidates if p.is_file()), None)
                if cand is not None:
                    stage(cand, rec)
            elif rec["domain"] == "uml":
                stem = rec["row_id"].split(":", 1)[1]
                matches = list(fc_dir.glob(f"**/{stem}.png")) if fc_dir.is_dir() else []
                if matches:
                    stage(matches[0], rec)
    atomic(DATA / "Visual.json", visual_rows)

    audit_data = read(datasets_dir / "split_audit.json")
    audit_data.update(dataset_signature=dataset_signature(datasets_dir, assets_root),
                      isolation_keys=verified["checked_isolation_keys"],
                      leaked_isolation_keys=verified["cross_split_leaks"])
    atomic(DATA / "SplitAudit.json", audit_data)
    print({p: len(by_part[p]) for p in PARTS})


def split_router_groups(
    records: Sequence[Dict],
    val_ratio: float = 0.2,
    seed: int = 42,
) -> Tuple[List[Dict], List[Dict]]:
    """
    Split non-test records into group-isolated router train / early-stop validation partitions.

    Guards enforced:
      1. Rejects any record with `split == 'test'` (strict router/test isolation).
      2. Deduplicates records by canonical `row_id` (prevents General + specialized duplicates
         from entering different partitions).
      3. Keeps every `group_id` and `source_id` completely intact within a single partition.
    """
    if not records:
        raise ValueError("Cannot split empty router records")
    if not 0.0 < val_ratio < 1.0:
        raise ValueError(f"val_ratio must be in (0, 1), got {val_ratio}")

    deduped: Dict[str, Dict] = {}
    for idx, rec in enumerate(records):
        split = str(rec.get('split', '')).strip().lower()
        if split == 'test':
            raise ValueError(
                f"Refusing to include test-split record '{rec.get('row_id')}' in router training/validation"
            )
        row_id = str(rec.get('row_id', '')).strip()
        group_id = str(rec.get('group_id', '')).strip()
        source_id = str(rec.get('source_id', '')).strip()
        if not row_id or not group_id or not source_id:
            raise ValueError(
                f"Router record at index {idx} must include non-empty row_id, source_id, and group_id"
            )
        if row_id in deduped:
            prev = deduped[row_id]
            if prev['group_id'] != group_id or prev['source_id'] != source_id:
                raise ValueError(f"Conflicting provenance for duplicated row_id '{row_id}'")
            continue
        deduped[row_id] = dict(rec)

    # Merge components sharing either group_id or source_id via Union-Find
    ordered = [deduped[rid] for rid in sorted(deduped)]
    parent = list(range(len(ordered)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    first_seen: Dict[Tuple[str, str], int] = {}
    for i, rec in enumerate(ordered):
        for key in (('group', rec['group_id']), ('source', rec['source_id'])):
            if key in first_seen:
                parent[find(i)] = find(first_seen[key])
            else:
                first_seen[key] = i

    comp_map: Dict[int, List[Dict]] = defaultdict(list)
    for i, rec in enumerate(ordered):
        comp_map[find(i)].append(rec)

    components = sorted(comp_map.values(), key=lambda c: (-len(c), c[0]['row_id']))
    if len(components) < 2:
        raise ValueError("Need at least 2 disjoint source/group components to split router train and early-stop val")

    rng = np.random.default_rng(seed)
    order = rng.permutation(len(components)).tolist()
    target_val = max(1, round(len(ordered) * val_ratio))

    val_rows: List[Dict] = []
    train_rows: List[Dict] = []
    for idx in order:
        comp = components[idx]
        if not val_rows or (len(val_rows) < target_val and len(train_rows) > 0):
            val_rows.extend(comp)
        else:
            train_rows.extend(comp)
    if not train_rows:
        # Ensure both partitions remain non-empty
        last_comp = components[order[-1]]
        val_ids = {r['row_id'] for r in last_comp}
        train_rows = [r for r in val_rows if r['row_id'] in val_ids]
        val_rows = [r for r in val_rows if r['row_id'] not in val_ids]

    train_rows.sort(key=lambda r: r['row_id'])
    val_rows.sort(key=lambda r: r['row_id'])

    # Final isolation invariant check
    for key in ('row_id', 'source_id', 'group_id'):
        tr_set = {r[key] for r in train_rows}
        va_set = {r[key] for r in val_rows}
        if tr_set & va_set:
            raise AssertionError(f"Router train/val leakage on {key}: {list(tr_set & va_set)[:3]}")

    return train_rows, val_rows
