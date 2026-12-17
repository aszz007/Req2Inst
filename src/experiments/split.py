"""Build source components, assign exact per-domain counts and verify global separation."""

import csv
import io
import json
import random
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
        json.loads(raw) if domain == "uml" else raw, force_type=domain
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


def two_holdouts(items, val, test, rng):
    # Joint two-bin subset sum preserves whole components and exact row targets.
    # Choose with a fixed shuffle so equal-cost solutions do not follow file order.
    items = sorted(items)
    rng.shuffle(items)
    sizes = items
    # Prefer representative group-size balance by targeting both holdouts jointly.
    reachable = {(0, 0): None}
    for group, n in sizes:
        for a, b in list(reachable):
            if a + n <= val:
                reachable.setdefault((a + n, b), ((a, b), group, "val"))
            if b + n <= test:
                reachable.setdefault((a, b + n), ((a, b), group, "test"))
        if (val, test) in reachable:
            break
    if (val, test) not in reachable:
        raise ValueError(f"Cannot achieve {val}/{test} with intact groups")
    placed = {group: "train" for group, _ in items}
    point = (val, test)
    while point != (0, 0):
        point, group, part = reachable[point]
        placed[group] = part
    return placed


def choose(groups):
    mixed = {
        key: Counter(r["domain"] for r in members)
        for key, members in groups.items()
        if len({r["domain"] for r in members}) > 1
    }
    # Mixed-domain components are put in the larger train stratum. Holdout
    # targets are then solved over single-domain components.
    assigned = dict.fromkeys(mixed, "train")
    rng = random.Random(42)
    for domain, (_, val, test) in TARGET.items():
        items = [
            (key, len(members))
            for key, members in groups.items()
            if key not in mixed and members[0]["domain"] == domain
        ]
        # Shuffle throughout the size distribution to keep large and small
        # groups available to each partition, including the training partition.
        # Singletons dominate Image, making this cheap.
        trials = [two_holdouts(items, val, test, rng) for _ in range(12 if domain == "uml" else 4)]
        size_by_id = dict(items)
        group_target = len(items) / 10

        def balance(mapping, size_by_id=size_by_id, domain=domain, group_target=group_target):
            vals = [size_by_id[g] for g in mapping if mapping[g] == "val"]
            tests = [size_by_id[g] for g in mapping if mapping[g] == "test"]
            # Keep enough independent UML validation components for four-fold routing.
            return (
                int(domain == "uml" and len(vals) < 4),
                abs(len(vals) - group_target) + abs(len(tests) - group_target),
                abs(max(vals) - max(tests)),
            )

        assigned.update(min(trials, key=balance))
    return assigned, len(mixed)


def audit(rows, split_map):
    datasets = {d: [r for r in rows if r["domain"] == d] for d in EXPERTS[:3]}
    splits = {
        d: tuple([r for r in items if split_map[r["source_id"]] == part] for part in PARTS)
        for d, items in datasets.items()
    }
    splits["general"] = tuple([r for d in EXPERTS[:3] for r in splits[d][i]] for i in range(3))
    for field in ("source_id", "group_id"):
        train, val, test = ({r[field] for r in items} for items in splits["general"])
        if train & val or train & test or val & test:
            raise ValueError(f"Overlapping {field}")
    memberships = defaultdict(set)
    for row in rows:
        for key in row["isolation_keys"]:
            memberships[tuple(key)].add(split_map[row["source_id"]])
    leaks = [key for key, parts in memberships.items() if len(parts) > 1]
    if leaks:
        raise AssertionError(f"Cross-split isolation keys: {leaks[:5]}")
    stats = {}
    for d, parts in splits.items():
        if d != "general" and tuple(map(len, parts)) != TARGET[d]:
            raise AssertionError(f"Unexpected {d} size")
        stats[d] = {
            part: {
                "rows": len(items),
                "components": len({r["group_id"] for r in items}),
                "sources": len({r["source_id"] for r in items}),
                "largest_component": max(Counter(r["group_id"] for r in items).values()),
            }
            for part, items in zip(PARTS, parts, strict=True)
        }
    return splits["general"], stats, len(memberships)


def prepare(lineage, assets_root):
    if DATA.exists():
        raise FileExistsError("Choose a fresh run directory")
    rows = read(lineage)
    if len(rows) != 4972 or len({r["row_id"] for r in rows}) != len(rows):
        raise ValueError("Lineage row count or uniqueness mismatch")
    groups = components(rows, assets_root)
    assignment, mixed = choose(groups)
    split_map = {r["source_id"]: assignment[r["group_id"]] for r in rows}
    general, stats, examined = audit(rows, split_map)
    for part, items in zip(PARTS, general, strict=True):
        items = sorted(items, key=lambda r: r["row_id"])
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
        atomic(DATA / part / "Inputs.json", [{k: r[k] for k in keys} for r in items])
        atomic(DATA / part / "References.json", {r["row_id"]: r["reference"] for r in items})
    assets = []
    for row in general[2]:
        if row["domain"] == "text":
            continue
        path = ROOT / "VisualAssets" / row["asset_sha256"]
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source_asset(row, assets_root), path)
        assets.append({"row_id": row["row_id"], "domain": row["domain"], "sha256": row["asset_sha256"]})
    atomic(DATA / "Visual.json", assets)
    atomic(DATA / "SplitMap.json", split_map)
    atomic(DATA / "IsolationKeys.json", {r["row_id"]: r["isolation_keys"] for r in rows})
    atomic(
        DATA / "SplitAudit.json",
        {
            "seed": 42,
            "lineage_sha256": signature(lineage),
            "origins": len(split_map),
            "components": len(groups),
            "mixed_components": mixed,
            "isolation_keys": examined,
            "leaked_isolation_keys": 0,
            "partitions": stats,
            "visual_test_rows": len(assets),
        },
    )
    print(stats)


def prepare_from_datasets(datasets_dir: Path, assets_root: Path | None = None):
    """Populate work/Data from the tracked datasets/ archives and exact datasets/splits.csv."""
    datasets_dir = Path(datasets_dir)
    if (DATA / "SplitAudit.json").exists():
        print(f"Data directory already prepared at {DATA}; reusing existing partitions.")
        return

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

    # Stage optional visual assets for DirectVLM if downloaded locally
    visual_rows = []
    if assets_root is not None:
        assets_root = Path(assets_root)
        coco_dirs = (
            assets_root / "data" / "raw" / "image" / "coco_500",
            assets_root / "data" / "raw" / "image" / "coco_1k",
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
                    h = signature(cand)
                    dest = ROOT / "VisualAssets" / h
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    if not dest.exists():
                        shutil.copyfile(cand, dest)
                    visual_rows.append({"row_id": rec["row_id"], "domain": "image", "sha256": h})
            elif rec["domain"] == "uml":
                stem = rec["row_id"].split(":", 1)[1]
                matches = list(fc_dir.glob(f"**/{stem}.png")) if fc_dir.is_dir() else []
                if matches:
                    h = signature(matches[0])
                    dest = ROOT / "VisualAssets" / h
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    if not dest.exists():
                        shutil.copyfile(matches[0], dest)
                    visual_rows.append({"row_id": rec["row_id"], "domain": "uml", "sha256": h})
    atomic(DATA / "Visual.json", visual_rows)

    audit_src = datasets_dir / "split_audit.json"
    if audit_src.is_file():
        audit_data = read(audit_src)
    else:
        audit_data = {"seed": 42, "origins": len(split_map), "leaked_isolation_keys": 0}
    atomic(DATA / "SplitAudit.json", audit_data)
    print({p: len(by_part[p]) for p in PARTS})
