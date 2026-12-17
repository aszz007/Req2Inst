"""RQ4 data scale comparison using the grouped training and fusion pipeline."""

import argparse
import random
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from src.experiments.data import atomic, digest, read

SCALES = (25, 50, 75, 100)


def scale_subset(rows, percent, seed=42):
    if percent not in SCALES or len({r["row_id"] for r in rows}) != len(rows):
        raise ValueError("Invalid training percentage or duplicate training ID")
    rng = random.Random(seed)
    selected = []
    for domain in sorted({r["domain"] for r in rows}):
        ids = sorted(r["row_id"] for r in rows if r["domain"] == domain)
        rng.shuffle(ids)
        selected.extend(ids[:max(1, len(ids) * percent // 100)])
    return sorted(selected)


def bind_scale(work, partition, percent):
    path = work / "Scale.json"
    train = partition("train")
    ids = scale_subset(train, percent)
    plan = dict(percent=percent, seed=42, train_ids=ids, train_sha256=digest(train),
                held_out={p: digest(partition(p)) for p in ("val", "test")})
    if path.exists():
        if read(path) != plan:
            raise ValueError("Scale or input mismatch. Use a fresh work directory.")
    elif any((work / d).exists() for d in ("Adapters", "MLP")):
        raise ValueError("Refusing to reuse unbound checkpoints")
    else:
        atomic(path, plan)
    print(f"{percent}%: {len(ids)} training rows")
    return set(ids)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=ROOT / "outputs/data_scale")
    for key, default in dict(base="base_models/Qwen3-8B", bert="base_models/roberta-large",
                             datasets="datasets", assets=".").items():
        parser.add_argument("--" + key, type=Path, default=ROOT / default)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare-only", "--test-mode", action="store_true")
    mode.add_argument("--from-cache", action="store_true")
    args = parser.parse_args()
    report = {}
    previous = set()
    held_out = None
    for percent in SCALES:
        work = args.work / f"{percent}pct"

        def run(stage, *extra):
            subprocess.run([sys.executable, ROOT / "scripts/evaluation/run_comparison.py",
                            stage, "--work", work, "--base", args.base, "--bert", args.bert,
                            "--datasets", args.datasets, "--assets", args.assets, *extra], check=True)

        if not args.from_cache:
            if not (work / "Data/SplitAudit.json").exists():
                run("prepare")
            run("scale-plan", "--train-percent", str(percent))
        plan = read(work / "Scale.json")
        ids = set(plan["train_ids"])
        if (percent != plan["percent"] or not previous <= ids or
                (held_out is not None and held_out != plan["held_out"])):
            raise ValueError("Inconsistent scale plans")
        previous, held_out = ids, plan["held_out"]
        if args.prepare_only:
            continue
        if not args.from_cache:
            run("scale-train", "--train-percent", str(percent))
            run("router")
            run("fusion")
        scores = read(work / "MLP/Scores.json")
        if scores["purpose"] != "evaluation":
            raise ValueError("Diagnostic scores cannot be used in RQ4")
        report[str(percent)] = dict(train_count=len(ids), plan_sha256=digest(plan),
                                    methods={k: scores["methods"][k] for k in ("weighted_top2", "specific")})
    if report:
        atomic(args.work / "Results.json", report)


if __name__ == "__main__":
    main()
