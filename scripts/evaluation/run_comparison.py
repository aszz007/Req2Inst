"""Run the grouped comparison from the repository root."""

import argparse
import gc
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
STAGES = ("train", "predict", "router", "fusion", "moa", "vision", "evaluate")
SINGLES = ("single", "specific", "tagged", "matched", "matched-last")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "all", *STAGES))
    parser.add_argument("--work", type=Path, default=REPO / "outputs/comparison")
    parser.add_argument("--lineage", type=Path, help="Optional raw lineage JSON for full Union-Find rebuild")
    parser.add_argument("--datasets", type=Path, default=REPO / "datasets", help="Tracked datasets directory for prepare")
    parser.add_argument("--assets", type=Path, default=REPO)
    parser.add_argument("--base", type=Path, default=REPO / "base_models/Qwen3-8B")
    parser.add_argument("--vlm", type=Path, default=REPO / "base_models/Qwen3-VL-8B-Instruct")
    parser.add_argument("--bert", type=Path, default=REPO / "base_models/roberta-large")
    args = parser.parse_args()
    work = args.work.resolve()
    os.environ["REQ2INST_RUN"] = str(work)
    from src.experiments.data import DATA, EXPERTS, partition

    if args.stage == "prepare":
        from src.experiments.split import prepare, prepare_from_datasets

        if args.lineage:
            prepare(args.lineage, args.assets)
        else:
            prepare_from_datasets(args.datasets, args.assets)
        return
    if not (DATA / "SplitAudit.json").is_file():
        parser.error("Run prepare first with the same --work directory.")
    if args.stage == "all":
        for stage in STAGES:
            subprocess.run(
                [
                    sys.executable,
                    __file__,
                    stage,
                    "--work",
                    work,
                    "--base",
                    args.base,
                    "--vlm",
                    args.vlm,
                    "--bert",
                    args.bert,
                ],
                check=True,
            )
        return
    base = args.base.resolve()
    if args.stage == "train":
        from src.experiments.training import train

        for arm in (*EXPERTS, *SINGLES[:-1]):
            train(base, work, arm)
            gc.collect()
    elif args.stage == "predict":
        from src.experiments.batch import solos

        for part in ("val", "test"):
            rows = partition(part)
            for arm in ("experts",) if part == "val" else ("experts", *SINGLES):
                solos(base, work, part, arm, rows)
                gc.collect()
    elif args.stage == "router":
        from src.experiments import router

        for part, action in (("val", router.fit), ("test", router.predict)):
            rows = partition(part)
            router.collect(base, work, part, rows)
            action(base, work, rows)
    elif args.stage == "fusion":
        from src.experiments.fusion import generate

        generate(work, base)
    elif args.stage == "moa":
        from src.experiments import moa

        moa.train(base, work, partition("val"))
        gc.collect()
        moa.predict(base, work, "test", partition("test"))
    elif args.stage == "vision":
        from src.experiments.vision import run

        run(args.vlm.resolve(), work, "test", partition("test"))
    else:
        from src.experiments.evaluation import report

        report(work, partition("test"), args.bert.resolve())
        print(work / "Results.json")


if __name__ == "__main__":
    main()
