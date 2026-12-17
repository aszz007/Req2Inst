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
SINGLES = ("single", "specific", "tagged", "matched")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("scale-plan", "scale-train", "prepare", "all", *STAGES))
    parser.add_argument("--work", type=Path, default=REPO / "outputs/comparison")
    parser.add_argument("--datasets", type=Path, default=REPO / "datasets", help="Tracked datasets directory for prepare")
    parser.add_argument("--assets", type=Path, default=REPO)
    parser.add_argument("--base", type=Path, default=REPO / "base_models/Qwen3-8B")
    parser.add_argument("--vlm", type=Path, default=REPO / "base_models/Qwen3-VL-8B-Instruct")
    parser.add_argument("--bert", type=Path, default=REPO / "base_models/roberta-large")
    parser.add_argument("--train-percent", type=int, choices=(25, 50, 75, 100))
    args = parser.parse_args()
    if args.stage.startswith("scale-") != (args.train_percent is not None):
        parser.error("--train-percent is required exclusively for scale-plan and scale-train")
    work = args.work.resolve()
    os.environ["REQ2INST_RUN"] = str(work)
    from src.experiments.data import DATA, EXPERTS, partition

    if args.stage == "prepare":
        from src.experiments.split import prepare_from_datasets
        prepare_from_datasets(args.datasets, args.assets)
        return
    if not (DATA / "SplitAudit.json").is_file():
        parser.error("Run prepare first with the same --work directory.")
    from src.experiments.split import require_current
    require_current(args.datasets, args.assets)
    if args.stage in ("all", "vision", "evaluate"):
        from src.experiments.data import read
        expected = {r["row_id"] for r in partition("test") if r["domain"] != "text"}
        staged = {r["row_id"] for r in read(DATA / "Visual.json")}
        if staged != expected:
            parser.error(f"Missing {len(expected - staged)} Test visual inputs. Prepare raw assets and use a fresh work directory.")
    if args.stage == "all":
        for stage in STAGES:
            subprocess.run(
                [
                    sys.executable,
                    __file__,
                    stage,
                    "--work",
                    work,
                    "--datasets", args.datasets, "--assets", args.assets,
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
    if args.stage.startswith("scale-"):
        from scripts.evaluation.experiments.exp5_data_efficiency_analysis import bind_scale
        ids = bind_scale(work, partition, args.train_percent)
        if args.stage == "scale-plan":
            return
        from src.experiments.training import train
        for arm in (*EXPERTS, "specific"):
            train(base, work, arm, train_ids=ids)
            gc.collect()
    elif args.stage == "train":
        if (work / "Scale.json").exists():
            parser.error("Use a separate work directory for full-data comparisons.")
        from src.experiments.training import train

        for arm in (*EXPERTS, *SINGLES):
            train(base, work, arm)
            gc.collect()
    elif args.stage == "predict":
        from src.experiments.batch import solos

        rows = partition("test")
        for arm in ("single", "tagged", "matched"):
            solos(base, work, "test", arm, rows)
            gc.collect()
    elif args.stage in ("router", "fusion"):
        from types import SimpleNamespace
        from src.experiments.data import references
        from scripts.evaluation.experiments.exp10_weighted_output import write_partitions

        dest = work / "MLP"
        manifest = dest / "Manifest.json"
        script = REPO / "scripts/evaluation/experiments/exp10_weighted_output.py"
        common = ["--manifest", manifest, "--work", dest, "--base", base,
                  "--adapters", work / "Adapters", "--max-new-tokens", "512"]

        def run(stage, *extra):
            subprocess.run([sys.executable, script, stage, *common, *extra], check=True)

        def samples(part):
            refs = references(part)
            return [dict(r, row_id=r["row_id"].replace("uml:", "flowchart:", 1),
                         domain="flowchart" if r["domain"] == "uml" else r["domain"],
                         split=part, output=refs[r["row_id"]]) for r in partition(part)]

        if args.stage == "router":
            write_partitions(SimpleNamespace(stage="make-manifest", manifest=manifest, work=dest, seed=42),
                             samples("val"), samples("test"))
            run("fit", "--references", dest / "DevReferences.json")
        else:
            run("predict", "--specific-adapter", work / "Adapters/specific")
            run("score", "--references", dest / "TestReferences.json", "--with-bertscore", "--bert", args.bert)
            subprocess.run([sys.executable, REPO / "scripts/evaluation/statistical_analysis.py",
                            "--cache-dir", dest, "--output-json", work / "Table4.json"], check=True)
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
