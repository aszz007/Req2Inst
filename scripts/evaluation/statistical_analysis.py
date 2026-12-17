"""Paired comparison of weighted Top-2 and task-specific LoRA on the fixed Test set."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from src.experiments.evaluation import holm, paired

DOMAIN_LABELS = (("text", "Text"), ("image", "Image"), ("flowchart", "FlowChart"), ("general", "General"))


def run_table4(folder):
    import csv
    from scripts.evaluation.experiments.exp10_weighted_output import file_digest

    report = json.loads((folder / "Scores.json").read_text(encoding="utf-8"))
    if report["purpose"] != "evaluation" or report["selected"] != {"mode": "logit", "temperature": 1.0}:
        raise ValueError("Table 4 requires the standard weighted logit evaluation")
    if report["predictions_sha256"] != file_digest(folder / "Predictions.json"):
        raise ValueError("Scores and predictions belong to different runs")
    with (REPO_ROOT / "datasets/splits.csv").open(encoding="utf-8-sig") as stream:
        meta = {r["row_id"]: (r["domain"], r["group_id"]) for r in csv.DictReader(stream)
                if r["split"] == "test"}
    pair = ("weighted_top2", "specific")
    metrics = {}
    for arm in pair:
        rows = report["per_method"].get(arm, [])
        metrics[arm] = {r["id"]: {"rouge": r["rougeL"]} for r in rows}
        if len(rows) != len(meta) or set(metrics[arm]) != set(meta):
            raise ValueError(f"Expected one score per Test ID for {arm}. Predict with --specific-adapter and score again.")
    return compare(meta, metrics, [pair], "table4")


def compare(meta, metrics_cache, contrasts, suite):
    rows_out = []
    for arm_a, arm_b in contrasts:
        ma, mb = metrics_cache[arm_a], metrics_cache[arm_b]
        if set(ma) != set(meta) or set(mb) != set(meta):
            raise ValueError(f"Incomplete paired IDs for {arm_a} and {arm_b}")
        common_ids = sorted(meta)
        for d_key, d_label in DOMAIN_LABELS:
            rids = [rid for rid in common_ids if d_key == "general" or meta[rid][0] == d_key]
            if not rids:
                continue
            diffs = [float(ma[rid]["rouge"]) - float(mb[rid]["rouge"]) for rid in rids]
            groups = [meta[rid][1] for rid in rids]
            res = paired(diffs, groups, key=f"{suite}:{d_label}:{arm_a}:{arm_b}")
            wins = sum(1 for x in diffs if x > 1e-12)
            losses = sum(1 for x in diffs if x < -1e-12)
            ties = len(diffs) - wins - losses
            rows_out.append(
                {
                    "domain": d_label,
                    "arm_a": arm_a,
                    "arm_b": arm_b,
                    "mean_a": float(np.mean([ma[rid]["rouge"] for rid in rids])),
                    "mean_b": float(np.mean([mb[rid]["rouge"] for rid in rids])),
                    "wins": wins,
                    "ties": ties,
                    "losses": losses,
                    **res,
                }
            )
    holm(rows_out)
    # Also compute Holm adjustment on cluster_p where defined
    cluster_rows = [r for r in rows_out if r["cluster_p"] is not None]
    cluster_sorted = sorted(cluster_rows, key=lambda r: r["cluster_p"])
    last = 0.0
    for idx, r in enumerate(cluster_sorted):
        last = max(last, min(1.0, r["cluster_p"] * (len(cluster_sorted) - idx)))
        r["cluster_holm_p"] = last
    return {"suite": suite, "contrasts": rows_out}


def _fmt_p(v: float | None) -> str:
    if v is None:
        return "—"
    return f"{v:.2e}" if v < 0.001 else f"{v:.5f}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("table4",), default="table4")
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args()
    report = run_table4(args.cache_dir)

    print(f"\n# Paired ROUGE-L Statistical Analysis ({report['suite']})")
    print("| Domain | Contrast | n | Groups | Delta | Sample 95% CI | Two-sided p | Holm p | Cluster p |")
    print("| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |")
    for r in report["contrasts"]:
        ci_s = f"[{r['sample_ci95'][0]:.5f}, {r['sample_ci95'][1]:.5f}]" if r["sample_ci95"] else "—"
        print(
            f"| {r['domain']} | {r['arm_a']} - {r['arm_b']} | {r['n']} | {r['groups']} | "
            f"{r['delta']:+.5f} | {ci_s} | {_fmt_p(r['p'])} | {_fmt_p(r.get('holm_p'))} | {_fmt_p(r.get('cluster_p'))} |"
        )

    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
