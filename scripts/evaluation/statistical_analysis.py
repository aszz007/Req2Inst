"""Paired statistical significance analysis across domains.

Computes per-domain and pooled paired ROUGE-L differences with:
  - Sample-level 95% percentile bootstrap CI (20,000 resamples)
  - Source-group-clustered 95% percentile bootstrap CI (when groups >= 5)
  - Two-sided paired t-test p-value (sample-level)
  - CR1 cluster-robust two-sided t-test p-value (when groups >= 5)
  - Family-wise Holm-Bonferroni adjusted p-values

Supported paired inputs:
  - `revision_v4` : Round 2 NF4 independent test set (497 rows, 182 source groups)
  - table4 : weighted_top2 and specific scored together on the fixed Test partition
  - `legacy_exp2` : Historical Exp2 paired caches (`lora_moe` vs `lora_single`, n=248/100/150/498)
"""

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


def _norm_domain(d: str) -> str:
    return "flowchart" if d == "uml" else d


def run_revision_v4_stats(cache_dir: Path, contrasts: list[tuple[str, str]]) -> dict:
    inputs = json.loads((cache_dir / "Data" / "test" / "Inputs.json").read_text(encoding="utf-8"))
    meta = {r["row_id"]: (_norm_domain(r["domain"]), r["group_id"]) for r in inputs}

    metrics_cache: dict[str, dict] = {}
    for arm_a, arm_b in contrasts:
        for arm in (arm_a, arm_b):
            if arm not in metrics_cache:
                p = cache_dir / "Metrics" / f"{arm}.json"
                if not p.is_file():
                    raise FileNotFoundError(f"Missing per-sample metrics cache for arm '{arm}': {p}")
                metrics_cache[arm] = json.loads(p.read_text(encoding="utf-8"))

    return compare(meta, metrics_cache, contrasts, "revision_v4_nf4")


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


def run_legacy_exp2_stats(cache_dir: Path) -> dict:
    """Paired analysis on legacy Exp2 `lora_moe` vs `lora_single` caches (historical diagnostic)."""
    ic = cache_dir / "inference_cache"
    if not ic.is_dir():
        ic = cache_dir
    from rouge_score.rouge_scorer import RougeScorer
    scorer = RougeScorer(["rougeL"], use_stemmer=False)
    rows_out = []
    for d_file, d_label in (("text", "Text"), ("image", "Image"), ("uml", "FlowChart"), ("general", "General")):
        p_moe = ic / "lora_moe" / f"{d_file}_predictions.json"
        p_single = ic / "lora_single" / f"{d_file}_predictions.json"
        s_moe = json.loads(p_moe.read_text(encoding="utf-8"))["samples"]
        s_single = json.loads(p_single.read_text(encoding="utf-8"))["samples"]
        assert len(s_moe) == len(s_single), f"Sample count mismatch for {d_label}"
        r_moe, r_single, groups = [], [], []
        for a, b in zip(s_moe, s_single, strict=True):
            assert a["input"] == b["input"] and a["reference"] == b["reference"], f"Input/ref mismatch in {d_label}"
            r_moe.append(scorer.score(a["reference"], a["prediction"])["rougeL"].fmeasure)
            r_single.append(scorer.score(b["reference"], b["prediction"])["rougeL"].fmeasure)
            groups.append(a["input"])
        diffs = [x - y for x, y in zip(r_moe, r_single)]
        res = paired(diffs, groups, key=f"legacy_exp2:{d_label}")
        rows_out.append(
            {
                "domain": d_label,
                "arm_a": "lora_moe",
                "arm_b": "lora_single",
                "mean_a": float(np.mean(r_moe)),
                "mean_b": float(np.mean(r_single)),
                **res,
            }
        )
    holm(rows_out)
    return {
        "suite": "legacy_exp2_diagnostic",
        "note": "Historical Exp2 diagnostic comparison (n=248/100/150/498) grouping identical inputs as source proxy.",
        "contrasts": rows_out,
    }


def _fmt_p(v: float | None) -> str:
    if v is None:
        return "—"
    return f"{v:.2e}" if v < 0.001 else f"{v:.5f}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("table4", "revision_v4", "legacy_exp2"), default="table4")
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument(
        "--contrast",
        action="append",
        default=[],
        help="Pair of arms 'ArmA:ArmB' (repeatable, RevisionV4 only). Defaults to the extended comparison set.",
    )
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args()

    if args.contrast and args.suite != "revision_v4":
        parser.error("--contrast is only supported for revision_v4")
    if args.suite == "table4":
        report = run_table4(args.cache_dir)
    elif args.suite == "revision_v4":
        if args.contrast:
            pairs = [tuple(c.split(":", 1)) for c in args.contrast]
        else:
            pairs = [
                ("FB-Whole-MBR", "single"),
                ("FB-Whole-MBR", "tagged"),
                ("FB-Whole-MBR", "matched"),
                ("FB-Whole-MBR", "matched-last"),
                ("FB-Whole-MBR", "HardDomain"),
                ("FB-Whole-MBR", "cross64Top1"),
                ("FB-Whole-MBR", "MoA-DomainRoute"),
                ("HardDomain", "single"),
                ("HardDomain", "matched"),
            ]
        report = run_revision_v4_stats(args.cache_dir, pairs)
    else:
        report = run_legacy_exp2_stats(args.cache_dir)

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
