"""Paired statistical significance analysis across domains.

Computes per-domain and pooled paired ROUGE-L differences with:
  - Sample-level 95% percentile bootstrap CI (20,000 resamples)
  - Source-group-clustered 95% percentile bootstrap CI (when groups >= 5)
  - Two-sided paired t-test p-value (sample-level)
  - CR1 cluster-robust two-sided t-test p-value (when groups >= 5)
  - Family-wise Holm-Bonferroni adjusted p-values

Works directly on released per-sample caches for:
  - `revision_v4` : Round 2 NF4 independent test set (497 rows, 182 source groups)
  - `round1_bf16` : Round 1 BF16 RoutingDev cohort (497 rows, 267 source groups)
  - `legacy_exp2` : Historical Exp2 paired caches (`lora_moe` vs `lora_single`, n=248/100/150/498)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from rouge_score.rouge_scorer import RougeScorer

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

    rows_out = []
    for arm_a, arm_b in contrasts:
        ma, mb = metrics_cache[arm_a], metrics_cache[arm_b]
        common_ids = sorted(set(ma) & set(mb))
        for d_key, d_label in DOMAIN_LABELS:
            rids = [rid for rid in common_ids if d_key == "general" or meta[rid][0] == d_key]
            if not rids:
                continue
            diffs = [float(ma[rid]["rouge"]) - float(mb[rid]["rouge"]) for rid in rids]
            groups = [meta[rid][1] for rid in rids]
            res = paired(diffs, groups, key=f"v4:{d_label}:{arm_a}:{arm_b}")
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
    return {"suite": "revision_v4_nf4", "contrasts": rows_out}


def run_legacy_exp2_stats(cache_dir: Path) -> dict:
    """Paired analysis on legacy Exp2 `lora_moe` vs `lora_single` caches (historical diagnostic)."""
    ic = cache_dir / "inference_cache"
    if not ic.is_dir():
        ic = cache_dir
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
    parser.add_argument("--suite", choices=("revision_v4", "legacy_exp2"), required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument(
        "--contrast",
        action="append",
        default=[],
        help="Pair of arms 'ArmA:ArmB' (repeatable, RevisionV4 only). Defaults to primary paper contrasts.",
    )
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args()

    if args.suite == "revision_v4":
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
