"""Offline metric recomputation from released per-sample predictions and caches.

Supports all three released experiment suites without requiring GPU model inference:
  1. `revision_v4`   : Round 2 NF4 independent test set (n=497: 247 Text, 100 Image, 150 FlowChart)
  2. `round1_bf16`   : Round 1 BF16 source-isolated RoutingDev cohort (n=497)
  3. `legacy_exp`    : Historical Exp1-Exp7 inference caches (Exp1 n=279; Exp2/Exp3 n=248/100/150/498)

Metric protocol (paper defaults, all configurable via CLI):
  - ROUGE-L F1: `rouge_score.rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False)`
  - BERTScore F1: `roberta-large` (reused from cached per-sample BERTScore when present;
    refuses silent fallback to ROUGE-only unless `--allow-no-bertscore` is passed)
  - Format pass: complete three-part structure (`Definition:` with non-empty content,
    `Emphasis & Caution:`, `Things to Avoid:`)
  - Semantic pass: `ROUGE-L >= rouge_threshold` AND `BERTScore F1 >= bertscore_threshold`
    (paper official: 0.50 / 0.85; legacy diagnostic option: 0.40 / 0.82)
  - Mutually exclusive Binary F1:
      TP = format_pass AND semantic_pass
      FP = format_pass AND NOT semantic_pass
      FN = NOT format_pass (regardless of semantic pass)
      Invariant verified on every cohort: TP + FP + FN == N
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

from src.utils.enhanced_metrics import EnhancedMetrics

DOMAIN_DISPLAY = {
    "text": "Text",
    "image": "Image",
    "uml": "FlowChart",
    "flowchart": "FlowChart",
    "general": "General",
    "visual": "Visual",
}


def check_format_valid(text: str, checker: EnhancedMetrics) -> bool:
    if not text or not isinstance(text, str):
        return False
    return bool(checker._check_single_instruction_format(text)["is_valid"])


def summarize_binary(
    rouges: list[float],
    berts: list[float] | None,
    formats: list[bool],
    rouge_threshold: float,
    bertscore_threshold: float,
    allow_no_bertscore: bool,
) -> dict:
    n = len(rouges)
    if n == 0:
        return {}
    if berts is None:
        if not allow_no_bertscore:
            raise RuntimeError(
                "Per-sample BERTScore F1 is missing for this cache. Refusing silent fallback to ROUGE-only "
                "semantic pass in official evaluation mode. Pass --allow-no-bertscore only for ROUGE-only diagnostics."
            )
    tp = fp = fn = sem_pass = fmt_pass = 0
    for i in range(n):
        f_ok = bool(formats[i])
        r_ok = rouges[i] >= rouge_threshold
        s_ok = r_ok if berts is None else (r_ok and berts[i] >= bertscore_threshold)
        if f_ok:
            fmt_pass += 1
        if s_ok:
            sem_pass += 1
        if f_ok and s_ok:
            tp += 1
        elif f_ok and not s_ok:
            fp += 1
        else:
            fn += 1
    assert tp + fp + fn == n, f"Mutually exclusive Binary F1 invariant failed: {tp}+{fp}+{fn} != {n}"
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
    return {
        "n": n,
        "rougeL_mean": float(np.mean(rouges)),
        "rougeL_sd": float(np.std(rouges, ddof=1)) if n > 1 else 0.0,
        "bertscore_f1_mean": float(np.mean(berts)) if berts is not None else None,
        "format_rate": fmt_pass / n,
        "semantic_pass_rate": sem_pass / n,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "binary_f1": f1,
        "rouge_threshold": rouge_threshold,
        "bertscore_threshold": bertscore_threshold if berts is not None else None,
        "rouge_use_stemmer": False,
    }


def recompute_revision_v4(
    cache_dir: Path,
    *,
    rouge_threshold: float,
    bertscore_threshold: float,
    allow_no_bertscore: bool,
    verify_predictions: bool,
) -> dict:
    """Recompute all RevisionV4 NF4 independent test tables from per-sample caches."""
    metrics_dir = cache_dir / "Metrics"
    preds_path = cache_dir / "Predictions.json"
    refs_path = cache_dir / "Data" / "test" / "References.json"
    inputs_path = cache_dir / "Data" / "test" / "Inputs.json"

    if not metrics_dir.is_dir():
        raise FileNotFoundError(f"Expected RevisionV4 Metrics/ directory under {cache_dir}")

    inputs = json.loads(inputs_path.read_text(encoding="utf-8"))
    refs = json.loads(refs_path.read_text(encoding="utf-8"))
    domain_by_id = {r["row_id"]: DOMAIN_DISPLAY.get(r["domain"], r["domain"]) for r in inputs}

    preds_by_id = {}
    if verify_predictions and preds_path.is_file():
        raw_preds = json.loads(preds_path.read_text(encoding="utf-8"))
        for row in raw_preds:
            preds_by_id[row["row_id"]] = row["predictions"]

    scorer = RougeScorer(["rougeL"], use_stemmer=False)
    checker = EnhancedMetrics(use_bertscore=False, strict_bertscore=False)

    summary: dict[str, dict] = {}
    max_rouge_drift = 0.0

    for mfile in sorted(metrics_dir.glob("*.json")):
        arm = mfile.stem
        per_sample = json.loads(mfile.read_text(encoding="utf-8"))

        # Optionally verify ROUGE-L & Format directly from raw predictions text
        recomputed: dict[str, tuple[float, float, bool]] = {}
        for rid, m in per_sample.items():
            if verify_predictions and rid in preds_by_id and arm in preds_by_id[rid]:
                pred_txt = preds_by_id[rid][arm]
                r_val = scorer.score(refs[rid], pred_txt)["rougeL"].fmeasure
                max_rouge_drift = max(max_rouge_drift, abs(r_val - float(m["rouge"])))
                f_ok = check_format_valid(pred_txt, checker)
            else:
                r_val = float(m["rouge"])
                f_ok = bool(m["format_pass"])
            b_val = float(m["bert_f1"])
            recomputed[rid] = (r_val, b_val, f_ok)

        arm_out = {}
        cohorts = {
            "Text": [rid for rid in per_sample if domain_by_id.get(rid) == "Text"],
            "Image": [rid for rid in per_sample if domain_by_id.get(rid) == "Image"],
            "FlowChart": [rid for rid in per_sample if domain_by_id.get(rid) == "FlowChart"],
            "General": list(per_sample.keys()),
        }
        if arm in ("DirectVLM", "ZeroShotJSON"):
            cohorts["Visual"] = [rid for rid in per_sample if domain_by_id.get(rid) in ("Image", "FlowChart")]
            del cohorts["Text"]
            del cohorts["General"]

        for cname, rids in cohorts.items():
            if not rids:
                continue
            rouges = [recomputed[rid][0] for rid in rids]
            berts = [recomputed[rid][1] for rid in rids]
            fmts = [recomputed[rid][2] for rid in rids]
            arm_out[cname] = summarize_binary(
                rouges, berts, fmts, rouge_threshold, bertscore_threshold, allow_no_bertscore
            )
        summary[arm] = arm_out

    return {
        "suite": "revision_v4_nf4",
        "split": "independent_test_497",
        "rouge_threshold": rouge_threshold,
        "bertscore_threshold": bertscore_threshold,
        "verified_from_raw_predictions": bool(verify_predictions and preds_by_id),
        "max_rouge_recompute_drift": max_rouge_drift,
        "arms": summary,
    }


def recompute_round1_bf16(
    cache_dir: Path,
    *,
    rouge_threshold: float,
    bertscore_threshold: float,
    allow_no_bertscore: bool,
) -> dict:
    """Recompute Round 1 BF16 RoutingDev (n=497) metrics from PerSample.json and BF16Replay/Rows.json."""
    ps_path = cache_dir / "RoutingDevTable3" / "PerSample.json"
    replay_path = cache_dir / "BF16Replay" / "Rows.json"
    out: dict = {"suite": "round1_bf16_dev", "split": "routing_dev_497", "arms": {}, "replay_rougeL": {}}

    if ps_path.is_file():
        data = json.loads(ps_path.read_text(encoding="utf-8"))
        arm_names = sorted({arm for row in data.values() for arm in row["arms"]})
        for arm in arm_names:
            arm_out = {}
            for cname, dom_filter in (
                ("Text", {"text"}),
                ("Image", {"image"}),
                ("FlowChart", {"uml", "flowchart"}),
                ("General", {"text", "image", "uml", "flowchart"}),
            ):
                rows = [v["arms"][arm] for v in data.values() if v["domain"] in dom_filter and arm in v["arms"]]
                if not rows:
                    continue
                rouges = [float(r["rouge_l"]) for r in rows]
                berts = [float(r["bertscore_f1"]) for r in rows]
                fmts = [bool(r["format_pass"]) for r in rows]
                arm_out[cname] = summarize_binary(
                    rouges, berts, fmts, rouge_threshold, bertscore_threshold, allow_no_bertscore
                )
            out["arms"][arm] = arm_out

    if replay_path.is_file():
        rows = json.loads(replay_path.read_text(encoding="utf-8"))
        methods = sorted({m for r in rows for m in r["scores"]})
        for method in methods:
            m_out = {}
            for cname, dom_filter in (
                ("Text", {"text"}),
                ("Image", {"image"}),
                ("FlowChart", {"uml", "flowchart"}),
                ("General", {"text", "image", "uml", "flowchart"}),
            ):
                vals = [float(r["scores"][method]) for r in rows if r["domain"] in dom_filter and method in r["scores"]]
                if vals:
                    m_out[cname] = {
                        "n": len(vals),
                        "rougeL_mean": float(np.mean(vals)),
                        "rougeL_sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                    }
            out["replay_rougeL"][method] = m_out

    return out


def recompute_legacy_exp(
    cache_dir: Path,
    *,
    rouge_threshold: float,
    bertscore_threshold: float,
    allow_no_bertscore: bool,
) -> dict:
    """Recompute ROUGE-L & Format directly from legacy Exp1-Exp7 prediction caches."""
    scorer = RougeScorer(["rougeL"], use_stemmer=False)
    checker = EnhancedMetrics(use_bertscore=False, strict_bertscore=False)
    ic_dir = cache_dir / "inference_cache"
    if not ic_dir.is_dir():
        ic_dir = cache_dir

    # Load optional precomputed per-sample BERTScore from Exp1 results.json if present
    bert_lookup: dict[str, list[float]] = {}
    exp1_res = cache_dir / "evaluations" / "experiments" / "exp1_baseline_comparison" / "results.json"
    if exp1_res.is_file():
        raw_exp1 = json.loads(exp1_res.read_text(encoding="utf-8"))
        for mname, mdata in raw_exp1.get("methods", {}).items():
            scores = mdata.get("generation_quality", {}).get("bertscore_f1_scores")
            if scores:
                bert_lookup[f"exp1_grouped/{mname}"] = scores

    files_out = {}
    for p in sorted(ic_dir.rglob("*_predictions.json")):
        rel = str(p.relative_to(ic_dir)).replace("\\", "/")
        raw = json.loads(p.read_text(encoding="utf-8"))
        samples = raw.get("samples", [])
        if not samples:
            continue
        rouges = [scorer.score(s.get("reference", ""), s.get("prediction", ""))["rougeL"].fmeasure for s in samples]
        fmts = [check_format_valid(s.get("prediction", ""), checker) for s in samples]
        berts = None
        # Match Exp1 grouped BERTScore cache when available
        if rel.startswith("exp1_grouped/"):
            stem = p.stem.replace("_text_predictions", "").replace("_predictions", "")
            if stem == "text":
                stem = "lora_moe"
            berts = bert_lookup.get(f"exp1_grouped/{stem}")
            if berts is not None and len(berts) != len(samples):
                berts = None

        files_out[rel] = summarize_binary(
            rouges,
            berts,
            fmts,
            rouge_threshold,
            bertscore_threshold,
            allow_no_bertscore=True if berts is None and allow_no_bertscore else (berts is None and allow_no_bertscore),
        ) if (berts is not None or allow_no_bertscore) else {
            "n": len(samples),
            "rougeL_mean": float(np.mean(rouges)),
            "rougeL_sd": float(np.std(rouges, ddof=1)) if len(rouges) > 1 else 0.0,
            "format_rate": sum(fmts) / len(fmts),
            "bertscore_f1_mean": None,
            "note": "BERTScore per-sample cache not stored in this legacy prediction JSON; pass --allow-no-bertscore for ROUGE-only diagnostic counts or recompute BERTScore with EnhancedMetrics.",
        }

    return {
        "suite": "legacy_exp1_to_exp7",
        "rouge_threshold": rouge_threshold,
        "bertscore_threshold": bertscore_threshold,
        "caches": files_out,
    }


def print_markdown_table(report: dict) -> None:
    suite = report["suite"]
    print(f"\n# Recomputed Metrics ({suite})")
    if "arms" in report and report["arms"]:
        print("| Arm | Text R-L | Image R-L | FlowChart R-L | General R-L | General BS | General Fmt | General Sem | General F1 |")
        print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for arm, domains in report["arms"].items():
            def g(dom, key):
                v = domains.get(dom, {}).get(key)
                return f"{v:.5f}" if isinstance(v, float) else "—"
            print(
                f"| {arm} | {g('Text', 'rougeL_mean')} | {g('Image', 'rougeL_mean')} | "
                f"{g('FlowChart', 'rougeL_mean')} | {g('General', 'rougeL_mean')} | "
                f"{g('General', 'bertscore_f1_mean')} | {g('General', 'format_rate')} | "
                f"{g('General', 'semantic_pass_rate')} | {g('General', 'binary_f1')} |"
            )
    elif "caches" in report:
        print("| Cache | n | ROUGE-L | Format Rate | Binary F1 |")
        print("| --- | ---: | ---: | ---: | ---: |")
        for rel, m in report["caches"].items():
            f1 = f"{m['binary_f1']:.4f}" if isinstance(m.get("binary_f1"), float) else "—"
            print(f"| {rel} | {m['n']} | {m['rougeL_mean']:.4f} | {m['format_rate']:.4f} | {f1} |")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("revision_v4", "round1_bf16", "legacy_exp"), required=True)
    parser.add_argument("--cache-dir", type=Path, required=True, help="Extracted cache directory for the selected suite")
    parser.add_argument("--rouge-threshold", type=float, default=0.50, help="Paper default: 0.50 (legacy diagnostic: 0.40)")
    parser.add_argument("--bertscore-threshold", type=float, default=0.85, help="Paper default: 0.85 (legacy diagnostic: 0.82)")
    parser.add_argument("--verify-predictions", action="store_true", help="Re-score raw text predictions for RevisionV4")
    parser.add_argument("--allow-no-bertscore", action="store_true", help="Allow ROUGE-only diagnostic mode when BERTScore cache is absent")
    parser.add_argument("--output-json", type=Path, default=None, help="Optional path to save JSON report")
    args = parser.parse_args()

    if args.suite == "revision_v4":
        report = recompute_revision_v4(
            args.cache_dir,
            rouge_threshold=args.rouge_threshold,
            bertscore_threshold=args.bertscore_threshold,
            allow_no_bertscore=args.allow_no_bertscore,
            verify_predictions=args.verify_predictions,
        )
    elif args.suite == "round1_bf16":
        report = recompute_round1_bf16(
            args.cache_dir,
            rouge_threshold=args.rouge_threshold,
            bertscore_threshold=args.bertscore_threshold,
            allow_no_bertscore=args.allow_no_bertscore,
        )
    else:
        report = recompute_legacy_exp(
            args.cache_dir,
            rouge_threshold=args.rouge_threshold,
            bertscore_threshold=args.bertscore_threshold,
            allow_no_bertscore=args.allow_no_bertscore,
        )

    print_markdown_table(report)
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"\nSaved JSON report to {args.output_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
