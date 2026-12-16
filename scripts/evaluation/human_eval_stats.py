"""Reproducible statistical analysis for the Req2Inst human evaluation.

Public human evaluation materials (questionnaire, anonymized ratings, and case
study) are hosted on Zenodo:
  https://zenodo.org/records/24889963  (DOI: 10.5281/zenodo.24889963)

Design reported in the manuscript:
  - 11 raters (4 industry practitioners, 7 graduate students)
  - 100 requirement instances
  - 3 ordinal 1-5 evaluation dimensions: Clarity, Completeness, Usability
  - Inter-rater reliability: Krippendorff's ordinal alpha
  - Significance testing: two-sided Wilcoxon signed-rank test on the 11 raters'
    paired mean scores

Privacy safeguard: this script reads only numeric rating columns and explicitly
ignores any non-numeric respondent metadata columns.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon


def krippendorff_ordinal_alpha(reliability_matrix: np.ndarray) -> float:
    """Compute Krippendorff's alpha for ordinal data.

    Args:
        reliability_matrix: 2D array of shape (n_raters, n_units) with numeric
            ordinal ratings (NaN for missing ratings).
    """
    data = np.asarray(reliability_matrix, dtype=float)
    if data.ndim != 2:
        raise ValueError("reliability_matrix must be 2D (n_raters, n_units)")

    # Keep only units rated by at least 2 coders
    valid_units = []
    for col in range(data.shape[1]):
        vals = data[:, col]
        vals = vals[~np.isnan(vals)]
        if len(vals) >= 2:
            valid_units.append(vals)
    if not valid_units:
        raise ValueError("No units with at least two non-missing ratings")

    all_vals = np.concatenate(valid_units)
    levels = np.sort(np.unique(all_vals))
    level_to_idx = {v: i for i, v in enumerate(levels)}
    k = len(levels)

    # Coincidence matrix O (k x k)
    coincidence = np.zeros((k, k), dtype=float)
    for vals in valid_units:
        m_u = len(vals)
        counts = np.zeros(k, dtype=float)
        for v in vals:
            counts[level_to_idx[v]] += 1.0
        for c in range(k):
            if counts[c] == 0:
                continue
            for d in range(k):
                if counts[d] == 0:
                    continue
                if c == d:
                    coincidence[c, d] += counts[c] * (counts[c] - 1.0) / (m_u - 1.0)
                else:
                    coincidence[c, d] += counts[c] * counts[d] / (m_u - 1.0)

    n_c = coincidence.sum(axis=1)
    n_total = n_c.sum()
    if n_total <= 1:
        return 1.0

    # Ordinal metric delta^2(c, d)
    delta_sq = np.zeros((k, k), dtype=float)
    for c in range(k):
        for d in range(c + 1, k):
            span = n_c[c : d + 1].sum() - 0.5 * (n_c[c] + n_c[d])
            delta_sq[c, d] = span * span
            delta_sq[d, c] = span * span

    d_obs = 0.0
    d_exp = 0.0
    for c in range(k):
        for d in range(c + 1, k):
            d_obs += coincidence[c, d] * delta_sq[c, d]
            d_exp += n_c[c] * n_c[d] * delta_sq[c, d]

    if d_exp == 0:
        return 1.0
    return float(1.0 - (n_total - 1.0) * d_obs / d_exp)


def paired_wilcoxon(scores_a: list[float], scores_b: list[float]) -> dict:
    """Two-sided Wilcoxon signed-rank test on per-rater paired mean scores."""
    a = np.asarray(scores_a, dtype=float)
    b = np.asarray(scores_b, dtype=float)
    if a.shape != b.shape or len(a) == 0:
        raise ValueError("Paired score arrays must be non-empty and share the same length")
    diff = a - b
    if np.allclose(diff, 0.0):
        stat, p_val = 0.0, 1.0
    else:
        res = wilcoxon(a, b, alternative="two-sided", zero_method="wilcox")
        stat, p_val = float(res.statistic), float(res.pvalue)
    return {
        "n_raters": int(len(a)),
        "mean_a": float(a.mean()),
        "sd_a": float(a.std(ddof=1)) if len(a) > 1 else 0.0,
        "mean_b": float(b.mean()),
        "sd_b": float(b.std(ddof=1)) if len(b) > 1 else 0.0,
        "mean_diff": float(diff.mean()),
        "wilcoxon_stat": stat,
        "two_sided_p": p_val,
    }


def analyze_json_input(data: dict) -> dict:
    """Compute full human-evaluation statistics from a structured anonymized JSON file.

    Expected schema:
      {
        "krippendorff": {
          "Clarity": [[rater1_unit1, ...], ...],        # shape (11, 100)
          "Completeness": [[...], ...],
          "Usability": [[...], ...]
        },
        "rater_means": {
          "Req2Inst": {"Clarity": [11 floats], "Completeness": [...], "Usability": [...]},
          "BaselineA": {"Clarity": [11 floats], ...}
        },
        "reference_method": "Req2Inst"
      }
    """
    report: dict = {"krippendorff_ordinal_alpha": {}, "method_summary": {}, "wilcoxon_tests": {}}

    for dim, matrix in data.get("krippendorff", {}).items():
        report["krippendorff_ordinal_alpha"][dim] = krippendorff_ordinal_alpha(np.asarray(matrix, dtype=float))

    rater_means = data.get("rater_means", {})
    for method, dims in rater_means.items():
        report["method_summary"][method] = {}
        for dim, vals in dims.items():
            arr = np.asarray(vals, dtype=float)
            report["method_summary"][method][dim] = {
                "n_raters": int(len(arr)),
                "mean": float(arr.mean()),
                "sd": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
            }

    ref_method = data.get("reference_method", "Req2Inst")
    if ref_method in rater_means:
        for method, dims in rater_means.items():
            if method == ref_method:
                continue
            report["wilcoxon_tests"][f"{ref_method}_vs_{method}"] = {
                dim: paired_wilcoxon(rater_means[ref_method][dim], vals)
                for dim, vals in dims.items()
                if dim in rater_means[ref_method]
            }

    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-json",
        type=Path,
        required=True,
        help="Path to anonymized numeric ratings JSON prepared from Zenodo record 24889963",
    )
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args()

    payload = json.loads(args.input_json.read_text(encoding="utf-8"))
    report = analyze_json_input(payload)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
