"""Compute the paper metrics from per-example scores."""

import numpy as np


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
