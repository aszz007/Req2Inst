"""Table 3 scoring, paired statistics, oracle diagnostics and single-card ledger."""

from hashlib import sha256


import numpy as np
from scipy.stats import ttest_1samp

from .data import EXPERTS, atomic, read, references

DOMAINS = (("text", "Text"), ("image", "Image"), ("uml", "FlowChart"), ("general", "General"))
BOOT = 20000
TIE = 1e-12


def ci(values, groups=None, key=""):
    rng = np.random.default_rng(int.from_bytes(sha256(key.encode()).digest()[:8], "little") ^ 42)
    values = np.asarray(values, dtype=float)
    if groups is None:
        sums, sizes = values, np.ones(len(values))
    else:
        unique, codes = np.unique(groups, return_inverse=True)
        if len(unique) < 2:
            return None
        sums = np.bincount(codes, weights=values)
        sizes = np.bincount(codes)
    n = len(sums)
    sample = []
    for start in range(0, BOOT, 500):
        j = rng.integers(0, n, size=(min(500, BOOT - start), n))
        sample.extend(sums[j].sum(1) / sizes[j].sum(1))
    return np.quantile(sample, [0.025, 0.975]).tolist()


def stats(vals, key):
    a = np.asarray(vals)
    return {
        "n": len(a),
        "mean": float(a.mean()),
        "sd": float(a.std(ddof=1)) if len(a) > 1 else None,
        "iqr": float(np.quantile(a, 0.75) - np.quantile(a, 0.25)),
        "ci95": ci(a, key=key),
    }


def paired(values, groups, key):
    x = np.asarray(values, dtype=float)
    if len(x) < 2:
        p = None
    elif x.std() == 0:
        p = 1.0 if x[0] == 0 else 0.0
    else:
        p = float(ttest_1samp(x, 0).pvalue)
    # Intercept-only cluster-robust t test of the row-weighted paired mean, CR1.
    from scipy.stats import t

    _, idx = np.unique(groups, return_inverse=True)
    g = len(set(groups))
    cp = None
    if g >= 5:
        sums = np.bincount(idx, weights=x - x.mean())
        se = float(np.sqrt((g / (g - 1)) * (sums @ sums)) / len(x))
        cp = float(2 * t.sf(abs(x.mean()) / se, g - 1)) if se > 0 else float(x.mean() == 0)
    return {
        "n": len(x),
        "groups": g,
        "cluster_p": cp,
        "delta": float(x.mean()),
        "sample_ci95": ci(x, key=key),
        "source_ci95": ci(x, groups, key + "source") if g >= 5 else None,
        "p": p,
    }


def holm(rows):
    candidates = sorted((r for r in rows if r["p"] is not None), key=lambda r: r["p"])
    last = 0.0
    for index, r in enumerate(candidates):
        last = max(last, min(1.0, r["p"] * (len(candidates) - index)))
        r["holm_p"] = last


def check(path, row):
    item = read(path)
    if item["row_id"] != row["row_id"]:
        raise ValueError(f"Prediction shard identity mismatch {path}")
    return item


def assemble(work, rows):
    data = read(work / "MLP/Predictions.json")
    if data["purpose"] != "evaluation" or data["selected"] != {"mode": "logit", "temperature": 1.0}:
        raise ValueError("Expected held-out logit fusion predictions")
    ids = [r["row_id"].replace("uml:", "flowchart:", 1) for r in rows]
    methods = {"specific", "weighted_top2", "equal_top2", "hard_by_domain", "learned_top1", "general_only"}
    if len(set(ids)) != len(ids) or set(data["outputs"]) != methods:
        raise ValueError("Invalid Test IDs or comparison methods")
    predictions = {}
    for arm, outputs in data["outputs"].items():
        by_id = {o["id"]: o["text"] for o in outputs}
        if len(outputs) != len(ids) or set(by_id) != set(ids):
            raise ValueError(f"Test IDs differ for {arm}")
        predictions[arm] = by_id
    result = []
    for i, row in enumerate(rows):
        shard = f"{i:04d}.json"
        out = {k: v[ids[i]] for k, v in predictions.items()}
        moa = check(work / "MoA/test" / shard, row)
        out["MoA"] = moa["columns"][moa["selected"]]["text"]
        for name in ("single", "tagged", "matched"):
            out[name] = check(work / name / "test" / shard, row)["columns"][name]["text"]
        if row["domain"] != "text":
            vis = check(work / "Vision/test" / shard, row)["columns"]
            out.update({k: v["text"] for k, v in vis.items()})
        result.append(dict(row_id=row["row_id"], domain=row["domain"], group_id=row["group_id"], predictions=out))
    return result


def metrics(work, rows, refs, bert_path):
    from bert_score import BERTScorer

    from src.utils.enhanced_metrics import EnhancedMetrics, EvaluationThresholds

    from rouge_score.rouge_scorer import RougeScorer
    no_stem = RougeScorer(["rougeL"], use_stemmer=False)
    fmt_checker = EnhancedMetrics(use_bertscore=False)
    bert = None
    bert_cache = {}
    arms = sorted({k for r in rows for k in r["predictions"]})
    for arm in arms:
        source = [r for r in rows if arm in r["predictions"]]
        path = work / "Metrics" / f"{arm}.json"
        if bert is None:
            bert = BERTScorer(
                lang="en", model_type=str(bert_path), num_layers=17, device="cuda", batch_size=8
            )
        predictions = [r["predictions"][arm] for r in source]
        targets = [refs[r["row_id"]] for r in source]
        pairs = list(zip(predictions, targets, strict=True))
        pending = list(dict.fromkeys(k for k in pairs if k not in bert_cache))
        if pending:
            cand, ref = zip(*pending, strict=True)
            _, _, f1 = bert.score(list(cand), list(ref))
            bert_cache.update(zip(pending, f1.tolist(), strict=True))
        values = {}
        for row, (pred, ref) in zip(source, pairs, strict=True):
            bf = bert_cache[pred, ref]
            rouge = no_stem.score(ref, pred)["rougeL"].fmeasure
            formatted = bool(fmt_checker._check_single_instruction_format(pred)["is_valid"])
            semantic = (
                rouge >= EvaluationThresholds.ROUGE_L_THRESHOLD
                and bf >= EvaluationThresholds.BERTSCORE_F1_THRESHOLD
            )
            values[row["row_id"]] = {
                "rouge": rouge,
                "bert_f1": bf,
                "format_pass": bool(formatted),
                "semantic_pass": bool(semantic),
                "tp": int(formatted and semantic),
                "fp": int(formatted and not semantic),
                "fn": int(not formatted),
            }
        atomic(path, values)
        for row in source:
            row.setdefault("metrics", {})[arm] = values[row["row_id"]]


def summarise(rows):
    reports = []
    for domain, label in DOMAINS:
        subset = [r for r in rows if domain == "general" or r["domain"] == domain]
        for arm in sorted({k for r in subset for k in r["metrics"]}):
            if domain == "general" and arm in ("DirectVLM", "ZeroShotJSON"):
                continue
            values = [r["metrics"][arm] for r in subset if arm in r["metrics"]]
            tp, fp, fn = (sum(v[k] for v in values) for k in ("tp", "fp", "fn"))
            reports.append({
                "domain": label, "method": arm, "n": len(values),
                "rouge": stats([v["rouge"] for v in values], f"{domain}:{arm}"),
                "bert_f1": float(np.mean([v["bert_f1"] for v in values])),
                "binary_f1": 2 * tp / max(1, 2 * tp + fp + fn),
                "format_pass": sum(v["format_pass"] for v in values) / len(values),
            })
    return reports


def report(work, test, bert_path):
    rows = assemble(work, test)
    metrics(work, rows, references("test"), bert_path)
    scores = summarise(rows)
    tests = read(work / "Table4.json")["contrasts"]
    training = {
        arm: read(work / "Adapters" / arm / "Finished.json")
        for arm in (*EXPERTS, "single", "specific", "tagged", "matched")
    }
    training["MoA"] = read(work / "MoA/Finished.json")
    base_arms = [training[e] for e in EXPERTS]
    target = {
        k: sum(v[k] for v in base_arms)
        for k in ("steps", "non_padding_tokens", "trainable_parameters", "trainer_flos")
    }
    actual = {k: training["matched"][k] for k in target}
    budget = {
        "four_expert_total": target,
        "matched_r256": actual,
        "delta": {k: actual[k] - v for k, v in target.items()},
    }
    result = {
        "table3": scores,
        "paired": tests,
        "training": training,
        "matched_budget": budget,
    }
    atomic(work / "Results.json", result)
    atomic(work / "Predictions.json", rows)
    return result
