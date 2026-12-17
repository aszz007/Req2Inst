"""Table 3 scoring, paired statistics, oracle diagnostics and single-card ledger."""

from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations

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


def fmt(x, p=False):
    if x is None:
        return "—"
    if p and x < 0.001:
        return f"{x:.2e}"
    return f"{x:.5f}"


def interval(x):
    return "—" if x is None else "[" + ", ".join(map(fmt, x)) + "]"


def latency(records):
    seconds = np.asarray([x["seconds"] for x in records])
    return {
        "n": len(records),
        "mean": float(seconds.mean()),
        "p50": float(np.percentile(seconds, 50)),
        "p95": float(np.percentile(seconds, 95)),
        "peak_mib": max(x["peak_mib"] for x in records),
    }


def check(path, row):
    item = read(path)
    if item["row_id"] != row["row_id"]:
        raise ValueError(f"Prediction shard identity mismatch {path}")
    return item


def assemble(work, rows, ref):
    from rouge_score.rouge_scorer import RougeScorer
    scorer = RougeScorer(["rougeL"], use_stemmer=False)

    def score(r, txt):
        return scorer.score(ref[r["row_id"]], txt)["rougeL"].fmeasure

    result = []
    for i, r in enumerate(rows):
        shard = f"{i:04d}.json"
        cols = check(work / "experts/test" / shard, r)["columns"]
        fusion = check(work / "Fusion/test" / shard, r)
        moa = check(work / "MoA/test" / shard, r)
        evidence = check(work / "Evidence/test" / shard, r)
        a, b = fusion["route"]["pair"]
        d = r["domain"]
        values = {key: c["text"] for key, c in cols.items()}
        qualities = {k: score(r, v) for k, v in values.items()}
        best = max(qualities.values())
        opt = [e for e in EXPERTS if best - qualities[e] <= TIE]
        q2 = sorted(qualities.values())[-2]
        unique_pair = (
            max(qualities[a], qualities[b]) >= best - TIE and min(qualities[a], qualities[b]) >= q2 - TIE
        )
        pair = (d, "general")

        def oracle(keys, scores=qualities):
            return max(keys, key=scores.get)

        ms = {k: x["text"] for k, x in moa["columns"].items()}
        scores = {k: score(r, v) for k, v in ms.items()}
        opt_moa = [k for k in scores if max(scores.values()) - scores[k] <= TIE]
        out = {
            "HardDomain": values[d],
            "GeneralOnly": values["general"],
            "FixedPairOracle": values[oracle(pair)],
            "FourExpertOracle": values[oracle(EXPERTS)],
            "cross64Top1": values[a],
            "MoA-DomainRoute": ms[d],
            "MoA": ms[moa["selected"]],
            "MoA3Oracle": ms[max(scores, key=scores.get)],
        }
        out.update({f"Expert-{e}": v for e, v in values.items()})
        from .fusion import consensus

        cpu, _ = consensus(fusion["candidates"], fusion["route"])
        assert list(cpu) == [
            fusion["outputs"][k]
            for k in ("FB-Whole-MBR", "FB-Whole-MBR (Equal-Weight)", "RawPool-MBR", "Solo-A-MBR", "Pair-MBR")
        ]
        out.update(fusion["outputs"])
        times = {"HardDomain": cols[d], "GeneralOnly": cols["general"], **fusion["ledger"]}
        times.update({f"Expert-{e}": value for e, value in cols.items()})
        route_seconds = evidence["wall_seconds"] + fusion["route"]["cpu_seconds"]
        times["cross64RoutingCached"] = {"seconds": route_seconds, "peak_mib": evidence["peak_mib"]}
        times["cross64RoutingFullCacheCost"] = {
            "seconds": route_seconds + sum(x["seconds"] for x in cols.values()),
            "peak_mib": max(evidence["peak_mib"], *(x["peak_mib"] for x in cols.values())),
        }
        times["cross64Top1Cached"] = times["cross64RoutingCached"]
        times["cross64Top1FullCacheCost"] = times["cross64RoutingFullCacheCost"]
        for name, item in fusion["ledger"].items():
            full = times["cross64RoutingFullCacheCost"]
            times[name + "WithRouting"] = {
                "seconds": item["seconds"] + full["seconds"],
                "peak_mib": max(item["peak_mib"], full["peak_mib"]),
            }
        item = moa["columns"][moa["selected"]]
        times["MoA"] = {
            "seconds": item["seconds"] + moa["route"]["seconds"],
            "peak_mib": max(item["peak_mib"], moa["route"]["peak_mib"]),
        }
        for n in ("single", "specific", "tagged", "matched", "matched-last"):
            t = check(work / n / "test" / shard, r)["columns"][n]
            out[n] = t["text"]
            times[n] = t
        if d != "text":
            vis = check(work / "Vision/test" / shard, r)["columns"]
            out.update({k: v["text"] for k, v in vis.items()})
            times.update(vis)
        cap = lambda v: int(len(v["raw_token_ids"]) == 512)
        cc = {k: cap(v) for k, v in times.items() if "raw_token_ids" in v}
        cc.update(
            {
                "MoA": cap(item),
                "MoA-DomainRoute": cap(moa["columns"][d]),
                "MoA3Oracle": cap(moa["columns"][max(scores, key=scores.get)]),
                "cross64Top1": cap(cols[a]),
                "FixedPairOracle": cap(cols[oracle(pair)]),
                "FourExpertOracle": cap(cols[oracle(EXPERTS)]),
            }
        )
        result.append(
            {
                "row_id": r["row_id"],
                "domain": d,
                "cap_counts": cc,
                "group_id": r["group_id"],
                "predictions": out,
                "times": {k: {j: v[j] for j in ("seconds", "peak_mib")} for k, v in times.items()},
                "expert_rouge": qualities,
                "oracle_ties": opt,
                "oracle_selected": oracle(EXPERTS),
                "fixed_pair_covered": bool(set(opt) & set(pair)),
                "cross64_pair": [a, b],
                "cross64_best_covered": bool(set(opt) & {a, b}),
                "cross64_pair_exact": bool(unique_pair),
                "moa_router": moa["selected"],
                "moa_oracle_ties": opt_moa,
                "moa_oracle_hit": moa["selected"] in opt_moa,
                "composition": fusion["composition"],
            }
        )
    return result


def metrics(work, rows, refs, bert_path):
    from bert_score import BERTScorer

    from src.utils.enhanced_metrics import EnhancedMetrics, EvaluationThresholds

    from rouge_score.rouge_scorer import RougeScorer
    no_stem = RougeScorer(["rougeL"], use_stemmer=False)
    stem = RougeScorer(["rougeL"], use_stemmer=True)
    fmt_checker = EnhancedMetrics(use_bertscore=False)
    bert = None
    bert_cache = {}
    arms = sorted({k for r in rows for k in r["predictions"]})
    for arm in arms:
        source = [r for r in rows if arm in r["predictions"]]
        path = work / "Metrics" / f"{arm}.json"
        if path.is_file():
            values = read(path)
        else:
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
                backup = stem.score(ref, pred)["rougeL"].fmeasure
                formatted = bool(fmt_checker._check_single_instruction_format(pred)["is_valid"])
                semantic = (
                    rouge >= EvaluationThresholds.ROUGE_L_THRESHOLD
                    and bf >= EvaluationThresholds.BERTSCORE_F1_THRESHOLD
                )
                values[row["row_id"]] = {
                    "rouge": rouge,
                    "stemmed": backup,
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
    reports, tests, diagnostic, ledger = [], [], {}, {}
    arms = sorted({k for r in rows for k in r["metrics"]})
    pairs = {("HardDomain", x) for x in ("single", "specific", "tagged", "matched", "matched-last")}
    pairs |= {("FB-Whole-MBR", x) for x in arms if x != "FB-Whole-MBR" and not x.startswith("Expert-")}
    pairs |= set(combinations(("DirectVLM", "ZeroShotJSON", "HardDomain", "FB-Whole-MBR"), 2))
    pairs |= {("tagged", "single"), ("Beam-A1S", "cross64Top1"), ("Beam-A1S", "HardDomain")}
    pairs.update(
        [
            ("A1-equal", "cross64Top1"),
            ("A1S", "cross64Top1"),
            ("A1S", "A1-equal"),
            ("Beam-A1S", "A1S"),
            ("MoA", "HardDomain"),
            ("Beam-A1S", "MoA"),
            ("RawPool-MBR", "Beam-A1S"),
        ]
    )
    pairs.update(
        [
            ("Pair-MBR", "Solo-A-MBR"),
            ("MoA-DomainRoute", "MoA"),
            ("A1S", "Engine-Top1"),
            ("A1-equal", "Engine-Top1"),
            ("Engine-Top1", "cross64Top1"),
        ]
    )
    canonical = {}
    for a, b in sorted(pairs):
        key = frozenset((a, b))
        if key not in canonical or a == "FB-Whole-MBR":
            canonical[key] = (a, b)
    for d, label in (*DOMAINS, ("visual", "Visual pooled")):
        subset = [
            r for r in rows if (d == "general" or r["domain"] == d or d == "visual" and r["domain"] != "text")
        ]
        for arm in arms:
            if d == "visual" and arm not in ("DirectVLM", "ZeroShotJSON", "HardDomain", "FB-Whole-MBR"):
                continue
            ms = [r["metrics"][arm] for r in subset if arm in r["metrics"]]
            if not ms:
                continue
            tp, fp, fn = (sum(m[j] for m in ms) for j in ("tp", "fp", "fn"))
            counts = {
                k: float(np.mean([m[k] for m in ms]))
                for k in ("stemmed", "bert_f1", "format_pass", "semantic_pass")
            }
            reports.append(
                dict(
                    domain=label,
                    arm=arm,
                    **stats([m["rouge"] for m in ms], label + arm),
                    **counts,
                    tp=tp,
                    fp=fp,
                    fn=fn,
                    binary_f1=2 * tp / max(1, 2 * tp + fp + fn),
                )
            )
        for a, b in canonical.values():
            if d == "visual" and (
                a not in ("DirectVLM", "ZeroShotJSON", "HardDomain", "FB-Whole-MBR")
                or b not in ("DirectVLM", "ZeroShotJSON", "HardDomain", "FB-Whole-MBR")
            ):
                continue
            m = [r for r in subset if a in r["metrics"] and b in r["metrics"]]
            if not m:
                continue
            # General covers the full three-domain test. Visual-only comparisons
            # get their own pooled row and identical tests are counted once.
            if d == "general" and len(m) != len(subset):
                continue
            delta = [r["metrics"][a]["rouge"] - r["metrics"][b]["rouge"] for r in m]
            tests.append(
                dict(domain=label, a=a, b=b, **paired(delta, [r["group_id"] for r in m], f"{label}{a}{b}"))
            )
        if d == "visual":
            continue
        diagnostic[label] = {
            "n": len(subset),
            "four_oracle_pick": dict(Counter(r["oracle_selected"] for r in subset)),
            "four_oracle_tie_adjusted": {
                e: sum(1 / len(r["oracle_ties"]) for r in subset if e in r["oracle_ties"]) / len(subset)
                for e in EXPERTS
            },
            "fixed_pair_coverage": float(np.mean([r["fixed_pair_covered"] for r in subset])),
            "cross64_best_covered": float(np.mean([r["cross64_best_covered"] for r in subset])),
            "cross64_exact_pair": float(np.mean([r["cross64_pair_exact"] for r in subset])),
            "moa_distribution": dict(Counter(r["moa_router"] for r in subset)),
            "moa_oracle_distribution": {
                e: sum(1 / len(r["moa_oracle_ties"]) for r in subset if e in r["moa_oracle_ties"])
                / len(subset)
                for e in EXPERTS[:3]
            },
            "moa_oracle_hit": float(np.mean([r["moa_oracle_hit"] for r in subset])),
            "fb_synthetic_selected": float(
                np.mean([r["composition"]["synthetic_candidate_selected"] for r in subset])
            ),
            "fb_new_section_composition": float(
                np.mean([r["composition"]["newly_composed"] for r in subset])
            ),
            "fb_identical_to_one_expert": float(
                np.mean([r["composition"]["same_as_expert"] for r in subset])
            ),
            "fb_selected_pool_roles": dict(
                Counter(
                    "+".join(sorted({role for rs in r["composition"]["matching_roles"] for role in rs}))
                    or "new-section-composition"
                    for r in subset
                )
            ),
        }
        times = defaultdict(list)
        for r in subset:
            for k, v in r["times"].items():
                times[k].append(v)
        ledger[label] = {k: latency(v) for k, v in sorted(times.items())}
    for r in tests:
        names = {r["a"], r["b"]}
        if names & {"DirectVLM", "ZeroShotJSON"} or r["domain"] == "Visual pooled":
            r["family"] = "Vision"
        elif names & {"single", "specific", "tagged", "matched", "matched-last"}:
            r["family"] = "LoRA"
        else:
            r["family"] = "Routing"
    for family in sorted({r["family"] for r in tests}):
        group = [r for r in tests if r["family"] == family]
        holm(group)
        alt = [{"p": r["cluster_p"]} for r in group]
        holm(alt)
        for r, q in zip(group, alt):
            r["cluster_holm_p"] = q.get("holm_p")
    tests.sort(key=lambda r: r["family"])
    return reports, tests, diagnostic, ledger


def report(work, test, bert_path):
    refs = references("test")
    rows = assemble(work, test, refs)
    metrics(work, rows, refs, bert_path)
    scores, tests, diagnostic, ledger = summarise(rows)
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
        "diagnostics": diagnostic,
        "training": training,
        "inference": ledger,
        "matched_budget": budget,
    }
    atomic(work / "Results.json", result)
    atomic(work / "Predictions.json", rows)
    return result
