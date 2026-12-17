"""Compare fixed-expert routing rules on the same held-out samples as fusion."""

import argparse
import logging
import random
import sys
from collections import Counter
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from scripts.evaluation.experiments import exp10_weighted_output as ex

ALL_TYPES = ex.EXPERTS
logger = logging.getLogger(__name__)


def routing_summary(rows, scores):
    ids = [row["id"] for row in rows]
    if len(ids) != len(set(ids)) or set(ids) != set(scores):
        raise ValueError("Expected exactly one score vector per sample")
    if any(set(v) != set(ALL_TYPES) for v in scores.values()):
        raise ValueError("All four experts must score every sample")
    domain = {r["id"]: "flowchart" if r["domain"] == "uml" else r["domain"] for r in rows}
    groups = {d: [i for i in ids if domain[i] == d] for d in ALL_TYPES[:-1]}
    if not all(groups.values()) or sum(map(len, groups.values())) != len(ids):
        raise ValueError("Expected Text, Image and FlowChart test inputs")
    groups["general"] = ids

    def aggregate(values):
        by_domain = {d: mean(values[i] for i in group) for d, group in groups.items()}
        return dict(per_domain=by_domain, average=mean(by_domain.values()))

    oracle = {i: max(scores[i], key=scores[i].get) for i in ids}
    runs = []
    for seed in (42, 43, 44):
        rng = random.Random(seed)
        runs.append(dict(seed=seed, **aggregate({i: scores[i][rng.choice(ALL_TYPES)] for i in sorted(ids)})))
    hard = aggregate({i: scores[i][domain[i]] for i in ids})
    best = aggregate({i: max(scores[i].values()) for i in ids})
    strategies = {
        "Worst Routing": aggregate({i: min(scores[i].values()) for i in ids}),
        "Hard Routing": hard,
        "Oracle Routing": best,
        "General-Only": aggregate({i: scores[i]["general"] for i in ids}),
        "Random Routing": dict(runs=runs, average=mean(r["average"] for r in runs),
                               per_domain={d: mean(r["per_domain"][d] for r in runs) for d in groups}),
    }
    return dict(strategies=strategies, test_set_sizes={d: len(g) for d, g in groups.items()},
                oracle_selections={d: dict(Counter(oracle[i] for i in g)) for d, g in groups.items()},
                gap_analysis=dict(per_domain_gaps={d: best["per_domain"][d] - hard["per_domain"][d]
                                                   for d in groups}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=ROOT / "outputs/comparison/MLP")
    parser.add_argument("--base", type=Path, default=ex.BASE)
    parser.add_argument("--adapters", type=Path)
    parser.add_argument("--all", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--plots", action="store_true")
    parser.add_argument("--from-cache", action="store_true")
    parser.add_argument("--test-mode", action="store_true")
    parser.set_defaults(device="cuda", precision="fp16", max_prompt_tokens=4096,
                        max_new_tokens=512, batch_size=1)
    args = parser.parse_args()
    args.adapters = args.adapters or args.work.parent / "Adapters"
    manifest, splits = ex.load_manifest(args.work / "Manifest.json")
    if manifest["purpose"] != "evaluation" and not args.test_mode:
        parser.error("Full evaluation requires a held-out manifest")
    rows = splits["test"]
    refs = ex.load_references(args.work / "TestReferences.json", rows)
    out = args.work / ("RoutingSmoke" if args.test_mode else "Routing")
    if args.test_mode:
        rows = [r for d in ex.DOMAINS for r in [x for x in rows if x["domain"] == d][:3]]
    fit = ex.read_json(args.work / "Fit.json")
    identity = dict(manifest=ex.digest(manifest), fit=ex.digest(fit), references=ex.digest(refs))
    if args.from_cache:
        cache = ex.read_json(out / "ExpertScores.json")
        if cache["identity"] != identity:
            raise ValueError("Routing cache is from another run")
        scores = cache["scores"]
    else:
        prompts = ex.build_prompts(splits)
        binding = ex.make_binding(args, manifest, prompts)
        if binding != fit["binding"]:
            raise ValueError("Expert assets or prompts differ from the router fit")
        decoder = ex.load_decoder(args)
        score = ex.quality_scorer()
        scores = {r["id"]: {} for r in rows}
        for expert in ALL_TYPES:
            outputs = ex.run_generation(args, decoder, rows, prompts, ex.single(expert, rows),
                                        "routing_" + expert, [binding, ex.environment(args)])
            for item in outputs:
                i = item["id"]
                scores[i][expert] = score(refs[i], item["text"])
        ex.write_json(out / "ExpertScores.json", dict(identity=identity, scores=scores))
    report = routing_summary(rows, scores)
    ex.write_json(out / "Results.json", report)
    if args.plots:
        global plt, np, sns, PLOT_DIR
        import matplotlib.pyplot as plt
        import numpy as np
        import seaborn as sns
        PLOT_DIR = out
        _plot_oracle_heatmap(report["oracle_selections"])
        _plot_per_domain_comparison(report["strategies"])
        _plot_general_oracle_distribution(report["oracle_selections"])
        _plot_gap_analysis(report["gap_analysis"])
        _plot_random_variance(report["strategies"]["Random Routing"])


def _plot_oracle_heatmap(oracle_selections):
    """图2: 4x4 Oracle选择热力图"""
    fig, ax = plt.subplots(figsize=(8, 6))

    matrix = np.zeros((4, 4))
    for d_idx, domain in enumerate(ALL_TYPES):
        selections = oracle_selections.get(domain, {})
        total = sum(selections.values()) if selections else 1
        for e_idx, expert in enumerate(ALL_TYPES):
            count = selections.get(expert, 0)
            matrix[d_idx][e_idx] = count / total * 100 if total > 0 else 0

    sns.heatmap(
        matrix, annot=True, fmt='.1f', cmap='YlOrRd',
        xticklabels=[f'{t}_expert' for t in ALL_TYPES],
        yticklabels=[f'{t}_test' for t in ALL_TYPES],
        ax=ax, vmin=0, vmax=100,
        cbar_kws={'label': 'Oracle Selection Rate (%)'}
    )
    ax.set_title('Oracle Expert Selection Heatmap', fontsize=14)
    ax.set_xlabel('Expert Used', fontsize=12)
    ax.set_ylabel('Test Domain', fontsize=12)

    plt.tight_layout()
    plt.savefig(PLOT_DIR / 'oracle_selection_heatmap.png', dpi=150, bbox_inches='tight')
    plt.close()
    logger.info("  [2/8] oracle_selection_heatmap.png")


def _plot_per_domain_comparison(strategies):
    """图3: 分域柱状图"""
    fig, ax = plt.subplots(figsize=(12, 6))

    strategy_names = ['Worst Routing', 'Random Routing', 'Hard Routing',
                      'General-Only', 'Oracle Routing']
    colors = ['#e74c3c', '#f39c12', '#3498db', '#95a5a6', '#2ecc71']

    x = np.arange(len(ALL_TYPES))
    width = 0.15
    offsets = np.arange(len(strategy_names)) - len(strategy_names) / 2 + 0.5

    for i, (name, color) in enumerate(zip(strategy_names, colors)):
        s = strategies.get(name, {})
        per_domain = s.get('per_domain', {})
        vals = [per_domain.get(d, 0) for d in ALL_TYPES]
        ax.bar(x + offsets[i] * width, vals, width, label=name, color=color, edgecolor='white')

    ax.set_xticks(x)
    ax.set_xticklabels([f'{t.capitalize()}' for t in ALL_TYPES], fontsize=11)
    ax.set_ylabel('ROUGE-L', fontsize=12)
    ax.set_title('Per-Domain Routing Strategy Comparison', fontsize=14)
    ax.legend(loc='upper right', fontsize=9)
    ax.set_ylim(0, 1.0)

    plt.tight_layout()
    plt.savefig(PLOT_DIR / 'per_domain_strategy_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()
    logger.info("  [3/8] per_domain_strategy_comparison.png")


def _plot_general_oracle_distribution(oracle_selections):
    """图4: General域Oracle选择分布饼图"""
    fig, ax = plt.subplots(figsize=(8, 6))

    general_sel = oracle_selections.get('general', {})
    if not general_sel:
        ax.text(0.5, 0.5, 'No Data', ha='center', va='center', fontsize=16)
        ax.set_title('General Domain: Oracle Expert Selection', fontsize=14)
    else:
        labels = [f'{k}' for k in general_sel.keys()]
        sizes = list(general_sel.values())
        colors = ['#3498db', '#e74c3c', '#2ecc71', '#f39c12'][:len(labels)]

        wedges, texts, autotexts = ax.pie(
            sizes, labels=labels, autopct='%1.1f%%', colors=colors,
            startangle=90, pctdistance=0.85
        )
        for t in autotexts:
            t.set_fontsize(10)
        ax.set_title('General Domain: Oracle Expert Selection Distribution', fontsize=14)

    plt.tight_layout()
    plt.savefig(PLOT_DIR / 'general_domain_oracle_distribution.png', dpi=150, bbox_inches='tight')
    plt.close()
    logger.info("  [4/8] general_domain_oracle_distribution.png")


def _plot_gap_analysis(gap_analysis):
    """图5: Oracle-Hard差距分析"""
    fig, ax = plt.subplots(figsize=(8, 5))

    per_domain_gaps = gap_analysis.get('per_domain_gaps', {})
    domains = list(per_domain_gaps.keys())
    gaps = [per_domain_gaps[d] * 100 for d in domains]

    colors = ['#e74c3c' if g < 0 else '#2ecc71' for g in gaps]
    bars = ax.bar(domains, gaps, color=colors, edgecolor='white', width=0.6)

    for bar, val in zip(bars, gaps):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                f'{val:.2f}%', ha='center', va='bottom', fontsize=10)

    ax.set_ylabel('ROUGE-L Gap (%)', fontsize=12)
    ax.set_title('Oracle - Hard Routing Gap by Domain', fontsize=14)
    ax.axhline(y=0, color='gray', linestyle='--', linewidth=0.8)
    ax.set_xticklabels([d.capitalize() for d in domains], fontsize=11)

    plt.tight_layout()
    plt.savefig(PLOT_DIR / 'routing_gap_analysis.png', dpi=150, bbox_inches='tight')
    plt.close()
    logger.info("  [5/8] routing_gap_analysis.png")


def _plot_random_variance(random_data):
    """图6: Random路由方差分析"""
    fig, ax = plt.subplots(figsize=(8, 5))

    runs = random_data.get('runs', [])
    if not runs:
        ax.text(0.5, 0.5, 'No Data', ha='center', va='center', fontsize=16)
    else:
        for run in runs:
            seed = run['seed']
            per_domain = run.get('per_domain', {})
            domains = list(per_domain.keys())
            vals = [per_domain[d] for d in domains]
            ax.plot(domains, vals, 'o-', label=f'seed={seed}', markersize=6)

        # 均值线
        mean_per_domain = {}
        for d in ALL_TYPES:
            d_vals = [r['per_domain'].get(d, 0) for r in runs]
            mean_per_domain[d] = np.mean(d_vals)
        ax.plot(list(mean_per_domain.keys()), list(mean_per_domain.values()),
                's--', color='black', label='Mean', markersize=8, linewidth=2)

        ax.set_ylabel('ROUGE-L', fontsize=12)
        ax.set_title('Random Routing Variance (3 Seeds)', fontsize=14)
        ax.legend(fontsize=10)
        ax.set_xticklabels([d.capitalize() for d in ALL_TYPES], fontsize=11)

    plt.tight_layout()
    plt.savefig(PLOT_DIR / 'random_routing_variance.png', dpi=150, bbox_inches='tight')
    plt.close()
    logger.info("  [6/8] random_routing_variance.png")




if __name__ == "__main__":
    main()
