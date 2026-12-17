"""Oracle, hard, random, general-only and worst routing comparisons."""
import sys
import gc
import argparse
import random as random_module
import traceback
from datetime import datetime
from pathlib import Path
from collections import defaultdict

project_root = Path(__file__).parent.parent.parent.parent
sys.path.insert(0, str(project_root))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

from config.settings import get_path_config
from src.training.data_loader import (
    TextDatasetLoader, ImageDatasetLoader, FlowChartDatasetLoader,
    GeneralDatasetLoader, split_dataset_for_expert,
)
from src.baselines.inference_utils import (
    save_predictions_cache, load_predictions_cache,
    compute_all_metrics, save_experiment_results,
)
from src.utils.logger import get_logger

logger = get_logger('experiments.exp9')

path_cfg = get_path_config()
CACHE_DIR = path_cfg.OUTPUTS_DIR / 'inference_cache'
EXP_DIR = path_cfg.OUTPUTS_DIR / 'evaluations' / 'experiments' / 'exp9_routing_strategy'
PLOT_DIR = EXP_DIR / 'plots'

ALL_TYPES = ['text', 'image', 'flowchart', 'general']
SPECIALIZED_TYPES = ['text', 'image', 'flowchart']


# ========== 工具函数 ==========

def _get_expert(expert_type, lora_path=None):
    """获取专家实例"""
    from src.experts import TextExpert, ImageExpert, FlowChartExpert, GeneralExpert
    cls = {
        'text': TextExpert, 'image': ImageExpert,
        'flowchart': FlowChartExpert, 'general': GeneralExpert
    }[expert_type]
    return cls(lora_path=lora_path, use_4bit=False)


def _load_test_data(expert_type):
    """加载指定类型的测试集"""
    if expert_type == 'text':
        data = TextDatasetLoader().load_csv_files()
    elif expert_type == 'image':
        data = ImageDatasetLoader().load_csv_file()
    elif expert_type == 'flowchart':
        data = FlowChartDatasetLoader().load_csv_file()
    else:
        data = GeneralDatasetLoader().load_all_data()
    _, _, test_data = split_dataset_for_expert(data, expert_type)
    return test_data


def _is_full_run_cache(cache_dir, filename):
    """检查缓存是否为完整运行（非test-mode）"""
    cached = load_predictions_cache(cache_dir, filename)
    if cached is None:
        return False
    n = cached.get('total_samples', 0)
    return n > 15


def _metrics_from_cache(cached, use_bertscore=True):
    """从缓存计算指标"""
    if cached is None:
        return {}
    samples = cached.get('samples', [])
    preds = [s.get('prediction', '') for s in samples]
    refs = [s.get('reference', '') for s in samples]
    return compute_all_metrics(preds, refs, use_bertscore=use_bertscore)


def _get_rougeL(metrics_dict):
    """从指标字典中提取ROUGE-L"""
    return metrics_dict.get('generation_quality', {}).get('rougeL', 0.0)


def _get_format_score(metrics_dict):
    """从指标字典中提取format_score"""
    return metrics_dict.get('format_metrics', {}).get('format_score', 0.0)


def _cleanup_gpu():
    """清理GPU显存"""
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


# ========== 缓存映射 ==========

def _get_cache_location(expert_type, eval_domain):
    """
    获取 expert_type 专家在 eval_domain 测试集上的缓存位置

    复用优先级:
    1. lora_moe/ - 匹配专家推理（exp2产物）
    2. exp3_cross_domain/ - 跨域推理（exp3产物）
    3. exp3_moe3_general_via_text/ - MoE-3退化路由（exp3产物）
    4. exp9_oracle/ - 本实验新增推理

    Returns:
        (cache_dir, filename): 缓存目录和文件名
    """
    if expert_type == eval_domain:
        # 匹配专家：复用 lora_moe 缓存
        return CACHE_DIR / 'lora_moe', f'{eval_domain}_predictions.json'

    if expert_type == 'text' and eval_domain == 'general':
        # text专家处理general：复用 exp3 MoE-3缓存
        return CACHE_DIR / 'exp3_moe3_general_via_text', 'general_via_text_predictions.json'

    if expert_type in SPECIALIZED_TYPES and eval_domain in SPECIALIZED_TYPES:
        # 跨域（专项域之间）：复用 exp3 缓存
        return (CACHE_DIR / 'exp3_cross_domain',
                f'{expert_type}_expert_on_{eval_domain}_predictions.json')

    # 其他情况：需要新增推理，存入 exp9_oracle
    return (CACHE_DIR / 'exp9_oracle',
            f'{expert_type}_expert_on_{eval_domain}_predictions.json')


# ========== Phase 1: Oracle上下界分析 ==========

def _run_single_inference(expert_type, eval_domain, test_data, args):
    """
    运行单个 expert-domain 推理组合

    Args:
        expert_type: 专家类型
        eval_domain: 评估域
        test_data: 测试数据
        args: 命令行参数

    Returns:
        缓存数据字典，或None
    """
    cache_dir, filename = _get_cache_location(expert_type, eval_domain)

    # 尝试加载缓存
    cached = load_predictions_cache(cache_dir, filename)
    if cached and not args.force_regenerate:
        n = cached.get('total_samples', 0)
        if n > 15 or args.test_mode:
            logger.info(f"缓存命中: {expert_type}->{eval_domain} ({n}条)")
            return cached

    # 需要新推理
    logger.info(f"执行推理: {expert_type}->{eval_domain}")
    expert = _get_expert(expert_type)
    if not expert.load_model():
        logger.error(f"加载 {expert_type} 专家失败")
        return None

    data_subset = test_data[:10] if args.test_mode else test_data
    inputs = [d['input'] for d in data_subset]
    refs = [d['output'] for d in data_subset]

    try:
        preds = expert.batch_generate_instruction(inputs, batch_size=4)
    except Exception as e:
        logger.error(f"推理失败 {expert_type}->{eval_domain}: {e}")
        preds = [''] * len(inputs)
    finally:
        expert.unload_model()
        _cleanup_gpu()

    samples = [
        {'index': i, 'input': inp, 'prediction': p, 'reference': r}
        for i, (inp, p, r) in enumerate(zip(inputs, preds, refs))
    ]

    save_predictions_cache(
        samples, 'exp9_oracle', eval_domain,
        {'expert': expert_type, 'eval_domain': eval_domain,
         'purpose': 'oracle_label_construction'},
        cache_dir, filename
    )
    return load_predictions_cache(cache_dir, filename)


def run_phase1(args):
    """
    Phase 1: Oracle上下界分析

    构建 4专家 x 4域 = 16 组推理结果，然后计算5种路由策略的得分。

    Returns:
        Dict: Phase 1结果
    """
    logger.info("=" * 80)
    logger.info("Phase 1: Oracle上下界分析")
    logger.info("=" * 80)

    # 加载所有测试集
    logger.info("加载测试集...")
    test_datasets = {}
    for et in ALL_TYPES:
        try:
            test_datasets[et] = _load_test_data(et)
            logger.info(f"  {et}: {len(test_datasets[et])} 条")
        except Exception as e:
            logger.error(f"  加载 {et} 测试集失败: {e}")

    # --- 步骤1: 收集/补充16组推理 ---
    logger.info("\n--- 步骤1: 收集16组推理结果 ---")

    # all_caches[expert_type][eval_domain] = cached_data
    all_caches = {}
    new_inference_count = 0
    reused_count = 0

    for expert_type in ALL_TYPES:
        all_caches[expert_type] = {}
        for eval_domain in ALL_TYPES:
            if eval_domain not in test_datasets:
                continue

            cache_dir, filename = _get_cache_location(expert_type, eval_domain)
            cached = load_predictions_cache(cache_dir, filename)

            if cached and not args.force_regenerate and (
                cached.get('total_samples', 0) > 15 or args.test_mode
            ):
                all_caches[expert_type][eval_domain] = cached
                reused_count += 1
                logger.info(f"  [复用] {expert_type}->{eval_domain}: "
                          f"{cached.get('total_samples', 0)}条")
            else:
                # 需要新推理
                cached = _run_single_inference(
                    expert_type, eval_domain,
                    test_datasets[eval_domain], args
                )
                all_caches[expert_type][eval_domain] = cached
                new_inference_count += 1

    logger.info(f"\n推理统计: 复用={reused_count}, 新增={new_inference_count}, "
              f"总计={reused_count + new_inference_count}")

    # --- 步骤2: 计算每组的ROUGE-L ---
    logger.info("\n--- 步骤2: 计算指标 ---")

    # score_matrix[expert_type][eval_domain] = rougeL
    score_matrix = {}
    metrics_matrix = {}
    use_bs = not args.no_bertscore

    for expert_type in ALL_TYPES:
        score_matrix[expert_type] = {}
        metrics_matrix[expert_type] = {}
        for eval_domain in ALL_TYPES:
            cached = all_caches.get(expert_type, {}).get(eval_domain)
            if cached is None:
                score_matrix[expert_type][eval_domain] = 0.0
                continue
            m = _metrics_from_cache(cached, use_bertscore=use_bs)
            score_matrix[expert_type][eval_domain] = _get_rougeL(m)
            metrics_matrix[expert_type][eval_domain] = m
            logger.info(f"  {expert_type}->{eval_domain}: "
                      f"ROUGE-L={score_matrix[expert_type][eval_domain]:.4f}")

    # --- 步骤3: 计算5种路由策略得分 ---
    logger.info("\n--- 步骤3: 计算5种路由策略得分 ---")

    strategies = {}

    # 3a. Hard Routing（匹配专家，对角线）
    hard_scores = {}
    for domain in ALL_TYPES:
        hard_scores[domain] = score_matrix.get(domain, {}).get(domain, 0.0)
    hard_avg = np.mean(list(hard_scores.values())) if hard_scores else 0.0
    strategies['Hard Routing'] = {
        'per_domain': hard_scores,
        'average': float(hard_avg),
    }
    logger.info(f"Hard Routing: 平均ROUGE-L={hard_avg:.4f}")

    # 3b. Oracle Routing（每个样本选最优专家）
    oracle_scores = {}
    oracle_selections = {}  # domain -> {expert: count}
    for domain in ALL_TYPES:
        if domain not in test_datasets:
            continue
        n_samples = len(test_datasets[domain])
        if args.test_mode:
            n_samples = min(10, n_samples)

        # 需要逐样本比较每个专家的ROUGE-L
        domain_per_sample_best = []
        domain_selections = defaultdict(int)

        for sample_idx in range(n_samples):
            best_score = -1.0
            best_expert = domain  # 默认选匹配专家

            for expert_type in ALL_TYPES:
                cached = all_caches.get(expert_type, {}).get(domain)
                if cached is None:
                    continue
                samples = cached.get('samples', [])
                if sample_idx >= len(samples):
                    continue

                pred = samples[sample_idx].get('prediction', '')
                ref = samples[sample_idx].get('reference', '')

                if not pred or not pred.strip():
                    continue

                # 计算单样本ROUGE-L（轻量级，不用BERTScore）
                try:
                    from rouge_score import rouge_scorer
                    scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=False)
                    score = scorer.score(ref, pred)
                    rl = score['rougeL'].fmeasure
                except Exception:
                    rl = 0.0

                if rl > best_score:
                    best_score = rl
                    best_expert = expert_type

            domain_per_sample_best.append(best_score)
            domain_selections[best_expert] += 1

        oracle_scores[domain] = float(np.mean(domain_per_sample_best)) if domain_per_sample_best else 0.0
        oracle_selections[domain] = dict(domain_selections)

    oracle_avg = np.mean(list(oracle_scores.values())) if oracle_scores else 0.0
    strategies['Oracle Routing'] = {
        'per_domain': oracle_scores,
        'average': float(oracle_avg),
        'selections': oracle_selections,
    }
    logger.info(f"Oracle Routing: 平均ROUGE-L={oracle_avg:.4f}")

    # 3c. Worst Routing（每个样本选最差专家）
    worst_scores = {}
    for domain in ALL_TYPES:
        if domain not in test_datasets:
            continue
        n_samples = len(test_datasets[domain])
        if args.test_mode:
            n_samples = min(10, n_samples)

        domain_per_sample_worst = []
        for sample_idx in range(n_samples):
            worst_score = float('inf')
            has_valid = False

            for expert_type in ALL_TYPES:
                cached = all_caches.get(expert_type, {}).get(domain)
                if cached is None:
                    continue
                samples = cached.get('samples', [])
                if sample_idx >= len(samples):
                    continue

                pred = samples[sample_idx].get('prediction', '')
                ref = samples[sample_idx].get('reference', '')
                if not pred or not pred.strip():
                    continue

                try:
                    from rouge_score import rouge_scorer
                    scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=False)
                    score = scorer.score(ref, pred)
                    rl = score['rougeL'].fmeasure
                except Exception:
                    rl = 0.0

                if rl < worst_score:
                    worst_score = rl
                    has_valid = True

            domain_per_sample_worst.append(worst_score if has_valid else 0.0)

        worst_scores[domain] = float(np.mean(domain_per_sample_worst)) if domain_per_sample_worst else 0.0

    worst_avg = np.mean(list(worst_scores.values())) if worst_scores else 0.0
    strategies['Worst Routing'] = {
        'per_domain': worst_scores,
        'average': float(worst_avg),
    }
    logger.info(f"Worst Routing: 平均ROUGE-L={worst_avg:.4f}")

    # 3d. Random Routing（3次运行取均值）
    random_seeds = [42, 43, 44]
    random_runs = []

    for seed in random_seeds:
        random_module.seed(seed)
        run_scores = {}

        for domain in ALL_TYPES:
            if domain not in test_datasets:
                continue
            n_samples = len(test_datasets[domain])
            if args.test_mode:
                n_samples = min(10, n_samples)

            domain_per_sample = []
            for sample_idx in range(n_samples):
                # 随机选一个专家
                chosen_expert = random_module.choice(ALL_TYPES)
                cached = all_caches.get(chosen_expert, {}).get(domain)
                if cached is None:
                    domain_per_sample.append(0.0)
                    continue
                samples = cached.get('samples', [])
                if sample_idx >= len(samples):
                    domain_per_sample.append(0.0)
                    continue

                pred = samples[sample_idx].get('prediction', '')
                ref = samples[sample_idx].get('reference', '')
                if not pred or not pred.strip():
                    domain_per_sample.append(0.0)
                    continue

                try:
                    from rouge_score import rouge_scorer
                    scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=False)
                    score = scorer.score(ref, pred)
                    rl = score['rougeL'].fmeasure
                except Exception:
                    rl = 0.0
                domain_per_sample.append(rl)

            run_scores[domain] = float(np.mean(domain_per_sample)) if domain_per_sample else 0.0

        run_avg = float(np.mean(list(run_scores.values()))) if run_scores else 0.0
        random_runs.append({'seed': seed, 'per_domain': run_scores, 'average': run_avg})

    random_avgs = [r['average'] for r in random_runs]
    random_mean = float(np.mean(random_avgs))
    random_std = float(np.std(random_avgs))

    # 汇总各域均值
    random_per_domain = {}
    for domain in ALL_TYPES:
        domain_vals = [r['per_domain'].get(domain, 0.0) for r in random_runs]
        random_per_domain[domain] = float(np.mean(domain_vals))

    strategies['Random Routing'] = {
        'per_domain': random_per_domain,
        'average': random_mean,
        'std': random_std,
        'runs': random_runs,
    }
    logger.info(f"Random Routing: 平均ROUGE-L={random_mean:.4f} +/- {random_std:.4f}")

    # 3e. General-Only Routing（所有样本走General Expert）
    general_only_scores = {}
    for domain in ALL_TYPES:
        general_only_scores[domain] = score_matrix.get('general', {}).get(domain, 0.0)
    general_only_avg = np.mean(list(general_only_scores.values())) if general_only_scores else 0.0
    strategies['General-Only'] = {
        'per_domain': general_only_scores,
        'average': float(general_only_avg),
    }
    logger.info(f"General-Only: 平均ROUGE-L={general_only_avg:.4f}")

    # --- 步骤4: 决策点分析 ---
    gap = oracle_avg - hard_avg
    logger.info("\n" + "=" * 60)
    logger.info("Phase 1 决策点分析")
    logger.info("=" * 60)
    logger.info(f"Oracle ROUGE-L: {oracle_avg:.4f}")
    logger.info(f"Hard   ROUGE-L: {hard_avg:.4f}")
    logger.info(f"Gap (Oracle - Hard): {gap:.4f} ({gap*100:.2f}%)")

    # General域单独分析
    general_gap = oracle_scores.get('general', 0) - hard_scores.get('general', 0)
    logger.info(f"\nGeneral域 Oracle-Hard Gap: {general_gap:.4f} ({general_gap*100:.2f}%)")

    results = {
        'phase': 'phase1',
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'strategies': strategies,
        'score_matrix': score_matrix,
        'oracle_selections': oracle_selections,
        'gap_analysis': {
            'overall_gap': float(gap),
            'general_domain_gap': float(general_gap),
            'per_domain_gaps': {
                domain: float(oracle_scores.get(domain, 0) - hard_scores.get(domain, 0))
                for domain in ALL_TYPES
            },
        },
        'test_set_sizes': {et: len(test_datasets.get(et, [])) for et in ALL_TYPES},
    }

    # 保存Phase 1结果
    EXP_DIR.mkdir(parents=True, exist_ok=True)
    save_experiment_results(results, EXP_DIR, 'phase1_results.json')
    logger.info(f"\nPhase 1 结果已保存: {EXP_DIR / 'phase1_results.json'}")

    return results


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



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("test-mode", "no-bertscore", "force-regenerate", "all"):
        parser.add_argument("--" + flag, action="store_true")
    results = run_phase1(parser.parse_args())
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    strategies = results["strategies"]
    _plot_oracle_heatmap(results["oracle_selections"])
    _plot_per_domain_comparison(strategies)
    _plot_general_oracle_distribution(results["oracle_selections"])
    _plot_gap_analysis(results["gap_analysis"])
    _plot_random_variance(strategies.get("Random Routing", {}))


if __name__ == "__main__":
    main()
