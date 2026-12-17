#!/usr/bin/env python3
"""
Experiment 3: MoE Architecture Validation

Validate the value of expert specialization by comparing:
  1. MoE-4: MLP Top-2 plus a separate hard-routing matrix
  2. MoE-3: Mask General before selecting the Top-2 experts
  3. Single-model (lora_single): All inputs through one unified model

Cross-domain analysis: evaluate each specialized expert on OTHER domains' test
sets to show that specialization matters (3x3 matrix).

Output: outputs/evaluations/experiments/exp3_moe_architecture/
"""

import sys
import traceback
import argparse
from datetime import datetime
from pathlib import Path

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
    GeneralDatasetLoader, split_dataset_for_expert
)
from src.baselines.inference_utils import (
    save_predictions_cache, load_predictions_cache,
    compute_all_metrics, save_experiment_results,
)
from src.utils.logger import get_logger

logger = get_logger('experiments.exp3')

path_cfg = get_path_config()
CACHE_DIR = path_cfg.OUTPUTS_DIR / 'inference_cache'
EXP_DIR = path_cfg.OUTPUTS_DIR / 'evaluations' / 'experiments' / 'exp3_moe_architecture'

SPECIALIZED_TYPES = ['text', 'image', 'flowchart']


def _get_expert(expert_type, lora_path=None):
    from src.experts import TextExpert, ImageExpert, FlowChartExpert, GeneralExpert
    cls = {'text': TextExpert, 'image': ImageExpert,
           'flowchart': FlowChartExpert, 'general': GeneralExpert}[expert_type]
    return cls(lora_path=lora_path, use_4bit=False)


def _load_test_data(expert_type):
    if expert_type == 'text':
        data = TextDatasetLoader().load_csv_files()
    elif expert_type == 'image':
        data = ImageDatasetLoader().load_csv_file()
    elif expert_type == 'flowchart':
        data = FlowChartDatasetLoader().load_csv_file()
    else:
        data = GeneralDatasetLoader(use_domain_templates=True).load_all_data()
    _, _, test_data = split_dataset_for_expert(data, expert_type)
    return test_data


def _run_or_load(cache_subdir, filename, run_fn, args):
    """从缓存加载或执行推理。"""
    cached = load_predictions_cache(cache_subdir, filename)
    if cached and not args.force_regenerate:
        logger.info(f'缓存命中: {cache_subdir.name}/{filename}')
        return cached
    return run_fn()


def run_matched_expert(expert_type, test_data, args):
    """运行与其领域匹配的专家（MoE-4对角线）。"""
    cache_subdir = CACHE_DIR / 'lora_moe'
    filename = f'{expert_type}_predictions.json'

    def _run():
        expert = _get_expert(expert_type)
        if not expert.load_model():
            return None
        inputs = [d['input'] for d in (test_data[:10] if args.test_mode else test_data)]
        refs = [d['output'] for d in (test_data[:10] if args.test_mode else test_data)]
        try:
            preds = expert.batch_generate_instruction(inputs, batch_size=4)
        finally:
            expert.unload_model()
        samples = [
            {'index': i, 'input': inp, 'prediction': p, 'reference': r}
            for i, (inp, p, r) in enumerate(zip(inputs, preds, refs))
        ]
        save_predictions_cache(samples, 'lora_moe', expert_type, {}, cache_subdir, filename)
        return load_predictions_cache(cache_subdir, filename)

    return _run_or_load(cache_subdir, filename, _run, args)


def run_cross_domain(expert_type, eval_domain, test_data, args):
    """使用expert_type训练的专家评估eval_domain领域的测试数据。"""
    cache_subdir = CACHE_DIR / 'exp3_cross_domain'
    filename = f'{expert_type}_expert_on_{eval_domain}_predictions.json'

    def _run():
        expert = _get_expert(expert_type)
        if not expert.load_model():
            return None
        inputs = [d['input'] for d in (test_data[:10] if args.test_mode else test_data)]
        refs = [d['output'] for d in (test_data[:10] if args.test_mode else test_data)]
        try:
            preds = expert.batch_generate_instruction(inputs, batch_size=4)
        except Exception as e:
            logger.error(f'跨域评估 {expert_type}->>{eval_domain}: {e}')
            preds = [''] * len(inputs)
        finally:
            expert.unload_model()
        samples = [
            {'index': i, 'input': inp, 'prediction': p, 'reference': r}
            for i, (inp, p, r) in enumerate(zip(inputs, preds, refs))
        ]
        save_predictions_cache(
            samples, 'cross_domain', eval_domain,
            {'expert': expert_type, 'eval_domain': eval_domain},
            cache_subdir, filename
        )
        return load_predictions_cache(cache_subdir, filename)

    return _run_or_load(cache_subdir, filename, _run, args)


def compare_expert_pools(rows, args, use_bertscore):
    from src.experiments.ensemble import Ensemble

    if args.test_mode:
        rows = rows[:10]
    if not rows:
        raise ValueError('General test partition is empty')
    inputs = [row['input'] for row in rows]
    domains = [row['domain'] for row in rows]
    refs = [row['output'] for row in rows]
    model = Ensemble(args)
    scores = {}
    try:
        for size in (3, 4):
            preds = model.batch_generate_instruction(inputs, domains=domains, include_general=size == 4)
            samples = [dict(index=i, row_id=row['row_id'], input=row['input'], prediction=pred,
                            reference=row['output']) for i, (row, pred) in enumerate(zip(rows, preds, strict=True))]
            name = f'Multi-Expert-{size}'
            save_predictions_cache(samples, name, 'general', {'router': str(args.router_checkpoint)},
                                   CACHE_DIR / 'exp3_top2' / name,
                                   'general_smoke.json' if args.test_mode else 'general_predictions.json')
            metrics = compute_all_metrics(preds, refs, use_bertscore=use_bertscore)
            scores[name] = dict(rougeL=metrics['generation_quality']['rougeL'],
                                f1=metrics['binary_classification']['f1_score'], n=len(rows))
    finally:
        model.unload_model()
    return scores


def run_single_model(expert_type, test_data, args):
    """在给定专家类型的测试数据上运行lora_single统一模型。"""
    cache_subdir = CACHE_DIR / 'lora_single'
    filename = f'{expert_type}_predictions.json'

    def _run():
        expert = _get_expert(expert_type, lora_path=str(path_cfg.LORA_SINGLE_CKPT))
        if not expert.load_model():
            return None
        inputs = [d['input'] for d in (test_data[:10] if args.test_mode else test_data)]
        refs = [d['output'] for d in (test_data[:10] if args.test_mode else test_data)]
        try:
            preds = expert.batch_generate_instruction(inputs, batch_size=4)
        finally:
            expert.unload_model()
        samples = [
            {'index': i, 'input': inp, 'prediction': p, 'reference': r}
            for i, (inp, p, r) in enumerate(zip(inputs, preds, refs))
        ]
        save_predictions_cache(samples, 'lora_single', expert_type, {}, cache_subdir, filename)
        return load_predictions_cache(cache_subdir, filename)

    return _run_or_load(cache_subdir, filename, _run, args)


def _metrics_from_cache(cached, use_bertscore=True):
    if cached is None:
        return {}
    preds = [s['prediction'] for s in cached['samples']]
    refs = [s['reference'] for s in cached['samples']]
    return compute_all_metrics(preds, refs, use_bertscore=use_bertscore)


def _is_full_run_cache(cache_subdir, filename):
    """Return True if a non-test-mode cache file exists for this combination."""
    import json as _json
    filepath = Path(cache_subdir) / filename
    if not filepath.exists():
        return False
    try:
        raw = _json.loads(filepath.read_text(encoding='utf-8'))
        return not (
            raw.get('test_mode', False)
            or raw.get('metadata', {}).get('test_mode', False)
        )
    except Exception:
        return False


def plot_cross_domain_heatmap(cross_domain_rougeL, exp_dir):
    plots_dir = exp_dir / 'plots'
    plots_dir.mkdir(parents=True, exist_ok=True)

    domains = SPECIALIZED_TYPES
    matrix = np.zeros((len(domains), len(domains)))
    for i, expert in enumerate(domains):
        for j, eval_dom in enumerate(domains):
            key = f'{expert}_on_{eval_dom}'
            matrix[i, j] = cross_domain_rougeL.get(key, 0)

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(matrix, vmin=0, vmax=1, cmap='YlOrRd')
    plt.colorbar(im, ax=ax, label='ROUGE-L')
    ax.set_xticks(range(len(domains)))
    ax.set_yticks(range(len(domains)))
    ax.set_xticklabels([d.capitalize() for d in domains])
    ax.set_yticklabels([d.capitalize() for d in domains])
    ax.set_xlabel('Evaluation Domain')
    ax.set_ylabel('Expert Type')
    ax.set_title('Exp3: Cross-Domain ROUGE-L Heatmap (Expert x Eval Domain)')
    for i in range(len(domains)):
        for j in range(len(domains)):
            ax.text(j, i, f'{matrix[i, j]:.3f}', ha='center', va='center', fontsize=10)
    plt.tight_layout()
    path = plots_dir / 'cross_domain_heatmap.png'
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    logger.info(f'热图已保存: {path}')


def plot_architecture_comparison(arch_scores, exp_dir):
    plots_dir = exp_dir / 'plots'
    plots_dir.mkdir(parents=True, exist_ok=True)

    configs = list(arch_scores.keys())
    rougeL_vals = [arch_scores[c].get('rougeL', 0) for c in configs]
    f1_vals = [arch_scores[c].get('f1', 0) for c in configs]

    x = np.arange(len(configs))
    width = 0.35
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x - width / 2, rougeL_vals, width, label='ROUGE-L')
    ax.bar(x + width / 2, f1_vals, width, label='F1 Score')
    ax.set_xticks(x)
    ax.set_xticklabels(configs)
    ax.set_ylabel('Score')
    ax.set_title('Exp3: MoE-4 vs MoE-3 vs Single Model')
    ax.legend()
    ax.set_ylim(0, 1.0)
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    path = plots_dir / 'architecture_comparison.png'
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    logger.info(f'架构对比图已保存: {path}')


def run(args):
    logger.info('=' * 80)
    logger.info('实验3: MoE架构验证')
    logger.info('=' * 80)

    results = {
        'experiment': 'exp3_moe_architecture_validation',
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'test_mode': args.test_mode,
        'matched_expert': {},
        'cross_domain': {},
        'single_model': {},
        'architecture_comparison': {},
    }

    # 加载所有专项领域的测试数据，以及General测试数据（用于MoE-3对比）
    test_datasets = {}
    for et in SPECIALIZED_TYPES + ['general']:
        try:
            test_datasets[et] = _load_test_data(et)
            logger.info(f'{et} 测试集: {len(test_datasets[et])} 个样本')
        except Exception as e:
            logger.error(f'加载 {et} 数据失败: {e}')

    use_bertscore = not getattr(args, 'no_bertscore', False)

    # 1. 匹配专家（Multi-Expert-4 对角线）
    logger.info('\n--- Multi-Expert-4: 匹配专家 ---')
    matched_rougeL = {}
    matched_f1 = {}
    for et in SPECIALIZED_TYPES:
        if et not in test_datasets:
            continue
        if getattr(args, 'only_missing', False) and _is_full_run_cache(
                CACHE_DIR / 'lora_moe', f'{et}_predictions.json'):
            logger.info(f'--only-missing: 跳过 {et} 匹配专家（缓存已存在）')
            continue
        try:
            cached = run_matched_expert(et, test_datasets[et], args)
            m = _metrics_from_cache(cached, use_bertscore=use_bertscore)
            q = m.get('generation_quality', {})
            b = m.get('binary_classification', {})
            results['matched_expert'][et] = {
                'n_samples': len(cached['samples']) if cached else 0,
                'generation_quality': q,
                'binary_classification': b,
            }
            matched_rougeL[et] = q.get('rougeL', 0)
            matched_f1[et] = b.get('f1_score', 0)
            logger.info(f'匹配 {et}: ROUGE-L={q.get("rougeL", 0):.4f}')
        except Exception as e:
            logger.error(f'匹配 {et} 失败: {e}')

    # 2. 跨域评估: expert_i在domain_j上（3x3矩阵，跳过对角线）
    logger.info('\n--- 跨域分析 ---')
    cross_domain_rougeL = {}
    for expert_type in SPECIALIZED_TYPES:
        for eval_domain in SPECIALIZED_TYPES:
            if expert_type == eval_domain:
                key = f'{expert_type}_on_{eval_domain}'
                cross_domain_rougeL[key] = matched_rougeL.get(expert_type, 0)
                continue
            if eval_domain not in test_datasets:
                continue
            cd_filename = f'{expert_type}_expert_on_{eval_domain}_predictions.json'
            if getattr(args, 'only_missing', False) and _is_full_run_cache(
                    CACHE_DIR / 'exp3_cross_domain', cd_filename):
                logger.info(f'--only-missing: 跳过跨域 {expert_type}->>{eval_domain}（缓存已存在）')
                continue
            try:
                cached = run_cross_domain(expert_type, eval_domain, test_datasets[eval_domain], args)
                m = _metrics_from_cache(cached, use_bertscore=use_bertscore)
                q = m.get('generation_quality', {})
                key = f'{expert_type}_on_{eval_domain}'
                cross_domain_rougeL[key] = q.get('rougeL', 0)
                results['cross_domain'][key] = {
                    'n_samples': len(cached['samples']) if cached else 0,
                    'generation_quality': q,
                }
                logger.info(f'跨域 {expert_type}->>{eval_domain}: ROUGE-L={q.get("rougeL", 0):.4f}')
            except Exception as e:
                logger.error(f'跨域 {expert_type}->>{eval_domain} 失败: {e}')

    arch_scores = compare_expert_pools(test_datasets['general'], args, use_bertscore)

    # 4. 单模型（lora_single）在所有领域上的评估（含 General）
    logger.info('\n--- 单模型（lora_single）---')
    single_rougeL_list = []
    single_f1_list = []
    for et in SPECIALIZED_TYPES + ['general']:
        if et not in test_datasets:
            continue
        if getattr(args, 'only_missing', False) and _is_full_run_cache(
                CACHE_DIR / 'lora_single', f'{et}_predictions.json'):
            logger.info(f'--only-missing: 跳过单模型 {et}（缓存已存在）')
            continue
        try:
            cached = run_single_model(et, test_datasets[et], args)
            m = _metrics_from_cache(cached, use_bertscore=use_bertscore)
            q = m.get('generation_quality', {})
            b = m.get('binary_classification', {})
            results['single_model'][et] = {
                'n_samples': len(cached['samples']) if cached else 0,
                'generation_quality': q,
                'binary_classification': b,
            }
            single_rougeL_list.append(q.get('rougeL', 0))
            single_f1_list.append(b.get('f1_score', 0))
            logger.info(f'单模型 {et}: ROUGE-L={q.get("rougeL", 0):.4f}')
        except Exception as e:
            logger.error(f'单模型 {et} 失败: {e}')

    # Compare all systems on exactly the same General partition.
    general = results['single_model'].get('general')
    if general and general['n_samples'] == arch_scores['Multi-Expert-4']['n']:
        arch_scores['LoRA (Unified)'] = {
            'rougeL': general['generation_quality']['rougeL'],
            'f1': general['binary_classification']['f1_score'],
        }
    results['architecture_comparison'] = arch_scores

    routing_stats = {et: len(test_datasets.get(et, [])) for et in SPECIALIZED_TYPES + ['general']}
    routing_stats['total'] = routing_stats['general']
    results['routing_statistics'] = routing_stats

    EXP_DIR.mkdir(parents=True, exist_ok=True)
    save_experiment_results(results, EXP_DIR, 'results.json')

    try:
        plot_cross_domain_heatmap(cross_domain_rougeL, EXP_DIR)
        plot_architecture_comparison(arch_scores, EXP_DIR)
    except Exception as e:
        logger.warning(f'绘图失败: {e}')

    # 汇总
    logger.info('\n' + '=' * 80)
    logger.info('架构对比汇总')
    logger.info('=' * 80)
    logger.info(f'{"配置":<12} {"ROUGE-L":>10} {"F1":>10}')
    logger.info('-' * 34)
    for config, scores in arch_scores.items():
        logger.info(f'{config:<12} {scores["rougeL"]:>10.4f} {scores["f1"]:>10.4f}')
    logger.info(f'\n结果已保存至: {EXP_DIR}')


def main():
    parser = argparse.ArgumentParser(description='Exp3: MoE architecture validation')
    parser.add_argument('--force-regenerate', action='store_true')
    parser.add_argument('--from-cache', action='store_true')
    parser.add_argument('--no-bertscore', action='store_true')
    parser.add_argument('--test-mode', action='store_true')
    parser.add_argument('--only-missing', action='store_true',
                        help='Skip combinations that already have a full-run cache. '
                             'Test-mode caches are treated as missing and re-run automatically.')
    from src.experiments.ensemble import add_ensemble_args
    add_ensemble_args(parser)
    args = parser.parse_args()
    if args.from_cache:
        args.force_regenerate = False
    run(args)


if __name__ == '__main__':
    main()