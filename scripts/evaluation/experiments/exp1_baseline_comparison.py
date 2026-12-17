#!/usr/bin/env python3
"""
Experiment 1 (RQ1 / Table 2): Baseline Comparison

Compare retrieval/rule-based baselines and zero-shot LLMs against Multi-Expert LoRA
on the official Text test split (`datasets/splits.csv`).

Methods evaluated (Table 2):
  - Local baselines: BM25, LSA, Template Filling, Zero-Shot (Qwen3-8B), Multi-Expert LoRA
  - Optional API zero-shot baselines (`--include-api-baselines`, requires `OPENAI_API_KEY`):
    Zero-Shot (Gemini-3.0), Zero-Shot (GPT-5.3), Zero-Shot (DeepSeek-V3), Zero-Shot (Claude-4.5-sonnet)

Output: outputs/evaluations/experiments/exp1_baseline_comparison/
"""

import sys
import json
import argparse
import traceback
from datetime import datetime
from pathlib import Path

project_root = Path(__file__).parent.parent.parent.parent
sys.path.insert(0, str(project_root))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from config.settings import get_path_config
from src.training.data_loader import TextDatasetLoader, split_dataset_for_expert
from src.baselines.ir_methods import BM25Retriever, LSARetriever
from src.baselines.template_filling import TemplateFiller
from src.baselines.zero_shot import APIZeroShotGenerator, ZeroShotGenerator
from src.baselines.inference_utils import (
    save_predictions_cache,
    load_predictions_cache,
    compute_all_metrics,
    save_experiment_results,
)
from src.utils.logger import get_logger

logger = get_logger('experiments.exp1')

path_cfg = get_path_config()
CACHE_DIR = path_cfg.OUTPUTS_DIR / 'inference_cache' / 'exp1_grouped'
EXP_DIR = path_cfg.OUTPUTS_DIR / 'evaluations' / 'experiments' / 'exp1_baseline_comparison'

LOCAL_METHODS = ['bm25', 'lsa', 'template', 'zeroshot', 'lora_moe']
API_ZERO_SHOT_METHODS = list(APIZeroShotGenerator.MANUSCRIPT_API_MODELS.keys())
METHODS = LOCAL_METHODS + API_ZERO_SHOT_METHODS


def _make_samples(inputs, predictions, references):
    return [
        {'index': i, 'input': inp, 'prediction': pred, 'reference': ref}
        for i, (inp, pred, ref) in enumerate(zip(inputs, predictions, references))
    ]


def _is_full_run_cache(cache_dir, filename):
    """Return True if a non-test-mode cache file exists for this combination."""
    import json as _json
    filepath = Path(cache_dir) / filename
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


def run_bm25(train_data, test_data, args):
    cache_path = CACHE_DIR / 'baselines' / 'bm25_text_predictions.json'
    cached = load_predictions_cache(cache_path.parent, cache_path.name)
    if cached and not args.force_regenerate:
        logger.info('BM25: 从缓存加载')
        return cached

    logger.info('BM25: 构建索引并检索...')
    retriever = BM25Retriever()
    retriever.build_index(train_data)

    inputs = [d['input'] for d in test_data]
    references = [d['output'] for d in test_data]

    if args.test_mode:
        inputs, references = inputs[:10], references[:10]

    predictions = retriever.batch_retrieve(inputs)
    samples = _make_samples(inputs, predictions, references)
    save_predictions_cache(samples, 'bm25', 'text', {}, cache_path.parent, cache_path.name)
    return load_predictions_cache(cache_path.parent, cache_path.name)


def run_lsa(train_data, test_data, args):
    cache_path = CACHE_DIR / 'baselines' / 'lsa_text_predictions.json'
    cached = load_predictions_cache(cache_path.parent, cache_path.name)
    if cached and not args.force_regenerate:
        logger.info('LSA: 从缓存加载')
        return cached

    logger.info('LSA: 构建索引并检索...')
    retriever = LSARetriever(n_components=100)
    retriever.build_index(train_data)

    inputs = [d['input'] for d in test_data]
    references = [d['output'] for d in test_data]

    if args.test_mode:
        inputs, references = inputs[:10], references[:10]

    predictions = retriever.batch_retrieve(inputs)
    samples = _make_samples(inputs, predictions, references)
    save_predictions_cache(samples, 'lsa', 'text', {}, cache_path.parent, cache_path.name)
    return load_predictions_cache(cache_path.parent, cache_path.name)


def run_template(test_data, args):
    cache_path = CACHE_DIR / 'baselines' / 'template_text_predictions.json'
    cached = load_predictions_cache(cache_path.parent, cache_path.name)
    if cached and not args.force_regenerate:
        logger.info('模板填充: 从缓存加载')
        return cached

    logger.info('模板填充: 生成中...')
    filler = TemplateFiller()
    inputs = [d['input'] for d in test_data]
    references = [d['output'] for d in test_data]

    if args.test_mode:
        inputs, references = inputs[:10], references[:10]

    predictions = filler.batch_fill(inputs)
    samples = _make_samples(inputs, predictions, references)
    save_predictions_cache(samples, 'template', 'text', {}, cache_path.parent, cache_path.name)
    return load_predictions_cache(cache_path.parent, cache_path.name)


def run_zeroshot(test_data, args):
    cache_path = CACHE_DIR / 'baselines' / 'zeroshot_text_predictions.json'
    cached = load_predictions_cache(cache_path.parent, cache_path.name)
    if cached and not args.force_regenerate:
        logger.info('零样本: 从缓存加载')
        return cached

    logger.info('零样本: 加载模型并生成...')
    generator = ZeroShotGenerator(use_4bit=False)
    if not generator.load_model():
        logger.error('零样本模型加载失败')
        return None

    inputs = [d['input'] for d in test_data]
    references = [d['output'] for d in test_data]

    if args.test_mode:
        inputs, references = inputs[:10], references[:10]

    try:
        predictions = generator.batch_generate(inputs, input_type='text', n_shots=0)
    finally:
        generator.unload_model()

    samples = _make_samples(inputs, predictions, references)
    save_predictions_cache(samples, 'zero_shot', 'text', {}, cache_path.parent, cache_path.name)
    return load_predictions_cache(cache_path.parent, cache_path.name)


def run_lora_moe(test_data, args):
    cache_path = CACHE_DIR / 'lora_moe' / 'text_predictions.json'
    cached = load_predictions_cache(cache_path.parent, cache_path.name)
    if cached and not args.force_regenerate:
        logger.info('LoRA-MoE: 从缓存加载')
        return cached

    logger.info('LoRA-MoE: 加载文本专家并生成...')
    from src.experts import TextExpert

    inputs = [d['input'] for d in test_data]
    references = [d['output'] for d in test_data]

    if args.test_mode:
        inputs, references = inputs[:10], references[:10]

    expert = TextExpert(lora_path=None, use_4bit=False)
    if not expert.load_model():
        logger.error('LoRA-MoE文本专家加载失败')
        return None

    try:
        predictions = expert.batch_generate_instruction(inputs, batch_size=8)
    finally:
        expert.unload_model()

    samples = _make_samples(inputs, predictions, references)
    save_predictions_cache(samples, 'lora_moe', 'text', {}, cache_path.parent, cache_path.name)
    return load_predictions_cache(cache_path.parent, cache_path.name)


def plot_comparison(metrics_by_method, exp_dir, test_mode=False):
    plots_dir = exp_dir / 'plots'
    plots_dir.mkdir(parents=True, exist_ok=True)

    metric_keys = ['bleu', 'rougeL', 'meteor', 'f1_score']
    metric_labels = ['BLEU', 'ROUGE-L', 'METEOR', 'F1 Score']
    method_labels = {
        'bm25': 'BM25',
        'lsa': 'LSA',
        'template': 'Template',
        'zeroshot': 'Zero-Shot',
        'lora_moe': 'LoRA-MoE',
    }

    methods = [m for m in METHODS if m in metrics_by_method]
    if not methods:
        logger.warning('No metrics to plot')
        return

    x = np.arange(len(metric_keys))
    width = 0.15
    fig, ax = plt.subplots(figsize=(12, 6))

    for i, method in enumerate(methods):
        m = metrics_by_method[method]
        quality = m.get('generation_quality', {})
        binary = m.get('binary_classification', {})
        values = [
            quality.get('bleu', 0),
            quality.get('rougeL', 0),
            quality.get('meteor', 0),
            binary.get('f1_score', 0),
        ]
        offset = (i - len(methods) / 2) * width + width / 2
        ax.bar(x + offset, values, width, label=method_labels.get(method, method))

    ax.set_xlabel('Metric')
    ax.set_ylabel('Score')
    title = 'Exp1: Baseline Comparison (Text Expert)'
    if test_mode:
        title += ' [Test Mode]'
    ax.set_title(title)
    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels)
    ax.legend()
    ax.set_ylim(0, 1.0)
    ax.grid(axis='y', alpha=0.3)

    plot_path = plots_dir / 'comparison.png'
    plt.tight_layout()
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    logger.info(f'Plot saved: {plot_path}')


def run(args):
    logger.info('=' * 80)
    logger.info('实验1: 基线方法对比')
    logger.info('=' * 80)

    # 加载数据（严格使用官方固定划分表 datasets/splits.csv，确保 BM25/LSA 仅在训练集建索引且零泄露）
    logger.info('加载文本数据集...')
    loader = TextDatasetLoader()
    all_data = loader.load_csv_files()
    train_data, val_data, test_data = split_dataset_for_expert(all_data, 'text')
    split_mode = 'official_splits_csv'
    train_groups = {d['group_id'] for d in train_data}
    test_groups = {d['group_id'] for d in test_data}
    train_sources = {d['source_id'] for d in train_data}
    test_sources = {d['source_id'] for d in test_data}
    assert not (train_groups & test_groups), 'Leakage: train and test share group_id!'
    assert not (train_sources & test_sources), 'Leakage: train and test share source_id!'
    train_inputs = set(d['input'] for d in train_data)
    test_inputs = set(d['input'] for d in test_data)
    assert not (train_inputs & test_inputs), 'Leakage: train and test share exact input text!'
    logger.info(f'划分模式={split_mode}: 训练集={len(train_data)}({len(train_inputs)}组), '
                f'验证集={len(val_data)}, 测试集={len(test_data)}({len(test_inputs)}组), '
                f'输入重叠={len(train_inputs & test_inputs)}')

    results = {
        'experiment': 'exp1_baseline_comparison',
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'test_mode': args.test_mode,
        'test_samples': len(test_data) if not args.test_mode else 10,
        'methods': {},
    }

    method_runners = {
        'bm25': lambda: run_bm25(train_data, test_data, args),
        'lsa': lambda: run_lsa(train_data, test_data, args),
        'template': lambda: run_template(test_data, args),
        'zeroshot': lambda: run_zeroshot(test_data, args),
        'lora_moe': lambda: run_lora_moe(test_data, args),
    }

    method_cache_paths = {
        'bm25':     (CACHE_DIR / 'baselines', 'bm25_text_predictions.json'),
        'lsa':      (CACHE_DIR / 'baselines', 'lsa_text_predictions.json'),
        'template': (CACHE_DIR / 'baselines', 'template_text_predictions.json'),
        'zeroshot': (CACHE_DIR / 'baselines', 'zeroshot_text_predictions.json'),
        'lora_moe': (CACHE_DIR / 'lora_moe',  'text_predictions.json'),
    }

    if getattr(args, 'include_api_baselines', False):
        def _make_api_runner(method_key, model_id):
            def _run_api():
                cache_path = CACHE_DIR / 'baselines' / f'{method_key}_text_predictions.json'
                cached = load_predictions_cache(cache_path.parent, cache_path.name)
                if cached and not args.force_regenerate:
                    logger.info(f'{method_key}: 从缓存加载')
                    return cached
                inputs = [d['input'] for d in test_data]
                references = [d['output'] for d in test_data]
                if args.test_mode:
                    inputs, references = inputs[:10], references[:10]
                gen = APIZeroShotGenerator(model_id)
                preds = gen.batch_generate(inputs, input_type='text', dry_run=getattr(args, 'dry_run', False))
                samples = _make_samples(inputs, preds, references)
                save_predictions_cache(samples, method_key, 'text', {'model': model_id}, cache_path.parent, cache_path.name)
                return load_predictions_cache(cache_path.parent, cache_path.name)
            return _run_api

        for m_key, m_id in APIZeroShotGenerator.MANUSCRIPT_API_MODELS.items():
            method_runners[m_key] = _make_api_runner(m_key, m_id)
            method_cache_paths[m_key] = (CACHE_DIR / 'baselines', f'{m_key}_text_predictions.json')

    metrics_by_method = {}

    for method, runner in method_runners.items():
        logger.info(f'\n--- 执行方法: {method} ---')
        if getattr(args, 'only_missing', False):
            cache_dir_m, cache_file_m = method_cache_paths[method]
            if _is_full_run_cache(cache_dir_m, cache_file_m):
                logger.info(f'{method}: cache exists, skipping (--only-missing)')
                continue
        try:
            cached = runner()
            if cached is None:
                logger.warning(f'{method}: 已跳过（推理失败）')
                continue

            samples = cached.get('samples', [])
            predictions = [s['prediction'] for s in samples]
            references = [s['reference'] for s in samples]

            logger.info(f'正在为 {method} 计算评估指标（共{len(predictions)}个样本）...')
            m = compute_all_metrics(predictions, references, use_bertscore=not args.no_bertscore)
            metrics_by_method[method] = m

            results['methods'][method] = {
                'n_samples': len(predictions),
                'generation_quality': m.get('generation_quality', {}),
                'format_metrics': m.get('format_metrics', {}),
                'binary_classification': m.get('binary_classification', {}),
            }

            quality = m.get('generation_quality', {})
            binary = m.get('binary_classification', {})
            logger.info(
                f'{method}: BLEU={quality.get("bleu", 0):.4f} '
                f'ROUGE-L={quality.get("rougeL", 0):.4f} '
                f'F1={binary.get("f1_score", 0):.4f}'
            )

        except Exception as e:
            logger.error(f'{method} 执行失败: {e}')
            logger.error(traceback.format_exc())

    # 保存结果
    EXP_DIR.mkdir(parents=True, exist_ok=True)
    save_experiment_results(results, EXP_DIR, 'results.json')

    # 绘图
    try:
        plot_comparison(metrics_by_method, EXP_DIR, test_mode=args.test_mode)
    except Exception as e:
        logger.warning(f'绘图失败: {e}')

    # 汇总表
    logger.info('\n' + '=' * 80)
    logger.info('结果汇总')
    logger.info('=' * 80)
    logger.info(f'{"方法":<16} {"BLEU":>8} {"ROUGE-L":>8} {"METEOR":>8} {"F1":>8}')
    logger.info('-' * 52)
    for method, m in results['methods'].items():
        q = m.get('generation_quality', {})
        b = m.get('binary_classification', {})
        logger.info(
            f'{method:<16} {q.get("bleu", 0):>8.4f} {q.get("rougeL", 0):>8.4f} '
            f'{q.get("meteor", 0):>8.4f} {b.get("f1_score", 0):>8.4f}'
        )
    logger.info('=' * 80)
    logger.info(f'结果已保存至: {EXP_DIR}')


def main():
    parser = argparse.ArgumentParser(description='Exp1: Baseline comparison')
    parser.add_argument('--force-regenerate', action='store_true',
                        help='Re-run inference even if cache exists')
    parser.add_argument('--from-cache', action='store_true',
                        help='Skip inference, load from cache only')
    parser.add_argument('--no-bertscore', action='store_true',
                        help='Disable BERTScore for faster evaluation')
    parser.add_argument('--test-mode', action='store_true',
                        help='Use 10 samples only (quick validation)')
    parser.add_argument('--include-api-baselines', action='store_true',
                        help='Also evaluate Table 2 external zero-shot API LLMs (Gemini-3.0, GPT-5.3, DeepSeek-V3, Claude-4.5-sonnet; requires OPENAI_API_KEY)')
    parser.add_argument('--dry-run', action='store_true',
                        help='Dry-run external API baselines without network calls')
    parser.add_argument('--only-missing', action='store_true',
                        help='Skip methods that already have a full-run cache. '
                             'Test-mode caches are treated as missing and re-run automatically.')
    args = parser.parse_args()

    if args.from_cache:
        args.force_regenerate = False

    run(args)


if __name__ == '__main__':
    main()