import sys
import json
import argparse
from pathlib import Path
from typing import Dict, List
from datetime import datetime

project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from src.utils.enhanced_metrics import EnhancedMetrics, EvaluationThresholds
from src.utils.logger import get_logger

logger = get_logger('evaluation.calculate_metrics_from_json')


def load_predictions_json(filepath: str) -> Dict:
    filepath = Path(filepath)

    if not filepath.exists():
        raise FileNotFoundError(f"文件不存在: {filepath}")

    logger.info(f"加载预测数据: {filepath}")

    with open(filepath, 'r', encoding='utf-8') as f:
        data = json.load(f)

    samples = data.get('samples', [])

    if not samples:
        raise ValueError("JSON文件中没有samples数据")

    inputs = [s['input'] for s in samples]
    predictions = [s['prediction'] for s in samples]
    references = [s['reference'] for s in samples]

    logger.info(f"成功加载 {len(samples)} 个样本")
    logger.info(f"专家: {data.get('expert_name', 'unknown')}")
    logger.info(f"时间戳: {data.get('timestamp', 'unknown')}")

    return {
        'expert_name': data.get('expert_name', 'unknown'),
        'original_timestamp': data.get('timestamp', 'unknown'),
        'inputs': inputs,
        'predictions': predictions,
        'references': references
    }


def calculate_metrics(
        predictions: List[str],
        references: List[str],
        use_bertscore: bool = True,
        rouge_threshold: float = None,
        bertscore_threshold: float = None,
        use_and_logic: bool = None,
        format_threshold: float = None
) -> Dict:
    logger.info("=" * 80)
    logger.info("开始计算评估指标")
    logger.info("=" * 80)

    metrics = EnhancedMetrics(use_bertscore=use_bertscore)

    valid_pairs = [
        (pred, ref) for pred, ref in zip(predictions, references)
        if pred.strip()
    ]

    if not valid_pairs:
        logger.error("没有有效的预测结果")
        return {}

    valid_predictions = [pair[0] for pair in valid_pairs]
    valid_references = [pair[1] for pair in valid_pairs]

    logger.info(f"有效样本数: {len(valid_predictions)}/{len(predictions)}")

    logger.info("\n[1/4] 计算生成质量指标...")
    quality_metrics = metrics.calculate_generation_quality(
        predictions=valid_predictions,
        references=valid_references
    )

    logger.info("\n[2/4] 计算格式指标...")
    format_metrics = metrics.calculate_format_metrics(
        instructions=valid_predictions
    )

    logger.info("\n[3/4] 计算二分类指标...")
    binary_metrics = metrics.calculate_binary_classification_metrics(
        predictions=valid_predictions,
        references=valid_references,
        format_threshold=format_threshold,
        rouge_threshold=rouge_threshold,
        bertscore_threshold=bertscore_threshold,
        use_and_logic=use_and_logic
    )

    logger.info("\n[4/4] 计算统计指标...")
    statistical_metrics = metrics.calculate_statistical_metrics(
        instructions=valid_predictions
    )

    results = {
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'total_samples': len(predictions),
        'valid_samples': len(valid_predictions),
        'generation_quality': quality_metrics,
        'format_metrics': format_metrics,
        'binary_classification': binary_metrics,
        'statistical_metrics': statistical_metrics,
        'threshold_config': EvaluationThresholds.get_config()
    }

    logger.info("=" * 80)
    logger.info("指标计算完成")
    logger.info("=" * 80)

    return results


def print_metrics_summary(results: Dict, expert_name: str):
    print("\n" + "=" * 80)
    print(f"评估结果摘要 - {expert_name}")
    print("=" * 80)

    print("\n[生成质量指标]")
    quality = results['generation_quality']
    print(f"  BLEU:        {quality['bleu']:.4f}")
    print(f"  ROUGE-L:     {quality['rougeL']:.4f}")
    print(f"  METEOR:      {quality['meteor']:.4f}")
    if 'bertscore_f1' in quality:
        print(f"  BERTScore F1: {quality['bertscore_f1']:.4f}")

    print("\n[格式指标]")
    format_m = results['format_metrics']
    print(f"  格式分数:    {format_m['avg_format_score']:.4f}")
    print(f"  通过率:      {format_m['valid_rate']:.2%}")

    print("\n[二分类指标]")
    binary = results['binary_classification']
    print(f"  Precision:   {binary['precision']:.4f}")
    print(f"  Recall:      {binary['recall']:.4f}")
    print(f"  F1 Score:    {binary['f1_score']:.4f}")
    print(f"  TP: {binary['TP']:<6d}  FP: {binary['FP']:<6d}  FN: {binary['FN']:<6d}")

    print("\n[阈值配置]")
    print(f"  ROUGE-L阈值:      {binary['rouge_threshold']:.2f}")
    print(f"  BERTScore阈值:    {binary['bertscore_threshold']:.2f}")
    print(f"  组合逻辑:         {'AND (两者都需满足)' if binary['use_and_logic'] else 'OR (满足一个即可)'}")
    print(f"  格式分数阈值:     {binary['format_threshold']:.2f}")

    print("=" * 80 + "\n")


def save_results(results: Dict, expert_name: str, save_dir: str):
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    filename = f'{expert_name}_metrics_{timestamp}.json'
    filepath = save_dir / filename

    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    logger.info(f"评估结果已保存至: {filepath}")


def main_single(args):
    try:
        data = load_predictions_json(args.input)
    except Exception as e:
        logger.error(f"加载预测数据失败: {e}")
        sys.exit(1)

    try:
        results = calculate_metrics(
            predictions=data['predictions'],
            references=data['references'],
            use_bertscore=args.use_bertscore,
            rouge_threshold=args.rouge_threshold,
            bertscore_threshold=args.bertscore_threshold,
            use_and_logic=args.use_and_logic,
            format_threshold=args.format_threshold
        )
    except Exception as e:
        logger.error(f"计算指标失败: {e}")
        import traceback
        logger.error(traceback.format_exc())
        sys.exit(1)

    results['expert_name'] = data['expert_name']
    results['original_timestamp'] = data['original_timestamp']
    results['input_file'] = args.input

    print_metrics_summary(results, data['expert_name'])

    save_results(results, data['expert_name'], args.save_dir)

    logger.info("完成!")


def main():
    import argparse as _argparse
    parser = _argparse.ArgumentParser(
        description='从预测JSON快速重新计算评估指标',
        formatter_class=_argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 使用默认阈值
  python calculate_metrics_from_json.py --input predictions.json

  # 调整ROUGE阈值
  python calculate_metrics_from_json.py --input predictions.json --rouge-threshold 0.6

  # 使用OR逻辑
  python calculate_metrics_from_json.py --input predictions.json --use-or

  # 禁用BERTScore加快速度
  python calculate_metrics_from_json.py --input predictions.json --no-bertscore
        """
    )
    parser.add_argument('--input', '-i', type=str, required=True,
                        help='预测数据JSON文件路径')
    parser.add_argument('--save-dir', '-o', type=str, default='outputs/evaluations/metrics',
                        help='结果保存目录')
    parser.add_argument('--rouge-threshold', type=float, default=None,
                        help=f'ROUGE-L阈值（默认: {EvaluationThresholds.ROUGE_L_THRESHOLD}）')
    parser.add_argument('--bertscore-threshold', type=float, default=None,
                        help=f'BERTScore F1阈值（默认: {EvaluationThresholds.BERTSCORE_F1_THRESHOLD}）')
    parser.add_argument('--format-threshold', type=float, default=None,
                        help=f'格式分数阈值（默认: {EvaluationThresholds.FORMAT_SCORE_THRESHOLD}）')
    logic_group = parser.add_mutually_exclusive_group()
    logic_group.add_argument('--use-and', dest='use_and_logic', action='store_true',
                             help='使用AND逻辑组合ROUGE和BERTScore（默认）')
    logic_group.add_argument('--use-or', dest='use_and_logic', action='store_false',
                             help='使用OR逻辑组合ROUGE和BERTScore')
    parser.set_defaults(use_and_logic=None)
    parser.add_argument('--use-bertscore', action='store_true', default=True,
                        help='使用BERTScore（默认启用）')
    parser.add_argument('--no-bertscore', dest='use_bertscore', action='store_false',
                        help='禁用BERTScore（加快计算速度）')
    args = parser.parse_args()
    main_single(args)


def scan_cache_files(cache_dir: Path) -> List[Path]:
    cache_dir = Path(cache_dir)
    if not cache_dir.exists():
        logger.warning(f'缓存目录不存在: {cache_dir}')
        return []
    return sorted(cache_dir.rglob('*_predictions.json'))


def main_batch(args):
    cache_dir = project_root / 'outputs' / 'inference_cache'

    if args.list_caches:
        files = scan_cache_files(cache_dir)
        if not files:
            print(f"未找到缓存文件，目录: {cache_dir}")
        for f in files:
            try:
                print(f.relative_to(cache_dir))
            except ValueError:
                print(f)
        return

    files = scan_cache_files(cache_dir)

    if args.exp:
        EXP_CACHE_MAP = {
            'exp1': ['baselines', 'lora_moe'],
            'exp2': ['lora_moe', 'lora_single', 'p_tuning', 'prompt_tuning'],
            'exp3': ['lora_moe', 'lora_single', 'exp3_cross_domain'],
            'exp4': ['lora_moe_exp4'],
            'exp5': ['lora_moe_exp5', 'lora_single_exp5'],
            'exp6': ['few_shot', 'lora_moe'],
        }
        valid_dirs = EXP_CACHE_MAP.get(args.exp, [])
        if not valid_dirs:
            logger.error(f"未知实验: {args.exp}。有效值: {list(EXP_CACHE_MAP.keys())}")
            return
        files = [f for f in files if any(d in str(f) for d in valid_dirs)]
        logger.info(f"已过滤至 {len(files)} 个文件（实验: {args.exp}）")

    if args.method:
        files = [f for f in files if args.method in str(f)]
        logger.info(f"已过滤至 {len(files)} 个文件（方法: '{args.method}'）")

    if not files:
        logger.warning("未找到匹配的缓存文件")
        return

    logger.info(f"正在处理 {len(files)} 个缓存文件...")
    save_dir = args.save_dir or 'outputs/evaluations/metrics'
    success_count = 0
    fail_count = 0

    for filepath in sorted(files):
        logger.info(f"\n--- 处理: {filepath} ---")
        try:
            data = load_predictions_json(str(filepath))
            results = calculate_metrics(
                data['predictions'],
                data['references'],
                use_bertscore=not args.no_bertscore
            )
            results['expert_name'] = data.get('expert_name', 'unknown')
            results['input_file'] = str(filepath)
            print_metrics_summary(results, data.get('expert_name', 'unknown'))
            save_results(results, data.get('expert_name', 'unknown'), save_dir)
            success_count += 1
        except Exception as e:
            logger.error(f"处理失败 {filepath}: {e}")
            fail_count += 1

    logger.info(f"\n批量处理完成: {success_count} 成功, {fail_count} 失败")


if __name__ == "__main__":
    import argparse as _argparse

    parser = _argparse.ArgumentParser(
        description='从预测JSON快速重新计算评估指标 (支持批量模式)',
        formatter_class=_argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # Single file mode (original behavior):
  python calculate_metrics_from_json.py --input predictions.json

  # List all available cache files:
  python calculate_metrics_from_json.py --list

  # Recompute metrics for all exp1 caches:
  python calculate_metrics_from_json.py --exp exp1

  # Recompute all caches, filter by method:
  python calculate_metrics_from_json.py --all --method lora_moe

  # Disable BERTScore for faster computation:
  python calculate_metrics_from_json.py --all --no-bertscore
        """
    )

    parser.add_argument('--input', '-i', type=str, required=False,
                        help='预测数据JSON文件路径 (single-file mode)')
    parser.add_argument('--save-dir', '-o', type=str, default='outputs/evaluations/metrics',
                        help='结果保存目录')

    parser.add_argument('--rouge-threshold', type=float, default=None,
                        help=f'ROUGE-L阈值（默认: {EvaluationThresholds.ROUGE_L_THRESHOLD}）')
    parser.add_argument('--bertscore-threshold', type=float, default=None,
                        help=f'BERTScore F1阈值（默认: {EvaluationThresholds.BERTSCORE_F1_THRESHOLD}）')
    parser.add_argument('--format-threshold', type=float, default=None,
                        help=f'格式分数阈值（默认: {EvaluationThresholds.FORMAT_SCORE_THRESHOLD}）')

    logic_group = parser.add_mutually_exclusive_group()
    logic_group.add_argument('--use-and', dest='use_and_logic', action='store_true',
                             help='使用AND逻辑组合ROUGE和BERTScore（默认）')
    logic_group.add_argument('--use-or', dest='use_and_logic', action='store_false',
                             help='使用OR逻辑组合ROUGE和BERTScore')
    parser.set_defaults(use_and_logic=None)

    parser.add_argument('--use-bertscore', action='store_true', default=True,
                        help='使用BERTScore（默认启用）')
    parser.add_argument('--no-bertscore', dest='use_bertscore', action='store_false',
                        help='禁用BERTScore（加快计算速度）')

    parser.add_argument('--list', dest='list_caches', action='store_true',
                        help='List all available inference cache files')
    parser.add_argument('--exp', type=str, default=None,
                        help='Compute metrics for all caches of a given experiment '
                             '(exp1, exp2, exp3, exp4, exp5, exp6)')
    parser.add_argument('--all', dest='compute_all', action='store_true',
                        help='Compute metrics for all available cache files')
    parser.add_argument('--method', type=str, default=None,
                        help='Filter cache files by method name (used with --exp or --all)')

    args = parser.parse_args()

    if args.list_caches or args.exp or args.compute_all:
        main_batch(args)
    elif args.input:
        main_single(args)
    else:
        parser.error('--input is required unless --list, --exp, or --all is specified')
