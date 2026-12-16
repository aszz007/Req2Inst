"""
Inference Utilities - Shared cache save/load and metric utilities for Phase 2 experiments.

Provides thin wrappers around EnhancedMetrics and JSON cache I/O so that all
experiment scripts share a consistent cache format compatible with
calculate_metrics_from_json.py.
"""

import hashlib
import json
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from src.utils.enhanced_metrics import EnhancedMetrics
from src.utils.logger import get_logger

logger = get_logger('baselines.inference_utils')


_DIAGNOSTICS_SAMPLE_COUNT = 5


def _build_diagnostics(samples: List[Dict]) -> Dict:
    """
    Build a compact diagnostics section for LLM-assisted debugging.

    Scans raw prediction strings and returns format compliance counts,
    empty/degenerate prediction counts, length statistics, and a short
    list of representative samples so that an LLM can identify quality
    problems without reading every sample.

    Args:
        samples: Full sample list with 'prediction' and 'reference' keys.

    Returns:
        Diagnostics dict embedded in the cache payload under 'diagnostics'.
    """
    total = len(samples)
    empty_count = 0
    format_counts = {'has_definition': 0, 'has_emphasis': 0, 'has_avoid': 0, 'all_three': 0}
    pred_lengths = []
    ref_lengths = []
    starts: Dict[str, int] = {}

    for s in samples:
        pred = s.get('prediction', '') or ''
        ref = s.get('reference', '') or ''

        if not pred.strip():
            empty_count += 1
            continue

        pred_lengths.append(len(pred))
        ref_lengths.append(len(ref))

        has_def = 'Definition:' in pred
        has_emph = 'Emphasis' in pred
        has_avoid = 'Things to Avoid' in pred
        if has_def:
            format_counts['has_definition'] += 1
        if has_emph:
            format_counts['has_emphasis'] += 1
        if has_avoid:
            format_counts['has_avoid'] += 1
        if has_def and has_emph and has_avoid:
            format_counts['all_three'] += 1

        start = pred.strip()[:60]
        starts[start] = starts.get(start, 0) + 1

    top_starts = sorted(starts.items(), key=lambda x: -x[1])[:5]

    def _avg(lst):
        return round(sum(lst) / len(lst), 1) if lst else 0.0

    valid_count = total - empty_count
    representative = []
    step = max(1, total // _DIAGNOSTICS_SAMPLE_COUNT)
    for i in range(0, total, step):
        if len(representative) >= _DIAGNOSTICS_SAMPLE_COUNT:
            break
        s = samples[i]
        pred = (s.get('prediction') or '')[:200]
        ref = (s.get('reference') or '')[:200]
        representative.append({'index': s.get('index', i), 'pred_preview': pred, 'ref_preview': ref})

    return {
        'total': total,
        'empty_predictions': empty_count,
        'valid_predictions': valid_count,
        'format_compliance': {
            k: {'count': v, 'rate': round(v / valid_count, 4) if valid_count else 0.0}
            for k, v in format_counts.items()
        },
        'pred_length': {
            'min': min(pred_lengths) if pred_lengths else 0,
            'max': max(pred_lengths) if pred_lengths else 0,
            'avg': _avg(pred_lengths),
        },
        'ref_length': {
            'min': min(ref_lengths) if ref_lengths else 0,
            'max': max(ref_lengths) if ref_lengths else 0,
            'avg': _avg(ref_lengths),
        },
        'top_repeated_starts': [
            {'start': s, 'count': c} for s, c in top_starts
        ],
        'representative_samples': representative,
    }


DEFAULT_DATASET_VERSION = 'req2inst-v1-splits'


def compute_sample_ids_sha256(row_ids: Sequence[str]) -> str:
    """Compute a stable SHA-256 fingerprint over an ordered sequence of canonical row_ids."""
    payload = json.dumps([str(r) for r in row_ids], ensure_ascii=True)
    return hashlib.sha256(payload.encode('utf-8')).hexdigest()


def build_cache_key(
    *,
    dataset_version: str,
    split: str,
    model_version: str,
    row_ids: Sequence[str],
) -> Dict:
    """Build an isolation metadata key binding caches to data, split, sample IDs, and model version."""
    clean_split = str(split).strip().lower()
    if clean_split not in {'train', 'val', 'test'}:
        raise ValueError(f"Invalid cache split '{split}' (expected 'train', 'val', or 'test')")
    clean_ids = [str(r).strip() for r in row_ids]
    if not clean_ids or any(not r for r in clean_ids):
        raise ValueError("Cache key requires non-empty canonical row_ids")
    return {
        'dataset_version': str(dataset_version).strip(),
        'split': clean_split,
        'model_version': str(model_version).strip(),
        'sample_count': len(clean_ids),
        'sample_ids_sha256': compute_sample_ids_sha256(clean_ids),
    }


def split_router_groups(
    records: Sequence[Dict],
    val_ratio: float = 0.2,
    seed: int = 42,
) -> Tuple[List[Dict], List[Dict]]:
    """
    Split non-test records into group-isolated router train / early-stop validation partitions.

    Guards enforced:
      1. Rejects any record with `split == 'test'` (strict router/test isolation).
      2. Deduplicates records by canonical `row_id` (prevents General + specialized duplicates
         from entering different partitions).
      3. Keeps every `group_id` and `source_id` completely intact within a single partition.
    """
    if not records:
        raise ValueError("Cannot split empty router records")
    if not 0.0 < val_ratio < 1.0:
        raise ValueError(f"val_ratio must be in (0, 1), got {val_ratio}")

    deduped: Dict[str, Dict] = {}
    for idx, rec in enumerate(records):
        split = str(rec.get('split', '')).strip().lower()
        if split == 'test':
            raise ValueError(
                f"Refusing to include test-split record '{rec.get('row_id')}' in router training/validation"
            )
        row_id = str(rec.get('row_id', '')).strip()
        group_id = str(rec.get('group_id', '')).strip()
        source_id = str(rec.get('source_id', '')).strip()
        if not row_id or not group_id or not source_id:
            raise ValueError(
                f"Router record at index {idx} must include non-empty row_id, source_id, and group_id"
            )
        if row_id in deduped:
            prev = deduped[row_id]
            if prev['group_id'] != group_id or prev['source_id'] != source_id:
                raise ValueError(f"Conflicting provenance for duplicated row_id '{row_id}'")
            continue
        deduped[row_id] = dict(rec)

    # Merge components sharing either group_id or source_id via Union-Find
    ordered = [deduped[rid] for rid in sorted(deduped)]
    parent = list(range(len(ordered)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    first_seen: Dict[Tuple[str, str], int] = {}
    for i, rec in enumerate(ordered):
        for key in (('group', rec['group_id']), ('source', rec['source_id'])):
            if key in first_seen:
                parent[find(i)] = find(first_seen[key])
            else:
                first_seen[key] = i

    comp_map: Dict[int, List[Dict]] = defaultdict(list)
    for i, rec in enumerate(ordered):
        comp_map[find(i)].append(rec)

    components = sorted(comp_map.values(), key=lambda c: (-len(c), c[0]['row_id']))
    if len(components) < 2:
        raise ValueError("Need at least 2 disjoint source/group components to split router train and early-stop val")

    rng = np.random.default_rng(seed)
    order = rng.permutation(len(components)).tolist()
    target_val = max(1, round(len(ordered) * val_ratio))

    val_rows: List[Dict] = []
    train_rows: List[Dict] = []
    for idx in order:
        comp = components[idx]
        if not val_rows or (len(val_rows) < target_val and len(train_rows) > 0):
            val_rows.extend(comp)
        else:
            train_rows.extend(comp)
    if not train_rows:
        # Ensure both partitions remain non-empty
        last_comp = components[order[-1]]
        val_ids = {r['row_id'] for r in last_comp}
        train_rows = [r for r in val_rows if r['row_id'] in val_ids]
        val_rows = [r for r in val_rows if r['row_id'] not in val_ids]

    train_rows.sort(key=lambda r: r['row_id'])
    val_rows.sort(key=lambda r: r['row_id'])

    # Final isolation invariant check
    for key in ('row_id', 'source_id', 'group_id'):
        tr_set = {r[key] for r in train_rows}
        va_set = {r[key] for r in val_rows}
        if tr_set & va_set:
            raise AssertionError(f"Router train/val leakage on {key}: {list(tr_set & va_set)[:3]}")

    return train_rows, val_rows


def save_feature_cache(
    path: Path,
    features: np.ndarray,
    *,
    dataset_version: str,
    split: str,
    model_version: str,
    row_ids: Sequence[str],
    labels: Optional[np.ndarray] = None,
    extra_meta: Optional[Dict] = None,
) -> Path:
    """Save router feature arrays with mandatory isolation sidecar metadata."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cache_key = build_cache_key(
        dataset_version=dataset_version,
        split=split,
        model_version=model_version,
        row_ids=row_ids,
    )
    if len(features) != len(row_ids):
        raise ValueError(f"Feature count ({len(features)}) != row_ids count ({len(row_ids)})")
    arrays = {'features': np.asarray(features, dtype=np.float32)}
    if labels is not None:
        if len(labels) != len(row_ids):
            raise ValueError(f"Label count ({len(labels)}) != row_ids count ({len(row_ids)})")
        arrays['labels'] = np.asarray(labels)
    np.savez(path, **arrays)

    meta_path = path.with_suffix('.meta.json')
    meta = {
        'cache_key': cache_key,
        'row_ids': [str(r) for r in row_ids],
        'has_labels': labels is not None,
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
    }
    if extra_meta:
        meta['extra'] = extra_meta
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    return path


def load_feature_cache(
    path: Path,
    *,
    expected_dataset_version: str,
    expected_split: str,
    expected_model_version: str,
    expected_row_ids: Sequence[str],
    for_router_training: bool = False,
) -> Optional[Dict]:
    """
    Load router feature cache only if data version, split, model version, and row_ids match.

    Raises ValueError if `for_router_training=True` and `expected_split == 'test'`,
    or if a cache file exists on disk with mismatched isolation metadata.
    """
    clean_split = str(expected_split).strip().lower()
    if for_router_training and clean_split == 'test':
        raise ValueError("Refusing to load test-split features or Oracle labels for router training")

    path = Path(path)
    if not path.is_file():
        return None
    meta_path = path.with_suffix('.meta.json')
    if not meta_path.is_file():
        raise ValueError(
            f"Feature cache {path} lacks isolation metadata ({meta_path.name}); "
            "refusing to reuse unversioned or legacy cache."
        )
    meta = json.loads(meta_path.read_text(encoding='utf-8'))
    actual_key = meta.get('cache_key', {})
    expected_key = build_cache_key(
        dataset_version=expected_dataset_version,
        split=clean_split,
        model_version=expected_model_version,
        row_ids=expected_row_ids,
    )
    if for_router_training and actual_key.get('split') == 'test':
        raise ValueError(f"Refusing to reuse test-split feature cache {path} for router training")
    if actual_key != expected_key:
        raise ValueError(
            f"Feature cache isolation mismatch for {path}: "
            f"actual={actual_key}, expected={expected_key}"
        )
    npz = np.load(path)
    out = {'features': npz['features'], 'row_ids': meta['row_ids'], 'cache_key': actual_key}
    if 'labels' in npz.files:
        out['labels'] = npz['labels']
    return out


def save_predictions_cache(
    samples: List[Dict],
    method: str,
    expert_type: str,
    config: Dict,
    cache_dir: Path,
    filename: str = None,
    *,
    dataset_version: str = DEFAULT_DATASET_VERSION,
    split: Optional[str] = None,
    model_version: Optional[str] = None,
) -> Path:
    """
    Save predictions to a cache JSON file with isolation metadata
    (`dataset_version`, `split`, `model_version`, `sample_ids_sha256`).
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    if filename is None:
        filename = f'{expert_type}_predictions.json'

    filepath = cache_dir / filename

    expert_name = f'{expert_type}_expert'

    diagnostics = _build_diagnostics(samples)

    stored_samples = []
    row_ids = []
    for s in samples:
        entry = {
            'index': s.get('index', 0),
            'input': s.get('input', '') or '',
            'prediction': s.get('prediction', '') or '',
            'reference': s.get('reference', '') or '',
        }
        if s.get('row_id'):
            entry['row_id'] = str(s['row_id'])
            row_ids.append(entry['row_id'])
        if s.get('source_id'):
            entry['source_id'] = str(s['source_id'])
        if s.get('group_id'):
            entry['group_id'] = str(s['group_id'])
        if s.get('domain'):
            entry['domain'] = str(s['domain'])
        stored_samples.append(entry)

    cache_key = None
    if split is not None and row_ids and len(row_ids) == len(samples):
        cache_key = build_cache_key(
            dataset_version=dataset_version,
            split=split,
            model_version=model_version or method,
            row_ids=row_ids,
        )

    payload = {
        'method': method,
        'expert_type': expert_type,
        'expert_name': expert_name,
        'config': config,
        'cache_key': cache_key,
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'total_samples': len(samples),
        'diagnostics': diagnostics,
        'samples': stored_samples,
    }

    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    logger.info(f'缓存已保存: {filepath}（{len(samples)}个样本）')
    return filepath


def load_predictions_cache(
    cache_dir: Path,
    filename: str,
    *,
    expected_dataset_version: Optional[str] = None,
    expected_split: Optional[str] = None,
    expected_model_version: Optional[str] = None,
    expected_row_ids: Optional[Sequence[str]] = None,
    for_router_training: bool = False,
    strict: bool = False,
) -> Optional[Dict]:
    """
    加载预测缓存JSON文件；当提供隔离约束参数时，严格核验数据版本、分区、样本ID与模型版本。
    """
    if for_router_training and expected_split and str(expected_split).strip().lower() == 'test':
        raise ValueError("Refusing to load test-split prediction cache for router training")

    filepath = Path(cache_dir) / filename
    if not filepath.exists():
        return None

    with open(filepath, 'r', encoding='utf-8') as f:
        data = json.load(f)

    actual_key = data.get('cache_key') or {}
    if for_router_training and actual_key.get('split') == 'test':
        raise ValueError(f"Refusing to reuse test-split prediction cache {filepath} for router training")

    checks_requested = any(
        v is not None
        for v in (expected_dataset_version, expected_split, expected_model_version, expected_row_ids)
    )
    if checks_requested:
        mismatches = []
        if not actual_key:
            mismatches.append('missing cache_key metadata')
        else:
            if expected_dataset_version is not None and actual_key.get('dataset_version') != expected_dataset_version:
                mismatches.append(
                    f"dataset_version={actual_key.get('dataset_version')} != {expected_dataset_version}"
                )
            if expected_split is not None and actual_key.get('split') != str(expected_split).strip().lower():
                mismatches.append(f"split={actual_key.get('split')} != {expected_split}")
            if expected_model_version is not None and actual_key.get('model_version') != expected_model_version:
                mismatches.append(
                    f"model_version={actual_key.get('model_version')} != {expected_model_version}"
                )
            if expected_row_ids is not None:
                expected_sha = compute_sample_ids_sha256(expected_row_ids)
                if actual_key.get('sample_ids_sha256') != expected_sha:
                    mismatches.append(
                        f"sample_ids_sha256={actual_key.get('sample_ids_sha256')} != {expected_sha}"
                    )
        if mismatches:
            msg = f"Prediction cache isolation mismatch for {filepath}: {'; '.join(mismatches)}"
            if strict:
                raise ValueError(msg)
            logger.warning(msg + " — ignoring stale/mismatched cache.")
            return None

    logger.info(f'缓存已加载: {filepath}（{data.get("total_samples", "?")}个样本）')
    return data


def compute_all_metrics(
    predictions: List[str],
    references: List[str],
    use_bertscore: bool = True
) -> Dict:
    """
    Run the full EnhancedMetrics suite and return a combined result dict.

    Filters empty predictions before evaluation and reports how many were
    skipped.

    Args:
        predictions: Model-generated strings
        references: Ground-truth strings
        use_bertscore: Whether to compute BERTScore (slower but richer)

    Returns:
        Combined dict with keys from generation_quality, format_metrics,
        binary_classification, and statistical_metrics
    """
    valid_pairs = [
        (p, r) for p, r in zip(predictions, references) if p and p.strip()
    ]

    skipped = len(predictions) - len(valid_pairs)
    if skipped:
        logger.warning(f'已跳过 {skipped} 条空预测（共{len(predictions)}条）')

    if not valid_pairs:
        logger.error('没有有效预测，无法评估')
        return {}

    valid_preds = [pair[0] for pair in valid_pairs]
    valid_refs = [pair[1] for pair in valid_pairs]

    metrics = EnhancedMetrics(use_bertscore=use_bertscore)

    quality = metrics.calculate_generation_quality(
        predictions=valid_preds,
        references=valid_refs
    )
    format_m = metrics.calculate_format_metrics(instructions=valid_preds)
    # 复用 generate_quality 已计算的 per-sample BERTScore F1，避免 calculate_binary 重复推理
    precomputed_bs = quality.get('bertscore_f1_scores', None)
    binary = metrics.calculate_binary_classification_metrics(
        predictions=valid_preds,
        references=valid_refs,
        precomputed_bertscore_f1=precomputed_bs
    )
    stats = metrics.calculate_statistical_metrics(instructions=valid_preds)

    result = {
        'total_samples': len(predictions),
        'valid_samples': len(valid_preds),
        'skipped_samples': skipped,
        'generation_quality': quality,
        'format_metrics': format_m,
        'binary_classification': binary,
        'statistical_metrics': stats,
    }

    logger.info(
        f'指标计算完成 | ROUGE-L={quality.get("rougeL", 0):.4f} '
        f'F1={binary.get("f1_score", 0):.4f}'
    )

    try:
        metrics.cleanup()
    except Exception:
        pass
    del metrics
    import gc
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass

    return result


def save_experiment_results(
    results: Dict,
    exp_dir: Path,
    filename: str = 'results.json'
) -> Path:
    """
    Save experiment results to a JSON file.

    Args:
        results: Results dict to serialize
        exp_dir: Output directory (created if needed)
        filename: Output filename

    Returns:
        Path to the saved file
    """
    exp_dir = Path(exp_dir)
    exp_dir.mkdir(parents=True, exist_ok=True)

    filepath = exp_dir / filename

    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False, default=str)

    logger.info(f'实验结果已保存: {filepath}')
    return filepath