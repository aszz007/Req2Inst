#!/usr/bin/env python3
"""Fit, run, and score the held-out Exp10 weighted-output comparison."""

import argparse
import hashlib
import importlib.metadata
import json
import re
import sys
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

DOMAINS = ('text', 'image', 'flowchart', 'uml')
EXPERTS = ('text', 'image', 'flowchart', 'general')
SPLITS = ('train', 'validation', 'test')
FUSION_CANDIDATES = (('logit', 1.0), ('logit', 0.5), ('logit', 2.0), ('probability', 1.0))
BASE = ROOT / 'base_models/Qwen3-8B'
ADAPTERS = ROOT / 'checkpoints/lora_moe'


def _resolve_adapter_dir(adapters_root: Path, expert: str) -> Path:
    """Resolve both public (`flowchart_expert`/`flowchart`) and archived (`uml_expert`/`uml`) adapter folders."""
    candidates = [adapters_root / f'{expert}_expert', adapters_root / expert]
    if expert == 'flowchart':
        candidates.extend([adapters_root / 'uml_expert', adapters_root / 'uml'])
    for cand in candidates:
        if (cand / 'adapter_config.json').is_file():
            return cand
    raise FileNotFoundError(
        f"Adapter for expert '{expert}' not found under {adapters_root} (checked {[c.name for c in candidates]})"
    )


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode('utf-8')).hexdigest()


def file_digest(path):
    checksum = hashlib.sha256()
    with path.open('rb') as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b''):
            checksum.update(chunk)
    return checksum.hexdigest()


def write_json(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent, delete=False) as output:
        temp = Path(output.name)
        try:
            json.dump(content, output, indent=2, ensure_ascii=False, allow_nan=False)
            output.write('\n')
            output.close()
            temp.replace(path)
        finally:
            output.close()
            temp.unlink(missing_ok=True)


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def input_key(text):
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return 'text:' + ' '.join(text.split()).casefold()
    return 'json:' + digest(parsed)


def load_manifest(path):
    manifest = read_json(path)
    if set(manifest) != {'purpose', 'rows'} or manifest['purpose'] not in ('diagnostic', 'evaluation'):
        raise ValueError('Manifest requires purpose (diagnostic or evaluation) and rows')
    seen = set()
    groups, inputs = {}, {}
    splits = {split: [] for split in SPLITS}
    for row in manifest['rows']:
        if set(row) != {'id', 'group_id', 'split', 'domain', 'input'}:
            raise ValueError('Manifest rows require only id, group_id, split, domain, and input')
        if not all(isinstance(value, str) and value.strip() for value in row.values()):
            raise ValueError('Manifest row fields must be nonempty strings')
        sample_id, split, group = row['id'], row['split'], row['group_id']
        if sample_id in seen or split not in splits or row['domain'] not in DOMAINS:
            raise ValueError(f'Duplicate ID or invalid split/domain: {sample_id}')
        seen.add(sample_id)
        if groups.setdefault(group, split) != split or inputs.setdefault(input_key(row['input']), split) != split:
            raise ValueError(f'Group or equivalent input crosses splits at {sample_id}')
        splits[split].append(row)
    if not all(splits.values()):
        raise ValueError('Each of train, validation, and test must contain rows')
    return manifest, splits


def load_references(path, rows):
    refs = read_json(path)
    if set(refs) != {row['id'] for row in rows}:
        raise ValueError(f'Reference IDs must exactly match the requested split(s): {path}')
    for row in rows:
        ref = refs[row['id']]
        if set(ref) != {'input_sha256', 'reference'} or ref['input_sha256'] != digest(row['input']):
            raise ValueError(f'Reference input digest mismatch for {row["id"]}')
        if not isinstance(ref['reference'], str) or not ref['reference'].strip():
            raise ValueError(f'Missing reference for {row["id"]}')
    return {sample_id: item['reference'] for sample_id, item in refs.items()}


def build_prompts(splits):
    from models.prompt_templates import FlowChartInstructionTemplate, ImageInstructionTemplate, TextInstructionTemplate

    templates = {'text': TextInstructionTemplate, 'image': ImageInstructionTemplate, 'uml': FlowChartInstructionTemplate, 'flowchart': FlowChartInstructionTemplate}
    prompts = {}
    prompt_splits = {}
    for split, rows in splits.items():
        for row in rows:
            prompt = templates[row['domain']].build_prompt(row['input'])
            if prompt_splits.setdefault(prompt, split) != split:
                raise ValueError(f'Identical rendered prompt crosses splits at {row["id"]}')
            prompts[row['id']] = prompt
    return prompts


def model_assets(args):
    model_file = args.base / 'model.safetensors'
    index = args.base / 'model.safetensors.index.json'
    if index.is_file():
        shards = sorted(set(read_json(index)['weight_map'].values()))
        weight_files = [index.name, *shards]
    else:
        weight_files = [model_file.name]
    model_files = ['config.json', 'generation_config.json', 'tokenizer.json', 'tokenizer_config.json', *weight_files]
    adapters = {}
    for expert in EXPERTS:
        path = _resolve_adapter_dir(args.adapters, expert)
        config = read_json(path / 'adapter_config.json')
        base_name = re.split(r'[/\\]', config['base_model_name_or_path'].rstrip('/\\'))[-1]
        if config['peft_type'] != 'LORA' or base_name != args.base.name:
            raise ValueError(f'Incompatible adapter metadata for {expert}: {base_name}')
        adapters[expert] = {
            'dir': path.name,
            'r': config.get('r'),
            'lora_alpha': config.get('lora_alpha'),
            'target_modules': sorted(config.get('target_modules') or []),
            'adapter_config.json': file_digest(path / 'adapter_config.json'),
            'adapter_model.safetensors': file_digest(path / 'adapter_model.safetensors'),
        }
    return {'base': {name: file_digest(args.base / name) for name in model_files}, 'adapters': adapters}


def environment(args):
    import torch

    packages = ['torch', 'transformers', 'peft', 'accelerate']
    if args.precision == 'nf4':
        packages.append('bitsandbytes')
    return {
        'packages': {name: importlib.metadata.version(name) for name in packages},
        'device': torch.cuda.get_device_name() if args.device == 'cuda' else 'cpu',
        'cuda': torch.version.cuda if args.device == 'cuda' else None,
    }


def load_decoder(args):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    from src.routing.weighted_output import WeightedDecoder

    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but PyTorch cannot access it')
    if args.device == 'cpu' and args.precision != 'fp32':
        raise ValueError('CPU execution requires --precision fp32')
    dtype = {'fp16': torch.float16, 'nf4': torch.float16, 'bf16': torch.bfloat16, 'fp32': torch.float32}[args.precision]
    config = {}
    if args.precision == 'nf4':
        config['quantization_config'] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=dtype,
                                                           bnb_4bit_use_double_quant=True, bnb_4bit_quant_type='nf4')
    tokenizer = AutoTokenizer.from_pretrained(args.base, local_files_only=True, padding_side='left')
    base = AutoModelForCausalLM.from_pretrained(args.base, local_files_only=True, dtype=dtype,
                                                device_map={'': args.device}, **config)
    model = PeftModel.from_pretrained(base, _resolve_adapter_dir(args.adapters, 'text'), adapter_name='text', local_files_only=True)
    for expert in EXPERTS[1:]:
        model.load_adapter(_resolve_adapter_dir(args.adapters, expert), adapter_name=expert, local_files_only=True)
    return WeightedDecoder(model, tokenizer, args.max_prompt_tokens, args.max_new_tokens)


def run_generation(args, decoder, rows, prompts, routes, name, binding, mode='logit'):
    """Persist complete shards, each bound to data, weights, routes and runtime settings."""
    selected = [prompts[row['id']] for row in rows]
    signature = digest([binding, name, mode, args.batch_size, rows, selected, routes])
    generations = []
    for start in range(0, len(rows), 24 * args.batch_size):
        end = start + 24 * args.batch_size
        ids = [row['id'] for row in rows[start:end]]
        path = args.work / 'Shards' / name / signature / f'{start:06d}.json'
        if path.is_file():
            outputs = read_json(path)
            if [output['id'] for output in outputs] != ids:
                raise ValueError(f'Shard IDs do not match {path}')
        else:
            try:
                results = decoder.generate(selected[start:end], routes[start:end], args.batch_size, mode)
            except (RuntimeError, ValueError) as error:
                raise RuntimeError(f'{name} shard starting at {start}, sample IDs {ids}: {error}') from error
            outputs = [{'id': sample_id, 'route': route, **asdict(result)}
                       for sample_id, route, result in zip(ids, routes[start:end], results, strict=True)]
            write_json(path, outputs)
            print(f'{name}: {min(end, len(rows))}/{len(rows)}', flush=True)
        generations.extend(outputs)
    return generations


def single(expert, rows):
    return [[(expert, 1.0)] for _ in rows]


def top2_routes(probabilities, temperature=1.0):
    """Rank once with stable expert ordering and normalize the selected pair."""
    import numpy as np

    routes = []
    for scores in probabilities:
        first, second = np.argsort(-scores, kind='stable')[:2].tolist()
        ratio = (float(scores[second]) / float(scores[first])) ** (1 / temperature)
        ratio = max(ratio, float(np.finfo(np.float32).tiny))
        routes.append([(EXPERTS[first], 1 / (1 + ratio)), (EXPERTS[second], ratio / (1 + ratio))])
    return routes


def train_router(features, scores, n_train, seed, epochs):
    import numpy as np
    import torch
    from torch.nn import functional as F

    from config.settings import get_router_config
    from src.routing.learned_router import RouterMLP

    router_cfg = get_router_config()
    torch.manual_seed(seed)
    router = RouterMLP(input_dim=features.shape[1])
    x = torch.from_numpy(features).to(router.device)
    quality = torch.tensor(np.asarray(scores), dtype=torch.float32, device=router.device)
    targets = (quality / 0.05).softmax(-1)
    optimizer = torch.optim.AdamW(
        router.model.parameters(),
        lr=router_cfg.learning_rate,
        weight_decay=router_cfg.weight_decay,
    )
    best_score, best_state = -1.0, None
    best_epoch = None
    for epoch in range(1, epochs + 1):
        router.model.train()
        for indices in torch.randperm(n_train).split(32):
            optimizer.zero_grad()
            F.cross_entropy(router.model(x[indices]), targets[indices]).backward()
            optimizer.step()
        router.model.eval()
        with torch.no_grad():
            choices = router.model(x[n_train:]).argmax(-1, keepdim=True)
            val_score = quality[n_train:].gather(1, choices).mean().item()
        if val_score > best_score:
            best_score, best_epoch = val_score, epoch
            best_state = {key: value.detach().cpu().clone() for key, value in router.model.state_dict().items()}
    router.model.load_state_dict(best_state)
    return router, {'epoch': best_epoch, 'validation_top1_rougeL': best_score}


def equal_top2_routes(weighted_routes):
    """Assign equal 0.5 / 0.5 weights to the exact same Top-2 experts chosen by the router."""
    return [[(route[0][0], 0.5), (route[1][0], 0.5)] for route in weighted_routes]


def quality_scorer(use_stemmer=False):
    from rouge_score.rouge_scorer import RougeScorer

    scorer = RougeScorer(['rougeL'], use_stemmer=use_stemmer)
    return lambda reference, prediction: scorer.score(reference, prediction)['rougeL'].fmeasure


def make_binding(args, manifest, prompts):
    return {
        'manifest_sha256': digest(manifest), 'prompt_sha256': digest(prompts), 'assets': model_assets(args),
        'precision': args.precision, 'max_prompt_tokens': args.max_prompt_tokens, 'max_new_tokens': args.max_new_tokens,
        'implementation': {path.name: file_digest(path) for path in (
            Path(__file__).resolve(), ROOT / 'src/routing/weighted_output.py', ROOT / 'src/routing/learned_router.py',
        )},
    }


def fit(args, manifest, splits, prompts, binding, runtime, decoder, refs):
    dev = splits['train'] + splits['validation']
    validation = splits['validation']
    score = quality_scorer()
    generation_binding = [binding, runtime]
    per_expert = []
    for expert in EXPERTS:
        outputs = run_generation(args, decoder, dev, prompts, single(expert, dev), 'dev_' + expert, generation_binding)
        per_expert.append([score(refs[row['id']], row['text']) for row in outputs])
    scores = list(zip(*per_expert, strict=True))
    features = decoder.features([prompts[row['id']] for row in dev], args.batch_size)
    n_train = len(splits['train'])
    router, training = train_router(features, scores, n_train, args.seed, args.epochs)
    probabilities = router.predict_proba(features[n_train:])
    candidates = []
    for mode, temperature in FUSION_CANDIDATES:
        routes = top2_routes(probabilities, temperature)
        outputs = run_generation(args, decoder, validation, prompts, routes, f'val_{mode}_{temperature}',
                                 generation_binding, mode)
        mean = sum(score(refs[row['id']], row['text']) for row in outputs) / len(outputs)
        candidates.append({'mode': mode, 'temperature': temperature, 'mean_rougeL': mean})
    chosen = max(candidates, key=lambda candidate: candidate['mean_rougeL'])
    args.work.mkdir(parents=True, exist_ok=True)
    checkpoint = args.work / 'Router.pt'
    temporary = args.work / 'Router.tmp'
    router.save(temporary)
    temporary.replace(checkpoint)
    write_json(args.work / 'RouterLabels.json', [
        {'id': row['id'], 'split': row['split'], 'rougeL': dict(zip(EXPERTS, values, strict=True))}
        for row, values in zip(dev, scores, strict=True)
    ])
    write_json(args.work / 'Fit.json', {
        'purpose': manifest['purpose'], 'binding': binding, 'runtime': runtime,
        'train_count': n_train, 'validation_count': len(validation), 'seed': args.seed, 'epochs': args.epochs,
        'fit_batch_size': args.batch_size, 'training': training, 'dev_reference_sha256': digest(refs),
        'checkpoint_sha256': file_digest(checkpoint), 'feature_dim': features.shape[1],
        'validation_candidates': candidates, 'selected': chosen,
    })


def predict(args, manifest, rows, prompts, binding, runtime, decoder):
    from src.routing.learned_router import RouterMLP

    fitted = read_json(args.work / 'Fit.json')
    checkpoint = args.work / 'Router.pt'
    if fitted['binding'] != binding or fitted['runtime'] != runtime or fitted['fit_batch_size'] != args.batch_size:
        raise ValueError('Manifest, model, implementation, runtime, or settings differ from the fitted experiment')
    if fitted['checkpoint_sha256'] != file_digest(checkpoint):
        raise ValueError('Router checkpoint does not match the fit record')
    router = RouterMLP(input_dim=fitted['feature_dim'])
    if not router.load(checkpoint):
        raise RuntimeError(f'Cannot load fitted router: {checkpoint}')
    started = perf_counter()
    features = decoder.features([prompts[row['id']] for row in rows], args.batch_size)
    probabilities = router.predict_proba(features)
    routing_seconds = perf_counter() - started
    chosen = fitted['selected']
    fusion_mode = args.fusion_mode if args.fusion_mode != 'auto' else chosen['mode']
    fused = top2_routes(probabilities, chosen['temperature'])
    equal_fused = equal_top2_routes(fused)
    methods = {
        'hard_by_domain': ([[('flowchart' if row['domain'] == 'uml' else row['domain'], 1.0)] for row in rows], 'logit'),
        'general_only': (single('general', rows), 'logit'),
        'learned_top1': ([[(route[0][0], 1.0)] for route in fused], 'logit'),
        'equal_top2': (equal_fused, fusion_mode),
        'weighted_top2': (fused, fusion_mode),
    }
    outputs = {}
    for name, (routes, mode) in methods.items():
        outputs[name] = run_generation(args, decoder, rows, prompts, routes, name, [binding, runtime], mode)
    write_json(args.work / 'Predictions.json', {
        'purpose': manifest['purpose'], 'binding': binding, 'runtime': runtime, 'batch_size': args.batch_size,
        'fit_sha256': digest(fitted), 'selected': chosen, 'routing_seconds': routing_seconds, 'outputs': outputs,
    })


def score_run(args):
    import numpy as np

    from src.utils.enhanced_metrics import EnhancedMetrics

    manifest, splits = load_manifest(args.manifest)
    rows = splits['test']
    refs = load_references(args.references, rows)
    path = args.work / 'Predictions.json'
    predictions = read_json(path)
    if predictions['binding']['manifest_sha256'] != digest(manifest):
        raise ValueError('Prediction manifest digest does not match')
    fitted = read_json(args.work / 'Fit.json')
    if predictions['fit_sha256'] != digest(fitted):
        raise ValueError('Predictions do not match the fit record')
    score = quality_scorer()
    metrics = EnhancedMetrics(use_bertscore=False)
    ids = [row['id'] for row in rows]
    groups = defaultdict(list)
    domains = defaultdict(list)
    for index, row in enumerate(rows):
        groups[row['group_id']].append(index)
        domains[row['domain']].append(index)
    per_method, summary = {}, {}
    if set(predictions['outputs']) != {'hard_by_domain', 'general_only', 'learned_top1', 'equal_top2', 'weighted_top2'}:
        raise ValueError('Prediction artifact is missing a paired method')
    for name, outputs in predictions['outputs'].items():
        if [item['id'] for item in outputs] != ids:
            raise ValueError(f'Prediction IDs do not match for {name}')
        format_results = metrics.calculate_format_metrics([item['text'] for item in outputs])['detailed_results']
        values = [{'id': item['id'], 'rougeL': score(refs[item['id']], item['text']),
                   'format_pass': result['is_valid']} for item, result in zip(outputs, format_results, strict=True)]
        seconds = sum(item['batch_seconds'] / item['batch_size'] for item in outputs)
        per_method[name] = values
        summary[name] = {
            'mean_rougeL': sum(item['rougeL'] for item in values) / len(rows),
            'format_pass_rate': sum(item['format_pass'] for item in values) / len(rows),
            'empty': sum(not item['text'].strip() for item in outputs),
            'stops': dict(Counter(item['stop_reason'] for item in outputs)), 'generation_seconds': seconds,
            'active_expert_counts': dict(Counter(len(item['route']) for item in outputs)),
            'per_domain': {domain: {'count': len(indices),
                                    'mean_rougeL': sum(values[i]['rougeL'] for i in indices) / len(indices)}
                           for domain, indices in domains.items()},
        }
    rng = np.random.default_rng(42)
    draws = rng.integers(len(groups), size=(2000, len(groups))) if len(groups) > 1 else None
    fused = np.array([item['rougeL'] for item in per_method['weighted_top2']])
    deltas = {}
    for name, values in per_method.items():
        if name == 'weighted_top2':
            continue
        differences = fused - [item['rougeL'] for item in values]
        interval = None
        if draws is not None:
            sums = np.array([differences[indices].sum() for indices in groups.values()])
            sizes = np.array([len(indices) for indices in groups.values()])
            interval = np.quantile(sums[draws].sum(1) / sizes[draws].sum(1), [0.025, 0.975]).tolist()
        deltas[name] = {'mean_delta': float(differences.mean()), 'group_bootstrap_ci95': interval,
                        'wins': int((differences > 0).sum()), 'ties': int((differences == 0).sum()),
                        'losses': int((differences < 0).sum())}
    report = {'purpose': manifest['purpose'], 'test_count': len(rows), 'group_count': len(groups),
              'predictions_sha256': file_digest(path), 'test_reference_sha256': digest(refs),
              'selected': predictions['selected'], 'shared_routing_seconds': predictions['routing_seconds'],
              'methods': summary, 'weighted_top2_minus_baseline': deltas, 'per_method': per_method}
    report['top2_same_token_ids_as_top1'] = sum(
        first['token_ids'] == second['token_ids'] for first, second in zip(
            predictions['outputs']['learned_top1'], predictions['outputs']['weighted_top2'], strict=True,
        )
    )
    write_json(args.work / 'Scores.json', report)
    print(json.dumps(summary, indent=2))


def make_diagnostic(args):
    """Build a strict source-isolated manifest using val for router train/validation and test strictly for test."""
    from src.baselines.inference_utils import split_router_groups
    from src.training.data_loader import GeneralDatasetLoader, split_dataset_for_expert

    _, val_rows, test_rows = split_dataset_for_expert(GeneralDatasetLoader(use_domain_templates=True).load_all_data(), 'general')
    router_train, router_val = split_router_groups(val_rows, val_ratio=0.25, seed=args.seed)

    def _pick(pool, split_name, limit_per_domain):
        chosen = []
        counts = Counter()
        for item in pool:
            domain = item['domain']
            if limit_per_domain and counts[domain] >= limit_per_domain:
                continue
            counts[domain] += 1
            chosen.append((split_name, item))
        return chosen

    limit = args.per_domain if args.stage == 'make-diagnostic' else 0
    selected = _pick(router_train, 'train', limit) + _pick(router_val, 'validation', limit) + _pick(test_rows, 'test', limit)

    rows = []
    refs = {'DevReferences.json': {}, 'TestReferences.json': {}}
    for split_name, item in selected:
        sample_id = item['row_id']
        rows.append({
            'id': sample_id,
            'group_id': item['group_id'],
            'split': split_name,
            'domain': item['domain'],
            'input': item['input'],
        })
        ref_file = 'TestReferences.json' if split_name == 'test' else 'DevReferences.json'
        refs[ref_file][sample_id] = {'input_sha256': digest(item['input']), 'reference': item['output']}
    purpose = 'diagnostic' if args.stage == 'make-diagnostic' else 'evaluation'
    write_json(args.manifest, {'purpose': purpose, 'rows': rows})
    for name, values in refs.items():
        write_json(args.work / name, values)


def verify_decoder(args, rows, prompts, decoder):
    """Check real HF greedy output, endpoint identity and batch invariance."""
    import torch
    from transformers import GenerationConfig

    chosen = list({row['domain']: prompts[row['id']] for row in rows}.values())
    pair = ('general', 'text')
    checks = {}
    for expert, other in (pair, pair[::-1]):
        route = [(expert, 1.0), (other, 0.0)]
        endpoint = decoder.generate(chosen, [route] * len(chosen), args.batch_size)
        solo = decoder.generate(chosen, [[(expert, 1.0)]] * len(chosen), 1)
        hf_tokens = []
        decoder.model.set_adapter(expert)
        for prompt in chosen:
            encoded = decoder._encode([prompt])
            config = GenerationConfig(max_new_tokens=args.max_new_tokens, do_sample=False,
                                      eos_token_id=sorted(decoder.stop_ids), pad_token_id=decoder.tokenizer.pad_token_id)
            with torch.inference_mode():
                sequence = decoder.model.generate(**encoded, generation_config=config,
                                                  use_model_defaults=False, do_sample=False)
            tokens = sequence[0, encoded.input_ids.shape[1]:].tolist()
            if tokens and tokens[-1] in decoder.stop_ids:
                tokens.pop()
            hf_tokens.append(tokens)
        solo_tokens = [item.token_ids for item in solo]
        checks[expert + '_endpoint_hf'] = solo_tokens == hf_tokens
        checks[expert + '_endpoint_batch'] = [item.token_ids for item in endpoint] == solo_tokens
    route = [(pair[0], 0.6), (pair[1], 0.4)]
    for mode in ('logit', 'probability'):
        routes = [route, route[::-1], [(pair[0], 0.3), (pair[1], 0.7)]][:len(chosen)]
        batch = decoder.generate(chosen, routes, args.batch_size, mode)
        solo = decoder.generate(chosen, routes, 1, mode)
        checks[mode + '_batch'] = [item.token_ids for item in batch] == [item.token_ids for item in solo]
        checks[mode + '_tokens'] = [len(item.token_ids) for item in batch]
    checks['prompt_count'] = len(chosen)
    if decoder.device.type == 'cuda':
        checks['peak_cuda_allocated_mib'] = round(torch.cuda.max_memory_allocated(decoder.device) / 1024**2)
    write_json(args.work / 'DecoderChecks.json', checks)
    print(json.dumps(checks, indent=2))
    if any(value is False for value in checks.values()):
        raise RuntimeError('Decoder verification failed')


def positive_int(value):
    result = int(value)
    if result < 1:
        raise argparse.ArgumentTypeError('must be positive')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('make-manifest', 'make-diagnostic', 'verify', 'fit', 'predict', 'score'))
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--references', type=Path)
    parser.add_argument('--base', type=Path, default=BASE)
    parser.add_argument('--adapters', type=Path, default=ADAPTERS)
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    parser.add_argument(
        '--precision',
        choices=('fp16', 'bf16', 'nf4', 'fp32'),
        default='fp16',
        help='Inference precision (fp16 matches manuscript Table 1; use bf16 for Round 1 BF16 adapters or nf4 for 4-bit NF4 adapters)',
    )
    parser.add_argument(
        '--fusion-mode',
        choices=('logit', 'probability', 'auto'),
        default='logit',
        help='Output fusion mode (logit = official manuscript output-level logit fusion; probability = softmax mixture; auto = validation-selected)',
    )
    parser.add_argument('--batch-size', type=positive_int, default=1)
    parser.add_argument('--max-new-tokens', type=positive_int, default=450)
    parser.add_argument('--max-prompt-tokens', type=positive_int, default=4096)
    parser.add_argument('--per-domain', type=positive_int, default=1)
    parser.add_argument('--epochs', type=positive_int, default=40)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    expects_refs = args.stage in ('fit', 'score')
    if expects_refs != (args.references is not None):
        parser.error('--references is required for fit and score only')
    if args.stage in ('make-manifest', 'make-diagnostic'):
        make_diagnostic(args)
    elif args.stage == 'score':
        score_run(args)
    else:
        manifest, splits = load_manifest(args.manifest)
        refs = load_references(args.references, splits['train'] + splits['validation']) if args.stage == 'fit' else None
        prompts = build_prompts(splits)
        if args.stage == 'verify':
            if args.batch_size < 2 or manifest['purpose'] != 'diagnostic':
                parser.error('verify requires a diagnostic manifest and --batch-size >= 2')
            verify_decoder(args, splits['test'], prompts, load_decoder(args))
        else:
            binding = make_binding(args, manifest, prompts)
            runtime = environment(args)
            decoder = load_decoder(args)
            if args.stage == 'fit':
                fit(args, manifest, splits, prompts, binding, runtime, decoder, refs)
            else:
                predict(args, manifest, splits['test'], prompts, binding, runtime, decoder)


if __name__ == '__main__':
    main()
