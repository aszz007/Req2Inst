"""Shared prompt-level router and token-level ensemble for inference and evaluation."""

from pathlib import Path
from types import SimpleNamespace

EXPERTS = ('text', 'image', 'flowchart', 'general')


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


def load_decoder(args):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from src.routing.weighted_output import WeightedDecoder

    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but PyTorch cannot access it')
    if args.device == 'cpu' and args.precision != 'fp32':
        raise ValueError('CPU execution requires --precision fp32')
    dtype = {'fp16': torch.float16, 'bf16': torch.bfloat16, 'fp32': torch.float32}[args.precision]
    tokenizer = AutoTokenizer.from_pretrained(args.base, local_files_only=True, padding_side='left')
    base = AutoModelForCausalLM.from_pretrained(args.base, local_files_only=True, dtype=dtype,
                                                device_map={'': args.device})
    model = PeftModel.from_pretrained(base, _resolve_adapter_dir(args.adapters, 'text'), adapter_name='text', local_files_only=True)
    for expert in EXPERTS[1:]:
        model.load_adapter(_resolve_adapter_dir(args.adapters, expert), adapter_name=expert, local_files_only=True)
    return WeightedDecoder(model, tokenizer, args.max_prompt_tokens, args.max_new_tokens)


def top2_routes(probabilities, temperature=1.0):
    """Rank once with stable expert ordering and normalize the selected pair."""
    import numpy as np

    probabilities = np.asarray(probabilities, dtype=float)
    if (probabilities.ndim != 2 or probabilities.shape[1] not in (3, 4)
            or not np.isfinite(probabilities).all() or (probabilities < 0).any()
            or (probabilities.sum(axis=1) <= 0).any() or not np.isfinite(temperature) or temperature <= 0):
        raise ValueError('Invalid router scores or temperature')
    routes = []
    for scores in probabilities:
        first, second = np.argsort(-scores, kind='stable')[:2].tolist()
        ratio = (float(scores[second]) / float(scores[first])) ** (1 / temperature)
        ratio = max(ratio, float(np.finfo(np.float32).tiny))
        routes.append([(EXPERTS[first], 1 / (1 + ratio)), (EXPERTS[second], ratio / (1 + ratio))])
    return routes


def add_ensemble_args(parser):
    from config.settings import get_path_config
    root = get_path_config().PROJECT_ROOT
    parser.add_argument('--router-checkpoint', type=Path, default=root / 'outputs/comparison/MLP/Router.pt')
    parser.add_argument('--adapters-dir', type=Path, default=root / 'outputs/comparison/Adapters')
    parser.add_argument('--ensemble-base', type=Path, default=get_path_config().get_text_model_path())


def adapter_files(args):
    yield args.router_checkpoint
    for expert in EXPERTS:
        folder = _resolve_adapter_dir(args.adapters_dir, expert)
        yield folder / 'adapter_config.json'
        yield next((p for p in (folder / 'adapter_model.safetensors', folder / 'adapter_model.bin')
                    if p.is_file()), folder / 'adapter_model.safetensors')


def runtime(base, adapters, checkpoint, max_new_tokens=512):
    import torch
    from src.routing.learned_router import RouterMLP

    if not checkpoint.is_file():
        raise FileNotFoundError(f'Missing MLP checkpoint: {checkpoint}')
    gpu = torch.cuda.is_available()
    decoder = load_decoder(SimpleNamespace(
        base=base, adapters=adapters, device='cuda' if gpu else 'cpu',
        precision='fp16' if gpu else 'fp32', max_prompt_tokens=4096, max_new_tokens=max_new_tokens))
    router = RouterMLP(input_dim=int(decoder.model.config.hidden_size))
    if not router.load(checkpoint):
        raise RuntimeError(f'Cannot load MLP checkpoint: {checkpoint}')
    return router, decoder


def route(prompts, router, decoder, batch_size, strategy='top2_weighted', include_general=True):
    scores = router.predict_proba(decoder.features(prompts, batch_size))
    routes = top2_routes(scores if include_general else scores[:, :3])
    if strategy == 'top1':
        routes = [[(r[0][0], 1.0)] for r in routes]
    elif strategy == 'top2_equal':
        routes = [[(name, 0.5) for name, _ in r] for r in routes]
    elif strategy != 'top2_weighted':
        raise ValueError(strategy)
    return scores, routes


class Ensemble:
    def __init__(self, args):
        self.router, self.decoder = runtime(args.ensemble_base, args.adapters_dir, args.router_checkpoint)

    def batch_generate_instruction(self, inputs, batch_size=1, *, domains=None, include_general=True):
        from models.prompt_templates import TextInstructionTemplate, ImageInstructionTemplate, FlowChartInstructionTemplate
        templates = dict(text=TextInstructionTemplate, image=ImageInstructionTemplate,
                         flowchart=FlowChartInstructionTemplate, uml=FlowChartInstructionTemplate)
        if domains is None:
            domains = ['text'] * len(inputs)
        prompts = [templates[d].build_prompt(x) for d, x in zip(domains, inputs, strict=True)]
        _, routes = route(prompts, self.router, self.decoder, batch_size, include_general=include_general)
        return [g.text for g in self.decoder.generate(prompts, routes, batch_size, mode='logit')]

    def unload_model(self):
        self.router = self.decoder = None


def evaluate_text(rows, args, cache_root):
    """Share paired Text predictions between baseline and few-shot comparisons."""
    import hashlib
    import json
    from src.baselines.inference_utils import load_predictions_cache, save_predictions_cache

    rows = rows[:10] if args.test_mode else rows
    ids = [r['row_id'] for r in rows]
    folder = cache_root / 'mlp_top2_weighted'
    filename = 'text_smoke.json' if args.test_mode else 'text_predictions.json'
    fingerprint = hashlib.sha256(json.dumps(
        [(r['row_id'], r['input'], r['output']) for r in rows], sort_keys=True).encode())
    fingerprint.update(str(args.ensemble_base.resolve()).encode())
    for path in adapter_files(args):
        with path.open('rb') as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                fingerprint.update(chunk)
    version = 'mlp-logit-t1-' + fingerprint.hexdigest()
    if not args.force_regenerate:
        cached = load_predictions_cache(folder, filename, expected_split='test',
                                        expected_model_version=version, expected_row_ids=ids)
        if cached:
            return cached
    if args.from_cache:
        raise FileNotFoundError('Missing compatible MLP Top-2 Text predictions')
    model = Ensemble(args)
    try:
        predictions = model.batch_generate_instruction([d['input'] for d in rows], batch_size=4)
    finally:
        model.unload_model()
    samples = [dict(index=i, row_id=row['row_id'], input=row['input'], prediction=pred, reference=row['output'])
               for i, (row, pred) in enumerate(zip(rows, predictions, strict=True))]
    save_predictions_cache(samples, 'mlp_top2_weighted', 'text', {'temperature': 1.0}, folder, filename,
                           split='test', model_version=version)
    return {'samples': samples}
