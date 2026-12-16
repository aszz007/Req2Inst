"""Decode a shared continuation from one or two Qwen3 LoRA experts."""

from collections import defaultdict
from dataclasses import dataclass
from math import isfinite
from time import perf_counter

import numpy as np
import torch


@dataclass(frozen=True)
class Generation:
    text: str
    token_ids: list[int]
    stop_reason: str
    batch_seconds: float
    batch_size: int


def combine_scores(logits, weights, mode):
    """Fuse in float32. Probability mixtures normalize each expert first."""
    if mode == 'logit':
        return sum(weight * scores.float() for scores, weight in zip(logits, weights))
    if mode == 'probability':
        return sum(weight * scores.float().softmax(-1) for scores, weight in zip(logits, weights))
    raise ValueError(f'Unknown fusion mode: {mode}')


def normalize_route(route):
    if not 1 <= len(route) <= 2 or len({expert for expert, _ in route}) != len(route):
        raise ValueError('A route must contain one or two distinct experts')
    if any(not isfinite(weight) or weight < 0 for _, weight in route):
        raise ValueError('Expert weights must be finite and nonnegative')
    total = sum(weight for _, weight in route)
    if total <= 0 or not isfinite(total):
        raise ValueError('Expert weights must have a finite positive sum')
    return sorted((expert, weight / total) for expert, weight in route if weight > 0)


class WeightedDecoder:
    """Use identical greedy decoding and stopping rules for all routes."""

    def __init__(self, model, tokenizer, max_prompt_tokens, max_new_tokens):
        if tokenizer.padding_side != 'left' or tokenizer.pad_token_id is None:
            raise ValueError('Decoder requires a tokenizer configured for left padding')
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.device = model.get_input_embeddings().weight.device
        self.max_prompt_tokens = max_prompt_tokens
        self.max_new_tokens = max_new_tokens
        eos = model.generation_config.eos_token_id
        stop_ids = [eos] if isinstance(eos, int) else list(eos or [])
        if not stop_ids:
            raise ValueError('Model generation config contains no EOS tokens')
        self.stop_ids = set(stop_ids)
        self.stop_tensor = torch.tensor(stop_ids, device=self.device)

    def _encode(self, prompts):
        encoded = self.tokenizer(prompts, padding=True, add_special_tokens=False,
                                 return_token_type_ids=False, return_tensors='pt')
        if encoded.input_ids.shape[1] > self.max_prompt_tokens:
            raise ValueError(f'Input exceeds {self.max_prompt_tokens} prompt tokens')
        return encoded.to(self.device)

    @torch.inference_mode()
    def features(self, prompts, batch_size):
        """Mean-pool the base model's final states with adapters disabled."""
        features = []
        backbone = self.model.get_base_model().model
        with self.model.disable_adapter():
            for start in range(0, len(prompts), batch_size):
                encoded = self._encode(prompts[start:start + batch_size])
                output = backbone(**encoded, position_ids=self._positions(encoded.attention_mask),
                                  use_cache=False, return_dict=True)
                mask = encoded.attention_mask.unsqueeze(-1)
                pooled = (output.last_hidden_state.float() * mask).sum(1) / mask.sum(1)
                if not torch.isfinite(pooled).all().item() or (pooled.norm(dim=-1) == 0).any().item():
                    raise RuntimeError('Invalid routing features')
                features.append(torch.nn.functional.normalize(pooled).cpu().numpy())
        return np.concatenate(features)

    @staticmethod
    def _positions(mask):
        return (mask.cumsum(-1) - 1).clamp_min(0)

    @torch.inference_mode()
    def _minibatch(self, prompts, experts, weights, mode):
        started = perf_counter()
        encoded = self._encode(prompts)
        tokens, attention = encoded.input_ids, encoded.attention_mask
        weights = torch.tensor(weights, device=self.device, dtype=torch.float32).T.unsqueeze(-1)
        positions = self._positions(attention)
        cache_position = torch.arange(tokens.shape[1], device=self.device)
        caches = [None] * len(experts)
        done = torch.zeros(len(prompts), dtype=torch.bool, device=self.device)
        invalid = torch.zeros((), dtype=torch.bool, device=self.device)
        generated = []

        for _ in range(self.max_new_tokens):
            logits = []
            for index, expert in enumerate(experts):
                self.model.set_adapter(expert)
                output = self.model(input_ids=tokens, attention_mask=attention,
                                    position_ids=positions, cache_position=cache_position,
                                    past_key_values=caches[index], use_cache=True,
                                    logits_to_keep=1, return_dict=True)
                caches[index] = output.past_key_values
                if caches[index] is None:
                    raise RuntimeError(f'Expert {expert} did not return a KV cache')
                expert_logits = output.logits[:, -1, :]
                invalid |= (~torch.isfinite(expert_logits).all(-1) & ~done).any()
                logits.append(expert_logits)

            scores = logits[0] if len(experts) == 1 else combine_scores(logits, weights, mode)
            tokens = scores.argmax(dim=-1, keepdim=True)
            tokens = tokens.masked_fill(done[:, None], self.tokenizer.pad_token_id)
            generated.append(tokens[:, 0])
            done |= torch.isin(tokens[:, 0], self.stop_tensor)
            if done.all().item():
                break
            attention = torch.cat((attention, (~done[:, None]).to(attention.dtype)), dim=1)
            positions = self._positions(attention)[:, -1:]
            cache_position = cache_position[-1:] + 1

        if invalid.item():
            raise RuntimeError(f'Non-finite logits from experts {experts}')
        outputs = torch.stack(generated, dim=1).cpu().tolist()
        elapsed = perf_counter() - started
        results = []
        for output in outputs:
            end = next((i for i, token in enumerate(output) if token in self.stop_ids), len(output))
            stop_reason = 'eos' if end < len(output) else 'max_new_tokens'
            ids = output[:end]
            text = self.tokenizer.decode(ids, skip_special_tokens=True)
            results.append(Generation(text, ids, stop_reason, elapsed, len(prompts)))
        return results

    def generate(self, prompts, routes, batch_size, mode='logit'):
        if len(prompts) != len(routes) or batch_size < 1:
            raise ValueError('Supply one route per prompt and a positive batch size')
        groups = defaultdict(list)
        for index, route in enumerate(routes):
            normalized = normalize_route(route)
            experts, weights = zip(*normalized)
            groups[experts].append((index, weights))
        results = [None] * len(prompts)
        for experts, items in groups.items():
            for start in range(0, len(items), batch_size):
                indices, weights = zip(*items[start:start + batch_size])
                try:
                    outputs = self._minibatch([prompts[i] for i in indices], experts, weights, mode)
                except RuntimeError as error:
                    raise RuntimeError(f'Decoding failed for experts {experts}, rows {indices}: {error}') from error
                for index, output in zip(indices, outputs):
                    results[index] = output
        return results
