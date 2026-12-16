from contextlib import nullcontext
from itertools import combinations
from time import perf_counter

import torch

from .data import EXPERTS

SIZES = (32, 64, "full")
JUDGES = (*EXPERTS, "base")


def entropy(logp):
    return -(logp.exp() * logp).sum(-1)


def score_candidates(core, cache, first, ids, n, verify, prompt_ids, judge):
    """Score several continuations from the same prompt KV state."""
    result = []
    size = 4 if n <= 768 else 2 if n <= 1800 else 1
    for start in range(0, len(ids), size):
        batch = ids[start : start + size]
        count = len(batch)
        lengths = [seq.shape[1] for seq in batch]
        padded = torch.nn.utils.rnn.pad_sequence([seq[0] for seq in batch], batch_first=True)
        if count > 1:
            cache.batch_repeat_interleave(count)
        candidate_lp = [first[0, padded[:, 0]][:, None]]
        candidate_entropy = [entropy(first).expand(count, 1)]
        pos = 0
        for block in padded[:, :-1].split(48, dim=-1):
            if block.shape[1] == 0:
                continue
            output = core.model(input_ids=block, past_key_values=cache, use_cache=True, return_dict=True)
            cache = output.past_key_values
            logits = core.lm_head(output.last_hidden_state).float()
            logp = logits.log_softmax(-1)
            take = padded[:, pos + 1 : pos + 1 + block.shape[1]]
            candidate_lp.append(logp.gather(-1, take.unsqueeze(-1)).squeeze(-1))
            diagonal = EXPERTS.index(judge) - start if judge in EXPERTS else -1
            h = torch.zeros_like(take, dtype=torch.float32)
            if 0 <= diagonal < count:
                h[diagonal] = entropy(logp[diagonal])
            candidate_entropy.append(h)
            pos += block.shape[1]
            del output, logits, logp
        cache.crop(n)
        if count > 1:
            cache.batch_select_indices(torch.tensor([0], device=padded.device))
        if cache.get_seq_length() != n:
            raise ValueError("Prompt cache crop disagrees")
        lps, entropies = torch.cat(candidate_lp, 1), torch.cat(candidate_entropy, 1)
        if verify and judge == "base" and start == 0:
            tail = ids[0][:, :8]
            check = core.model(input_ids=torch.cat((prompt_ids, tail), -1), use_cache=False, return_dict=True)
            direct = core.lm_head(check.last_hidden_state[:, n - 1 : n - 1 + tail.shape[1]]).float()
            direct = direct.log_softmax(-1).gather(-1, tail.unsqueeze(-1)).flatten()
            if not torch.allclose(direct, lps[0, : tail.shape[1]], atol=0.15, rtol=0.04):
                raise ValueError("Batched continuation scoring differs from one-shot teacher forcing")
        for j, length in enumerate(lengths):
            values = []
            for k in SIZES:
                k = length if k == "full" else min(length, k)
                values.append(
                    torch.stack(
                        (
                            lps[j, :k].mean(),
                            entropies[j, :k].mean(),
                            entropies[j, : min(16, k)].mean(),
                            torch.tensor(k, device=padded.device),
                        )
                    )
                )
            result.append(torch.stack(values))
    return result


def learned_evidence(decoder, prompt, candidates, chunk, verify=False):
    wrapped = decoder.model
    core = wrapped.get_base_model()
    device = decoder.device
    prompt_ids = decoder._encode([prompt]).input_ids
    ids = [torch.tensor([word_ids], device=device) for word_ids in candidates]
    n = prompt_ids.shape[-1]
    torch.cuda.synchronize()
    started = perf_counter()
    prefill, continuation, boundary, scores = [], [], [], []
    for judge in JUDGES:
        wrapped.set_adapter(judge if judge != "base" else EXPERTS[0])
        context = wrapped.disable_adapter() if judge == "base" else nullcontext()
        with context:
            torch.cuda.synchronize()
            before = perf_counter()
            cache = None
            for block in prompt_ids.split(chunk, dim=-1):
                output = core.model(input_ids=block, past_key_values=cache, use_cache=True, return_dict=True)
                cache = output.past_key_values
            h = output.last_hidden_state[:, -1].float()
            first = core.lm_head(output.last_hidden_state[:, -1]).float().log_softmax(-1)
            del output
            torch.cuda.synchronize()
            prefill.append(perf_counter() - before)
            boundary.append((h, first[0]))
            before = perf_counter()
            by_candidate = score_candidates(core, cache, first, ids, n, verify, prompt_ids, judge)
            torch.cuda.synchronize()
            continuation.append(perf_counter() - before)
            scores.append(torch.stack(by_candidate))
            del cache

    h, logp = zip(*boundary, strict=True)
    shifts = torch.stack([(p - h[-1]).norm() for p in h[:-1]])
    first_entropy = torch.stack([entropy(v) for v in logp])
    js = torch.zeros((5, 5), device=device)
    for a, b in combinations(range(5), 2):
        m = torch.logaddexp(logp[a], logp[b]) - 0.6931471805599453
        js[a, b] = js[b, a] = (
            (logp[a].exp() * (logp[a] - m)).sum() + (logp[b].exp() * (logp[b] - m)).sum()
        ) / 2
    values = torch.stack(scores)
    if not all(torch.isfinite(x).all().item() for x in (values, shifts, first_entropy, js)):
        raise ValueError("Non-finite evidence")
    return {
        "prompt_tokens": n,
        "prefill_seconds": prefill,
        "full_continuation_seconds": continuation,
        "wall_seconds": perf_counter() - started,
        "score": values.tolist(),
        "shift": shifts.tolist(),
        "js": js.tolist(),
        "first_entropy": first_entropy.tolist(),
    }
