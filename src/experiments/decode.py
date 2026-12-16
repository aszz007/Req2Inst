"""Cached probability mixing and four-beam search for a selected expert pair."""

from copy import deepcopy
from dataclasses import dataclass, field
from math import log

import torch

from .consensus import HEADER, SECTIONS


def limits(gib, tokens):
    size = (32, 24, 16) if gib >= 80 else (16, 12, 8) if gib >= 29 else (12, 8, 4)
    return size[0 if tokens <= 512 else 1 if tokens <= 1000 else 2]


def policies(logits, arms, route, biases, sections):
    a = logits[0].float()
    if len(logits) == 1:
        return a.softmax(-1)
    b = logits[1].float()
    pa, pb = a.softmax(-1), b.softmax(-1)
    weights = a.new_tensor(route["weights"]).expand(len(arms), 2)
    section_idx = a.new_tensor([0 if s is None else s + 1 for s in sections], dtype=torch.long)
    shifted = (weights.log() + biases.index_select(0, section_idx)).softmax(1)
    result = weights[:, 0, None] * pa + weights[:, 1, None] * pb
    is_arm = lambda *labels: torch.tensor([m in labels for m in arms], device=a.device)[:, None]
    result = torch.where(is_arm("A1S"), shifted[:, 0, None] * pa + shifted[:, 1, None] * pb, result)
    result = torch.where(is_arm("A1-equal"), (pa + pb) * 0.5, result)
    return result


def take_tokens(probs, uniforms=None):
    if uniforms is None:
        return probs.argmax(-1)
    mass = (probs.clamp_min(1e-30).log() / 0.3).softmax(-1)
    values, ids = mass.sort(descending=True, stable=True)
    values, ids = values[:, :40], ids[:, :40]
    values = values / values.sum(-1, keepdim=True)
    cdf = values.cumsum(-1)
    values = values.masked_fill((cdf - values >= 0.85) | (probs.gather(1, ids) == 0), 0)
    cdf = values.cumsum(-1)
    index = (cdf <= (uniforms[:, None] * cdf[:, -1:])).sum(-1).clamp_max(ids.size(1) - 1)
    return ids.gather(1, index[:, None]).squeeze(1)


@dataclass
class Path:
    ids: list = field(default_factory=list)
    logp: float = 0.0
    text: str = ""
    committed: int = 0
    section: int | None = None
    stop: str = ""

    def add(self, token, score, backend):
        self.ids.append(token)
        self.logp += score
        terminal = token in backend.stop_ids or len(self.ids) >= backend.cap
        if not terminal and token not in backend.boundaries and len(self.ids) - self.committed < 8:
            return
        visible = backend.decode(self.ids)
        markers = [m[1].casefold() for m in HEADER.finditer(visible)]
        self.section = (
            len(markers) - 1
            if markers and markers == [x.casefold() for x in SECTIONS[: len(markers)]]
            else None
        )
        if terminal:
            self.stop = "eos" if token in backend.stop_ids else "max_new_tokens"
            self.text = backend.clean(self.ids)
        self.committed = len(self.ids)

    def branch(self):
        return Path(self.ids.copy(), self.logp, self.text, self.committed, self.section, self.stop)


@dataclass
class State:
    cache: object
    logits: torch.Tensor


class Engine:
    def __init__(self, b, ids, route, bias):
        self.b, self.route = b, route
        self.prompt_ids = ids
        self.experts = tuple(route["pair"])
        d = route["domain"]
        offsets = {d: 0.5, "general": -0.5}
        self.bias = torch.tensor(
            [[0.0, 0.0], *[[x * offsets.get(e, 0) for e in self.experts] for x in bias]],
            dtype=torch.float32,
            device=b.device,
        )
        self.root = {e: b.prefill(e, ids) for e in self.experts}
        self.micro = limits(b.gib, len(ids))

    def batch(self, arms, experts, seed=None, capture=False):
        n = len(arms)
        paths = [Path() for _ in arms]
        sessions = [self.b.fork(self.root[e], n) for e in experts]
        active = list(range(n))
        traces = [[] for _ in arms]
        random = None
        if seed is not None:
            # Each draw belongs to its logical candidate, independent of EOS and OOM splits.
            random = torch.stack(
                [
                    torch.rand(
                        self.b.cap,
                        device=self.b.device,
                        generator=torch.Generator(device=self.b.device).manual_seed(
                            seed + (0 if tuple(arms) == ("A1-equal", "A1S") else i)
                        ),
                    )
                    for i in range(n)
                ]
            )
        for step in range(self.b.cap):
            self.b.tick = step
            if (step + 1) % 32 == 0:
                self.b.heartbeat(step + 1)
            logits = self.b.adjust([s.logits for s in sessions], self.prompt_ids, [paths[i] for i in active])
            probs = policies(
                logits, [arms[i] for i in active], self.route, self.bias, [paths[i].section for i in active]
            )
            if capture:
                for j, i in enumerate(active):
                    traces[i].append(torch.stack([l[j] for l in logits]).cpu())
            uniforms = None if random is None else random[active, step]
            chosen = take_tokens(probs, uniforms)
            keeps = []
            for j, (i, token) in enumerate(zip(active, chosen.tolist(), strict=True)):
                paths[i].add(token, 0.0, self.b)
                if not paths[i].stop:
                    keeps.append(j)
            if not keeps:
                break
            if len(keeps) != len(active):
                indices = torch.tensor(keeps, device=self.b.device)
                active = [active[j] for j in keeps]
                for state in sessions:
                    self.b.trace("sample-select", len(keeps))
                    state.cache.batch_select_indices(indices)
                chosen = chosen.index_select(0, indices)
            sessions = [self.b.step(e, s, chosen) for e, s in zip(experts, sessions, strict=True)]
        return paths, traces

    def rollout(self, arms, experts=None, seed=None, capture=False):
        experts = experts or self.experts
        return self.b.microbatch(
            len(arms),
            self.micro,
            lambda start, end: self.batch(
                arms[start:end],
                experts,
                None if seed is None else seed + (0 if tuple(arms) == ("A1-equal", "A1S") else start),
                capture,
            ),
        )

    def beam(self, width, penalty):
        try:
            return self._beam(width, penalty)
        except torch.cuda.OutOfMemoryError:
            print("BEAM CUDA OOM", self.b.context, self.b.tick, flush=True)
            raise

    def _beam(self, width, penalty):
        active = [Path()]
        states = [self.b.fork(self.root[e], 1) for e in self.experts]
        done = []

        def rank(path):
            return (-path.logp / len(path.ids) ** penalty, path.ids)

        for step in range(self.b.cap):
            self.b.tick = step
            if (step + 1) % 32 == 0:
                self.b.heartbeat(step + 1)
            logits = [group.logits for group in states]
            logits = self.b.adjust(logits, self.prompt_ids, active)
            p = policies(logits, ["A1S"] * len(active), self.route, self.bias, [v.section for v in active])
            values, ids = torch.topk(p, min(width, p.size(1)), dim=1)
            top = torch.stack((values, ids.float()), -1).tolist()
            live = []
            for parent, (path, tokens) in enumerate(zip(active, top, strict=True)):
                for prob, tok in tokens:
                    if prob <= 0:
                        continue
                    child = path.branch()
                    child.add(int(tok), log(prob), self.b)
                    if child.stop:
                        done.append(child)
                    else:
                        live.append((child, parent, int(tok)))
            live = sorted(live, key=lambda x: rank(x[0]))[:width]
            done = sorted(done, key=rank)[:width]
            if not live or (
                len(done) == width and -live[0][0].logp / self.b.cap**penalty > rank(done[-1])[0]
            ):
                break
            active = [x[0] for x in live]
            parents = torch.tensor([x[1] for x in live], device=self.b.device)
            ids = torch.tensor([x[2] for x in live], device=self.b.device)
            for s in states:
                self.b.trace("beam-select", len(live))
                s.cache.batch_select_indices(parents)
            states = [self.b.step(e, s, ids) for e, s in zip(self.experts, states, strict=True)]
        return done


class Cache:
    def decode(self, ids):
        return self.tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)

    def forward(self, e, ids, cache, last=1):
        self.trace("switch", e)
        self.switch(e)
        old = cache.get_seq_length() if cache is not None else 0
        end = old + ids.size(1)
        if end > self.model.config.max_position_embeddings:
            raise ValueError("Untruncated sequence exceeds model context")
        pos = torch.arange(old, end, device=self.device)
        self.trace("forward", e)
        return self.model(
            input_ids=ids,
            position_ids=pos[None].expand(ids.size(0), -1),
            cache_position=pos,
            past_key_values=cache,
            use_cache=True,
            logits_to_keep=last,
            return_dict=True,
        )

    def prefill(self, e, ids):
        cache = None
        for part in torch.tensor([ids], device=self.device).split(256, dim=1):
            result = self.forward(e, part, cache)
            cache = result.past_key_values
        return State(cache, result.logits[:, -1].float())

    def fork(self, root, n):
        self.trace("cache-copy", n)
        cache = deepcopy(root.cache)
        if n > 1:
            cache.batch_repeat_interleave(n)
        return State(cache, root.logits.expand(n, -1))

    def step(self, e, state, ids):
        out = self.forward(e, ids[:, None], state.cache)
        if out.past_key_values is not state.cache:
            raise RuntimeError("Model did not reuse the resident DynamicCache")
        state.logits = out.logits[:, -1].float()
        return state

    def microbatch(self, total, limit, f):
        results, traces = [], []
        index = 0
        while index < total:
            n = min(limit, total - index)
            try:
                result, trace = f(index, index + n)
            except torch.cuda.OutOfMemoryError:
                print("CUDA OOM microbatch", index, n, "retry width", n // 2, flush=True)
                if n == 1:
                    raise
                limit = max(1, n // 2)
            else:
                results.extend(result)
                traces.extend(trace)
                index += n
                continue
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
        return results, traces
