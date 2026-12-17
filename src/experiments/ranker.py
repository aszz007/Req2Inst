import json
from dataclasses import dataclass
from itertools import combinations

import numpy as np
import torch
from torch import nn

from .data import EXPERTS

PAIRS = np.array(list(combinations(range(4), 2)))
UNSELECTED = np.array([sorted(set(range(4)) - set(pair)) for pair in PAIRS])
EPOCHS = (2, 5, 10, 16)
ALPHA = 0.75
EPS = 1e-5
TIE = 1e-7


@dataclass(frozen=True)
class Config:
    feature: str = "cross64"
    architecture: str = "set"
    gamma: float = 0.0
    beta: float = 0.3


class Scorer(nn.Module):
    def __init__(self, feature_count, architecture):
        super().__init__()
        self.architecture = architecture
        if architecture != "set":
            raise ValueError(architecture)
        width = 24
        self.encoder = nn.Linear(feature_count, width)
        self.attention = nn.MultiheadAttention(width, 3, dropout=0.15, batch_first=True)
        self.norm1 = nn.LayerNorm(width)
        self.norm2 = nn.LayerNorm(width)
        self.ff = nn.Sequential(nn.Linear(width, 48), nn.GELU(), nn.Dropout(0.2), nn.Linear(48, width))
        self.head = nn.Linear(width, 1)

    def forward(self, x):
        h = self.encoder(x)
        if self.architecture == "set":
            value, _ = self.attention(h, h, h, need_weights=False)
            h = self.norm1(h + value)
            h = self.norm2(h + self.ff(h))
        return self.head(h).squeeze(-1)


def pair_log_probs(scores):
    first = scores.log_softmax(-1)
    excluded = torch.eye(4, dtype=torch.bool)
    conditional = scores[:, None].expand(-1, 4, -1).masked_fill(excluded, -torch.inf).log_softmax(-1)
    order = first[:, :, None] + conditional
    a, b = PAIRS.T
    return torch.logaddexp(order[:, a, b], order[:, b, a])


def lcs(a, b):
    dp = [0] * (len(b) + 1)
    for x in a:
        corner = 0
        for j, y in enumerate(b, 1):
            previous = dp[j]
            dp[j] = corner + 1 if x == y else max(dp[j], dp[j - 1])
            corner = previous
    return dp[-1]


def rouge(a, b):
    return 2 * lcs(a, b) / max(1, len(a) + len(b))


def crop(ids, budget):
    return ids if budget == "full" else ids[:budget]


def value_strings(obj):
    if isinstance(obj, dict):
        return [s for x in obj.values() for s in value_strings(x)]
    if isinstance(obj, list):
        return [s for x in obj for s in value_strings(x)]
    return [obj] if isinstance(obj, str) else []


def roles(domain, words, disagree):
    index = EXPERTS.index(domain)
    value = []
    for e in range(4):
        domain_match, general = e == index, e == 3
        image_ood = e == 1 and not domain_match
        value.append(
            [
                domain_match,
                general,
                image_ood,
                not (domain_match or general or image_ood),
                image_ood * np.log1p(words),
                image_ood * disagree,
            ]
        )
    return np.asarray(value, dtype=np.float32)


def surface(rows, columns, tokenizer, lengths):
    import re

    from rouge_score.tokenizers import DefaultTokenizer

    tokenize = DefaultTokenizer(use_stemmer=True).tokenize
    stopwords = set(
        tokenize(
            "the a an is are for and or as all to by in of on this that these those shall must should will"
        )
    )
    shapes = {k: [] for k in lengths}
    static = []
    for row, entry in zip(rows, columns, strict=True):
        domain, raw = row["domain"], row["input"]
        raw_tokens = tokenize(raw)
        static.append(roles(domain, len(re.findall(r"\w+", raw)), 0)[:, :5])
        if domain in ("uml", "flowchart"):
            graph = json.loads(raw)
            if "use_cases" in graph:
                action_names = [x["name"] for x in graph["use_cases"]]
            else:
                action_names = list(
                    dict.fromkeys(
                        n["label"]
                        for n in graph.get("nodes", [])
                        if isinstance(n, dict) and n.get("type") == "action" and n.get("label")
                    )
                )
            actor_names = [
                x["name"] if isinstance(x, dict) else str(x)
                for x in graph.get("actors", [])
            ]
            use_cases = tokenize(" ".join(action_names))
            entities = tokenize(" ".join(actor_names) + " " + " ".join(action_names))
        elif domain == "image":
            graph = json.loads(raw)
            detail = value_strings(graph.get("details", graph))
            entities = tokenize(" ".join(detail) if detail else graph.get("description", raw))
            use_cases = entities
        else:
            entities = raw_tokens
            use_cases = raw_tokens
        keywords = set(entities) - stopwords
        for k in lengths:
            text = [
                tokenizer.decode(crop(entry["columns"][e]["raw_token_ids"], k), skip_special_tokens=True)
                for e in EXPERTS
            ]
            lexical = [tokenize(seq) for seq in text]
            similarities = np.ones((4, 4))
            for a, b in PAIRS:
                similarities[a, b] = similarities[b, a] = rouge(lexical[a], lexical[b])
            d = EXPERTS.index(domain)
            features = []
            for i in range(4):
                words = set(lexical[i])
                recall = len(words & keywords) / max(1, len(keywords))
                fid = (
                    (lcs(use_cases, lexical[i]) / max(1, len(use_cases)), rouge(entities, lexical[i]))
                    if domain == "uml"
                    else ((recall, 0.0) if domain == "image" else (rouge(raw_tokens, lexical[i]), recall))
                )
                collapsed = (
                    bool(
                        re.search(
                            r"\b(?:various|workflow where|workflow involving|multiple processes)\b",
                            text[i],
                            re.IGNORECASE,
                        )
                    )
                    if domain == "uml"
                    else False
                )
                features.append(
                    [
                        *fid,
                        (similarities[i].sum() - 1) / 3,
                        similarities[i, d],
                        similarities[i, 3],
                        np.log1p(len(lexical[i])),
                        np.log1p(len(text[i])),
                        collapsed,
                    ]
                )
            values = np.asarray(features, dtype=np.float32)
            shapes[k].append(
                np.column_stack(
                    (
                        roles(domain, len(re.findall(r"\w+", raw)), 1 - similarities[d, 3]),
                        values - values.mean(0),
                    )
                )
            )
    return {k: np.asarray(value, dtype=np.float32) for k, value in shapes.items()}, np.stack(static)


def preprocess(values, fit_rows):
    sampled = values[fit_rows]
    result = np.clip((values - sampled.mean(axis=(0, 1))) / sampled.std(axis=(0, 1)).clip(1e-5), -5, 5)
    return torch.from_numpy(result.astype(np.float32))


def train(x, q, exact, t, v, config, seed, limit=16):
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    model = Scorer(x.shape[2], config.architecture)
    learned = sum(p.numel() for p in model.parameters())
    if config.architecture == "set" and not 2000 <= learned <= 8000:
        raise ValueError(f"SetRanker parameter budget violation: {learned}")
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.02)
    by_pair = torch.from_numpy(q[:, PAIRS]).float()
    utility = ALPHA * by_pair.amax(-1) + (1 - ALPHA) * by_pair.mean(-1)
    utility -= utility.mean(1, keepdim=True)
    order = np.sort(q, axis=1)
    weights = torch.from_numpy(np.maximum(order[:, -2] - order[:, -3], EPS) ** config.gamma).float()
    weights /= weights[t].mean()
    acceptable = torch.from_numpy(exact)
    snapshots = {}
    for epoch in range(1, limit + 1):
        model.train()
        for batch_indices in torch.randperm(len(t), generator=generator).split(64):
            batch = t[batch_indices.numpy()]
            lp = pair_log_probs(model(x[batch]))
            likelihood = -lp.masked_fill(~acceptable[batch], -torch.inf).logsumexp(1)
            objective = (
                (1 - config.beta) * weights[batch] * likelihood
                - config.beta * (lp.exp() * utility[batch]).sum(1)
            ).mean()
            opt.zero_grad(set_to_none=True)
            objective.backward()
            opt.step()
        if epoch in EPOCHS:
            model.eval()
            with torch.inference_mode():
                snapshots[epoch] = model(x[v]).numpy()
    return snapshots, model, learned
