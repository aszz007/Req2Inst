"""Whole-instruction voting with family-balanced support and optional section synthesis."""

import re
from functools import lru_cache

import numpy as np
from rouge_score.tokenizers import DefaultTokenizer

SECTIONS = ("Definition", "Emphasis & Caution", "Things to Avoid")
HEADER = re.compile(
    r"(?im)^[ \t]*(?:\*{1,2})?(Definition|Emphasis & Caution|Things to Avoid)(?:\*{1,2})?\s*:(?:\*{1,2})?"
)


def split(text):
    matches = list(HEADER.finditer(text))
    if [m[1].casefold() for m in matches] != [s.casefold() for s in SECTIONS]:
        return None
    parts = [
        text[m.end() : matches[i + 1].start() if i < 2 else len(text)].strip() for i, m in enumerate(matches)
    ]
    return parts if all(parts) else None


def join(parts):
    return "\n".join(f"{heading}: {part}" for heading, part in zip(SECTIONS, parts, strict=True))


TOK = DefaultTokenizer(use_stemmer=True)


@lru_cache(maxsize=4096)
def stem(value):
    return tuple(TOK.tokenize(value))


def lcs(a, b):
    bits = {}
    for i, word in enumerate(b):
        bits[word] = bits.get(word, 0) | (1 << i)
    state = 0
    for word in a:
        union = state | bits.get(word, 0)
        state = union & ~(union - ((state << 1) | 1))
    return state.bit_count()


def rouge(a, b):
    left, right = stem(a), stem(b)
    return 2 * lcs(left, right) / (len(left) + len(right)) if left and right else 0.0


def candidate(text, role, tokens=None):
    return {
        "text": text.strip(),
        "roles": [role],
        "length": tokens if tokens is not None else len(stem(text)),
    }


def dedupe(items):
    unique = {}
    for item in items:
        key = " ".join(item["text"].split())
        if not key:
            continue
        if key in unique:
            row = unique[key]
            row["roles"] = sorted(set(row["roles"] + item["roles"]))
        else:
            unique[key] = {**item}
    return list(unique.values())


def family_of(roles):
    rs = set(roles)
    if rs == {"third"}:
        return "third"
    if (rs & {"expert", "sampleb"}) and not (rs & {"top1", "samplea", "a1", "a1gs", "beam", "samplemix"}):
        return "B"
    if (rs & {"top1", "samplea"}) and not (rs & {"expert", "sampleb", "a1", "a1gs", "beam", "samplemix"}):
        return "A"
    return "M"


def family_balanced_whole_mbr(shard, raw_only=False):
    """Assign half the mass to mixed drafts and split the rest by router weight.
    Compare legal drafts with an optional candidate built from the best sections.
    """
    raw_pool = [c for c in shard["pool"] if set(c["roles"]) != {"posthoc"}]
    wa, wb = shard["route"]["weights"]
    fams = [family_of(c["roles"]) for c in raw_pool]
    w = np.zeros(len(raw_pool), dtype=float)
    for k, mass in (("A", 0.5 * wa), ("M", 0.5), ("B", 0.5 * wb)):
        idx = [i for i, f in enumerate(fams) if f == k]
        if idx:
            w[idx] = mass / len(idx)
    if w.sum() <= 0:
        w = np.ones(len(raw_pool), dtype=float)
    w /= w.sum()

    raw_parts = [split(c["text"]) for c in raw_pool]
    legal_idx = [i for i, p in enumerate(raw_parts) if p is not None]
    legal_mask = np.array([p is not None for p in raw_parts])

    # Synthesize 3-section consensus candidate
    if legal_idx:
        wl = w[legal_idx]
        wl = wl / wl.sum()
        chosen_sec = []
        for j in range(3):
            sj = [raw_parts[i][j] for i in legal_idx]
            mat = np.array([[rouge(a, b) for b in sj] for a in sj])
            chosen_sec.append(sj[int(np.argmax(mat @ wl))])
        ph_text = join(chosen_sec)
    else:
        ph_text = raw_pool[0]["text"]

    # Whole-sequence ROUGE-L consensus against raw support
    w_raw = np.array([[rouge(a["text"], b["text"]) for b in raw_pool] for a in raw_pool])
    u_raw = w_raw @ w
    if legal_mask.any():
        u_raw = np.where(legal_mask, u_raw, -np.inf)
    best_raw = int(np.argmax(u_raw))
    if raw_only:
        if not legal_idx:
            raise ValueError("No legal raw candidate")
        return raw_pool[best_raw]["text"]
    ph_w = np.array([rouge(ph_text, c["text"]) for c in raw_pool])
    u_ph = float(ph_w @ w)
    picked_posthoc = bool(u_ph > u_raw[best_raw])
    final_text = ph_text if picked_posthoc else raw_pool[best_raw]["text"]
    return final_text, ph_text, picked_posthoc
