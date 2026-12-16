"""Immutable batch transactions. All state required to resume is in each commit."""

import base64
import gc
from time import perf_counter

import torch

from .data import EXPERTS, atomic, digest, read, signature

SIZES = {"text": 16, "image": 16, "uml": 8, "general": 12}


def state():
    def encode(t):
        return base64.b64encode(t.cpu().numpy().tobytes()).decode("ascii")

    return [encode(torch.get_rng_state()), *(encode(t) for t in torch.cuda.get_rng_state_all())]


def restore(states):
    def tensor(t):
        return torch.frombuffer(bytearray(base64.b64decode(t)), dtype=torch.uint8)

    if len(states) != 1 + torch.cuda.device_count():
        raise RuntimeError("GPU count changed")
    torch.set_rng_state(tensor(states[0]))
    torch.cuda.set_rng_state_all([tensor(t) for t in states[1:]])


def safe(render, group):
    before = state()
    try:
        return render(group)
    except torch.cuda.OutOfMemoryError:
        if len(group) == 1:
            raise
    gc.collect()
    torch.cuda.empty_cache()
    restore(before)
    half = len(group) // 2
    print("OOM retry split", len(group), half, flush=True)
    return safe(render, group[:half]) + safe(render, group[half:])


def stream(folder, rows, size, render, identity):
    if not rows:
        return {}
    torch.manual_seed(42)
    prev = digest([identity, size, [x["row_id"] for x in rows], 42])
    values = {}
    for start in range(0, len(rows), size):
        chunk = rows[start : start + size]
        path = folder / f"{start:04d}.json"
        ids = [x["row_id"] for x in chunk]
        if path.is_file():
            saved = read(path)
            if saved["previous"] != prev or saved["ids"] != ids:
                raise RuntimeError(f"Batch chain changed at {path}")
            restore(saved["rng"])
        else:
            outputs = safe(render, chunk)
            if len(outputs) != len(ids):
                raise ValueError("Missing batch outputs")
            saved = {"previous": prev, "ids": ids, "outputs": outputs, "rng": state()}
            atomic(path, saved)
            print(folder.name, start + len(chunk), "/", len(rows), flush=True)
        prev = digest(saved)
        values.update(zip(ids, saved["outputs"], strict=True))
    if len(values) != len(rows):
        raise ValueError("Repeated IDs")
    return values


def trim(ids, stops):
    for i, k in enumerate(ids):
        if k in stops:
            return ids[: i + 1]
    return ids


def decode(lm, inputs, started):
    from .prompts import clean_text, generation_config

    cfg = generation_config(lm)
    width = inputs["input_ids"].shape[1]
    if width > 4096:
        raise ValueError("Input limit")
    output = lm._model_generate(inputs, cfg)[:, width:].tolist()
    lengths = inputs["attention_mask"].sum(1).tolist()
    decoded = lm.tokenizer.batch_decode(output, skip_special_tokens=True)
    values = []
    for ids, txt, length in zip(output, decoded, lengths, strict=True):
        ids = trim(ids, cfg["eos_token_id"])
        text = clean_text(lm, txt)
        if not ids or not text.strip():
            raise RuntimeError("Empty completion")
        values.append({"text": text, "raw_token_ids": ids, "input_tokens": length})
    torch.cuda.synchronize()
    elapsed = perf_counter() - started
    peak = torch.cuda.max_memory_reserved() / 2**20
    for v in values:
        v.update(seconds=elapsed / len(values), batch_seconds=elapsed, batch_size=len(values), peak_mib=peak)
    return values


def batch_text(lm, rows, arm):
    from .prompts import prompt

    torch.cuda.reset_peak_memory_stats()
    started = perf_counter()
    prompts = [lm._suppress_thinking(prompt(x, arm in ("single", "tagged"), arm == "tagged")) for x in rows]
    if lm.tokenizer.padding_side != "left":
        raise RuntimeError("Expected left padding")
    inputs = lm.tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=4096).to(
        lm.device
    )
    return decode(lm, inputs, started)


def by_domain(lm, root, rows, name, identity, combined=False):
    result = {}
    for d in ["general"] if combined else EXPERTS[:3]:
        subset = [r for r in rows if combined or r["domain"] == d]
        result.update(
            stream(
                root / (name + "-" + d),
                subset,
                SIZES[d],
                lambda batch: batch_text(lm, batch, name),
                [identity, name, d],
            )
        )
    return result


def write_rows(folder, rows, columns, extra=None):
    for i, row in enumerate(rows):
        rid = row["row_id"]
        item = {"row_id": rid, "columns": {key: col[rid] for key, col in columns.items()}}
        if extra:
            item.update(extra[rid])
        dest = folder / f"{i:04d}.json"
        if dest.exists():
            if read(dest) != item:
                raise RuntimeError(f"Inconsistent derived row {dest}")
        else:
            atomic(dest, item)


def solos(base, work, part, arm, rows):
    from .prompts import load

    folder = work / arm / part
    if all((folder / f"{i:04d}.json").exists() for i in range(len(rows))):
        return
    root = work / "Transactions" / arm / part
    if arm == "matched-last":

        def sha(n):
            return signature(work / "Adapters" / n / "adapter_model.safetensors")

        if sha("matched") == sha("matched-last"):
            col = {}
            for i, r in enumerate(rows):
                rec = read(work / "matched" / part / f"{i:04d}.json")
                assert rec["row_id"] == r["row_id"]
                col[r["row_id"]] = rec["columns"]["matched"]
            write_rows(folder, rows, {arm: col})
            return
    names = EXPERTS if arm == "experts" else (arm,)
    lm = load(base, work / "Adapters", names)
    columns = {}
    for name in names:
        lm.model.set_adapter(name)
        identity = signature(work / "Adapters" / name / "adapter_model.safetensors")
        columns[name] = by_domain(lm, root, rows, name, identity, name == "general")
    write_rows(folder, rows, columns)
