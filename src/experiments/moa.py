"""Adapted MoA with joint routing/LoRA training and fixed-expert Oracle outputs."""

import random
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

from .data import atomic, partition, read, references
from .prompts import encode, prompt

DOMAINS = ("text", "image", "uml")


def make(base, work, *, training=False):
    import torch

    from models.language_model import LanguageModel

    from .moa_model import MoA

    torch.manual_seed(42)
    if training:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    lm = LanguageModel(str(base), weight_dtype=torch.bfloat16 if training else torch.float16)
    aliases = work / "MoA" / "Init"
    aliases.mkdir(parents=True, exist_ok=True)
    for domain in DOMAINS:
        link = aliases / f"{domain}_expert"
        if not link.exists():
            link.symlink_to((work / "Adapters" / domain).resolve(), target_is_directory=True)
    return lm, MoA(lm.model, aliases, 64, 128, 0.05)


def save(path, state):
    import torch

    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
        torch.save(state, stream)
        stream.flush()
        import os

        os.fsync(stream.fileno())
    temp.replace(path)


def batches(rows, count, smoke):
    rng = random.Random(42)
    if smoke:
        return [[next(r for r in rows if r["domain"] == d) for d in DOMAINS]]
    result = []
    for _ in range(2):
        stream = []
        for d in DOMAINS:
            pool = sorted((r for r in rows if r["domain"] == d), key=lambda r: r["row_id"])
            stream.extend(rng.sample(pool, count))
        rng.shuffle(stream)
        result.extend(stream[i : i + 16] for i in range(0, len(stream), 16))
    return result


def train(base, work, val, smoke=False):
    import torch
    from transformers import get_cosine_schedule_with_warmup

    from src.training.data_loader import InstructionDataCollator, InstructionDataset

    out = work / "MoA"
    out.mkdir(exist_ok=True)
    if (out / "Finished.json").is_file():
        return
    lm, model = make(base, work, training=True)
    lm.tokenizer.padding_side = "right"
    tr = partition("train")
    trrefs, valrefs = references("train"), references("val")
    schedule = batches(tr, 800, smoke)
    relevant = {r["row_id"]: r for batch in schedule for r in batch}

    def tokenize(r, ref):
        return InstructionDataset(
            [{"input": r["input"], "input_with_prompt": prompt(r), "output": ref[r["row_id"]]}],
            lm.tokenizer,
            4096,
        )[0]

    examples = {rid: tokenize(r, trrefs) for rid, r in relevant.items()}
    vals = [(DOMAINS.index(r["domain"]), tokenize(r, valrefs)) for r in val]
    parameters = model.expert_parameters()
    optimizer = torch.optim.AdamW(parameters.values(), lr=1e-5, weight_decay=0.01)
    scheduler = get_cosine_schedule_with_warmup(optimizer, 0 if smoke else 30, len(schedule))
    collator = InstructionDataCollator(lm.tokenizer, pad_to_multiple_of=8)
    cursor = out / "Resume.pt"
    state = {"step": 0, "seconds": 0.0, "tokens": 0, "peak": 0.0, "best": None, "wait": 0, "validation": []}
    if cursor.is_file():
        restored = torch.load(cursor, map_location="cpu", weights_only=True)
        state = restored["meter"]
        model.load_expert_parameters(restored["parameters"])
        optimizer.load_state_dict(restored["optimizer"])
        scheduler.load_state_dict(restored["scheduler"])
        torch.set_rng_state(restored["cpu_rng"])
        torch.cuda.set_rng_state(restored["cuda_rng"])
    start = perf_counter()
    prior_time = state["seconds"]
    torch.cuda.reset_peak_memory_stats()

    def loss(example, d):
        inp = {k: v.to(model.device) for k, v in collator([example]).items()}
        targets = torch.tensor([d], device=model.device)
        return model.losses(**inp, domain=targets)

    def cpu_parameters():
        return {k: p.detach().cpu() for k, p in parameters.items()}

    steps_per_epoch = 1 if smoke else 150
    for i in range(state["step"], len(schedule)):
        if state["wait"] >= 2:
            break
        model.train()
        batch = [(DOMAINS.index(r["domain"]), examples[r["row_id"]]) for r in schedule[i]]
        target_tokens = sum(int(x["labels"].ne(-100).sum()) for _, x in batch)
        if not target_tokens:
            raise ValueError("MoA optimizer step has no supervised tokens")
        optimizer.zero_grad(set_to_none=True)
        for domain, item in batch:
            nll, gate = loss(item, domain)
            (nll / target_tokens + gate / (len(batch) * len(model.routers))).backward()
            state["tokens"] += int(item["attention_mask"].sum())
        torch.nn.utils.clip_grad_norm_(parameters.values(), 0.1, error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        step = state["step"] = i + 1
        if step % (1 if smoke else 50) == 0 or step == len(schedule):
            model.eval()
            with torch.no_grad():
                results = [(float(nll), float(gate)) for d, item in vals for nll, gate in (loss(item, d),)]
            score = sum(x[0] for x in results) / sum(int(x["labels"].ne(-100).sum()) for _, x in vals)
            score += sum(x[1] for x in results) / (len(vals) * len(model.routers))
            import math

            if not math.isfinite(score):
                raise ValueError("MoA validation produced non-finite loss")
            state["validation"].append([step, score])
            if state["best"] is None or score < state["best"]["loss"] - 1e-4:
                name = f"Best-{step}.pt"
                save(out / name, cpu_parameters())
                state["best"] = {"loss": score, "step": step, "file": name}
                state["wait"] = 0
            else:
                state["wait"] += 1
        if step % (1 if smoke else 10) == 0 or step == len(schedule):
            state["seconds"] = prior_time + perf_counter() - start
            state["peak"] = max(state["peak"], torch.cuda.max_memory_reserved() / 2**20)
            save(
                cursor,
                {
                    "parameters": cpu_parameters(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "meter": state,
                    "cpu_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state(),
                },
            )
            print("MoA optimizer step", step, flush=True)
    if state["best"] is None:
        raise ValueError("MoA has no validation-selected checkpoint")
    atomic(
        out / "Finished.json",
        dict(
            **state,
            epoch=state["step"] / steps_per_epoch,
            trainable_parameters=sum(p.numel() for p in parameters.values()),
            flops_base_token_proxy=6 * sum(p.numel() for p in model.base.parameters()) * state["tokens"],
            flops_note="Stored parameter numel proxy; adapter FLOPs are not normalized here",
        ),
    )


def predict(base, work, part, rows):
    import torch

    from .moa_model import dispatch

    out = work / "MoA"
    folder = out / part
    pending = [(i, r) for i, r in enumerate(rows) if not (folder / f"{i:04d}.json").is_file()]
    if not pending:
        return
    lm, model = make(base, work)
    best = read(out / "Finished.json")["best"]["file"]
    state = torch.load(out / best, map_location="cpu", weights_only=True)
    model.load_expert_parameters(state)
    model.eval()
    from .batch import by_domain, write_rows
    from .data import signature

    identity = signature(out / best)
    routes = {}
    columns = {}
    with torch.no_grad():
        for i, r in enumerate(rows):
            rid = r["row_id"]
            path = work / "MoARoutes" / part / f"{i:04d}.json"
            if path.exists():
                entry = read(path)
                assert entry["row_id"] == rid
                routes[rid] = entry["decision"]
                continue
            torch.cuda.reset_peak_memory_stats()
            start = perf_counter()
            enc = encode(lm, prompt(r))
            _, logits = model.layers(enc.input_ids, enc.attention_mask, enc.attention_mask.sum(-1) - 1)
            votes = [DOMAINS[v] for v in logits[:, 0].argmax(-1).tolist()]
            torch.cuda.synchronize()
            routes[rid] = {
                "selected": votes[-1],
                "layer_predictions": votes,
                "route": {
                    "seconds": perf_counter() - start,
                    "peak_mib": torch.cuda.max_memory_reserved() / 2**20,
                },
            }
            atomic(path, {"row_id": rid, "decision": routes[rid]})
        for index, d in enumerate(DOMAINS):
            with dispatch(index):
                columns[d] = by_domain(lm, work / "Transactions" / "MoA" / part, rows, d, identity)
    write_rows(folder, rows, columns, routes)
