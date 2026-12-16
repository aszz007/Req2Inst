import time

import torch
from transformers import RepetitionPenaltyLogitsProcessor

from .consensus import candidate, dedupe, family_balanced_whole_mbr
from .data import EXPERTS, atomic, partition, read
from .decode import Cache, Engine
from .prompts import clean_text, encode, generation_config, load, prompt

ARMS = (
    "Engine-Top1",
    "A1-equal",
    "A1S",
    "Beam-A1S",
    "FB-Whole-MBR",
    "FB-Whole-MBR (Equal-Weight)",
    "RawPool-MBR",
    "Solo-A-MBR",
    "Pair-MBR",
)


def consensus(items, route):
    pool = dedupe(items)
    if not pool or any("third" in c["roles"] for c in pool):
        raise ValueError("Invalid candidate pool")
    shard = {"pool": pool, "route": route}
    final, _, synthetic = family_balanced_whole_mbr(shard)
    equal = family_balanced_whole_mbr({"pool": pool, "route": dict(route, weights=[0.5, 0.5])})[0]
    raw = family_balanced_whole_mbr(shard, raw_only=True)
    norm = lambda x: " ".join(x.split())
    roles = [c["roles"] for c in pool if norm(c["text"]) == norm(final)]

    # Seven pre-dedup draws per control. Pair uses no beam or mixed generations.
    def limited(idx):
        return family_balanced_whole_mbr({"pool": dedupe([items[j] for j in idx]), "route": route})[0]

    solo = limited([0, 14, 15, 16, 17, 18, 19])
    pair = limited([0, 1, 14, 15, 16, 20, 21])
    return (final, equal, raw, solo, pair), {
        "synthetic_candidate_selected": synthetic,
        "newly_composed": synthetic and not roles,
        "matching_roles": roles,
        "same_as_expert": any(norm(i["text"]) == norm(final) for i in items[:2]),
        "pool_size": len(pool),
    }


class Backend(Cache):
    tick = 0

    def __init__(self, base, work):
        self.lm = load(base, work / "Adapters", EXPERTS)
        self.model, self.tokenizer = self.lm.model, self.lm.tokenizer
        self.device = torch.device(self.lm.device)
        self.gib = torch.cuda.get_device_properties(0).total_memory / 2**30
        self.kw = generation_config(self.lm)
        self.stop_ids = set(self.kw["eos_token_id"])
        self.cap = self.kw["max_new_tokens"]
        assert self.cap == 512
        assert [self.kw[k] for k in ("temperature", "top_p", "top_k", "repetition_penalty")] == [
            0.3,
            0.85,
            40,
            1.15,
        ]
        self.rep = RepetitionPenaltyLogitsProcessor(self.kw["repetition_penalty"])
        self.boundaries = {i for t, i in self.tokenizer.get_vocab().items() if ":" in t or "Ċ" in t}
        self.switch = self.model.set_adapter
        self.last = time.monotonic()
        self.context = {}

    def heartbeat(self, n):
        print(
            "heartbeat",
            self.context,
            n,
            "allocated MiB",
            round(torch.cuda.memory_allocated() / 2**20),
            "reserved MiB",
            round(torch.cuda.memory_reserved() / 2**20),
            flush=True,
        )

    def trace(self, op, value):
        if time.monotonic() - self.last > 10:
            print(time.time(), self.context, op, value, "token", self.tick, flush=True)
            self.last = time.monotonic()

    def clean(self, ids):
        return clean_text(self.lm, self.tokenizer.decode(ids, skip_special_tokens=True))

    def adjust(self, logits, prompt_ids, paths):
        seq = torch.tensor([prompt_ids + x.ids for x in paths], device=self.device)
        return [self.kw["logits_processor"](seq, self.rep(seq, z)) for z in logits]

    @torch.inference_mode()
    def validate_switch(self, ids):
        assert torch.is_inference_mode_enabled()
        self.model.eval()
        from peft.tuners.lora.bnb import Linear4bit
        from peft.tuners.tuners_utils import BaseTunerLayer

        leaves = [m for m in self.model.modules() if isinstance(m, BaseTunerLayer)]
        if not leaves or any(
            type(m) != Linear4bit or m.merged or m.disable_adapters or not all(e in m.lora_A for e in EXPERTS)
            for m in leaves
        ):
            return "native: unsupported layer"
        if any(
            c.modules_to_save or c.use_dora or c.use_rslora or c.is_prompt_learning
            for c in self.model.peft_config.values()
        ):
            return "native: adapter variant"

        def fast(e):
            if self.model.active_adapter == e:
                return
            for m in leaves:
                m._active_adapter = [e]
            self.model.active_adapter = e
            self.model.base_model.active_adapter = e

        def probe(e):
            t = torch.tensor([ids[:48]], device=self.device)
            return self.forward(e, t, None).logits.detach().clone()

        baseline = {e: probe(e) for e in EXPERTS}
        self.switch = fast
        try:
            for e in EXPERTS:
                out = probe(e)
                if not torch.isfinite(out).all() or not torch.equal(baseline[e], out):
                    raise ValueError("logit mismatch")
        except (ValueError, AttributeError, RuntimeError) as err:
            self.switch = self.model.set_adapter
            self.switch(EXPERTS[0])
            return "native: " + str(err)
        return "cached NF4 leaves verified exact for all four experts"


def generate(work, base):
    rows = partition("test")
    queue = [i for i in range(len(rows)) if not (work / "Fusion/test" / f"{i:04d}.json").exists()]
    if not queue:
        return
    routes = read(work / "Router.json")
    b = Backend(base, work)
    mode = b.validate_switch(encode(b.lm, prompt(rows[2])).input_ids[0].tolist())
    print(mode, flush=True)

    @torch.inference_mode()
    def one(i):
        row = rows[i]
        rid = row["row_id"]
        dest = work / "Fusion/test" / f"{i:04d}.json"
        if dest.is_file():
            return

        def mark(step):
            b.context = {"index": i, "row_id": rid, "step": step, "time": time.time()}

            print(b.context, flush=True)

        mark("prefill")
        start = time.monotonic()
        cols = read(work / "experts/test" / dest.name)["columns"]
        route = dict(**routes["test"][rid], domain=row["domain"])
        a, c = route["pair"]
        assert a != c and len(route["weights"]) == 2
        torch.cuda.reset_peak_memory_stats()
        ids = encode(b.lm, prompt(row)).input_ids[0].tolist()
        engine = Engine(b, ids, route, routes["domain_vs_general_log_bias"][row["domain"]])
        torch.cuda.synchronize()
        pre = time.monotonic() - start
        peak = torch.cuda.max_memory_reserved() / 2**20
        ledger = {}

        def measure(names, fn, overhead):
            mark(names[0])
            torch.cuda.reset_peak_memory_stats()
            t = time.monotonic()
            value = fn()
            torch.cuda.synchronize()
            record = {
                "seconds": time.monotonic() - t + overhead,
                "peak_mib": max(peak, torch.cuda.max_memory_reserved() / 2**20),
            }
            for n in names:
                ledger[n] = record
            return value

        stream = 100000 + i
        top = measure([ARMS[0]], lambda: engine.rollout(["solo"], experts=(a,), seed=stream)[0][0], pre)
        singles = measure(ARMS[1:3], lambda: engine.rollout(list(ARMS[1:3]), seed=stream)[0], pre)
        beams = measure([ARMS[3]], lambda: engine.beam(4, 0.8), pre)
        if len(beams) != 4:
            raise ValueError("Expected four beams")
        items = [candidate(cols[a]["text"], "top1"), candidate(cols[c]["text"], "expert")]
        items.extend(candidate(p.text, "beam") for p in beams)
        sampled = []

        def pool():
            for arm, pair, n, offset, role in (
                ("A1S", (a, c), 8, 0, "samplemix"),
                ("solo", (a,), 6, 8, "samplea"),
                ("solo", (c,), 2, 14, "sampleb"),
            ):
                mark(role)
                paths, _ = engine.rollout([arm] * n, experts=pair, seed=42 + 16 * i + offset)
                items.extend(candidate(p.text, role) for p in paths)
                sampled.extend(paths)
            assert len(items) == 22

        measure(["pool"], pool, ledger[ARMS[3]]["seconds"])
        mark("cpu-consensus")
        t = time.monotonic()
        outputs, composition = consensus(items, route)
        cpu = time.monotonic() - t
        cost = ledger.pop("pool")
        for k in ARMS[4:]:
            ledger[k] = {
                "seconds": cost["seconds"] + cpu,
                "peak_mib": max(cost["peak_mib"], ledger[ARMS[3]]["peak_mib"]),
            }
        values = dict(
            zip(ARMS, [top.text, singles[0].text, singles[1].text, beams[0].text, *outputs], strict=True)
        )
        if not all(x.strip() for x in values.values()):
            raise ValueError("Empty output")
        diag = [{"tokens": len(p.ids), "stop": p.stop} for p in [top, *singles, *beams, *sampled]]
        atomic(
            dest,
            {
                "row_id": rid,
                "route": route,
                "outputs": values,
                "ledger": ledger,
                "composition": composition,
                "candidates": items,
                "stops": diag,
                "single_seed": stream,
                "beam_stops": [p.stop for p in beams],
                "adapter_switch": mode,
                "seconds": time.monotonic() - start,
                "cpu_ablations_seconds": cpu,
            },
        )

    for i in queue:
        one(i)
        torch.cuda.empty_cache()
