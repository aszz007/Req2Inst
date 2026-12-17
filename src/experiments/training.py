"""Train individual LoRA adapters and the budget-matched baseline."""

import inspect
import random
from bisect import bisect_left
from collections import defaultdict
from pathlib import Path
from time import perf_counter

from .data import atomic, read
from .prompts import records


def matching_schedule(lengths, target_tokens, slots, width=128, seed=42):
    if not slots or not lengths or min(lengths) < 1:
        raise ValueError("Empty training budget")
    items = defaultdict(list)
    for i, length in enumerate(lengths):
        items[length].append(i)
    support = sorted(items)
    if not support[0] * slots <= target_tokens <= support[-1] * slots:
        raise ValueError("Expert token total outside the range of complete specific-template samples")
    rng = random.Random(seed)
    order = []
    while len(order) < slots:
        epoch = list(range(len(lengths)))
        rng.shuffle(epoch)
        order.extend(epoch[: slots - len(order)])
    delta = target_tokens - sum(lengths[i] for i in order)
    # Spread changes across the original shuffled sequence. Limit each
    # replacement to a nearby length until a larger offset is necessary.
    positions = list(range(slots))
    rng.shuffle(positions)
    for max_edit in (32, 96, 256, 1024, support[-1]):
        for index in positions:
            if not delta:
                return order
            length = lengths[order[index]]
            change = min(abs(delta), max_edit)
            if delta > 0:
                j = bisect_left(support, length + change + 1) - 1
            else:
                j = bisect_left(support, length - change)
            candidate = support[j]
            if candidate != length:
                order[index] = rng.choice(items[candidate])
                delta -= candidate - length
    if delta:
        # Try a two-example exchange for a residual that no single item can close.
        position_for = {lengths[order[i]]: i for i in positions}
        pool = set(support)
        for a, ia in position_for.items():
            for b, ib in position_for.items():
                if ia == ib:
                    continue
                for x in support:
                    y = a + b + delta - x
                    if y in pool:
                        order[ia], order[ib] = rng.choice(items[x]), rng.choice(items[y])
                        return order
        raise ValueError(f"Exact token budget has a residual of {delta} complete-example tokens")
    return order


NAME = ("text", "image", "uml", "general", "single", "specific", "tagged", "matched")


def train(base, work, arm, smoke=False):
    import torch
    from torch.utils.data import SequentialSampler, Subset
    from transformers import Trainer, TrainerCallback, TrainingArguments, set_seed

    from src.training import base_trainer as historical
    from src.training.lora_trainer import LoRATrainer

    dest = work / "Adapters" / arm
    receipt = dest / "Finished.json"
    if receipt.exists():
        return
    set_seed(42)
    rank = 256 if arm == "matched" else 64
    dest.mkdir(parents=True, exist_ok=True)
    unified = arm in ("single", "tagged")
    specific_expert = arm in NAME[:3]
    expert = arm if specific_expert else "general"
    expected = None
    target_steps = 0
    if arm == "matched" and not smoke:
        experts = [read(work / "Adapters" / d / "Finished.json") for d in NAME[:4]]
        target_steps = sum(x["steps"] for x in experts)
        expected = sum(x["non_padding_tokens"] for x in experts)

    class FixedSplit(LoRATrainer):
        def prepare_data(self):
            tr = records("train", expert, unified, arm == "tagged")
            val = records("val", expert, unified, arm == "tagged")
            if smoke:
                tr.sort(key=lambda item: -len(item["input"]))
                tr, val = tr[:2], val[:2]
            self._raw_train_data = self.train_dataset = tr
            self._raw_val_data = self.val_dataset = val
            self._raw_test_data = self.test_dataset = []
            self.train_cfg.num_epochs = 1 if smoke else self._get_num_epochs_from_data()
            self.train_cfg.max_seq_length = 4096
            return bool(tr and val)

        def _get_batch_config(self):
            return (1, 1) if smoke else super()._get_batch_config()

    class Ledger(TrainerCallback):
        def on_save(self, args, state, control, **kwargs):
            folder = Path(args.output_dir) / f"checkpoint-{state.global_step}"
            # An interrupted checkpoint is ignored at resume until accounting is complete.
            atomic(folder / "Accounting.json", accounting(state))

        def on_step_end(self, args, state, control, **kwargs):
            if state.global_step == state.max_steps:
                control.should_evaluate = True
                control.should_save = True
            return control

    def accounting(state):
        early = next(
            (
                c
                for c in trainer.callback_handler.callbacks
                if isinstance(c, historical.NaNAwareEarlyStoppingCallback)
            ),
            None,
        )
        stopping = (
            {k: getattr(early, k) for k in ("best_metric", "patience_counter", "nan_count")}
            if early
            else None
        )
        return {
            "steps": int(state.global_step),
            "epoch": state.epoch,
            "non_padding_tokens": tokens,
            "seconds": previous["seconds"] + perf_counter() - started,
            "peak_mib": max(previous["peak_mib"], torch.cuda.max_memory_reserved() / 2**20),
            "trainer_flos": state.total_flos,
            "early_stopping_state": stopping,
        }

    class MeteredTrainer(Trainer):
        def _get_train_sampler(self, *args, **kwargs):
            if arm == "matched" or smoke:
                return SequentialSampler(self.train_dataset)
            return super()._get_train_sampler(*args, **kwargs)

        def train(self, *args, **kwargs):
            if latest:
                kwargs["resume_from_checkpoint"] = latest
            return super().train(*args, **kwargs)

        def training_step(self, model, inputs, *args, **kwargs):
            nonlocal tokens
            tokens += int(inputs["attention_mask"].sum().item())
            return super().training_step(model, inputs, *args, **kwargs)

        def _load_best_model(self):
            if arm == "matched" and not smoke:
                self.model.save_pretrained(work / "Adapters" / "matched-last")
            return super()._load_best_model()

    path = dest / "training_checkpoints"
    eligible = [p for p in path.glob("checkpoint-*") if (p / "Accounting.json").is_file()]
    latest = str(max(eligible, key=lambda p: int(p.name.rsplit("-", 1)[1]))) if eligible else None
    previous = (
        read(Path(latest) / "Accounting.json")
        if latest
        else {"seconds": 0.0, "peak_mib": 0.0, "non_padding_tokens": 0}
    )
    tokens = previous["non_padding_tokens"]
    started = perf_counter()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    runner = FixedSplit(
        expert,
        "lora_moe" if arm in NAME[:4] else "lora_single",
        base_model_path=str(base),
        output_dir=str(dest),
        use_4bit=False,
        use_rtx4090_optimization=True,
        lora_rank=rank,
        lora_alpha=2 * rank,
        use_domain_templates=not unified,
    )
    if not runner.prepare_data() or not runner.setup_model():
        raise RuntimeError(f"Setup failed for {arm}")
    model = runner.model
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if expected is not None and trainable != sum(x["trainable_parameters"] for x in experts):
        raise ValueError("r256 parameter count differs from the combined r64 experts")
    trainer = None
    argument_keys = inspect.signature(TrainingArguments).parameters

    def arguments(**kwargs):
        kwargs.update(seed=42, data_seed=42, save_total_limit=2)
        if "restore_callback_states_from_checkpoint" in argument_keys:
            kwargs["restore_callback_states_from_checkpoint"] = True
        if smoke:
            kwargs.update(max_steps=1, eval_steps=1, save_steps=1, dataloader_num_workers=0)
            kwargs.pop("dataloader_prefetch_factor", None)
        elif arm == "matched":
            period = min(kwargs["eval_steps"], max(1, target_steps // 8))
            kwargs.update(max_steps=target_steps, eval_steps=period, save_steps=period)
        return TrainingArguments(**kwargs)

    def make_trainer(**kwargs):
        nonlocal trainer
        if arm == "matched" and not smoke:
            original = kwargs["train_dataset"]
            lengths = [int(original[i]["attention_mask"].sum().item()) for i in range(len(original))]
            accumulation = kwargs["args"].gradient_accumulation_steps
            indices = matching_schedule(lengths, expected, target_steps * accumulation)
            kwargs["train_dataset"] = Subset(original, indices)
            # The fixed-budget run completes, while preserving the best
            # validation checkpoint with the same metric used by the experts.
            kwargs["callbacks"] = kwargs["callbacks"][:1]
        for callback in kwargs["callbacks"]:
            if isinstance(callback, historical.NaNAwareEarlyStoppingCallback):
                for key, value in (previous.get("early_stopping_state") or {}).items():
                    setattr(callback, key, value)
        kwargs["callbacks"].append(Ledger())
        trainer = MeteredTrainer(**kwargs)
        return trainer

    # Restrict the Trainer overrides to this single-process training call.
    original = historical.Trainer, historical.TrainingArguments
    try:
        historical.Trainer, historical.TrainingArguments = make_trainer, arguments
        if not runner.train():
            raise RuntimeError(f"Historical training failed for {arm}")
    finally:
        historical.Trainer, historical.TrainingArguments = original
    state = trainer.state
    details = accounting(state)
    if "best_model_checkpoint" in vars(state) and not state.best_model_checkpoint:
        raise RuntimeError(f"No validation checkpoint for {arm}")
    if expected is not None:
        if (tokens, state.global_step) != (expected, target_steps):
            raise ValueError(
                f"Training budget mismatch: {tokens}/{state.global_step} != {expected}/{target_steps}"
            )
        if not (work / "Adapters/matched-last/adapter_config.json").is_file():
            raise RuntimeError("Missing step-aligned terminal checkpoint")
    if not (dest / "adapter_model.safetensors").is_file():
        raise RuntimeError(f"Missing saved adapter for {arm}")
    atomic(
        receipt,
        dict(
            **details,
            trainable_parameters=trainable,
            validation_best=state.best_model_checkpoint,
            validation_best_loss=state.best_metric,
            limits={
                "train_tokens": 4096,
                "epochs": runner.train_cfg.num_epochs,
                "matched_steps": target_steps or None,
                "matched_tokens": expected,
            },
        ),
    )
