"""Qwen3 with the sequence-level MoA routing specified for Req2Inst."""

import json
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from transformers.masking_utils import (
    create_causal_mask,
    create_sliding_window_causal_mask,
)

DOMAINS = ("text", "image", "uml")
PROJECTIONS = ("q_proj", "k_proj", "v_proj", "o_proj")
ALL_PROJECTIONS = PROJECTIONS + ("gate_proj", "up_proj", "down_proj")
_dispatch = ContextVar("moa_dispatch")


@contextmanager
def dispatch(groups):
    token = _dispatch.set(groups)
    try:
        yield
    finally:
        _dispatch.reset(token)


class ExpertProjection(nn.Module):
    def __init__(self, base, adapters, scale, dropout):
        super().__init__()
        self.base = base
        self.a = nn.ParameterList(
            nn.Parameter(a.to(device=base.weight.device, dtype=torch.float32)) for a, _ in adapters
        )
        self.b = nn.ParameterList(
            nn.Parameter(b.to(device=base.weight.device, dtype=torch.float32)) for _, b in adapters
        )
        self.scale = scale
        self.dropout = nn.Dropout(dropout)

    def forward(self, states):
        out = self.base(states)
        groups = _dispatch.get()
        if isinstance(groups, int):
            return (out + self.delta(states, groups)).to(out.dtype)
        for expert, index in enumerate(groups):
            if index.numel():
                selected = out.index_select(0, index)
                update = self.delta(states.index_select(0, index), expert)
                out = out.index_copy(0, index, (selected + update).to(out.dtype))
        return out

    def delta(self, states, expert):
        x = self.dropout(states.to(self.a[expert].dtype))
        return F.linear(F.linear(x, self.a[expert]), self.b[expert]) * self.scale


class MoA(nn.Module):
    """Three Qwen3 adapters with an independently supervised router at each layer."""

    def __init__(self, base, adapters: Path, rank, alpha, dropout):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.active_expert = 0
        self.checkpoint_layers = True
        self.routers = nn.ModuleList()
        self.projections = []
        targets = None
        for expert in DOMAINS:
            config = json.loads((adapters / f"{expert}_expert" / "adapter_config.json").read_bytes())
            modules = set(config["target_modules"])
            if targets is None:
                targets = PROJECTIONS if modules == set(PROJECTIONS) else ALL_PROJECTIONS
            if (
                config["r"] != rank
                or config["lora_alpha"] != alpha
                or modules != set(targets)
                or config.get("bias") != "none"
                or config.get("use_dora")
                or config.get("use_rslora")
                or config.get("fan_in_fan_out")
                or config.get("rank_pattern")
                or config.get("alpha_pattern")
            ):
                raise ValueError(f"MoA adapter configuration mismatch: {expert}")
        states = [
            load_file(adapters / f"{expert}_expert" / "adapter_model.safetensors") for expert in DOMAINS
        ]
        for index, layer in enumerate(base.model.layers):
            router = nn.Linear(base.config.hidden_size, len(DOMAINS), device=self.device)
            nn.init.normal_(router.weight, std=base.config.initializer_range)
            nn.init.zeros_(router.bias)
            self.routers.append(router)
            for name in targets:
                block = "self_attn" if name in PROJECTIONS else "mlp"
                owner = getattr(layer, block)
                projection = getattr(owner, name)
                prefix = f"base_model.model.model.layers.{index}.{block}.{name}"
                experts = [
                    (state.pop(f"{prefix}.lora_A.weight"), state.pop(f"{prefix}.lora_B.weight"))
                    for state in states
                ]
                if any(
                    a.shape != (rank, projection.in_features) or b.shape != (projection.out_features, rank)
                    for a, b in experts
                ):
                    raise ValueError(f"MoA tensor shape mismatch: {prefix}")
                replacement = ExpertProjection(projection, experts, alpha / rank, dropout)
                setattr(owner, name, replacement)
                self.projections.append(replacement)
        if any(states):
            raise ValueError("Unconsumed LoRA tensors")

    @property
    def device(self):
        return self.get_input_embeddings().weight.device

    @property
    def generation_config(self):
        return self.base.generation_config

    @property
    def config(self):
        return self.base.config

    def get_input_embeddings(self):
        return self.base.get_input_embeddings()

    def set_adapter(self, expert):
        self.active_expert = DOMAINS.index(expert)

    def forward(self, **inputs):
        """Use a single selected expert for the complete fresh decode."""
        with dispatch(self.active_expert):
            return self.base(**inputs)

    def expert_parameters(self):
        return {name: value for name, value in self.named_parameters() if value.requires_grad}

    def load_expert_parameters(self, state):
        params = self.expert_parameters()
        if set(params) != set(state) or any(params[k].shape != v.shape for k, v in state.items()):
            raise ValueError("MoA checkpoint tensor structure differs")
        with torch.no_grad():
            for key, parameter in params.items():
                parameter.copy_(state[key])

    def layers(self, input_ids, attention_mask, prompt_end, domain=None, forced=None):
        """Compute slot logits at the last real prompt token before each block."""
        decoder = self.base.model
        hidden = decoder.embed_tokens(input_ids)
        cache_position = torch.arange(hidden.size(1), device=hidden.device)
        position_ids = cache_position.unsqueeze(0)
        mask_options = {
            "config": decoder.config,
            "input_embeds": hidden,
            "attention_mask": attention_mask,
            "cache_position": cache_position,
            "past_key_values": None,
            "position_ids": position_ids,
        }
        masks = {"full_attention": create_causal_mask(**mask_options)}
        if decoder.has_sliding_layers:
            masks["sliding_attention"] = create_sliding_window_causal_mask(**mask_options)
        rotary = decoder.rotary_emb(hidden, position_ids)
        rows = torch.arange(hidden.size(0), device=hidden.device)
        supervised_groups = None
        if domain is not None:
            supervised_groups = tuple(
                (domain == expert).nonzero().flatten() for expert in range(len(DOMAINS))
            )
        routes = []
        for block, router in zip(decoder.layers, self.routers, strict=True):
            logits = router(hidden[rows, prompt_end].float())
            routes.append(logits)
            groups = forced if forced is not None else supervised_groups
            if groups is None:
                if hidden.size(0) != 1:
                    raise ValueError("MoA routing inference accepts one prompt at a time")
                groups = int(logits.argmax(-1).item())

            def apply_layer(x, layer=block, active=groups):
                with dispatch(active):
                    return layer(
                        x,
                        attention_mask=masks[layer.attention_type],
                        position_ids=position_ids,
                        cache_position=cache_position,
                        position_embeddings=rotary,
                        use_cache=False,
                    )

            if self.training and self.checkpoint_layers:
                hidden = checkpoint(apply_layer, hidden, use_reentrant=False)
            else:
                hidden = apply_layer(hidden)
        return decoder.norm(hidden), torch.stack(routes)

    def losses(self, input_ids, attention_mask, labels, domain):
        prompt_end = labels.ne(-100).to(torch.int64).argmax(-1) - 1
        hidden, decision = self.layers(input_ids, attention_mask, prompt_end, domain)
        targets = labels[:, 1:]
        mask = targets.ne(-100)
        lm_logits = self.base.lm_head(hidden[:, :-1][mask]).float()
        lm_loss = F.cross_entropy(lm_logits, targets[mask], reduction="sum")
        router_loss = F.cross_entropy(
            decision.flatten(0, 1), domain.repeat(len(self.routers)), reduction="sum"
        )
        return lm_loss, router_loss
