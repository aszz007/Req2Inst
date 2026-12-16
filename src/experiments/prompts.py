"""NF4 model, templates, tokenization and generation."""

import json

from config.settings import get_inference_config
from models.prompt_templates import (
    GeneralInstructionTemplate,
    ImageInstructionTemplate,
    TextInstructionTemplate,
    FlowChartInstructionTemplate,
)

from .data import partition, references

TEMPLATES = {
    "text": TextInstructionTemplate,
    "image": ImageInstructionTemplate,
    "uml": FlowChartInstructionTemplate,
}

TAGS = {"text": "[TEXT]", "image": "[IMAGE]", "uml": "[UML]", "flowchart": "[UML]"}
INPUT_LIMIT = 4096


def prompt(row, unified=False, tagged=False):
    domain, raw = row["domain"], row["input"]
    if not unified:
        return TEMPLATES[domain].build_prompt(raw)
    text = GeneralInstructionTemplate.build_prompt(
        json.loads(raw) if domain in ("uml", "flowchart") else raw, force_type=("flowchart" if domain == "uml" else domain)
    )
    if tagged:
        start = "<|im_start|>user\n"
        if text.count(start) != 1:
            raise ValueError("Historical template changed its user turn")
        text = text.replace(start, start + TAGS[domain] + "\n", 1)
    return text


def records(part, expert, unified, tagged=False):
    if part not in ("train", "val"):
        raise ValueError("Test labels are sealed off from training")
    refs = references(part)
    return [
        {
            "input": r["input"],
            "input_with_prompt": prompt(r, unified, tagged),
            "output": refs[r["row_id"]],
            "data_type": r["domain"],
        }
        for r in partition(part)
        if expert in ("general", r["domain"])
    ]


def generation_config(lm):
    cfg = get_inference_config()
    return lm._build_generation_config(
        cfg.max_new_tokens, cfg.temperature, cfg.top_p, cfg.top_k, cfg.repetition_penalty
    )


def encode(lm, prompt_text):
    return lm.tokenizer(
        [lm._suppress_thinking(prompt_text)],
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=INPUT_LIMIT,
    ).to(lm.device)


def clean_text(lm, text):
    from src.experts.base_expert import BaseExpert

    return BaseExpert._normalize_instruction(None, lm._post_process_text(text))


def load(base, paths, expert_names):
    from peft import PeftModel

    from models.language_model import LanguageModel

    lm = LanguageModel(str(base), use_4bit=True)
    if not lm.use_4bit or not lm.model.is_loaded_in_4bit:
        raise RuntimeError("Historical NF4 model is required")
    names = list(expert_names)
    lm.model = PeftModel.from_pretrained(lm.model, str(paths / names[0]), adapter_name=names[0])
    for name in names[1:]:
        lm.model.load_adapter(str(paths / name), adapter_name=name)
    lm.model.eval()
    return lm
