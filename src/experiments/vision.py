import json
from pathlib import Path
from time import perf_counter

import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoTokenizer, Qwen3VLProcessor

from .batch import decode, stream, trim
from .data import DATA, ROOT, atomic, read
from .prompts import generation_config, prompt


def load_qwen3vl_processor(model_dir: Path) -> Qwen3VLProcessor:
    """Construct Qwen3VLProcessor for image+text without requiring torchvision video processor."""
    img_proc = AutoImageProcessor.from_pretrained(str(model_dir), use_fast=False)
    tok = AutoTokenizer.from_pretrained(str(model_dir))
    ct_path = model_dir / "chat_template.json"
    chat_template = (
        json.loads(ct_path.read_text("utf-8"))["chat_template"] if ct_path.exists() else tok.chat_template
    )

    proc = Qwen3VLProcessor.__new__(Qwen3VLProcessor)
    proc.image_processor = img_proc
    proc.tokenizer = tok
    proc.video_processor = None
    proc.chat_template = chat_template
    proc.image_token = getattr(tok, "image_token", None) or "<|image_pad|>"
    proc.video_token = getattr(tok, "video_token", None) or "<|video_pad|>"
    proc.image_token_id = getattr(tok, "image_token_id", None) or tok.convert_tokens_to_ids(proc.image_token)
    proc.video_token_id = getattr(tok, "video_token_id", None) or tok.convert_tokens_to_ids(proc.video_token)
    proc.vision_start_token = getattr(tok, "vision_start_token", None) or "<|vision_start|>"
    proc.vision_end_token = getattr(tok, "vision_end_token", None) or "<|vision_end|>"
    proc.vision_start_token_id = getattr(tok, "vision_start_token_id", None) or tok.convert_tokens_to_ids(
        proc.vision_start_token
    )
    proc.vision_end_token_id = getattr(tok, "vision_end_token_id", None) or tok.convert_tokens_to_ids(
        proc.vision_end_token
    )
    return proc


"""Keep visual and structured candidates paired, with a continuous stream across paired batches."""


def collate(items, pad):
    width = max(x["input_ids"].size(1) for x in items)
    result = {}
    for key in items[0]:
        values = [x[key] for x in items]
        if key in ("input_ids", "attention_mask", "token_type_ids", "mm_token_type_ids"):
            values = [
                torch.nn.functional.pad(v, (width - v.size(1), 0), value=pad if key == "input_ids" else 0)
                for v in values
            ]
        result[key] = torch.cat(values, dim=0).to("cuda")
    return result


def paired(language, processor, assets, rows, folder, messages):
    modes = ("DirectVLM", "ZeroShotJSON")
    chosen = [(i, r) for i, r in enumerate(rows) if r["row_id"] in assets]

    def encode(row, mode):
        with Image.open(ROOT / "VisualAssets" / assets[row["row_id"]]) as f:
            img = f.convert("RGB")
        x = processor.apply_chat_template(
            messages(row, mode, img),
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )
        length = x["input_ids"].shape[1]
        if length > 4096:
            tail = x["input_ids"][:, 4096:]
            if mode == "DirectVLM" and any(
                (tail == t).any()
                for t in (
                    processor.image_token_id,
                    processor.vision_start_token_id,
                    processor.vision_end_token_id,
                )
            ):
                raise ValueError("Image truncation: " + row["row_id"])
            for k in ("input_ids", "attention_mask", "token_type_ids", "mm_token_type_ids"):
                if k in x:
                    x[k] = x[k][:, :4096]
        return x, length

    def render(chunk):
        cols = [{} for _ in chunk]
        for mode in modes:
            torch.cuda.reset_peak_memory_stats()
            start = perf_counter()
            xs, lengths = zip(*(encode(r, mode) for r in chunk))
            inputs = collate(xs, language.tokenizer.pad_token_id)
            result = decode(language, inputs, start)
            for col, v, length in zip(cols, result, lengths, strict=True):
                col[mode] = dict(v, pre_truncation_tokens=length)
            del inputs
        return cols

    check = folder.parent.parent / "VisionCheck.json"
    if not check.exists():
        sample = [r for d in ("image", "uml") for r in [z for _, z in chosen if z["domain"] == d][:2]]
        assert len(sample) == 4

        @torch.inference_mode()
        def greedy(chunk, mode):
            inputs = collate([encode(r, mode)[0] for r in chunk], language.tokenizer.pad_token_id)
            cfg = generation_config(language)
            cfg.update(do_sample=False, temperature=1.0, top_p=1.0, top_k=0)
            y = language._model_generate(inputs, cfg)[:, inputs["input_ids"].shape[1] :].tolist()
            return [trim(t, cfg["eos_token_id"]) for t in y]

        decisions = {}
        for mode in modes:
            one = [greedy([r], mode)[0] for r in sample]
            try:
                two = greedy(sample[:2], mode) + greedy(sample[2:], mode)
                decisions[mode] = [a == b for a, b in zip(one, two, strict=True)]
            except torch.cuda.OutOfMemoryError:
                decisions[mode] = [False] * 4
                print("VLM batch=2 OOM, using one", flush=True)
            torch.cuda.empty_cache()
        equal = all(all(v) for v in decisions.values())
        atomic(
            check,
            {
                "equal": equal,
                "batch": 2 if equal else 1,
                "agreement": decisions,
                "ids": [r["row_id"] for r in sample],
            },
        )
    size = read(check)["batch"]
    print("VLM verified batch", size, flush=True)
    for d in ("image", "uml"):
        subset = [r for i, r in chosen if r["domain"] == d]
        if not subset:
            continue
        pairs = stream(
            folder.parent / "Batches" / folder.name / d, subset, size, render, ["vision", d, folder.name]
        )
        for i, r in chosen:
            if r["domain"] == d:
                rid = r["row_id"]
                atomic(folder / f"{i:04d}.json", {"row_id": rid, "columns": pairs[rid]})


"""Run the common specific VLM comparison with FP16 inference."""


def messages(row, mode, image):
    if mode == "ZeroShotJSON":
        body = prompt(row)
        messages = []
        for role in ("system", "user"):
            s = body.index(f"<|im_start|>{role}\n") + len(f"<|im_start|>{role}\n")
            message = body[s : body.index("<|im_end|>", s)].strip()
            messages.append({"role": role, "content": [{"type": "text", "text": message}]})
        return messages
    prompts_cfg = read(Path(__file__).with_name("visual_prompts.json"))
    prompt_key = row["domain"]
    if prompt_key == "uml" and "flowchart" in prompts_cfg:
        prompt_key = "flowchart"
    elif prompt_key == "image" and (
        row["row_id"].startswith("image:design2code_") or row["row_id"].startswith("image:webpage_")
    ) and "image_ui" in prompts_cfg:
        prompt_key = "image_ui"
    direct = prompts_cfg[prompt_key]
    return [
        {"role": "system", "content": [{"type": "text", "text": direct["system"]}]},
        {
            "role": "user",
            "content": [{"type": "text", "text": direct["user"]}, {"type": "image", "image": image}],
        },
    ]


def run(base, work, part, rows):
    import torch
    from transformers import Qwen3VLForConditionalGeneration

    from models.language_model import LanguageModel

    folder = work / "Vision" / part
    assets = read(DATA / "Visual.json")
    assets = {r["row_id"]: r["sha256"] for r in assets if r["sha256"]}
    pending = [
        (i, r)
        for i, r in enumerate(rows)
        if r["row_id"] in assets and not (folder / f"{i:04d}.json").exists()
    ]
    if not pending:
        return
    processor = load_qwen3vl_processor(base)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        str(base), torch_dtype=torch.float16, device_map={"": 0}, local_files_only=True
    ).eval()
    language = LanguageModel.__new__(LanguageModel)
    language.tokenizer = processor.tokenizer
    language.model = model
    language.use_4bit = False
    if processor.tokenizer.pad_token_id is None:
        processor.tokenizer.pad_token = "<|endoftext|>"
    processor.tokenizer.padding_side = "left"
    paired(language, processor, assets, rows, folder, messages)
