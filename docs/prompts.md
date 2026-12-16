# Prompt Templates and Reference Instruction Generation

Req2Inst strictly separates four prompt families used across dataset construction, visual preprocessing, model fine-tuning/inference, and zero-shot baseline evaluation. All verbatim templates and few-shot examples are also archived in machine-readable JSON at [`config/reference_generation_prompts.json`](../config/reference_generation_prompts.json).

## 1. Three-Part Output Structure

Every generated instruction adheres to the same three-line schema:

```text
Definition: In this task, ...
Emphasis & Caution: ...
Things to Avoid: ...
```

- **Definition:** imperative statement describing the primary task objective; must be non-empty (cannot be `-`) and begin with `In this task,`.
- **Emphasis & Caution:** key constraints, prerequisites, or visual cues; uses `-` when none apply.
- **Things to Avoid:** prohibited actions or background distractors; uses `-` when none apply.

## 2. Reference Instruction Generation Prompts (Dataset Construction)

Used with GPT-5.3 to produce the reference instructions in the dataset CSVs. All scripts use standard OpenAI-compatible environment variables (`OPENAI_API_KEY`, optional `OPENAI_BASE_URL`) and support `--dry-run` for offline prompt inspection.

| Modality | Script | Batch Size | Few-Shot Examples & Cleaning |
| --- | --- | ---: | --- |
| Text | [`scripts/preprocessing/build_final_dataset/text/generate_instructions.py`](../scripts/preprocessing/build_final_dataset/text/generate_instructions.py) | 10 | Batch-indexed prompt (`【需求1】` .. `【需求10】`) + separate `QUALITY_CHECK_PROMPT` + repair script [`regenerate_failed.py`](../scripts/preprocessing/build_final_dataset/text/regenerate_failed.py). |
| Image | [`scripts/preprocessing/build_final_dataset/image/generate_instructions.py`](../scripts/preprocessing/build_final_dataset/image/generate_instructions.py) | 1 | Strips recognition metadata (`confidence`, `recognition_status`, `processing_time`), keeping only `description` and `details`; includes `IMAGE_ANNOTATION_EXAMPLE` few-shot pair and [`regenerate_failed.py`](../scripts/preprocessing/build_final_dataset/image/regenerate_failed.py). |
| FlowChart | [`scripts/preprocessing/build_final_dataset/flowchart/generate_instructions_flowchart.py`](../scripts/preprocessing/build_final_dataset/flowchart/generate_instructions_flowchart.py) | 1 | Strips layout-only `position` attributes from `actors`; selects a domain-matched few-shot example from all 10 domains (`DOMAIN_EXAMPLES`); translates `include` / `extend` / `association` into mandatory / conditional / interaction semantics; paired with [`regenerate_failed_flowchart.py`](../scripts/preprocessing/build_final_dataset/flowchart/regenerate_failed_flowchart.py). |

## 3. Visual-to-JSON Recognition Prompts

Used with `Qwen/Qwen3-VL-8B-Instruct` via [`models/vision_model.py`](../models/vision_model.py):

- **Image recognition:** `ImageInstructionTemplate.IMAGE_RECOGNITION_PROMPT` in [`models/prompt_templates/image_template.py`](../models/prompt_templates/image_template.py), invoked by [`scripts/preprocessing/raw_to_interim/image/recognize_image.py`](../scripts/preprocessing/raw_to_interim/image/recognize_image.py). Extracts `{description, details: {objects, scene, spatial_info}}`.
- **FlowChart swimlane recognition:** `FlowChartInstructionTemplate.FLOWCHART_RECOGNITION_PROMPT` in [`models/prompt_templates/flowchart_template.py`](../models/prompt_templates/flowchart_template.py), invoked by [`scripts/preprocessing/raw_to_interim/flowchart/recognize_flowchart.py`](../scripts/preprocessing/raw_to_interim/flowchart/recognize_flowchart.py). Extracts `{system_boundary, actors, nodes, edges, overall_description}`.

## 4. Model Training and Inference Templates

Used for Qwen3-8B LoRA fine-tuning and inference (`<|im_start|>system` / `<|im_start|>user` / `<|im_start|>assistant\n<think>\n\n</think>\n\n` with thinking disabled):

- **Domain-specific templates:** [`text_template.py`](../models/prompt_templates/text_template.py), [`image_template.py`](../models/prompt_templates/image_template.py), and [`flowchart_template.py`](../models/prompt_templates/flowchart_template.py) — used by the three specialized experts, the template-matched `General` expert, `LoRA Task-Specific`, `LoRA Budget-Matched (r=256)`, and `MoA`.
- **Unified template:** [`general_template.py`](../models/prompt_templates/general_template.py) — used by `LoRA Unified (single)`.
- **Modality-ID template:** Unified template with an explicit modality header (`[TEXT]`, `[IMAGE]`, or `[UML]`) prepended to the user turn in [`src/experiments/prompts.py`](../src/experiments/prompts.py) — used by `LoRA Modality-ID (tagged)`.

## 5. Zero-Shot and Few-Shot Baseline Prompts

- **Text zero-shot and few-shot (`Qwen3-8B` without LoRA):** [`src/baselines/zero_shot.py`](../src/baselines/zero_shot.py).
- **Direct VLM (raw image/diagram input to `Qwen3-VL-8B-Instruct`) and Zero-Shot JSON:** [`src/experiments/visual_prompts.json`](../src/experiments/visual_prompts.json) and [`src/experiments/vision.py`](../src/experiments/vision.py).
