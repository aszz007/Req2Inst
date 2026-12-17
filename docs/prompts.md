# Prompt Templates and Reference Instruction Generation

Req2Inst strictly separates four prompt families used across dataset construction, visual preprocessing, model fine-tuning/inference, and zero-shot baseline evaluation. All verbatim templates and few-shot examples are also archived in machine-readable JSON at [`config/reference_generation_prompts.json`](../config/reference_generation_prompts.json).

## 1. Three-Part Output Structure

Every generated instruction adheres to the same three-line schema:

```text
Definition: In this task, ...
Emphasis & Caution: ...
Things to Avoid: ...
```

- **Definition:** imperative statement describing the primary task objective; must be non-empty (cannot be `-`); dataset generation templates conventionally begin with `In this task,`.
- **Emphasis & Caution:** key constraints, prerequisites, or visual cues; uses `-` when none apply.
- **Things to Avoid:** prohibited actions or distractors; uses `-` when none apply.

## 2. Reference Instruction Generation Prompts (Dataset Construction)

Used with GPT-5.3 to produce the reference instructions in the dataset CSVs. All scripts use standard OpenAI-compatible environment variables (`OPENAI_API_KEY`, optional `OPENAI_BASE_URL`) and support `--dry-run` for offline prompt inspection.

| Modality | Script | Batch Size | Few-Shot Examples & Cleaning |
| --- | --- | ---: | --- |
| Text | [`scripts/preprocessing/build_final_dataset/text/generate_instructions.py`](../scripts/preprocessing/build_final_dataset/text/generate_instructions.py) | 10 | Batch-indexed prompt (`【需求1】` .. `【需求10】`) + separate `QUALITY_CHECK_PROMPT` + repair script [`regenerate_failed.py`](../scripts/preprocessing/build_final_dataset/text/regenerate_failed.py). |
| Image | [`scripts/preprocessing/build_final_dataset/image/generate_instructions.py`](../scripts/preprocessing/build_final_dataset/image/generate_instructions.py) | 1 | Strips recognition metadata (`confidence`, `recognition_status`, `processing_time`), keeping only `description` and `details`; includes `IMAGE_ANNOTATION_EXAMPLE` few-shot pair and [`regenerate_failed.py`](../scripts/preprocessing/build_final_dataset/image/regenerate_failed.py). |
| FlowChart | [`scripts/preprocessing/build_final_dataset/flowchart/generate_instructions_flowchart.py`](../scripts/preprocessing/build_final_dataset/flowchart/generate_instructions_flowchart.py) | 1 | Uses canonical 5-field swimlane FlowChart JSON (`system_boundary`, `actors`, `nodes`, `edges`, `overall_description`); selects a domain-matched few-shot example from all 10 domains (`DOMAIN_EXAMPLES`); translates `required`/`optional` steps and `sequence`/`handoff`/`branch` transitions into workflow logic; paired with [`regenerate_failed_flowchart.py`](../scripts/preprocessing/build_final_dataset/flowchart/regenerate_failed_flowchart.py). |

## 3. Visual-to-JSON Recognition Prompts

Per manuscript Section 3.1.2 & Table 1, offline visual preprocessing uses `BLIP-2` (`Blip2VisionModel`) for MS COCO open-domain images and `Qwen/Qwen3-VL-8B-Instruct` (`VisionModel`) for Design2Code UI design screenshots and FlowChart diagrams via [`models/vision_model.py`](../models/vision_model.py):

- **MS COCO open-domain image recognition:** `Blip2VisionModel.recognize_image` (BLIP-2) or `ImageInstructionTemplate.IMAGE_RECOGNITION_PROMPT` (`Qwen3-VL-8B`), invoked by [`scripts/preprocessing/raw_to_interim/image/recognize_image.py`](../scripts/preprocessing/raw_to_interim/image/recognize_image.py) (`--source-type coco --backend blip2|qwen3_vl`). Extracts `{description, details: {objects, scene, spatial_info}}`.
- **Design2Code UI screenshot recognition:** `ImageInstructionTemplate.UI_SCREENSHOT_RECOGNITION_PROMPT` via `VisionModel.recognize_ui_screenshot` (`--source-type ui_screenshot --backend qwen3_vl`). Extracts `{description, details: {page_modules, ui_components, scene, spatial_info}}`.
- **FlowChart recognition:** `FlowChartInstructionTemplate.FLOWCHART_RECOGNITION_PROMPT` in [`models/prompt_templates/flowchart_template.py`](../models/prompt_templates/flowchart_template.py), invoked by [`scripts/preprocessing/raw_to_interim/flowchart/recognize_flowchart.py`](../scripts/preprocessing/raw_to_interim/flowchart/recognize_flowchart.py). Extracts `{system_boundary, actors, nodes, edges, overall_description}`.

## 4. Model Training and Inference Templates

Used for `Qwen3-8B` LoRA fine-tuning and inference (`<|im_start|>system` / `<|im_start|>user` / `<|im_start|>assistant\n<think>\n\n</think>\n\n` with thinking disabled):

- **Domain-specific templates:** [`text_template.py`](../models/prompt_templates/text_template.py), [`image_template.py`](../models/prompt_templates/image_template.py) (both MS COCO annotation and Design2Code UI screenshot templates), and [`flowchart_template.py`](../models/prompt_templates/flowchart_template.py) — used by `Multi-Expert LoRA`, `LoRA (Task-Specific)`, `LoRA (Budget-Matched)`, and `Adapted MoA`.
- **Unified template:** [`general_template.py`](../models/prompt_templates/general_template.py) — used by `LoRA (Unified)`.
- **Modality-ID template:** Unified template with an explicit modality header (`[TEXT]`, `[IMAGE]`, or `[FLOWCHART]`) prepended to the user turn in [`src/experiments/prompts.py`](../src/experiments/prompts.py) — used by `LoRA (Modality-ID)`.

## 5. Zero-Shot and Few-Shot Baseline Prompts

- **Text zero-shot and few-shot (`Qwen3-8B` without LoRA):** [`src/baselines/zero_shot.py`](../src/baselines/zero_shot.py).
- **Direct VLM (raw image/diagram input to `Qwen3-VL-8B-Instruct`) and Zero-Shot JSON:** [`src/experiments/visual_prompts.json`](../src/experiments/visual_prompts.json) and [`src/experiments/vision.py`](../src/experiments/vision.py).
