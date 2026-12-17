"""Reference instruction generation script for the Image modality.

Preserves the reference-generation prompts, few-shot examples, JSON metadata
cleaning, three-part instruction parser, and quality checks used to construct
the 1,000 Image reference instructions across both complementary visual sources:
  - 500 UI design screenshots (484 Design2Code + 16 captured webpages, extracted
    with Qwen3-VL-8B-Instruct)
  - 500 MS COCO 2017 open-domain images (extracted with BLIP-2)

Transport uses standard OpenAI-compatible API credentials via environment
variables (`OPENAI_API_KEY`, optional `OPENAI_BASE_URL`). Use `--dry-run` to
inspect rendered prompts without making API calls.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO_ROOT))

from scripts.preprocessing.build_final_dataset.api_client import DEFAULT_MODEL, call_chat_completion

DEFAULT_INPUT_CSV = REPO_ROOT / "data" / "interim" / "image" / "image_interim.csv"
DEFAULT_OUTPUT_CSV = REPO_ROOT / "data" / "dataset" / "image" / "image_dataset.csv"

UI_SCREENSHOT_EXAMPLE = {
    "json": """{
  "description": "A SaaS analytics dashboard with a left sidebar navigation menu, top search bar, four KPI metric cards, a revenue chart, and a recent subscriptions table.",
  "details": {
    "page_modules": ["sidebar navigation", "top header bar", "KPI summary cards", "revenue chart panel", "subscriptions table"],
    "ui_components": ["search input", "date range dropdown", "export button", "bar chart", "status badges", "data table"],
    "scene": "SaaS analytics dashboard",
    "spatial_info": "Fixed dark sidebar on the left; white header across the top; four KPI cards in a row above a two-column chart section and a full-width table below"
  }
}""",
    "instruction": """Definition: In this task, implement the SaaS analytics dashboard interface with a left sidebar navigation, top header bar, four KPI summary cards, revenue chart panel, and recent subscriptions table.
Emphasis & Caution: Preserve the two-column chart layout and include the search input, date range dropdown, export button, and active status badges.
Things to Avoid: Do not omit the sidebar navigation or replace the structured subscriptions table with unformatted text.""",
}

UI_SCREENSHOT_REFERENCE_PROMPT_TEMPLATE = """You are a frontend software engineering and crowdsourcing task designer. Based on the input structured UI design description, write an English crowdsourcing task instruction for implementing the described webpage or user interface.

Core Principles:
1. Implementation Focus: Specify the page modules, layout hierarchy, and core UI components to implement.
2. Spatial & Visual Fidelity: Preserve module alignment, navigation structure, and interactive controls from the JSON data.
3. Direct Reference: Use English component and module names directly from the JSON data.
4. Extreme Conciseness: Keep Emphasis & Caution and Things to Avoid brief. Use "-" if no extra constraints or exclusions apply.

Output Format Requirements:

Definition: Use a clear imperative sentence to describe the UI implementation objective and core page modules. Must start with "In this task,".
Emphasis & Caution: Highlight key layout constraints, interactive controls, or visual hierarchy details. Use "-" if nothing specific to emphasize.
Things to Avoid: List unsupported layout alterations or omitted core UI components to avoid. Use "-" if nothing specific to avoid.

CRITICAL RULES:
- Each section must be on a separate line
- Each line must start with the section label (Definition: / Emphasis & Caution: / Things to Avoid:)
- Keep all sections concise
- Output ONLY these three lines, nothing else

UI design structured data (JSON format):
```json
{json_str}
```
"""

IMAGE_ANNOTATION_EXAMPLE = {
    "json": """{
  "description": "A busy urban street with cars and traffic signs in the foreground.",
  "details": {
    "objects": ["car", "traffic sign", "person", "building", "road"],
    "scene": "urban street",
    "spatial_info": "Cars are in the foreground, buildings in the background"
  }
}""",
    "instruction": """Definition: In this task, draw bounding boxes around all "car", "traffic sign", and "person" objects.
Emphasis & Caution: Focus on foreground objects. Ensure bounding boxes are tight and accurate.
Things to Avoid: Do not annotate "building" or "road" as these are background elements.""",
}

IMAGE_REFERENCE_PROMPT_TEMPLATE = """You are a computer vision data expert and crowdsourcing task designer. Based on the input image analysis structured data, write an English image annotation instruction for crowdsourcing workers.

Core Principles:
1. Annotation Focus: The instruction must explicitly require workers to draw bounding boxes.
2. Foreground Extraction: Extract main foreground objects (e.g., people, vehicles) from the objects list as annotation targets. Ignore background elements.
3. Direct Reference: Use English terms directly from the JSON data. Do not replace with synonyms.
4. Extreme Conciseness: Keep Emphasis and Avoid sections brief. Use "-" if no significant visual features or distractors exist.

Output Format Requirements:

Definition: Use a clear imperative sentence to describe the annotation targets. Must start with "In this task," and explicitly mention "draw bounding boxes around".
Emphasis & Caution: Only list highly distinctive visual features (e.g., specific colors, positions). Use "-" if nothing specific to emphasize.
Things to Avoid: Only list confusing background distractors. Use "-" if nothing specific to avoid.

CRITICAL RULES:
- Each section must be on a separate line
- Each line must start with the section label (Definition: / Emphasis & Caution: / Things to Avoid:)
- Definition must include "draw bounding boxes around" and list specific objects from JSON data
- Keep all sections concise
- Output ONLY these three lines, nothing else

Image analysis structured data (JSON format):
```json
{json_str}
```
"""


def clean_image_json(description: str) -> str:
    """Retain only `description` and `details`, removing recognition metadata."""
    try:
        data = json.loads(description)
        filtered = {
            "description": data.get("description", ""),
            "details": data.get("details", {}),
        }
        return json.dumps(filtered, ensure_ascii=False, separators=(",", ":"))
    except (json.JSONDecodeError, TypeError):
        return description.strip()


def is_ui_screenshot_json(description: str) -> bool:
    try:
        data = json.loads(description)
        details = data.get("details", {}) if isinstance(data, dict) else {}
        return isinstance(details, dict) and ("page_modules" in details or "ui_components" in details)
    except (json.JSONDecodeError, TypeError, AttributeError):
        return False


def build_image_reference_prompt(description: str, include_few_shot: bool = False) -> str:
    json_str = clean_image_json(description)
    if is_ui_screenshot_json(json_str):
        prompt = UI_SCREENSHOT_REFERENCE_PROMPT_TEMPLATE.format(json_str=json_str)
        if include_few_shot:
            example_block = (
                f"Reference Example:\n```json\n{UI_SCREENSHOT_EXAMPLE['json']}\n```\n"
                f"Output:\n{UI_SCREENSHOT_EXAMPLE['instruction']}\n\n"
            )
            prompt = prompt.replace("UI design structured data", example_block + "UI design structured data", 1)
        return prompt
    prompt = IMAGE_REFERENCE_PROMPT_TEMPLATE.format(json_str=json_str)
    if include_few_shot:
        example_block = (
            f"Reference Example:\n```json\n{IMAGE_ANNOTATION_EXAMPLE['json']}\n```\n"
            f"Output:\n{IMAGE_ANNOTATION_EXAMPLE['instruction']}\n\n"
        )
        prompt = prompt.replace("Image analysis structured data", example_block + "Image analysis structured data", 1)
    return prompt


def _clean_section(text: str) -> str:
    cleaned = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line == "-":
            cleaned.append("-")
        else:
            line = re.sub(r"^[•\-\*]\s+", "", line).strip()
            if line:
                cleaned.append(line)
    joined = "; ".join(cleaned) if len(cleaned) > 1 else (cleaned[0] if cleaned else "")
    return "-" if joined == "-" else re.sub(r"\s+", " ", joined).strip()


def parse_image_instruction(response_text: str) -> str | None:
    text = response_text.strip()
    if "Definition:" not in text or "Emphasis & Caution:" not in text or "Things to Avoid:" not in text:
        return None
    d_pos = text.find("Definition:")
    e_pos = text.find("Emphasis & Caution:")
    a_pos = text.find("Things to Avoid:")
    if not (d_pos < e_pos < a_pos):
        return None
    d_body = _clean_section(text[d_pos + len("Definition:") : e_pos])
    e_body = _clean_section(text[e_pos + len("Emphasis & Caution:") : a_pos])
    a_body = _clean_section(text[a_pos + len("Things to Avoid:") :])
    return f"Definition: {d_body}\nEmphasis & Caution: {e_body}\nThings to Avoid: {a_body}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-csv", type=Path, default=DEFAULT_INPUT_CSV)
    parser.add_argument("--output-csv", type=Path, default=DEFAULT_OUTPUT_CSV)
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--include-few-shot", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    with args.input_csv.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)

    if "Instruction" not in fieldnames:
        fieldnames.append("Instruction")

    target_rows = rows[: args.limit] if args.limit > 0 else rows
    for idx, row in enumerate(target_rows):
        prompt = build_image_reference_prompt(row["Description"], include_few_shot=args.include_few_shot)
        if args.dry_run:
            print(f"=== DRY RUN row {idx} (Header={row.get('Header')}) ===")
            print(prompt)
            return 0
        raw = call_chat_completion(prompt, model=args.model, max_tokens=512)
        parsed = parse_image_instruction(raw)
        row["Instruction"] = parsed or raw

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.output_csv.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
