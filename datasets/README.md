# Req2Inst Datasets

This directory stores the structured datasets, exact split tables, FlowChart diagrams/sources, and Image manifests required to reproduce Req2Inst.

For trained adapters, archived predictions and evaluation caches, see the [v1.0.0 download guide](../docs/data-and-artifacts.md#release-downloads).

## Partition Summary

[`splits.csv`](splits.csv) assigns every sample (`4,972` rows total) to a unique `row_id`, `domain`, `source_id`, `group_id` (Union-Find connected component), and `split` (`train` / `val` / `test`). [`split_audit.json`](split_audit.json) records the verified audit (**3,431** origins, **1,754** connected groups, **25,151** isolation keys, **0** cross-split leaks).

| Domain | Total | Train | Validation | Test | Key Format |
| --- | ---: | ---: | ---: | ---: | --- |
| Text | 2,472 | 1,978 | 247 | 247 | `text:{corpus}:{id}` |
| Image | 1,000 | 800 | 100 | 100 | `image:design2code_{idx}`, `image:webpage_{idx}`, `image:{coco_image_id}` |
| FlowChart | 1,500 | 1,200 | 150 | 150 | `flowchart:{topic}_{complexity}_{idx}` |
| General | 4,972 | 3,978 | 497 | 497 | Exact partition-wise union of the three domains |

Run `python scripts/preprocessing/build_general_dataset.py` to extract all modality CSVs into `data/dataset/` and generate `data/dataset/general/{train,val,test}.jsonl`. Run `python scripts/evaluation/verify_splits.py` to verify all counts and zero cross-split leakage.

## Text (`text.zip`)

`text.zip` contains 6 UTF-8-SIG CSV files (`CCHIT`, `CM1`, `GANNT`, `InfusionPump`, `Modis`, `WARC`) totaling **2,472** rows across **931** unique `source_id` origins.

- Columns: `id`, `source_id`, `High_Requirements`, `Low_Requirements`, `Instruction`.
- Model input: `Low_Requirements.strip()`; reference target: `Instruction`.
- Text preprocessing & augmentation (manuscript Section 3.1.2 & Algorithm 1 — TextRank sentence extraction, dependency parsing, RSR/BT/RWS augmentation, and manual three-criterion quality rubric $S_{total} = S_{sem} + S_{ling} + S_{rel} \ge 5$) are implemented in [`src/preprocessing/text_preprocessing.py`](../src/preprocessing/text_preprocessing.py) and [`scripts/preprocessing/preprocess_and_augment_text.py`](../scripts/preprocessing/preprocess_and_augment_text.py).
- All augmented requirements derived from the same `source_id` are assigned to the same Union-Find component so they never cross train/val/test boundaries.

## Image (`image/`)

The Image modality contains **1,000** visual samples (`800` Train / `100` Validation / `100` Test) drawn equally from two complementary visual sources (`400/50/50` each):

1. **500 UI design screenshots** (software-related visual specifications for frontend development tasks; offline extraction uses `Qwen/Qwen3-VL-8B-Instruct` via `recognize_image.py --source-type ui_screenshot --backend qwen3_vl`):
   - **484** samples from [`SALT-NLP/Design2Code-hf`](https://huggingface.co/datasets/SALT-NLP/Design2Code-hf) (`source_type=design2code`, `387` Train / `48` Validation / `49` Test).
   - **16** supplemental webpage screenshots captured using the Design2Code-style headless Chromium capture workflow (`source_type=webpage_capture`, `13` Train / `2` Validation / `1` Test), archived with both HTML sources and rendered `1280x1024` PNGs in [`image/webpage_captures.zip`](image/webpage_captures.zip).
2. **500 MS COCO 2017 open-domain images** (generic image annotation tasks; offline extraction uses `BLIP-2` via `recognize_image.py --source-type coco --backend blip2`, `source_type=coco`, `400` Train / `50` Validation / `50` Test).

Tracked files under `datasets/image/`:

- [`image/image_dataset.zip`](image/image_dataset.zip): contains `image_dataset.csv` (`1,000` rows, columns `Header`, `Description` structured JSON, `Instruction` three-part reference instruction).
- [`image/manifest.csv`](image/manifest.csv): maps every `row_id` to `source_id` (`design2code:<idx>`, `webpage:<idx>`, `coco:<id>`), `group_id`, `split`, `source_type`, `original_id`, `filename`, image dimensions, file size, SHA-256 checksum, source dataset, and license note.
- [`image/webpage_captures.zip`](image/webpage_captures.zip): HTML sources and rendered PNG screenshots for all 16 supplemental webpage captures.

Reconstruct and SHA-256 verify all 1,000 raw visual assets locally:

```bash
# 484 Design2Code PNG screenshots (Hugging Face)
python scripts/preprocessing/prepare_design2code_images.py --output-dir data/raw/image/design2code_484

# 16 supplemental webpage screenshots (unpack or re-capture HTML via headless Chromium)
python scripts/preprocessing/capture_webpage_screenshots.py unpack --output-dir data/raw/image/webpage_captures

# 500 MS COCO 2017 JPEG images (official MS COCO mirrors; governed by MS COCO / Flickr licenses)
python scripts/preprocessing/download_coco_images.py --output-dir data/raw/image/coco_500
```

Example UI design screenshot JSON input schema:

```json
{"description":"A medium-contrast SaaS analytics dashboard titled \"PulseMetrics SaaS Analytics Dashboard\" structured with top header bar, sidebar panel, hero or introductory header section, main content area.","details":{"page_modules":["top header bar","sidebar panel","main content area","structured card grid","structured data table"],"ui_components":["navigation links (7)","action buttons (Export CSV)","search input bar","dropdown selectors","tabular rows and columns"],"scene":"SaaS analytics dashboard","spatial_info":"wide desktop viewport (1280x1024px) combining a side navigation column with a top bar and central main workspace."}}
```

Example MS COCO image annotation JSON input schema:

```json
{"description":"A cup on a table.","details":{"objects":["cup","table"],"scene":"kitchen","spatial_info":{"cup":"on the table"}}}
```

## FlowChart (`flowcharts/` & `activity-diagrams.zip`)

The FlowChart modality covers **10** software domains (`authentication`, `booking_system`, `content_management`, `customer_service`, `data_analysis`, `ecommerce`, `file_management`, `notification_system`, `permission_management`, `social_interaction`), with **150** swimlane activity diagrams per domain (**75** Simple, **60** Medium, **15** Complex = **1,500** total; `1,200` Train / `150` Validation / `150` Test):

- [`flowcharts/flowchart_dataset.zip`](flowcharts/flowchart_dataset.zip): contains `flowchart_dataset.csv` (`1,500` rows, columns `Header`, `Description` canonical 5-field FlowChart JSON, `Instruction` three-part reference instruction).
- [`flowcharts/*.zip`](flowcharts/): 10 per-topic ZIP archives containing all **1,500** rendered swimlane FlowChart PNGs. Extract into `data/raw/flowchart/diagrams/`.
- [`activity-diagrams.zip`](activity-diagrams.zip): all **1,500** PlantUML `.puml` source files corresponding 1:1 to the PNGs and JSON entries.
- [`flowcharts/manifest.csv`](flowcharts/manifest.csv): maps each `row_id` (`flowchart:<stem>`) to its `topic`, `complexity`, `split`, PNG path, `.puml` path, and exact SHA-256 digests.

### Schema, Verification, and Rendering

1. **Canonical 5-field FlowChart JSON schema:** The offline recognition pipeline uses Qwen3-VL-8B-Instruct to read the rendered diagram image. It normalizes the model response into five fields and stores the JSON in `Description`. Training and the JSON baseline load this field from the CSV. PlantUML supplies diagrams for rendering and source hashes for split checks.
   ```json
   {"system_boundary":{"name":"Orders","is_present":true},"actors":[{"name":"Buyer","role_status":"active"}],"nodes":[{"id":"N0","type":"start","actor":"Buyer","label":"Start","kind":"primary","is_ref":false},{"id":"N1","type":"action","actor":"Buyer","label":"Order","kind":"primary","is_ref":false},{"id":"N2","type":"end","actor":"Buyer","label":"End","kind":"primary","is_ref":false}],"edges":[{"from":"N0","to":"N1","type":"sequence"},{"from":"N1","to":"N2","type":"sequence"}],"overall_description":"The buyer places an order."}
   ```
2. **Image recognition and dataset construction.** Extract the PNGs as described above and configure the [vision model](../docs/reproducibility.md#local-model-paths). Run from the repository root. The second command matches each successful recognition to its image stem. The last command previews the reference prompt. Remove `--dry-run` to generate drafts using the [reference generation settings](../docs/prompts.md).
   ```bash
   python scripts/preprocessing/raw_to_interim/flowchart/recognize_flowchart.py --version qwen3 --input data/raw/flowchart/diagrams --output data/interim/flowchart/recognition.json
   python scripts/preprocessing/build_interim_dataset/flowchart/match_and_build.py --json data/interim/flowchart/recognition.json
   python scripts/preprocessing/build_final_dataset/flowchart/generate_instructions_flowchart.py --dry-run
   ```
3. **PlantUML rendering:** All 1,500 PNGs are rendered from `datasets/activity-diagrams.zip` using **PlantUML 1.2024.3** and **Java 17**:
   ```bash
   java -jar /path/to/plantuml-1.2024.3.jar -charset UTF-8 -tpng -Sdpi=140 "*/*.puml"
   ```
4. **Standalone synthetic template generator:** [`scripts/preprocessing/generate_flowcharts.py`](../scripts/preprocessing/generate_flowcharts.py) provides a template-based swimlane FlowChart generator across all 10 software domains. It supports sequences, conditional branches and retry loops in complex workflows. Use `--seed 42` for deterministic generation.
