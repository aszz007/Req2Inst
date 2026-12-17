# Data and Artifact Policy

## 1. Repository-Tracked Research Materials

Structured datasets, manifests, exact split tables, FlowChart diagrams/sources, prompt registries, and experiment catalogs are tracked directly in Git:

| Path | Content |
| --- | --- |
| `datasets/text.zip` | 6 Text requirement CSVs (2,472 rows, 931 source IDs) |
| `datasets/image/image_dataset.zip` | 1,000 Image structured visual JSONs and three-part reference instructions (484 Design2Code UI + 16 captured webpages + 500 MS COCO) |
| `datasets/image/manifest.csv` | 1,000 Image provenance records (`design2code` / `webpage_capture` / `coco`), original IDs, dimensions, split assignments, and SHA-256 digests |
| `datasets/image/webpage_captures.zip` | HTML sources and rendered `1280x1024` PNGs for the 16 supplemental captured webpage UI screenshots |
| `datasets/flowcharts/flowchart_dataset.zip` | 1,500 canonical 5-field swimlane FlowChart JSONs (`system_boundary`, `actors`, `nodes`, `edges`, `overall_description`) and reference instructions |
| `datasets/flowcharts/*.zip` | 1,500 rendered swimlane FlowChart PNGs across 10 topics (75 Simple / 60 Medium / 15 Complex per topic) |
| `datasets/flowcharts/manifest.csv` | Row IDs, splits, and PNG/PlantUML SHA-256 checksums for all 1,500 FlowCharts |
| `datasets/activity-diagrams.zip` | 1,500 PlantUML `.puml` source files matching `datasets/flowcharts/*.zip` and `flowchart_dataset.zip` 1:1 |
| `datasets/splits.csv` & `datasets/split_audit.json` | Exact Union-Find source-isolated partition table (4,972 rows, 3,431 origins, 1,754 groups, 25,506 isolation keys, 0 cross-split leaks) |
| `artifacts/manifest.json` | Permanent GitHub Release URLs, sizes, SHA-256 checksums, and extraction paths |
| `config/reference_generation_prompts.json` | Verbatim prompt registry across reference generation, visual recognition, training/inference, and zero-shot baselines |
| `config/experiments_catalog.json` | Machine-readable mapping from research questions to scripts, checkpoints, and caches |

## 2. GitHub Releases Artifacts (`v1.0.0`, `v1.0.1`, `v1.0.2`)

Large model adapters, router checkpoints, and full per-sample prediction/evaluation caches are hosted via GitHub Releases ([`v1.0.0`](https://github.com/aszz007/Req2Inst/releases/tag/v1.0.0), [`v1.0.1`](https://github.com/aszz007/Req2Inst/releases/tag/v1.0.1), and [`v1.0.2`](https://github.com/aszz007/Req2Inst/releases/tag/v1.0.2)) and installed automatically with SHA-256 verification via `scripts/download_artifacts.py`.

### Framework Defaults and Release Suites

- **Framework defaults (`config/settings.py`):** `Qwen/Qwen3-8B` with LoRA `r=64`, `alpha=128` (FlowChart `r=96`, `alpha=192`), `dropout=0.05`, all 7 linear layers (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`), effective batch `16`, `BF16 + TF32` training, `FP16` inference, Fused AdamW, lr `2e-4`, Cosine scheduler, 10% warmup, max `10` epochs, early stopping patience `3`/`4`; Router AdamW `5e-4`; `Budget-Matched` `r=256`, `Modality-ID` `r=64`.
- **Archived Release adapters:** PEFT reads each checkpoint's exact `target_modules` and adapter hyperparameters automatically from its `adapter_config.json`. Fresh evaluation runs default to `--precision fp16` (`--precision bf16` for unquantized BF16, `--precision fp32` on CPU).

Released archive groups (pass `--include-development` to `scripts/download_artifacts.py` to also list development-partition control packages):

1. **Primary Evaluation Suite (`adapters-v4`, `revision-v4-caches`):**
   - Exact source-isolated `Train 3,978 / Val 497 / Independent Test 497` evaluation bundle on `Qwen/Qwen3-8B`, including four modality/general LoRA experts, `LoRA (Unified)`, `LoRA (Modality-ID)`, `LoRA (Budget-Matched, r=256)`, `VLM (Direct)`, `VLM (JSON)`, `Adapted MoA`, and the leak-free `cross64` router + consensus-fusion outputs.
2. **Baseline & Ablation Archive (`adapters-legacy`, `caches-legacy-exp1-to-exp10.zip`):**
   - Per-sample prediction caches and checkpoints for `BM25`, `LSA`, `Template Filling`, `Zero-Shot Qwen3-8B`, `Prompt Tuning`, `P-Tuning v2`, `LoRA` hyperparameter sensitivity (`Exp4`, `Exp7`), data efficiency (`Exp5`), few-shot prompting (`Exp6`), cross-domain expert validation (`Exp3`), and MLP router weights (`Exp10`).
3. **BF16 Development Control Suite (`--include-development`):**
   - Unquantized BF16 adapters, 4-fold leak-free MLP / Set-Ranker routers, and development-partition (`n=497`) diagnostic prediction caches archived separately from held-out Test evaluations.

## 3. Local-Only Ignored Directories

The following working directories are ignored by Git and populated locally by scripts:

| Directory | Populated By |
| --- | --- |
| `base_models/` | Hugging Face downloads (`Qwen/Qwen3-8B`, `Qwen/Qwen3-VL-8B-Instruct`, `Salesforce/blip2-opt-2.7b`, `FacebookAI/roberta-large`) |
| `data/` | `scripts/preprocessing/build_general_dataset.py`, `prepare_design2code_images.py`, `capture_webpage_screenshots.py`, and `download_coco_images.py` |
| `checkpoints/` | `scripts/download_artifacts.py --group adapters-*` or local training |
| `outputs/` | `scripts/download_artifacts.py --group revision-v4-caches` or local evaluation runs |
| `inputs/`, `logs/`, `lora_weights/` | Local user inference inputs, logs, and custom adapters |

## 4. Third-Party Licenses and Human Evaluation Privacy

- Source code in this repository is licensed under the [Apache License 2.0](../LICENSE).
- Raw Design2Code UI screenshots are fetched directly from Hugging Face (`SALT-NLP/Design2Code-hf`) via `scripts/preprocessing/prepare_design2code_images.py`, the 16 supplemental webpage captures are archived in `datasets/image/webpage_captures.zip` under Apache-2.0, and raw MS COCO 2017 images are fetched directly from official MS COCO mirrors under the MS COCO Terms of Use / Flickr licenses via `scripts/preprocessing/download_coco_images.py`.
- Human evaluation evaluator backgrounds and protocol are documented in [human-evaluation.md](human-evaluation.md); raw questionnaires and rating sheets are hosted on Zenodo (`https://zenodo.org/records/24889963`, DOI `10.5281/zenodo.24889963`) and are not duplicated in Git. Use the offline allow-list converter `scripts/evaluation/convert_human_eval_excel.py` with `config/human_eval_field_mapping.example.json` to strip any non-allowlisted respondent columns locally before running `scripts/evaluation/human_eval_stats.py`.
