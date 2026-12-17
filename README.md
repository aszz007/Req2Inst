# Req2Inst

**Req2Inst: Toward Task Instruction Generation for Crowdsourcing from Multimodal Software Requirements**

Req2Inst is a multi-expert LoRA framework for transforming multimodal software requirements (**Text**, **Image**, and **FlowChart**, as well as pooled **General** cohorts) into standardized three-part crowdsourcing task instructions (`Definition`, `Emphasis & Caution`, and `Things to Avoid`).

## 1. Project Overview

Req2Inst processes three requirement modalities and supports both modality-specific and mixed-modality (**General**) workloads:

- **Text:** natural-language software requirements (`2,472` samples across 6 software requirement corpora: `GANNT`, `WARC`, `CCHIT`, `InfusionPump`, `CM1`, and `MODIS`), supported by TextRank sentence extraction, dependency parsing, Algorithm 1 augmentation (`RSR`, `BT`, `RWS`), and three-criterion manual quality filtering (`src/preprocessing/text_preprocessing.py`).
- **Image:** visual requirements (`1,000` samples) combining two complementary visual sources: **500 UI design screenshots** (`484` from [`SALT-NLP/Design2Code-hf`](https://huggingface.co/datasets/SALT-NLP/Design2Code-hf) and `16` supplemental webpage screenshots captured via the Design2Code-style headless capture workflow, processed with `Qwen/Qwen3-VL-8B-Instruct` to extract page module structures and core UI components) and **500 MS COCO 2017 open-domain images** (processed with `BLIP-2` to extract salient visual entities and attributes for image annotation tasks).
- **FlowChart:** procedural workflow diagrams across 10 software engineering domains (`1,500` diagrams = 75 Simple, 60 Medium, 15 Complex per domain, inspired by Roboflow UML use-case structures and processed with `Qwen/Qwen3-VL-8B-Instruct`).
- **General:** partition-wise union of all three modalities (`4,972` samples = `3,978` Train / `497` Validation / `497` Test).

Every instruction follows the three-part schema:

- **Definition:** concise imperative statement describing the primary task objective (dataset templates conventionally begin with `In this task,`).
- **Emphasis & Caution:** mandatory constraints, prerequisites, or visual cues (`-` when none apply).
- **Things to Avoid:** prohibited actions or distractors (`-` when none apply).

Core routing and fusion methods included in this repository:

- **Primary Manuscript Architecture — Multi-Expert LoRA (`Multi-Expert-4`) with MLP Router Top-2 Output-Level Logit Fusion (`Output Ensemble`):** `Qwen/Qwen3-8B` paired with four independently trained LoRA experts (`Text`, `Image`, `FlowChart`, `General`) and a sample-level `MLP Router` selecting the Top-2 experts, normalizing their probabilities, and combining their output logits before decoding ($\mathbf{z}'_t = \sum_{i \in \mathcal{S}} \alpha_i \mathbf{z}_{i,t}$; `src/routing/moe_model.py`, `src/routing/weighted_output.py`, `scripts/evaluation/experiments/exp10_weighted_output.py`). Supports `Output Ensemble` (`Top-2 Weighted`), `Top-2 Equal`, `Learned Router` (`Top-1`), and `Hard Routing`, kept strictly separate from legacy parameter-space merging (`src/routing/soft_router.py`).
- **Optional Extended Consensus-Fusion Suite (`cross64`, `Beam-A1S`, `FB-Whole-MBR`):** standalone extended research pipeline (`scripts/evaluation/run_comparison.py`, `src/experiments/`) implementing 64-token prefix set-ranking (`cross64`), section-aware token probability mixtures (`A1-equal`, `A1S`), beam search (`Beam-A1S`), and family-balanced whole-instruction MBR consensus (`FB-Whole-MBR`). These extended ablations are separate from the main manuscript's MLP Top-2 logit fusion method.

## 2. Installation

Create an isolated Python 3.10–3.12 environment from the repository root:

```bash
python -m venv .venv
```

Activate the environment:

```powershell
# Windows PowerShell
.venv\Scripts\Activate.ps1
```

```bash
# Linux / macOS
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Install the PyTorch wheel matching your operating system and CUDA toolkit if running GPU inference or training. Offline dataset verification, cache-based metric recomputation, and statistical tests run on CPU.

## 3. Dataset Preparation

All structured datasets, split tables, FlowChart PNGs/PlantUML sources, and Image manifests are tracked in `datasets/`:

| Modality | Total | Train | Validation | Test | Repository Files |
| --- | ---: | ---: | ---: | ---: | --- |
| Text | 2,472 | 1,978 | 247 | 247 | `datasets/text.zip` (6 CSVs, 931 source IDs) |
| Image | 1,000 | 800 | 100 | 100 | `datasets/image/image_dataset.zip`, `datasets/image/manifest.csv`, `datasets/image/webpage_captures.zip` (484 Design2Code + 16 captured webpages + 500 MS COCO) |
| FlowChart | 1,500 | 1,200 | 150 | 150 | `datasets/flowcharts/flowchart_dataset.zip`, `datasets/flowcharts/*.zip`, `datasets/flowcharts/manifest.csv`, `datasets/activity-diagrams.zip` |
| General | 4,972 | 3,978 | 497 | 497 | Partition-wise union of the three modalities via `scripts/preprocessing/build_general_dataset.py` |

Extract the structured CSVs into `data/dataset/` and construct the pooled `General` partitions:

```bash
python scripts/preprocessing/build_general_dataset.py
```

### Raw Visual Assets (Image Modality: 500 UI Screenshots + 500 MS COCO)

`datasets/image/manifest.csv` records every sample's `source_type` (`design2code`, `webpage_capture`, or `coco`), original ID, filename, image dimensions, split assignment (`400/50/50` UI and `400/50/50` MS COCO), and SHA-256 digest:

```bash
# 1. Download and SHA-256 verify the 484 Design2Code UI screenshots from Hugging Face
python scripts/preprocessing/prepare_design2code_images.py --output-dir data/raw/image/design2code_484

# 2. Extract and SHA-256 verify the 16 supplemental webpage screenshots (HTML + PNG)
python scripts/preprocessing/capture_webpage_screenshots.py unpack --output-dir data/raw/image/webpage_captures

# 3. Download and SHA-256 verify the 500 MS COCO 2017 images from official MS COCO mirrors
python scripts/preprocessing/download_coco_images.py --output-dir data/raw/image/coco_500
```

### FlowChart Diagrams and PlantUML Sources

Extract the 10 topic archives under `datasets/flowcharts/*.zip` into `data/raw/flowchart/diagrams/`. To regenerate all 1,500 swimlane `.puml` sources deterministically from `datasets/flowcharts/flowchart_dataset.zip` and verify bit-for-bit parity with `datasets/activity-diagrams.zip`:

```bash
python scripts/preprocessing/convert_uml_json_to_flowchart.py --no-render --output-dir outputs/flowchart_conversion
```

See [datasets/README.md](datasets/README.md) for full details on Image provenance, FlowChart version alignment, Roboflow structural references, PlantUML 1.2024.3 / Java 17 rendering, and prompt templates ([docs/prompts.md](docs/prompts.md)).

## 4. Data Splits

Exact source-isolated split assignments are fixed in [`datasets/splits.csv`](datasets/splits.csv) and summarized in [`datasets/split_audit.json`](datasets/split_audit.json). Partitions are constructed by Union-Find connected-component grouping over:

- Text `source_id` lineage (linking original and augmented requirements);
- Raw visual asset SHA-256 digests;
- FlowChart `topic × complexity` family keys and normalized PlantUML source hashes;
- Normalized input strings, canonical JSON hashes, and rendered specific/general prompt hashes.

Verified audit statistics (from `datasets/split_audit.json`): **4,972** samples, **3,431** origins, **1,754** connected groups, **25,506** isolation keys, and **0** cross-split leaks. `src/training/data_loader.py` strictly reads `datasets/splits.csv` across all training, inference, retrieval, routing, and evaluation entrypoints (no random re-splitting or missing-ID fallback; explicit errors on missing/empty/unknown/duplicate IDs, conflicting splits, or cross-partition source/group overlap). Retrieval baselines (`BM25`, `LSA`) index exclusively the training partition, and router training/early-stopping is strictly isolated from the test partition.

Verify all datasets and split invariants locally:

```bash
python scripts/evaluation/verify_splits.py
```

## 5. Pretrained Base Models

Base models are downloaded directly from Hugging Face under their upstream licenses and are not redistributed in this repository:

| Role | Model ID | Source |
| --- | --- | --- |
| Base LLM | `Qwen/Qwen3-8B` | https://huggingface.co/Qwen/Qwen3-8B |
| Visual Model (UI Screenshots, FlowCharts, & VLM Baselines) | `Qwen/Qwen3-VL-8B-Instruct` | https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct |
| Visual Model (Open-Domain MS COCO Offline Extraction) | `Salesforce/blip2-opt-2.7b` (`BLIP-2`) | https://huggingface.co/Salesforce/blip2-opt-2.7b |
| Semantic Metric Backbone (BERTScore) | `FacebookAI/roberta-large` | https://huggingface.co/FacebookAI/roberta-large |

## 6. Trained Adapters and Router Checkpoints

Trained LoRA adapters, baseline checkpoints, router checkpoints (`MLP Router` and `cross64` Set-Ranker), historical PlantUML use-case PNGs, and per-sample prediction/evaluation caches are published via GitHub Releases ([`v1.0.0`](https://github.com/aszz007/Req2Inst/releases/tag/v1.0.0), incremental [`v1.0.1`](https://github.com/aszz007/Req2Inst/releases/tag/v1.0.1), and incremental [`v1.0.2`](https://github.com/aszz007/Req2Inst/releases/tag/v1.0.2)) and indexed with sizes and SHA-256 checksums in [`artifacts/manifest.json`](artifacts/manifest.json).

Inspect non-development artifacts:

```bash
python scripts/download_artifacts.py --list
```

Download the independent evaluation suite by group. Use the [archive guide](docs/data-and-artifacts.md) for historical runs and development controls.

```bash
# RevisionV4 predictions and metrics (separate Test and validation partitions)
python scripts/download_artifacts.py --group revision-v4-caches

# Archived RevisionV4 adapters + cross64 router + baselines + MoA
python scripts/download_artifacts.py --group adapters-v4

# Historical Exp2/Exp3/Exp10 adapters (LoRA-MoE, LoRA-Single, Prompt Tuning, P-Tuning v2, MLP router)
python scripts/download_artifacts.py --group adapters-legacy

# Historical 1,500 PlantUML UML use-case PNGs (v0-historical-usecase-png; separate from datasets/flowcharts/ swimlane PNGs)
python scripts/download_artifacts.py --group datasets-historical
```

### Official Framework Training Defaults vs. Archived Release Checkpoints

New training runs use BF16 with TF32 enabled. GPU inference uses FP16. Archived results retain their recorded precision and partition in the [artifact ledger](docs/data-and-artifacts.md).

- **Official framework defaults (`config/settings.py`, `src/training/lora_trainer.py`, `scripts/training/lora_moe/train_*.py`):** `Qwen/Qwen3-8B`, LoRA `r=64, alpha=128` (FlowChart `r=96, alpha=192`), `dropout=0.05`, **all 7 linear layers** (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`), effective batch size `16`, `BF16 + TF32` training (`FP16` inference), `Fused AdamW`, lr `2e-4`, `Cosine` scheduler, `10%` warmup, max `10` epochs, early stopping patience `3` (`Text`/`General`) and `4` (`Image`/`FlowChart`). `Budget-Matched` preset uses `r=256, alpha=512`; `Modality-ID` uses `r=64, alpha=128`; MLP Router uses `AdamW` at lr `5e-4`.
- **Existing adapters** target four attention projections. Loading these adapters for a new FP16 run does not recreate the historical training or inference conditions. Use a fresh output directory and report the new settings separately.

## 7. Inference

Run end-to-end instruction generation on local inputs (`inputs/text/`, `inputs/image/`, `inputs/flowchart/`), supporting both **MLP Top-2 Output-Level Logit Fusion** (`top2_weighted`, manuscript main method) and **Hard Routing** (`hard`):

```bash
# Primary manuscript method: MLP Router Top-2 output-level logit fusion
python scripts/inference/generate_instructions.py \
  --input-dir inputs \
  --routing-strategy top2_weighted \
  --router-checkpoint outputs/exp10_eval/Router.pt \
  --output-format json

# Rule-based Hard Routing (no router checkpoint required)
python scripts/inference/generate_instructions.py --input-dir inputs --routing-strategy hard --output-format json
```

Run offline preprocessing standalone (TextRank + dependency parsing + Algorithm 1 augmentation, `BLIP-2` for MS COCO images, `Qwen3-VL-8B` for Design2Code UI screenshots & FlowCharts):

```bash
# Text preprocessing, Algorithm 1 augmentation (RSR/BT/RWS), and S_total >= 5 rubric filter
python scripts/preprocessing/preprocess_and_augment_text.py preprocess --input-csv path/to/text.csv --output-json outputs/text_preprocessed.json

# Offline image recognition (BLIP-2 for MS COCO; Qwen3-VL-8B for UI screenshots)
python scripts/preprocessing/raw_to_interim/image/recognize_image.py --source-type coco --backend blip2 --single path/to/coco_image.jpg
python scripts/preprocessing/raw_to_interim/image/recognize_image.py --source-type ui_screenshot --backend qwen3_vl --single path/to/ui_screenshot.png

# Offline FlowChart recognition (Qwen3-VL-8B)
python scripts/inference/recognize_inputs.py --input path/to/diagram.png --type flowchart
```

## 8. Evaluation

Official evaluation metrics are implemented in `src/utils/enhanced_metrics.py`, `src/experiments/evaluation.py`, and `scripts/evaluation/recompute_from_caches.py`:

- **ROUGE-L:** `rouge-score` `RougeScorer(["rougeL"], use_stemmer=False)` (arithmetic mean across samples).
- **BERTScore:** `roberta-large` (`lang="en"`, `num_layers=17`). Strict mode raises an error if BERTScore is unavailable rather than silently falling back to ROUGE-only evaluation.
- **Format Pass:** complete three-part structure (`Definition:` with non-empty content, `Emphasis & Caution:`, `Things to Avoid:`).
- **Semantic Pass:** `ROUGE-L >= 0.50` AND `BERTScore F1 >= 0.85` (thresholds are CLI-configurable; legacy `0.40 / 0.82` can be audited explicitly).
- **Mutually Exclusive Binary F1 (`TP + FP + FN = N`):**
  - `TP`: format valid AND semantic pass;
  - `FP`: format valid AND semantic fail;
  - `FN`: format invalid (regardless of semantic score).

## 9. Predictions and Evaluation Caches

For independent evaluation, select `caches-revision-v4-nf4.zip` and use its **Test** partition. The [archive guide](docs/data-and-artifacts.md) documents separate historical and development runs. Default downloads exclude the development runs.

The RevisionV4 bundle contains independent Test and validation outputs (497 each), candidate pools, router outputs, metrics and calibration records. Only use Test rows for held-out comparisons.

## 10. Experiment Reproduction

### Path 1: Fast Offline Reproduction from Released Caches (No GPU or Retraining)

```bash
# 1. Verify datasets and source-isolated splits
python scripts/evaluation/verify_splits.py

# 2. Fetch only the RevisionV4 cache archive
python scripts/download_artifacts.py --group revision-v4-caches

# 3. Recompute archived RevisionV4 independent test tables (verifying raw predictions + Format + ROUGE-L + Binary F1)
python scripts/evaluation/recompute_from_caches.py \
  --suite revision_v4 \
  --cache-dir outputs/artifacts/revision_v4_nf4 \
  --verify-predictions

# 4. Run paired statistical significance tests (20,000 bootstrap CI, paired t-test, cluster t-test, Holm p)
python scripts/evaluation/statistical_analysis.py \
  --suite revision_v4 \
  --cache-dir outputs/artifacts/revision_v4_nf4
```

### Path 2: Full Inference and Evaluation from Downloaded Datasets and Adapters

```bash
# 1. Prepare structured datasets and General partitions
python scripts/preprocessing/build_general_dataset.py

# 2. Download trained adapters & routers, plus raw visual assets if running Direct VLM
python scripts/download_artifacts.py --group adapters-v4
python scripts/preprocessing/prepare_design2code_images.py --output-dir data/raw/image/design2code_484
python scripts/preprocessing/capture_webpage_screenshots.py unpack --output-dir data/raw/image/webpage_captures
python scripts/preprocessing/download_coco_images.py --output-dir data/raw/image/coco_500

# 3. New MLP logit-fusion run using the downloaded adapters. This fits a new router.
#    Keep --precision fp16 for the archived RevisionV4 adapters.
python scripts/evaluation/experiments/exp10_weighted_output.py make-manifest --manifest outputs/exp10_eval/Manifest.json --work outputs/exp10_eval
python scripts/evaluation/experiments/exp10_weighted_output.py fit     --manifest outputs/exp10_eval/Manifest.json --work outputs/exp10_eval --references outputs/exp10_eval/DevReferences.json --base base_models/Qwen3-8B --adapters checkpoints/revision_v4_nf4/Adapters --precision fp16
python scripts/evaluation/experiments/exp10_weighted_output.py predict --manifest outputs/exp10_eval/Manifest.json --work outputs/exp10_eval --base base_models/Qwen3-8B --adapters checkpoints/revision_v4_nf4/Adapters --precision fp16 --fusion-mode logit
python scripts/evaluation/experiments/exp10_weighted_output.py score   --manifest outputs/exp10_eval/Manifest.json --work outputs/exp10_eval --references outputs/exp10_eval/TestReferences.json

```

### Path 3: End-to-End Training from Scratch

```bash
# Leak-free grouped comparison suite (prepare splits, then train all experts + single/specific/tagged/matched/MoA)
python scripts/evaluation/run_comparison.py prepare --work outputs/train_from_scratch
python scripts/evaluation/run_comparison.py all \
  --work outputs/train_from_scratch \
  --base base_models/Qwen3-8B \
  --vlm base_models/Qwen3-VL-8B-Instruct \
  --bert base_models/roberta-large

# Individual modality experts (uses official datasets/splits.csv)
python scripts/training/lora_moe/train_all_experts.py --all
```

For Exp1, Exp3, Exp6 and Exp8, pass the same `--adapters-dir`, `--ensemble-base` and `--router-checkpoint` used for the MLP evaluation. FlowCharts use Qwen3-VL. For raw images, use `--vision-version blip2` for open-domain photographs and `--vision-version qwen3` for UI screenshots.

For Table 4, add `--specific-adapter outputs/train_from_scratch/Adapters/specific` to the Exp10 `predict` command with the corresponding four experts and router, then run `score` and `python scripts/evaluation/statistical_analysis.py --suite table4 --cache-dir outputs/exp10_eval`. The comparison requires both methods on every Test ID.

### Paper Table and Experiment Mapping

See [experiment metadata](config/experiments_catalog.json) and [archive coverage](docs/data-and-artifacts.md). The mapping identifies implementations and available evidence for each experiment. Exact per-example records for some manuscript entries are unavailable, including the original paired inputs for Table 4.

**Table 3 / RQ2.** For the single LoRA (`r=256`), `matched-last` is the step-matched endpoint (324 steps) and `matched` is the validation-selected checkpoint (step 60). Use the independent RevisionV4 Test partition for these comparisons. Neither checkpoint has been established as the source of the four published Budget-Matched values. RoutingDev results are development controls only.

| Research Question / Experiment | Primary Script | Checkpoints / Release Group | Cache Suite |
| --- | --- | --- | --- |
| RQ1 (Table 2): Baselines (`BM25`, `LSA`, `Template Filling`, `Zero-Shot` LLMs, `Multi-Expert LoRA`) | `scripts/evaluation/experiments/exp1_baseline_comparison.py` (`--include-api-baselines` for external API LLMs) | `adapters-legacy` / `adapters-v4` | `caches-legacy-exp1-to-exp10.zip` (5 local methods; 4 external API baselines configurable via env vars) |
| RQ2 (Table 3): `LoRA (Unified)`, `LoRA (Task-Specific)`, `LoRA (Budget-Matched)`, `LoRA (Modality-ID)`, `VLM (Direct)`, `VLM (JSON)` | `scripts/evaluation/run_comparison.py` | `adapters-v4` | `caches-revision-v4-nf4.zip` (Test) |
| RQ2 (Table 3): Historical fine-tuning comparisons (`Prompt Tuning`, `P-Tuning v2`, `LoRA`) | `scripts/evaluation/experiments/exp2_compare_finetuning_methods.py` | `adapters-legacy` | `caches-legacy-exp1-to-exp10.zip` (historical splits) |
| RQ3 (Tables 5–6): `Multi-Expert-3` vs `Multi-Expert-4` (`Hard` & `Top-2`), Cross-Domain Matrix, `Adapted MoA` | `scripts/evaluation/experiments/exp3_moe_architecture_validation.py`, `scripts/evaluation/run_comparison.py` | `adapters-legacy`, `adapters-v4` | `caches-legacy-exp1-to-exp10.zip`, `caches-revision-v4-nf4.zip` |
| RQ4 (Tables 7–9): LoRA Hyperparameter Sensitivity (Text & FlowChart) & Data Scale | `exp4_lora_hyperparameter_optimization.py`, `exp5_data_efficiency_analysis.py`, `exp7_flowchart_hyperparameter_optimization.py` | `adapters-legacy` | `caches-legacy-exp1-to-exp10.zip` |
| RQ5 (Fig. 5): Few-Shot Prompting vs `Multi-Expert LoRA` | `exp6_fewshot_vs_finetuning.py` | `adapters-legacy` | `caches-legacy-exp1-to-exp10.zip` |
| RQ6 (Tables 10–13): Routing Strategies (`Hard`, `Learned Router` Top-1, `Output Ensemble` Top-2 Equal/Weighted), Inference Efficiency | `exp9_routing_strategy.py`, `exp10_weighted_output.py`, `exp8_inference_efficiency.py` | `adapters-v4`, `adapters-legacy` | `caches-revision-v4-nf4.zip` (extended suite) / `caches-legacy-exp1-to-exp10.zip` |
| Paired Statistical Significance (Table 4 / Bootstrap CI, Paired t, Cluster t, Holm) | `scripts/evaluation/statistical_analysis.py --suite table4` | CPU | Exp10 `Scores.json` and `Predictions.json` with `weighted_top2` and `specific` |

## 11. Human Evaluation

The anonymized backgrounds of all **11** evaluators (**4** industry practitioners and **7** postgraduate students), rating protocol, Likert dimensions (**Clarity**, **Completeness**, **Usability**), and statistical analysis procedures are documented in **[docs/human-evaluation.md](docs/human-evaluation.md)**.

The raw questionnaire, individual rating sheets, and case study materials are archived publicly on Zenodo:

- **Zenodo record:** https://zenodo.org/records/24889963 (DOI: `10.5281/zenodo.24889963`)

The study evaluates **100** requirement instances rated by **11** evaluators (**4** industry practitioners and **7** graduate students) on 1–5 ordinal scales for **Clarity**, **Completeness**, and **Usability**. Convert local Excel/CSV spreadsheets offline into strictly anonymized numeric JSON (dropping all non-allowlisted columns such as contact fields, timestamps, or regions, and enforcing consistent rater ordering and validation) and compute all statistics (mean, SD, Krippendorff's ordinal alpha, and two-sided Wilcoxon signed-rank tests over the 11 raters' paired mean scores) with:

```bash
# 1. Offline allow-list Excel/CSV -> anonymized JSON conversion (see config/human_eval_field_mapping.example.json)
python scripts/evaluation/convert_human_eval_excel.py wide \
  --rater-means path/to/local_rater_means.xlsx \
  --krippendorff path/to/local_item_ratings.xlsx \
  --mapping-json config/human_eval_field_mapping.example.json \
  --output-json outputs/anonymized_human_ratings.json

# 2. Compute Krippendorff's ordinal alpha and paired two-sided Wilcoxon signed-rank tests
python scripts/evaluation/human_eval_stats.py --input-json outputs/anonymized_human_ratings.json
```

Raw spreadsheets from Zenodo are linked directly rather than duplicated in Git.

## 12. License and Data Availability

- **Source code:** [Apache License 2.0](LICENSE).
- **Datasets & third-party models:** Text requirement corpora (`datasets/text.zip`), Design2Code UI screenshots (`SALT-NLP/Design2Code-hf`), MS COCO 2017 images (`datasets/image/manifest.csv`), PlantUML / Roboflow structural references, and pretrained base models (`Qwen3-8B`, `Qwen3-VL-8B-Instruct`, `Salesforce/blip2-opt-2.7b`, `roberta-large`) remain subject to their respective upstream licenses and terms of use.
- **Citation:** See [CITATION.cff](CITATION.cff).
- **Documentation index:** See [docs/README.md](docs/README.md), [docs/reproducibility.md](docs/reproducibility.md), [docs/data-and-artifacts.md](docs/data-and-artifacts.md), [docs/prompts.md](docs/prompts.md), and [docs/human-evaluation.md](docs/human-evaluation.md).
