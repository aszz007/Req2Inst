# Req2Inst

**Req2Inst: Toward Task Instruction Generation for Crowdsourcing from Multimodal Software Requirements**

Req2Inst is a multi-expert LoRA framework for transforming multimodal software requirements (**Text**, **Image**, and **FlowChart**, as well as pooled **General** cohorts) into standardized three-part crowdsourcing task instructions (`Definition`, `Emphasis & Caution`, and `Things to Avoid`).

## 1. Project Overview

Req2Inst processes three requirement modalities and supports both modality-specific and mixed-modality (**General**) workloads:

- **Text:** natural-language software requirements (`2,472` samples across 6 software requirement corpora: `GANNT`, `WARC`, `CCHIT`, `InfusionPump`, `CM1`, and `MODIS`), supported by TextRank sentence extraction, dependency parsing, Algorithm 1 augmentation (`RSR`, `BT`, `RWS`), and three-criterion manual quality filtering (`src/preprocessing/text_preprocessing.py`).
- **Image:** visual requirements (`1,000` samples) combining two complementary visual sources: **500 UI design screenshots** (`484` from [`SALT-NLP/Design2Code-hf`](https://huggingface.co/datasets/SALT-NLP/Design2Code-hf) and `16` supplemental webpage screenshots captured via the Design2Code-style headless capture workflow, processed with `Qwen/Qwen3-VL-8B-Instruct` to extract page module structures and core UI components) and **500 MS COCO 2017 open-domain images** (processed with `BLIP-2` to extract salient visual entities and attributes for image annotation tasks).
- **FlowChart:** procedural workflow diagrams across 10 software engineering domains (`1,500` swimlane activity diagrams = 75 Simple, 60 Medium, 15 Complex per domain, paired with PlantUML `.puml` sources and canonical 5-field structured FlowChart JSON extracted for `Qwen/Qwen3-VL-8B-Instruct`).
- **General:** partition-wise union of all three modalities (`4,972` samples = `3,978` Train / `497` Validation / `497` Test).

Every instruction follows the three-part schema:

- **Definition:** concise imperative statement describing the primary task objective (dataset templates conventionally begin with `In this task,`).
- **Emphasis & Caution:** mandatory constraints, prerequisites, or visual cues (`-` when none apply).
- **Things to Avoid:** prohibited actions or distractors (`-` when none apply).

Core routing and fusion methods included in this repository:

- **Primary Manuscript Architecture — Multi-Expert LoRA (`Multi-Expert-4`) with MLP Router Top-2 Output-Level Logit Fusion (`Output Ensemble`):** `Qwen/Qwen3-8B` paired with four independently trained LoRA experts (`Text`, `Image`, `FlowChart`, `General`) and a sample-level `MLP Router` selecting the Top-2 experts, normalizing their probabilities, and combining their output logits before decoding ($\mathbf{z}'_t = \sum_{i \in \mathcal{S}} \alpha_i \mathbf{z}_{i,t}$; `src/routing/moe_model.py`, `src/routing/weighted_output.py`, `scripts/evaluation/experiments/exp10_weighted_output.py`). Supports `Output Ensemble` (`Top-2 Weighted`), `Top-2 Equal`, `Learned Router` (`Top-1`), and `Hard Routing`.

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

Install the PyTorch wheel matching your operating system and CUDA toolkit if running GPU inference or training. Offline dataset verification, and statistical tests run on CPU.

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

Extract the 10 topic archives under `datasets/flowcharts/*.zip` into `data/raw/flowchart/diagrams/`. For new diagrams, use Qwen3-VL-8B to extract the five-field graph as shown in Section 7. Verify the stored graphs against their PlantUML sources with the following command.

```bash
python scripts/preprocessing/build_flowchart_json_from_puml.py --verify-only
```

See [datasets/README.md](datasets/README.md) for full details on Image and FlowChart schemas, PlantUML 1.2024.3 / Java 17 rendering, and prompt templates ([docs/prompts.md](docs/prompts.md)).

## 4. Data Splits

Exact source-isolated split assignments are fixed in [`datasets/splits.csv`](datasets/splits.csv) and summarized in [`datasets/split_audit.json`](datasets/split_audit.json). Partitions are constructed by Union-Find connected-component grouping over:

- Text `source_id` lineage (linking original and augmented requirements);
- Raw visual asset SHA-256 digests;
- FlowChart `topic × complexity` family keys and normalized PlantUML source hashes;
- Normalized input strings, canonical JSON hashes, and rendered specific/general prompt hashes.

Verified audit statistics (from `datasets/split_audit.json`): **4,972** samples, **3,431** origins, **1,754** connected groups, **25,151** isolation keys, and **0** cross-split leaks. `src/training/data_loader.py` strictly reads `datasets/splits.csv` across all training, inference, retrieval, routing, and evaluation entrypoints (no random re-splitting or missing-ID fallback; explicit errors on missing/empty/unknown/duplicate IDs, conflicting splits, or cross-partition source/group overlap). Retrieval baselines (`BM25`, `LSA`) index exclusively the training partition, and router training/early-stopping is strictly isolated from the test partition.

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

## 6. Training and Inference Configuration

Fresh training runs use BF16 with TF32 enabled, and GPU inference uses FP16:

- **Framework defaults (`config/settings.py`, `src/training/lora_trainer.py`, `scripts/training/lora_moe/train_*.py`):** `Qwen/Qwen3-8B`, LoRA `r=64, alpha=128` (FlowChart `r=96, alpha=192`), `dropout=0.05`, **all 7 linear layers** (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`), effective batch size `16`, `BF16 + TF32` training (`FP16` inference), `Fused AdamW`, lr `2e-4`, `Cosine` scheduler, `10%` warmup, max `10` epochs, early stopping patience `3` (`Text`/`General`) and `4` (`Image`/`FlowChart`). `Budget-Matched` uses `r=256, alpha=512`; `Modality-ID` uses `r=64, alpha=128`; MLP Router uses `AdamW` at lr `5e-4`.

## 7. Inference

Automatic image recognition uses the filename in `datasets/image/manifest.csv`. COCO photos use BLIP-2. Design2Code and webpage captures use Qwen3-VL-8B. Place unlisted UI screenshots in `inputs/image/ui/` or use `--vision-version qwen3` for an all-UI batch. Unmarked images default to BLIP-2. FlowChart uses Qwen3-VL-8B.

Run end-to-end instruction generation on local inputs (`inputs/text/`, `inputs/image/`, `inputs/flowchart/`), supporting both **MLP Top-2 Output-Level Logit Fusion** (`top2_weighted`, manuscript main method) and **Hard Routing** (`hard`):

```bash
# Primary manuscript method: MLP Router Top-2 output-level logit fusion
python scripts/inference/generate_instructions.py \
  --input-dir inputs \
  --routing-strategy top2_weighted \
  --adapters-dir outputs/comparison/Adapters \
  --router-checkpoint outputs/comparison/MLP/Router.pt \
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
- **Semantic Pass:** `ROUGE-L >= 0.50` AND `BERTScore F1 >= 0.85`.
- **Mutually Exclusive Binary F1 (`TP + FP + FN = N`):**
  - `TP`: format valid AND semantic pass;
  - `FP`: format valid AND semantic fail;
  - `FN`: format invalid (regardless of semantic score).

## 9. Grouped comparison

Prepare the raw assets from Section 3 and base models from Section 5 before running the comparison. Use a fresh work directory for each run.

```bash
python scripts/evaluation/verify_splits.py
python scripts/evaluation/run_comparison.py prepare --work outputs/comparison
python scripts/evaluation/run_comparison.py all --work outputs/comparison
```

See [reproduction instructions](docs/reproducibility.md) for individual stages. The run writes expert and baseline adapters to `Adapters/`, the router to `MLP/Router.pt`, and held-out predictions and scores to `MLP/` under the work directory.

## 10. Experiment mapping

| Comparison | Entry point and outputs |
| --- | --- |
| Single LoRA, task-specific prompts, Modality-ID and Budget-Matched | `run_comparison.py` trains and evaluates `single`, `specific`, `tagged` and `matched` |
| MLP routing and output fusion | `router` fits on development data. `fusion` scores the independent Test partition and writes `Table4.json` |
| Adapted MoA and visual baselines | `moa` and `vision` produce Test predictions for `evaluate` |
| Fine-tuning methods | [Exp2](scripts/evaluation/experiments/exp2_compare_finetuning_methods.py) reads the grouped `Predictions.json` after `evaluate` and compares the LoRA methods with P-Tuning v2 and Prompt Tuning |
| Training data scale | [Exp5](scripts/evaluation/experiments/exp5_data_efficiency_analysis.py) uses nested 25%, 50%, 75% and 100% Train subsets for weighted Top-2 and task-specific LoRA. Use `--prepare-only` to inspect the sampled IDs without training |
| Routing bounds and strategy controls | [Exp9](scripts/evaluation/experiments/exp9_routing_strategy.py) uses the fitted comparison experts on Test. Hard routing follows the source modality of each sample, including in the pooled General evaluation |
| Additional baseline, ablation and efficiency experiments | [Experiment scripts](scripts/evaluation/experiments/) |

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
