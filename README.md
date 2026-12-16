# Req2Inst

**Req2Inst: Toward Task Instruction Generation for Crowdsourcing from Multimodal Software Requirements**

Req2Inst is a multi-expert LoRA framework for transforming multimodal software requirements (**Text**, **Image**, and **FlowChart**, as well as pooled **General** cohorts) into standardized three-part crowdsourcing task instructions (`Definition`, `Emphasis & Caution`, and `Things to Avoid`).

## 1. Project Overview

Req2Inst processes three requirement modalities and supports both modality-specific and mixed-modality (**General**) workloads:

- **Text:** natural-language software requirements (`2,472` samples across 6 software requirement corpora).
- **Image:** visual requirements converted to structured JSON descriptions by `Qwen/Qwen3-VL-8B-Instruct` (`1,000` samples backed by MS COCO 2017 image IDs and SHA-256 manifests).
- **FlowChart:** procedural workflow diagrams across 10 software engineering domains (`1,500` swimlane activity diagrams rendered with PlantUML, paired with structured JSON and reference instructions).
- **General:** partition-wise union of all three modalities (`4,972` samples = `3,978` Train / `497` Validation / `497` Test).

Every instruction follows the three-part schema:

- **Definition:** imperative statement describing the primary task objective (begins with `In this task,`).
- **Emphasis & Caution:** mandatory constraints, prerequisites, or visual cues (`-` when none apply).
- **Things to Avoid:** prohibited actions or distractors (`-` when none apply).

Core routing and fusion methods included in this repository:

- **Official Paper Entrypoint — Multi-Expert LoRA with MLP Top-2 Output-Level Logit Fusion:** `Qwen/Qwen3-8B` paired with four independently trained LoRA experts (`Text`, `Image`, `FlowChart`, `General`), a sample-level `MLP Router` selecting the Top-2 experts, normalizing their two probabilities, and combining their output logits before decoding (`src/routing/weighted_output.py`, `scripts/evaluation/experiments/exp10_weighted_output.py`). `Top-1`, `Top-2 Equal`, and `Top-2 Weighted` share the exact same expert pool and decoding settings and are cleanly separated from `Hard` routing, `Oracle` evaluation bounds, probability-space mixture (`--fusion-mode probability`), and legacy parameter-space adapter merging (`src/routing/soft_router.py`).
- **Extended Fusion Pipeline (`cross64`, `Beam-A1S`, `FB-Whole-MBR`, NF4):** independent entrypoint (`scripts/evaluation/run_comparison.py`, `src/experiments/`) implementing 64-token prefix set-ranking (`cross64`), section-aware token probability mixtures (`A1-equal`, `A1S`), beam search (`Tier 2: Beam-A1S`), and family-balanced whole-instruction Minimum Bayes Risk consensus (`Tier 3: FB-Whole-MBR`, plus `RawPool-MBR`, `Pair-MBR`, `Solo-A-MBR`).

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
| Image | 1,000 | 800 | 100 | 100 | `datasets/image/image_dataset.zip`, `datasets/image/manifest.csv` |
| FlowChart | 1,500 | 1,200 | 150 | 150 | `datasets/flowcharts/flowchart_dataset.zip`, `datasets/flowcharts/*.zip`, `datasets/flowcharts/manifest.csv`, `datasets/activity-diagrams.zip` |
| General | 4,972 | 3,978 | 497 | 497 | Partition-wise union of the three modalities via `scripts/preprocessing/build_general_dataset.py` |

Extract the structured CSVs into `data/dataset/` and construct the pooled `General` partitions:

```bash
python scripts/preprocessing/build_general_dataset.py
```

### Raw MS COCO Images (Image Modality)

Because raw MS COCO 2017 photographs are governed by the MS COCO Terms of Use and upstream Flickr licenses, raw JPEG files are not redistributed in Git. `datasets/image/manifest.csv` records every MS COCO image ID, filename, image dimension, split assignment, and SHA-256 digest. Download and verify all 1,000 raw images directly from the official MS COCO mirror:

```bash
python scripts/preprocessing/download_coco_images.py --output-dir data/raw/image/coco_1k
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

Verified audit statistics (from `datasets/split_audit.json`): **4,972** samples, **3,431** origins, **1,754** connected groups, **30,808** isolation keys, and **0** cross-split leaks. `src/training/data_loader.py` strictly reads `datasets/splits.csv` across all training, inference, retrieval, routing, and evaluation entrypoints (no random re-splitting or missing-ID fallback; explicit errors on missing/empty/unknown/duplicate IDs, conflicting splits, or cross-partition source/group overlap). Retrieval baselines (`BM25`, `LSA`) index exclusively the training partition, and router training/early-stopping is strictly isolated from the test partition.

Verify all datasets and split invariants locally:

```bash
python scripts/evaluation/verify_splits.py
```

## 5. Pretrained Base Models

Base models are downloaded directly from Hugging Face under their upstream licenses and are not redistributed in this repository:

| Role | Model ID | Source |
| --- | --- | --- |
| Base LLM | `Qwen/Qwen3-8B` | https://huggingface.co/Qwen/Qwen3-8B |
| Visual Model (JSON extraction & Direct VLM) | `Qwen/Qwen3-VL-8B-Instruct` | https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct |
| Semantic Metric Backbone (BERTScore) | `FacebookAI/roberta-large` | https://huggingface.co/FacebookAI/roberta-large |

## 6. Trained Adapters and Router Checkpoints

Trained LoRA adapters, baseline checkpoints, router checkpoints (`MLP Router` and `cross64` Set-Ranker), historical PlantUML use-case PNGs, and per-sample prediction/evaluation caches are published via GitHub Releases ([`v1.0.0`](https://github.com/aszz007/Req2Inst/releases/tag/v1.0.0), incremental [`v1.0.1`](https://github.com/aszz007/Req2Inst/releases/tag/v1.0.1), and incremental [`v1.0.2`](https://github.com/aszz007/Req2Inst/releases/tag/v1.0.2)) and indexed with sizes and SHA-256 checksums in [`artifacts/manifest.json`](artifacts/manifest.json).

Inspect available artifacts:

```bash
python scripts/download_artifacts.py --list
```

Download and verify artifacts by group or release tag:

```bash
# Per-sample predictions and evaluation caches (~39.4 MB total across v1.0.0 + v1.0.1 + v1.0.2)
python scripts/download_artifacts.py --group caches

# Primary leak-free RevisionV4 NF4 adapters + cross64 router + baselines + MoA
python scripts/download_artifacts.py --group adapters-v4

# Historical Exp2/Exp3/Exp10 adapters (LoRA-MoE, LoRA-Single, Prompt Tuning, P-Tuning v2, MLP router)
python scripts/download_artifacts.py --group adapters-legacy

# Round 1 BF16 RoutingDev adapters, budget-matched r=256 controls (4ep/8ep), MLP router, and expert-branch source_isolated Set-Ranker
python scripts/download_artifacts.py --group adapters-bf16

# Historical 1,500 PlantUML UML use-case PNGs (v0-historical-usecase-png; separate from datasets/flowcharts/ swimlane PNGs)
python scripts/download_artifacts.py --group datasets-historical
```

### Official Framework Training Defaults vs. Archived Release Checkpoints

To avoid ambiguity, the repository separates the **framework's official default training configuration** from the **actual training configuration of archived Release `v1.0.0` checkpoints**:

- **Official framework defaults (`config/settings.py`, `src/training/lora_trainer.py`, `scripts/training/lora_moe/train_*.py`):** `Qwen/Qwen3-8B`, LoRA `r=64`, `alpha=128`, `dropout=0.05`, **all 7 linear layers** (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`), effective batch size `16`, `BF16 + TF32` training (`FP16` inference), `Fused AdamW`, lr `2e-4`, `Cosine` scheduler, `10%` warmup, max `10` epochs, early stopping patience `3` (`Text`/`General`) and `4` (`Image`/`FlowChart`). `Budget-Matched` preset uses `r=256, alpha=512`; `Modality-ID` uses `r=64, alpha=128`; MLP Router uses `AdamW` at lr `5e-4`.
- **Archived Release `v1.0.0` & `v1.0.1` checkpoints (`adapters-v4`, `adapters-bf16`, `adapters-legacy`):** all published LoRA adapters were actually trained with the **4 attention projections** `['q_proj', 'k_proj', 'v_proj', 'o_proj']` (`lora_dropout=0.05`, `alpha=2*r`) and are never labeled as all-linear-layer trained. Round 1 BF16 `matched_expert` (4ep) and `matched_specific_8ep` (8ep) are `RoutingDev` budget controls and must not be treated as main-paper four-expert weights or substituted for independent test evaluations. PEFT automatically reads `target_modules` from each checkpoint's `adapter_config.json` during loading. When running `scripts/evaluation/experiments/exp10_weighted_output.py`, pass `--precision fp16` for newly trained framework adapters, `--precision bf16` for `adapters-bf16`, or `--precision nf4` for `adapters-v4` / `adapters-legacy`. See [docs/data-and-artifacts.md](docs/data-and-artifacts.md) for the exact checkpoint ledger.

## 7. Inference

Run end-to-end instruction generation on local inputs (`inputs/text/`, `inputs/image/`, `inputs/flowchart/`):

```bash
python scripts/inference/generate_instructions.py --input-dir inputs --output-format json
```

Run visual-to-JSON recognition standalone (`Qwen/Qwen3-VL-8B-Instruct`):

```bash
python scripts/inference/recognize_inputs.py --input path/to/image.jpg --type image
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

Five distinct, non-interchangeable experiment cache archives are published across [`v1.0.0`](https://github.com/aszz007/Req2Inst/releases/tag/v1.0.0), [`v1.0.1`](https://github.com/aszz007/Req2Inst/releases/tag/v1.0.1), and [`v1.0.2`](https://github.com/aszz007/Req2Inst/releases/tag/v1.0.2) under `--group caches`:

1. **`v1.0.0/caches-revision-v4-nf4.zip`** (`outputs/artifacts/revision_v4_nf4/`): Independent Test (`n=497`) and Validation (`n=497`) per-sample predictions, 22-candidate fusion pools, `cross64` routing outputs, per-sample `Metrics/*.json`, `Results.json`, and `CalibrationAudit/` (4-bit NF4 on RTX 5090).
2. **`v1.0.0/caches-round1-bf16.zip`** (`outputs/artifacts/round1_bf16_dev/`): Source-isolated `RoutingDev` (`n=497`, 267 groups; development partition, not independent Test) per-sample predictions and metrics in unquantized BF16, including leak-free `MLP Top-1`, `MLP Top-2 Equal Logit`, `MLP Top-2 Weighted Logit`, `cross64`, `Beam-A1S`, `FB-Whole-MBR`, `DirectVLM`, `ZeroShotJSON`, `matched` (4ep), and `MoA` (does **not** contain `matched_specific_8ep`; see archive #5 below).
3. **`v1.0.0/caches-legacy-exp1-to-exp10.zip`** (`outputs/artifacts/legacy_exp1_to_exp10/`): Historical Exp1 (`n=279` grouped Text), Exp2/Exp3 (`n=248/100/150/498`, including cross-domain matrix and `Multi-Expert-3` General-via-Text `0.4672`), Exp4–Exp7 ablation caches, and Exp10 Phase 1 features.
4. **`v1.0.1/caches-r2c8-direct-vlm-historical.zip`** (`outputs/artifacts/r2c8_direct_vlm_historical/`): Historical Exp2 visual-cohort Direct VLM baseline (`Qwen/Qwen3-VL-8B-Instruct` BF16; `100` Image, `150` FlowChart, `232` General visual-only = `94` Image + `138` FlowChart across `460` unique visual assets; NOT the new 497 split).
5. **`v1.0.2/caches-round1-bf16-matched-specific-8ep-routingdev.zip`** (`outputs/artifacts/round1_bf16_matched_specific_8ep_routingdev/`): Standalone `RoutingDev` (`n=497`: `247` Text, `100` Image, `150` FlowChart) unmodified per-sample predictions and provenance (`Binding.json`, `Seal.json`, `Resources.json`, `r2c8_matched_specific_8ep.json`) for `matched_specific_8ep` (`BF16`, `r=256`, domain-specific templates, `8` epochs, training effective `batch=16`, greedy inference `Batch=1`), linked to `v1.0.1/adapters-round1-bf16-matched-specific-8ep.zip`. Strictly a development-side `RoutingDev` control — **not** a substitute for main-paper independent Test results.

## 10. Experiment Reproduction

### Path 1: Fast Offline Reproduction from Released Caches (No GPU or Retraining)

```bash
# 1. Verify datasets and source-isolated splits
python scripts/evaluation/verify_splits.py

# 2. Download and SHA-256 verify all per-sample prediction and metric caches
python scripts/download_artifacts.py --group caches

# 3. Recompute RevisionV4 NF4 independent test tables (verifying raw predictions + Format + ROUGE-L + Binary F1)
python scripts/evaluation/recompute_from_caches.py \
  --suite revision_v4 \
  --cache-dir outputs/artifacts/revision_v4_nf4 \
  --verify-predictions

# 4. Run paired statistical significance tests (20,000 bootstrap CI, paired t-test, cluster t-test, Holm p)
python scripts/evaluation/statistical_analysis.py \
  --suite revision_v4 \
  --cache-dir outputs/artifacts/revision_v4_nf4

# 5. Recompute Round 1 BF16 (MLP logit fusion + cross64) and Legacy Exp1-Exp7 caches
python scripts/evaluation/recompute_from_caches.py --suite round1_bf16 --cache-dir outputs/artifacts/round1_bf16_dev
python scripts/evaluation/recompute_from_caches.py --suite legacy_exp --cache-dir outputs/artifacts/legacy_exp1_to_exp10 --allow-no-bertscore
```

### Path 2: Full Inference and Evaluation from Downloaded Datasets and Adapters

```bash
# 1. Prepare structured datasets and General partitions
python scripts/preprocessing/build_general_dataset.py

# 2. Download RevisionV4 trained adapters & cross64 router (and raw MS COCO images for Direct VLM)
python scripts/download_artifacts.py --group adapters-v4
python scripts/preprocessing/download_coco_images.py --output-dir data/raw/image/coco_1k

# 3. Official MLP Top-2 output-level logit fusion (Top-1 / Top-2 Equal / Top-2 Weighted / Hard / General-Only)
#    Use --precision nf4 for adapters-v4/adapters-legacy, --precision bf16 for adapters-bf16, or --precision fp16 for newly trained Table 1 adapters
python scripts/evaluation/experiments/exp10_weighted_output.py make-manifest --manifest outputs/exp10_eval/Manifest.json --work outputs/exp10_eval
python scripts/evaluation/experiments/exp10_weighted_output.py fit     --manifest outputs/exp10_eval/Manifest.json --work outputs/exp10_eval --references outputs/exp10_eval/DevReferences.json --base base_models/Qwen3-8B --adapters checkpoints/revision_v4_nf4/Adapters --precision nf4
python scripts/evaluation/experiments/exp10_weighted_output.py predict --manifest outputs/exp10_eval/Manifest.json --work outputs/exp10_eval --base base_models/Qwen3-8B --adapters checkpoints/revision_v4_nf4/Adapters --precision nf4 --fusion-mode logit
python scripts/evaluation/experiments/exp10_weighted_output.py score   --manifest outputs/exp10_eval/Manifest.json --work outputs/exp10_eval --references outputs/exp10_eval/TestReferences.json

# 4. Extended fusion pipeline (NF4, cross64, Beam-A1S, FB-Whole-MBR, MoA, Direct VLM)
python scripts/evaluation/run_comparison.py prepare  --work checkpoints/revision_v4_nf4
python scripts/evaluation/run_comparison.py predict  --work checkpoints/revision_v4_nf4 --base base_models/Qwen3-8B
python scripts/evaluation/run_comparison.py router   --work checkpoints/revision_v4_nf4 --base base_models/Qwen3-8B
python scripts/evaluation/run_comparison.py fusion   --work checkpoints/revision_v4_nf4 --base base_models/Qwen3-8B
python scripts/evaluation/run_comparison.py vision   --work checkpoints/revision_v4_nf4 --vlm base_models/Qwen3-VL-8B-Instruct
python scripts/evaluation/run_comparison.py evaluate --work checkpoints/revision_v4_nf4 --bert base_models/roberta-large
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
python scripts/training/lora_moe/train_all_experts.py
```

### Paper Table and Experiment Mapping

Full machine-readable metadata is in [`config/experiments_catalog.json`](config/experiments_catalog.json). **Reproducibility scope note:** each released suite (`RevisionV4-NF4` independent test 497, `Round1-BF16` RoutingDev 497, `Legacy-Exp1-Exp10` historical splits, and `R2C8DirectVLM-Historical` 100/150/232) is archived under its own exact cohort and configuration rather than merged across batches. Some historical manuscript entries (commercial zero-shot API baselines, legacy `Image 0.7479`, legacy `General 0.6141` / `Top-1 0.5917` / `Top-2 Equal 0.6118`, Table 6 `MoA 0.5854`, and original same-batch paired inputs for Table 4) do not have retained local per-sample caches and are explicitly documented as unavailable in [docs/data-and-artifacts.md](docs/data-and-artifacts.md).

| Research Question / Experiment | Primary Script | Checkpoints / Release Group | Cache Suite |
| --- | --- | --- | --- |
| RQ1: Baselines (BM25, LSA, Template, Zero-Shot, Multi-Expert) | `scripts/evaluation/experiments/exp1_baseline_comparison.py` | `adapters-legacy` / `adapters-v4` | `caches-legacy-exp1-to-exp10.zip` (5 local methods; 4 commercial API baselines unavailable) |
| RQ2: Fine-Tuning & Ablation Baselines (Unified, Task-Specific, Budget-Matched `r=256`, Modality-ID, Prompt/P-Tuning, VLM Direct, VLM JSON) | `scripts/evaluation/run_comparison.py`, `scripts/evaluation/experiments/exp2_compare_finetuning_methods.py` | `adapters-v4`, `adapters-bf16` (RoutingDev), `adapters-legacy` | `caches-revision-v4-nf4.zip`, `caches-round1-bf16.zip`, `caches-round1-bf16-matched-specific-8ep-routingdev.zip`, `caches-legacy-exp1-to-exp10.zip`, `caches-r2c8-direct-vlm-historical.zip` |
| Multi-Expert-3 vs Multi-Expert-4 & Cross-Domain Matrix | `scripts/evaluation/experiments/exp3_moe_architecture_validation.py` | `adapters-legacy` | `caches-legacy-exp1-to-exp10.zip` |
| LoRA Hyperparameter Sensitivity (Text & FlowChart) | `exp4_lora_hyperparameter_optimization.py`, `exp7_flowchart_hyperparameter_optimization.py` | `adapters-legacy` | `caches-legacy-exp1-to-exp10.zip` |
| Data Efficiency & Few-Shot Learning | `exp5_data_efficiency_analysis.py`, `exp6_fewshot_vs_finetuning.py` | `adapters-legacy` | `caches-legacy-exp1-to-exp10.zip` |
| Inference Latency & VRAM | `exp8_inference_efficiency.py`, `scripts/evaluation/run_comparison.py` | `adapters-v4`, `adapters-legacy` | `caches-revision-v4-nf4.zip` |
| Routing Strategies, MLP Logit Fusion, Adapted MoA, & Extended Consensus Fusion (`cross64`, `Beam-A1S`, `FB-Whole-MBR`) | `exp9_routing_strategy.py`, `exp10_weighted_output.py`, `exp10_advanced_routing.py`, `scripts/evaluation/run_comparison.py` | `adapters-v4`, `adapters-bf16` (RoutingDev), `adapters-legacy` | `caches-revision-v4-nf4.zip`, `caches-round1-bf16.zip` |
| Paired Statistical Significance (Bootstrap CI, Paired t, Cluster t, Holm) | `scripts/evaluation/statistical_analysis.py` | — (CPU from caches) | `caches-revision-v4-nf4.zip`, `caches-round1-bf16.zip`, `caches-legacy-exp1-to-exp10.zip` |

## 11. Human Evaluation

The human evaluation questionnaire, ratings, and case study materials are archived publicly on Zenodo:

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
- **Datasets & third-party models:** Text requirement corpora (`datasets/text.zip`), MS COCO 2017 images (`datasets/image/manifest.csv`), PlantUML / Roboflow structural references, and pretrained base models (`Qwen3-8B`, `Qwen3-VL-8B-Instruct`, `roberta-large`) remain subject to their respective upstream licenses and terms of use.
- **Citation:** See [CITATION.cff](CITATION.cff).
- **Documentation index:** See [docs/README.md](docs/README.md), [docs/reproducibility.md](docs/reproducibility.md), [docs/data-and-artifacts.md](docs/data-and-artifacts.md), and [docs/prompts.md](docs/prompts.md).
