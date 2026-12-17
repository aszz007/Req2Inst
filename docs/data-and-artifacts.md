# Data and Artifact Policy

## 1. Repository-Tracked Research Materials

Small datasets, manifests, exact split tables, FlowChart diagrams/sources, prompt registries, and experiment catalogs are tracked directly in Git:

| Path | Content |
| --- | --- |
| `datasets/text.zip` | 6 Text requirement CSVs (2,472 rows, 931 source IDs) |
| `datasets/image/image_dataset.zip` | 1,000 Image structured visual JSONs and three-part reference instructions (484 Design2Code UI + 16 captured webpages + 500 MS COCO) |
| `datasets/image/manifest.csv` | 1,000 Image provenance records (`design2code` / `webpage_capture` / `coco`), original IDs, dimensions, split assignments, and SHA-256 digests |
| `datasets/image/webpage_captures.zip` | HTML sources and rendered `1280x1024` PNGs for the 16 supplemental captured webpage UI screenshots |
| `datasets/flowcharts/flowchart_dataset.zip` | 1,500 FlowChart structured JSONs and reference instructions |
| `datasets/flowcharts/*.zip` | 1,500 rendered swimlane FlowChart PNGs across 10 topics (75 Simple / 60 Medium / 15 Complex per topic) |
| `datasets/flowcharts/manifest.csv` | Row IDs, splits, and PNG/PlantUML SHA-256 checksums for all 1,500 FlowCharts |
| `datasets/activity-diagrams.zip` | 1,500 PlantUML `.puml` source files matching `datasets/flowcharts/*.zip` |
| `datasets/splits.csv` & `datasets/split_audit.json` | Exact Union-Find source-isolated partition table (4,972 rows, 3,431 origins, 1,754 groups, 25,506 isolation keys, 0 cross-split leaks) |
| `artifacts/manifest.json` | Permanent GitHub Release URLs, sizes, SHA-256 checksums, and extraction paths |
| `config/reference_generation_prompts.json` | Verbatim prompt registry across reference generation, visual recognition, training/inference, and zero-shot baselines |
| `config/experiments_catalog.json` | Machine-readable mapping from paper experiments to scripts, checkpoints, and caches |

## 2. GitHub Releases Artifacts (`v1.0.0`, Incremental `v1.0.1` & `v1.0.2`)

Large model adapters, router checkpoints, historical use-case diagrams, and full per-sample prediction/evaluation caches are hosted via GitHub Releases ([`v1.0.0`](https://github.com/aszz007/Req2Inst/releases/tag/v1.0.0), incremental [`v1.0.1`](https://github.com/aszz007/Req2Inst/releases/tag/v1.0.1), and incremental [`v1.0.2`](https://github.com/aszz007/Req2Inst/releases/tag/v1.0.2)) and installed automatically with SHA-256 verification via `scripts/download_artifacts.py`. All original `v1.0.0` and `v1.0.1` URLs and checksums remain unchanged.

### Experiment Suite Distinction & Config Compatibility (Do Not Mix Across Suites)

- **Framework defaults (`config/settings.py`)** match the manuscript Table 1 training setup (`r=64`, `alpha=128`, `dropout=0.05`, all 7 linear layers, effective batch `16`, `BF16+TF32` training, `FP16` inference, Fused AdamW, lr `2e-4`, Cosine, 10% warmup, max `10` epochs, early stopping patience `3`/`4`; Router AdamW `5e-4`; `Budget-Matched` `r=256`, `Modality-ID` `r=64`; optional `flowchart` preset `r=96, alpha=192` matching Table 9).
- **Archived Release `v1.0.0` and `v1.0.1` adapters** were trained with the 4 attention projection layers `['q_proj', 'k_proj', 'v_proj', 'o_proj']` (matching manuscript Section 3.3.2; PEFT reads `target_modules` automatically from each checkpoint's `adapter_config.json`). Framework inference (`exp10_weighted_output.py` / `LanguageModel`) uses `--precision fp16` by default (`--precision bf16` for unquantized BF16, `--precision fp32` on CPU).

RoutingDev is archived separately. Use `--include-development` for a historical inventory. Default lists and bulk downloads exclude those six assets.

Each release archive is tagged with its exact experiment version, quantization precision, split cohort, and checkpoint lineage:

1. **`RevisionV4-NF4` (`adapters-v4`, `caches-revision-v4-nf4.zip`):**
   - Single RTX 5090, `Qwen/Qwen3-8B` 4-bit NF4 double quantization, exact source-isolated `Train 3,978 / Val 497 / Independent Test 497`.
   - LoRA adapters: `r=64, alpha=128, dropout=0.05`, target modules `['q_proj', 'k_proj', 'v_proj', 'o_proj']`, effective batch size `128`, lr `2e-4`, Val early stopping (`text` 5 ep, `image` 8 ep, `flowchart`/`uml` 6 ep, template-matched `general` 4 ep).
   - Budget-Matched single LoRA (`matched` Val-best step 60 and `matched-last` step-324 endpoint): `r=256, alpha=512`, exact trainable parameter match (`245,366,784`) and optimization step match (`324` steps).
   - Adapted 3-expert `MoA` (`Best-300.pt`) and leak-free `cross64` Set-Ranker router (`Router.pt`, 4-fold source-grouped CV on Val, frozen before Test).
   - See the archived run settings above for provenance. New framework runs use FP16 inference.
2. **`Round1-BF16-Dev` (`adapters-bf16`, `v1.0.0/caches-round1-bf16.zip`, plus `v1.0.1` & `v1.0.2` additions):**
   - Unquantized BF16 `Qwen/Qwen3-8B`, target modules `['q_proj', 'k_proj', 'v_proj', 'o_proj']`, training effective batch size `16`, evaluated on source-isolated **`RoutingDev` (`n=497`, 267 groups; development partition, not independent Test)**.
   - `v1.0.0/adapters-round1-bf16-experts-router.zip`: 4 `r=64` experts + `single_expert` + `modality_expert` (fixed 4 epochs) + leak-free 4-fold `MLP Router` (`Final.pt`, `Fold0..3.pt`).
   - `v1.0.1/adapters-round1-bf16-matched-4ep.zip`: `matched_expert` (`r=256, alpha=512`, 4 epochs / 996 steps, unified `GeneralInstructionTemplate`; RoutingDev control matching method `matched` in `v1.0.0/caches-round1-bf16.zip`; NOT main-paper 4-expert weights).
   - `v1.0.1/adapters-round1-bf16-matched-specific-8ep.zip`: `matched_specific_8ep_expert` (`r=256, alpha=512`, 8 epochs / 1,992 steps, training effective batch `16`, domain-specific templates; NOT main-paper 4-expert weights). Its `RoutingDev` `Batch=1` per-sample predictions are **not** inside `v1.0.0/caches-round1-bf16.zip`; download them separately from [`v1.0.2/caches-round1-bf16-matched-specific-8ep-routingdev.zip`](https://github.com/aszz007/Req2Inst/releases/download/v1.0.2/caches-round1-bf16-matched-specific-8ep-routingdev.zip).
   - `v1.0.2/caches-round1-bf16-matched-specific-8ep-routingdev.zip`: standalone unmodified `497`-sample `RoutingDev` prediction cache (`247` Text, `100` Image, `150` FlowChart; greedy `Batch=1` inference vs training effective `batch=16`) + cryptographic `Binding.json` / `Seal.json` / `Resources.json` / `r2c8_matched_specific_8ep.json` linked to `v1.0.1/adapters-round1-bf16-matched-specific-8ep.zip`. **Strictly a development-side `RoutingDev` control — MUST NOT replace main-paper independent Test results.**
   - `v1.0.1/router-round1-bf16-setranker-source-isolated.zip`: `expert`-branch `source_isolated` 4-fold Set-Ranker (`source_isolatedFold0..3.pt`, `source_isolatedScores.json`, `source_isolatedTraining.json`, `BestOOF_source_isolated.json`; `within_source` and `surface` branch excluded). `softmax(source_isolatedScores['cross64'])` matches `v1.0.0/caches-round1-bf16.zip` (`Calibration497_BF16.json`) on `497/497` rows (`Fold 0` and `Fold 2` `.pt` are `cross64`; `Fold 1` and `Fold 3` `.pt` are the inner-val nested winners `surface64`/`prefill`, while fixed-`cross64` Folds 1 & 3 `.pt` were not persisted during training). Strictly for Round 1 BF16 RoutingDev — do NOT mix with RevisionV4 NF4 router `Router.pt`.
   - See the archived run settings above for provenance. New framework runs use FP16 inference.
3. **`Legacy-Exp1-Exp10` & Historical Visual Cohort (`adapters-legacy`, `v1.0.0/caches-legacy-exp1-to-exp10.zip`, `v1.0.1` historical Direct VLM & diagrams):**
   - Original manuscript caches retained for forensic audit (`Exp1` grouped Text `n=279`; `Exp2`/`Exp3` `n=248/100/150/498`, including `Exp3` cross-domain matrix and `Multi-Expert-3` General-via-Text `0.4672`; `Exp4`–`Exp7` ablations; `Exp10` Phase 1 MLP features and `router_mlp_best.pt`).
   - `v1.0.1/caches-r2c8-direct-vlm-historical.zip`: complete sanitized `R2C8DirectVLM` historical Direct VLM predictions (`Qwen/Qwen3-VL-8B-Instruct` BF16, both initial visual prompt and `TemplateAligned`), `HistoricalManifest.json`, `PromptManifest.json`, `MetricsSummary.json`, `EvalOutputs`, and summaries on the **historical Exp2 visual subsets** (`100` Image MS COCO, `150` FlowChart historical use-case PNGs, `232` General visual-only = `94` Image + `138` FlowChart across `460` unique visual assets; NOT the new 497 split).
   - `v1.0.1/dataset-historical-usecase-diagrams.zip`: all `1,500` project-generated synthetic PlantUML UML use-case PNGs (`v0-historical-usecase-png`, byte-verified `279/279` against `R2C8DirectVLM`, `150/150` against BF16 RoutingDev VLM, `230/230` against `OldPipeRerun/VisualAssets`, and `0/1,500` byte-identical to the newer swimlane activity diagrams in `datasets/flowcharts/`). Original intermediate `.puml` files were deleted upon successful render by `scripts/preprocessing/generate_plantuml_usecases.py`.
   - Note: Historical `Exp10` Phase 1 reused test splits when constructing router labels. That legacy execution path has been removed from `scripts/evaluation/experiments/exp10_advanced_routing.py`, which now enforces strict validation-only group-isolated router training and versioned cache keys. Historical artifacts remain archived solely for traceability.
   - Note on unavailable per-sample records (not fabricated or substituted): commercial zero-shot API baselines (`Gemini-3.0`, `GPT-5.3`, `DeepSeek-V3`, `Claude-4.5-sonnet`), legacy `Image 0.7479`, legacy `General 0.6141` / `Top-1 0.5917` / `Top-2 Equal 0.6118` output-ensemble runs, Table 6 `Adapted MoA 0.5854`, and original same-batch paired per-sample inputs matching manuscript Table 4 (`0.05137` / `0.07134` / `0.54157` / `8.70e-37`) are not present in local archives. This repository provides verifiable caches for the archived suites rather than claiming full bit-for-bit reproduction of every manuscript table cell.

## 3. Local-Only Ignored Directories

The following working directories are ignored by Git and populated locally by scripts:

| Directory | Populated By |
| --- | --- |
| `base_models/` | Hugging Face downloads (`Qwen/Qwen3-8B`, `Qwen/Qwen3-VL-8B-Instruct`, `Salesforce/blip2-opt-2.7b`, `FacebookAI/roberta-large`) |
| `data/` | `scripts/preprocessing/build_general_dataset.py`, `prepare_design2code_images.py`, `capture_webpage_screenshots.py`, and `download_coco_images.py` |
| `checkpoints/` | `scripts/download_artifacts.py --group adapters-*` or local training |
| `outputs/` | `scripts/download_artifacts.py --group caches` or local evaluation runs |
| `inputs/`, `logs/`, `lora_weights/` | Local user inference inputs, logs, and custom adapters |

## 4. Third-Party Licenses and Human Evaluation Privacy

- Source code in this repository is licensed under the [Apache License 2.0](../LICENSE).
- Raw Design2Code UI screenshots are fetched directly from Hugging Face (`SALT-NLP/Design2Code-hf`) via `scripts/preprocessing/prepare_design2code_images.py`, the 16 supplemental webpage captures are archived in `datasets/image/webpage_captures.zip` under Apache-2.0, and raw MS COCO 2017 images are fetched directly from official MS COCO mirrors under the MS COCO Terms of Use / Flickr licenses via `scripts/preprocessing/download_coco_images.py`.
- Human evaluation evaluator backgrounds and protocol are documented in [human-evaluation.md](human-evaluation.md); raw questionnaires and rating sheets are hosted on Zenodo (`https://zenodo.org/records/24889963`, DOI `10.5281/zenodo.24889963`) and are not duplicated in Git. Use the offline allow-list converter `scripts/evaluation/convert_human_eval_excel.py` with `config/human_eval_field_mapping.example.json` to strip any non-allowlisted respondent columns locally before running `scripts/evaluation/human_eval_stats.py`.
