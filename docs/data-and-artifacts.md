# Data and Artifact Policy

## 1. Repository-Tracked Research Materials

Small datasets, manifests, exact split tables, FlowChart diagrams/sources, prompt registries, and experiment catalogs are tracked directly in Git:

| Path | Content |
| --- | --- |
| `datasets/text.zip` | 6 Text requirement CSVs (2,472 rows, 931 source IDs) |
| `datasets/image/image_dataset.zip` | 1,000 Image visual-recognition JSONs (`Qwen3-VL-8B-Instruct`) and reference instructions |
| `datasets/image/manifest.csv` | 1,000 MS COCO 2017 image IDs, filenames, sizes, split assignments, and SHA-256 digests |
| `datasets/flowcharts/flowchart_dataset.zip` | 1,500 FlowChart structured JSONs and reference instructions |
| `datasets/flowcharts/*.zip` | 1,500 rendered swimlane FlowChart PNGs across 10 topics (75 Simple / 60 Medium / 15 Complex per topic) |
| `datasets/flowcharts/manifest.csv` | Row IDs, splits, and PNG/PlantUML SHA-256 checksums for all 1,500 FlowCharts |
| `datasets/activity-diagrams.zip` | 1,500 PlantUML `.puml` source files matching `datasets/flowcharts/*.zip` |
| `datasets/splits.csv` & `datasets/split_audit.json` | Exact Union-Find source-isolated partition table (4,972 rows, 3,431 origins, 1,754 groups, 30,808 isolation keys, 0 cross-split leaks) |
| `artifacts/manifest.json` | Permanent GitHub Release URLs, sizes, SHA-256 checksums, and extraction paths |
| `config/reference_generation_prompts.json` | Verbatim prompt registry across reference generation, visual recognition, training/inference, and zero-shot baselines |
| `config/experiments_catalog.json` | Machine-readable mapping from paper experiments to scripts, checkpoints, and caches |

## 2. GitHub Releases Artifacts (`v1.0.0`)

Large model adapters, router checkpoints, and full per-sample prediction/evaluation caches are hosted via GitHub Releases (`https://github.com/aszz007/Req2Inst/releases/tag/v1.0.0`) and installed automatically with SHA-256 verification via `scripts/download_artifacts.py`.

### Experiment Suite Distinction & Config Compatibility (Do Not Mix Across Suites)

- **Framework defaults (`config/settings.py`)** match the manuscript Table 1 training setup (`r=64`, `alpha=128`, `dropout=0.05`, all 7 linear layers, effective batch `16`, `BF16+TF32` training, `FP16` inference, Fused AdamW, lr `2e-4`, Cosine, 10% warmup, max `10` epochs, early stopping patience `3`/`4`; Router AdamW `5e-4`; `Budget-Matched` `r=256`, `Modality-ID` `r=64`).
- **All archived Release `v1.0.0` adapters below** were actually trained with the 4 attention projections `['q_proj', 'k_proj', 'v_proj', 'o_proj']` (never labeled as all-linear-layer trained). PEFT reads each checkpoint's `target_modules` automatically from its `adapter_config.json`; pass the matching `--precision` flag (`nf4` or `bf16`) during inference.

Each release archive is tagged with its exact experiment version, quantization precision, split cohort, and checkpoint lineage:

1. **`RevisionV4-NF4` (`adapters-v4`, `caches-revision-v4-nf4.zip`):**
   - Single RTX 5090, `Qwen/Qwen3-8B` 4-bit NF4 double quantization, exact source-isolated `Train 3,978 / Val 497 / Independent Test 497`.
   - LoRA adapters: `r=64, alpha=128, dropout=0.05`, target modules `['q_proj', 'k_proj', 'v_proj', 'o_proj']`, effective batch size `128`, lr `2e-4`, Val early stopping (`text` 5 ep, `image` 8 ep, `flowchart`/`uml` 6 ep, template-matched `general` 4 ep).
   - Budget-Matched single LoRA (`matched` Val-best step 60 and `matched-last` step-324 endpoint): `r=256, alpha=512`, exact trainable parameter match (`245,366,784`) and optimization step match (`324` steps).
   - Adapted 3-expert `MoA` (`Best-300.pt`) and leak-free `cross64` Set-Ranker router (`Router.pt`, 4-fold source-grouped CV on Val, frozen before Test).
   - Compatible inference precision: `--precision nf4` (or `scripts/evaluation/run_comparison.py`).
2. **`Round1-BF16-Dev` (`adapters-bf16`, `caches-round1-bf16.zip`):**
   - Unquantized BF16 `Qwen/Qwen3-8B`, target modules `['q_proj', 'k_proj', 'v_proj', 'o_proj']`, effective batch size `16`, fixed 4 epochs, evaluated on source-isolated `RoutingDev` (`n=497`, 267 groups).
   - Includes leak-free 4-fold `MLP Router` (`Final.pt`, `Fold0..3.pt`) and per-sample predictions for `MLP Top-1`, `MLP Top-2 Equal Logit`, `MLP Top-2 Weighted Logit`, `cross64`, `Tier 2`, and `Tier 3`.
   - Compatible inference precision: `--precision bf16`.
3. **`Legacy-Exp1-Exp10` (`adapters-legacy`, `caches-legacy-exp1-to-exp10.zip`):**
   - Original manuscript caches retained for forensic audit (`Exp1` grouped Text `n=279`; `Exp2`/`Exp3` `n=248/100/150/498`, including `Exp3` cross-domain matrix and `Multi-Expert-3` General-via-Text `0.4672`; `Exp4`–`Exp7` ablations; `Exp10` Phase 1 MLP features and `router_mlp_best.pt`).
   - Note: Historical `Exp10` Phase 1 reused test splits when constructing router labels. That legacy execution path has been removed from `scripts/evaluation/experiments/exp10_advanced_routing.py`, which now enforces strict validation-only group-isolated router training and versioned cache keys. Historical artifacts remain archived solely for traceability.
   - Note: Per-sample predictions for commercial zero-shot API baselines (`Gemini-3.0`, `GPT-5.3`, `DeepSeek-V3`, `Claude-4.5-sonnet`), a legacy `Image 0.7479` run, and a legacy `General 0.6141` / `Top-1 0.5917` / `Top-2 Equal 0.6118` output-ensemble run are not present in local archives and are therefore not fabricated or substituted.

## 3. Local-Only Ignored Directories

The following working directories are ignored by Git and populated locally by scripts:

| Directory | Populated By |
| --- | --- |
| `base_models/` | Hugging Face downloads (`Qwen/Qwen3-8B`, `Qwen/Qwen3-VL-8B-Instruct`, `FacebookAI/roberta-large`) |
| `data/` | `scripts/preprocessing/build_general_dataset.py` and `scripts/preprocessing/download_coco_images.py` |
| `checkpoints/` | `scripts/download_artifacts.py --group adapters-*` or local training |
| `outputs/` | `scripts/download_artifacts.py --group caches` or local evaluation runs |
| `inputs/`, `logs/`, `lora_weights/` | Local user inference inputs, logs, and custom adapters |

## 4. Third-Party Licenses and Human Evaluation Privacy

- Source code in this repository is licensed under the [Apache License 2.0](../LICENSE).
- Raw MS COCO 2017 images are fetched directly from official MS COCO mirrors under the MS COCO Terms of Use / Flickr licenses via `scripts/preprocessing/download_coco_images.py`.
- Human evaluation materials are hosted on Zenodo (`https://zenodo.org/records/24889963`, DOI `10.5281/zenodo.24889963`) and are not duplicated in Git; `scripts/evaluation/human_eval_stats.py` reads only numeric rating arrays and ignores any respondent metadata.
