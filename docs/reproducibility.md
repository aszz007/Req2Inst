# Reproducibility Guide

Req2Inst provides three reproducibility tiers depending on available compute resources. All released datasets, splits, adapters, router checkpoints, and per-sample prediction caches (`v1.0.0` and incremental `v1.0.1`) are verified with SHA-256 digests. Because several historical manuscript entries lack retained same-batch per-sample archives (see [Data and Artifact Policy](data-and-artifacts.md)), offline verification reproduces each released suite faithfully under its own documented cohort (`RevisionV4-NF4` Independent Test 497, `Round1-BF16` RoutingDev 497, `Legacy-Exp1-Exp10` historical splits, and `R2C8DirectVLM-Historical` 100/150/232) without substituting development partitions for test partitions or claiming bit-for-bit reproduction of every manuscript table cell.

## 1. Environment Setup

```bash
python -m venv .venv
# Activate (.venv\Scripts\Activate.ps1 on Windows, source .venv/bin/activate on Linux/macOS)
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

- **CPU-only verification** (split checks, offline metric recomputation, statistical tests, FlowChart `.puml` regeneration, unit tests) requires no GPU and no base model downloads.
- **GPU inference / training** requires a CUDA-capable GPU (RTX 4090 / 5090 recommended for 4-bit NF4 or BF16 `Qwen/Qwen3-8B` and `Qwen/Qwen3-VL-8B-Instruct`).

## 2. Tier A — Offline Verification from Released Caches (CPU, < 2 minutes)

Recomputes paper metrics and paired significance tests directly from released per-sample predictions and BERTScore caches without retraining:

```bash
# Verify dataset sizes (2,472 Text / 1,000 Image / 1,500 FlowChart / 4,972 General) and zero leakage
python scripts/evaluation/verify_splits.py

# Download and SHA-256 verify all cache bundles (~39 MB total across v1.0.0 + v1.0.1)
python scripts/download_artifacts.py --group caches

# Recompute Round 2 NF4 RevisionV4 independent test set (n=497) verifying raw predictions
python scripts/evaluation/recompute_from_caches.py \
  --suite revision_v4 \
  --cache-dir outputs/artifacts/revision_v4_nf4 \
  --verify-predictions \
  --output-json outputs/recomputed_revision_v4.json

# Run paired bootstrap CI, paired t-test, cluster-robust t-test, and Holm correction
python scripts/evaluation/statistical_analysis.py \
  --suite revision_v4 \
  --cache-dir outputs/artifacts/revision_v4_nf4 \
  --output-json outputs/stats_revision_v4.json

# Recompute Round 1 BF16 RoutingDev (n=497) including leak-free MLP Top-2 Logit Fusion
python scripts/evaluation/recompute_from_caches.py \
  --suite round1_bf16 \
  --cache-dir outputs/artifacts/round1_bf16_dev

# Audit historical Exp1-Exp7 caches (ROUGE-L & Format; pass --rouge-threshold 0.40 --bertscore-threshold 0.82 to audit legacy thresholds)
python scripts/evaluation/recompute_from_caches.py \
  --suite legacy_exp \
  --cache-dir outputs/artifacts/legacy_exp1_to_exp10 \
  --allow-no-bertscore
```

## 3. Tier B — Full Inference from Released Adapters & Routers (GPU)

1. Extract structured datasets and construct `General`:
   ```bash
   python scripts/preprocessing/build_general_dataset.py
   ```
2. Download raw MS COCO 2017 images (required for Direct VLM raw-image baselines and end-to-end visual recognition):
   ```bash
   python scripts/preprocessing/download_coco_images.py --output-dir data/raw/image/coco_1k
   ```
3. Download pretrained base models (`Qwen/Qwen3-8B`, `Qwen/Qwen3-VL-8B-Instruct`, `FacebookAI/roberta-large`) under `base_models/`.
4. Download trained adapters and router checkpoints:
   ```bash
   python scripts/download_artifacts.py --group adapters-v4
   # Optional: also download --group adapters-bf16 or --group adapters-legacy
   ```
5. **Official MLP Top-2 output-level logit fusion** (`Hard`, `General-Only`, `Top-1`, `Top-2 Equal`, `Top-2 Weighted`, zero test-set leakage, fitting strictly on source-grouped validation splits):
   ```bash
   # Match --precision to the loaded checkpoint suite:
   #   --precision fp16 (newly trained Table 1 adapters)
   #   --precision bf16 (adapters-bf16)
   #   --precision nf4  (adapters-v4 or adapters-legacy)
   python scripts/evaluation/experiments/exp10_weighted_output.py make-manifest --manifest outputs/exp10_eval/Manifest.json --work outputs/exp10_eval
   python scripts/evaluation/experiments/exp10_weighted_output.py fit     --manifest outputs/exp10_eval/Manifest.json --work outputs/exp10_eval --references outputs/exp10_eval/DevReferences.json --base base_models/Qwen3-8B --adapters checkpoints/revision_v4_nf4/Adapters --precision nf4
   python scripts/evaluation/experiments/exp10_weighted_output.py predict --manifest outputs/exp10_eval/Manifest.json --work outputs/exp10_eval --base base_models/Qwen3-8B --adapters checkpoints/revision_v4_nf4/Adapters --precision nf4 --fusion-mode logit
   python scripts/evaluation/experiments/exp10_weighted_output.py score   --manifest outputs/exp10_eval/Manifest.json --work outputs/exp10_eval --references outputs/exp10_eval/TestReferences.json
   ```

6. **Extended NF4 comparison & consensus suite** (`cross64`, `Beam-A1S`, `FB-Whole-MBR`, `MoA`, `DirectVLM`, `ZeroShotJSON`):
   ```bash
   python scripts/evaluation/run_comparison.py prepare  --work checkpoints/revision_v4_nf4
   python scripts/evaluation/run_comparison.py predict  --work checkpoints/revision_v4_nf4 --base base_models/Qwen3-8B
   python scripts/evaluation/run_comparison.py router   --work checkpoints/revision_v4_nf4 --base base_models/Qwen3-8B
   python scripts/evaluation/run_comparison.py fusion   --work checkpoints/revision_v4_nf4 --base base_models/Qwen3-8B
   python scripts/evaluation/run_comparison.py moa      --work checkpoints/revision_v4_nf4 --base base_models/Qwen3-8B
   python scripts/evaluation/run_comparison.py vision   --work checkpoints/revision_v4_nf4 --vlm base_models/Qwen3-VL-8B-Instruct
   python scripts/evaluation/run_comparison.py evaluate --work checkpoints/revision_v4_nf4 --bert base_models/roberta-large
   ```

## 4. Tier C — Full Training from Scratch (GPU)

Train the four individual experts using the official framework defaults (`config/settings.py`: `r=64`, `alpha=128`, `dropout=0.05`, all 7 linear layers, effective batch `16`, `BF16 + TF32`, Fused AdamW, lr `2e-4`, Cosine, 10% warmup, max `10` epochs, early stopping patience `3` for Text/General and `4` for Image/FlowChart) on exact `datasets/splits.csv`:

```bash
python scripts/training/lora_moe/train_all_experts.py --all
# Or train a single expert with optional --lora-preset (conservative | budget_matched | modality_id | attention_only) or --use_4bit:
python scripts/training/lora_moe/train_text_expert.py
```

Or run the independent extended NF4 comparison suite (`4` attention projections, effective batch `128`, `cross64`, `Beam-A1S`, `FB-Whole-MBR`, `MoA`):

```bash
python scripts/evaluation/run_comparison.py prepare --work outputs/train_from_scratch
python scripts/evaluation/run_comparison.py all \
  --work outputs/train_from_scratch \
  --base base_models/Qwen3-8B \
  --vlm base_models/Qwen3-VL-8B-Instruct \
  --bert base_models/roberta-large
```

## 5. Evaluation Protocol Contract

All official paper metrics adhere to the following fixed specification:

| Metric | Specification |
| --- | --- |
| ROUGE-L | `rouge_score.rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False)` |
| BLEU / METEOR | Hugging Face `evaluate` (`bleu`, `meteor` with NLTK WordNet/Punkt) |
| BERTScore | `bert-score` with `FacebookAI/roberta-large` (`lang="en"`, `num_layers=17`) |
| Format Pass | Three-part schema: non-empty `Definition:` (not `-`), `Emphasis & Caution:`, `Things to Avoid:` |
| Semantic Pass | `ROUGE-L >= 0.50` AND `BERTScore F1 >= 0.85` (configurable; strict mode rejects silent ROUGE-only fallback) |
| Binary F1 | Mutually exclusive `TP = fmt & sem`, `FP = fmt & ~sem`, `FN = ~fmt`; `TP + FP + FN = N` |
| Statistical Tests | 20,000 paired bootstrap resamples (sample-level & source-group-clustered), two-sided paired t-test, CR1 cluster-robust t-test (`groups >= 5`), family-wise Holm-Bonferroni correction |

## 6. Offline Human Evaluation Conversion & Statistics

Raw human-evaluation spreadsheets from Zenodo (`https://zenodo.org/records/24889963`) can be converted offline to strictly anonymized numeric JSON (dropping all non-allowlisted metadata columns and enforcing consistent rater ordering, valid dimensions, no missing scores, and no duplicate entries) before computing Krippendorff's ordinal alpha and paired two-sided Wilcoxon signed-rank tests:

```bash
# Convert offline spreadsheet(s) using the allow-list field mapping template
python scripts/evaluation/convert_human_eval_excel.py wide \
  --rater-means path/to/local_rater_means.xlsx \
  --krippendorff path/to/local_item_ratings.xlsx \
  --mapping-json config/human_eval_field_mapping.example.json \
  --output-json outputs/anonymized_human_ratings.json

# Compute summary statistics, Krippendorff's ordinal alpha, and paired Wilcoxon tests
python scripts/evaluation/human_eval_stats.py --input-json outputs/anonymized_human_ratings.json
```

## 7. Automated Offline Test Suite

```bash
python -m unittest discover -s tests -v
```
