# Reproducibility Guide

Use archived predictions for offline verification. Fresh runs use BF16 training with TF32 enabled and FP16 inference. See [data-and-artifacts.md](data-and-artifacts.md) for package metadata and evaluation scopes.

## 1. Environment Setup

```bash
python -m venv .venv
# Activate (.venv\Scripts\Activate.ps1 on Windows, source .venv/bin/activate on Linux/macOS)
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

- **CPU-only verification** (split checks, offline metric recomputation, statistical tests, FlowChart `.puml` regeneration, unit tests) requires no GPU and no base model downloads.
- **GPU inference and training** require sufficient memory for unquantized weights and activations. Training requires BF16 support.

## 2. Tier A — Offline Verification from Released Caches (CPU, < 2 minutes)

This path verifies the held-out Test partition (`n=497`) offline without GPU hardware (see [data-and-artifacts.md](data-and-artifacts.md) for additional archive suites).

```bash
# Verify dataset sizes (2,472 Text / 1,000 Image / 1,500 FlowChart / 4,972 General) and zero leakage
python scripts/evaluation/verify_splits.py

# Verify FlowChart JSON <-> PlantUML 1:1 structural parity
python scripts/preprocessing/build_flowchart_json_from_puml.py --verify-only

# Fetch the primary held-out evaluation cache archive
python scripts/download_artifacts.py --group revision-v4-caches

# Recompute held-out test metrics (n=497) verifying raw predictions
python scripts/evaluation/recompute_from_caches.py \
  --suite revision_v4 \
  --cache-dir outputs/artifacts/revision_v4_nf4 \
  --verify-predictions \
  --output-json outputs/recomputed_test.json

# Run paired bootstrap CI, paired t-test, cluster-robust t-test, and Holm correction
python scripts/evaluation/statistical_analysis.py \
  --suite revision_v4 \
  --cache-dir outputs/artifacts/revision_v4_nf4 \
  --output-json outputs/stats_test.json
```

## 3. Tier B — Full Inference from Released Adapters & Routers (GPU)

1. Extract structured datasets and construct `General`:
   ```bash
   python scripts/preprocessing/build_general_dataset.py
   ```
2. Reconstruct raw visual assets (required for Direct VLM raw-image baselines and end-to-end visual recognition):
   ```bash
   python scripts/preprocessing/prepare_design2code_images.py --output-dir data/raw/image/design2code_484
   python scripts/preprocessing/capture_webpage_screenshots.py unpack --output-dir data/raw/image/webpage_captures
   python scripts/preprocessing/download_coco_images.py --output-dir data/raw/image/coco_500
   ```
3. Download pretrained base models (`Qwen/Qwen3-8B`, `Qwen/Qwen3-VL-8B-Instruct`, `Salesforce/blip2-opt-2.7b` for MS COCO offline preprocessing, and `FacebookAI/roberta-large`) under `base_models/`.
4. Download trained adapters and router checkpoints:
   ```bash
   python scripts/download_artifacts.py --group adapters-v4
   ```
5. **Official MLP Top-2 output-level logit fusion** (`Hard`, `General-Only`, `Top-1`, `Top-2 Equal`, `Top-2 Weighted`, zero test-set leakage, fitting strictly on source-grouped validation splits):
   ```bash
   # FP16 inference with existing adapters is a new evaluation.
   python scripts/evaluation/experiments/exp10_weighted_output.py make-manifest --manifest outputs/exp10_eval/Manifest.json --work outputs/exp10_eval
   python scripts/evaluation/experiments/exp10_weighted_output.py fit     --manifest outputs/exp10_eval/Manifest.json --work outputs/exp10_eval --references outputs/exp10_eval/DevReferences.json --base base_models/Qwen3-8B --adapters checkpoints/revision_v4_nf4/Adapters --precision fp16
   python scripts/evaluation/experiments/exp10_weighted_output.py predict --manifest outputs/exp10_eval/Manifest.json --work outputs/exp10_eval --base base_models/Qwen3-8B --adapters checkpoints/revision_v4_nf4/Adapters --precision fp16 --fusion-mode logit
   python scripts/evaluation/experiments/exp10_weighted_output.py score   --manifest outputs/exp10_eval/Manifest.json --work outputs/exp10_eval --references outputs/exp10_eval/TestReferences.json
   ```

## 4. Tier C — Full Training from Scratch (GPU)

Train the four individual experts using the official framework defaults (`config/settings.py`: `r=64, alpha=128` for Text, Image and General, `r=96, alpha=192` for FlowChart, `dropout=0.05`, all 7 linear layers, effective batch `16`, `BF16 + TF32`, Fused AdamW, lr `2e-4`, Cosine, 10% warmup, max `10` epochs, early stopping patience `3` for Text/General and `4` for Image/FlowChart) on exact `datasets/splits.csv`:

```bash
python scripts/training/lora_moe/train_all_experts.py --all
# Or train a single expert with optional --lora-preset (conservative | budget_matched | modality_id | attention_only):
python scripts/training/lora_moe/train_text_expert.py
```

For a new extended comparison, use a clean working directory.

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

Anonymized backgrounds for all `11` evaluators (`4` industry practitioners, `7` postgraduate students) and the full evaluation protocol are documented in [human-evaluation.md](human-evaluation.md). Raw human-evaluation spreadsheets from Zenodo (`https://zenodo.org/records/24889963`) can be converted offline to strictly anonymized numeric JSON (dropping all non-allowlisted metadata columns and enforcing consistent rater ordering, valid dimensions, no missing scores, and no duplicate entries) before computing Krippendorff's ordinal alpha and paired two-sided Wilcoxon signed-rank tests:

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
