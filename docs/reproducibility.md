# Reproducing the grouped comparison

Run commands from the repository root. To use the [released weights](data-and-artifacts.md#use-the-released-experts), complete installation and obtain the required base models. For a new comparison, prepare the datasets and use a fresh work directory.

## Installation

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

Install the PyTorch wheel matching your operating system and CUDA toolkit if running GPU inference or training. Offline dataset verification and statistical tests run on CPU.

## Base models

Base models are downloaded directly from Hugging Face under their upstream licenses and are not redistributed in this repository:

| Role | Model ID | Source |
| --- | --- | --- |
| Base LLM | `Qwen/Qwen3-8B` | https://huggingface.co/Qwen/Qwen3-8B |
| Visual Model (UI Screenshots, FlowCharts, & VLM Baselines) | `Qwen/Qwen3-VL-8B-Instruct` | https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct |
| Visual Model (Open-Domain MS COCO Offline Extraction) | `Salesforce/blip2-opt-2.7b` (`BLIP-2`) | https://huggingface.co/Salesforce/blip2-opt-2.7b |
| Semantic Metric Backbone (BERTScore) | `FacebookAI/roberta-large` | https://huggingface.co/FacebookAI/roberta-large |

### Local model paths

The [standalone inference script](../scripts/inference/generate_instructions.py) reads [model settings](../config/settings.py). The [comparison script](../scripts/evaluation/run_comparison.py) accepts explicit paths. Directory names below are relative to the repository root and are case-sensitive on Linux.

| Model | Standalone inference | Grouped comparison default |
| --- | --- | --- |
| Qwen3-8B | `base_models/qwen3-8B/Qwen/Qwen3-8B` | `--base base_models/Qwen3-8B` |
| Qwen3-VL | `base_models/qwen3-VL-8B/qwen/Qwen3-VL-8B-Instruct` | `--vlm base_models/Qwen3-VL-8B-Instruct` |
| BLIP-2 | `base_models/blip2-opt-2.7b` | Used for offline image preprocessing |
| RoBERTa | Used for scoring | `--bert base_models/roberta-large` |

For text-only inference, use the standalone Qwen3-8B path. To reuse the same weights in the comparison, pass `--base base_models/qwen3-8B/Qwen/Qwen3-8B` to `all` or the individual training and inference stages. Use `--vlm` in the same way for a shared visual model.

## Prepare the datasets

The comparison reads structured data from the archives in `datasets/`. Before running `prepare`, follow the [dataset guide](../datasets/README.md) to populate these raw asset directories for the visual baselines.

- `data/raw/image/design2code_484/`
- `data/raw/image/webpage_captures/`
- `data/raw/image/coco_500/`
- `data/raw/flowchart/diagrams/`

For a separate local copy of the per-modality CSVs and pooled General partitions in `data/dataset/`, run the optional export below.

```bash
python scripts/preprocessing/build_general_dataset.py
```

## Run the comparison

```bash
python scripts/evaluation/verify_splits.py
python scripts/evaluation/run_comparison.py prepare --work outputs/comparison
python scripts/evaluation/run_comparison.py all --work outputs/comparison
```

To run a single stage, replace `all` with the stage name. Keep the same paths throughout a run. Start a fresh directory when changing inputs, models or prompts.

1. `train` fits the four experts and single-adapter baselines on Train.
2. `predict` generates single-adapter baseline predictions on Test.
3. `router` splits Validation by source group for MLP training and early stopping.
4. `fusion` decodes Test with the fitted router and evaluates routing controls and the task-specific baseline. Weighted Top-2 uses normalized expert probabilities to combine logits before decoding.
5. `moa` fits and evaluates Adapted MoA.
6. `vision` evaluates visual baselines on Image and FlowChart.
7. `evaluate` checks prediction IDs and aggregates the [results](data-and-artifacts.md).

Recompute the paired comparison from scored Test predictions with the command below.

```bash
python scripts/evaluation/statistical_analysis.py --cache-dir outputs/comparison/MLP --output-json outputs/comparison/Table4.json
```


## Inference after training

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
python scripts/inference/generate_instructions.py --input-dir inputs --routing-strategy hard --adapters-dir outputs/comparison/Adapters --output-format json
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

## Budget-matched comparison

For the parameter-matched comparison, use the separate four-expert run with rank 64 for **each** expert (Text, Image, FlowChart and General) and the rank-256 single adapter. The comparison uses the same target modules. The main configuration with a higher FlowChart rank is a separate setting.

In `eval-caches-all.zip`, use `03_eval_caches/06_budget_accounting/Results.json` → `matched_budget` for the recorded comparison. Compare `four_expert_total` and `matched_r256` and check `delta` for the actual step, parameter and non-padding token differences. The default grouped training command uses the main expert ranks.

## Experiment scripts

| Comparison | Entry point and outputs |
| --- | --- |
| Single LoRA, task-specific prompts, Modality-ID and Budget-Matched | `run_comparison.py` trains and evaluates `single`, `specific`, `tagged` and `matched` |
| MLP routing and output fusion | `router` fits on development data. `fusion` scores the independent Test partition and writes `Table4.json` |
| Adapted MoA and visual baselines | `moa` and `vision` produce Test predictions for `evaluate` |
| Fine-tuning methods | [Exp2](../scripts/evaluation/experiments/exp2_compare_finetuning_methods.py) reads the grouped `Predictions.json` after `evaluate` and compares the LoRA methods with P-Tuning v2 and Prompt Tuning |
| Training data scale | [Exp5](../scripts/evaluation/experiments/exp5_data_efficiency_analysis.py) uses nested 25%, 50%, 75% and 100% Train subsets for weighted Top-2 and task-specific LoRA. Use `--prepare-only` to inspect the sampled IDs without training |
| Routing bounds and strategy controls | [Exp9](../scripts/evaluation/experiments/exp9_routing_strategy.py) uses the fitted comparison experts on Test. Hard routing follows the source modality of each sample, including in the pooled General evaluation |
| Additional baseline, ablation and efficiency experiments | [Experiment scripts](../scripts/evaluation/experiments/) |
