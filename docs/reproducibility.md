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

Place the model directories under `base_models/`.

## Prepare the datasets

Follow the [dataset guide](../datasets/README.md) to prepare Image assets and extract the FlowChart PNGs. Extract the structured CSVs into `data/dataset/` and build the pooled General partitions.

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
