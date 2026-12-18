# Req2Inst

**Req2Inst: Toward Task Instruction Generation for Crowdsourcing from Multimodal Software Requirements**

[Quick start](#quick-start) · [Data and downloads](#data-and-downloads) · [Inference](#generate-instructions) · [Reproduction guide](docs/reproducibility.md) · [Citation](CITATION.cff)

Req2Inst turns a software requirement into instructions for a crowdsourcing worker. Each input can be a text description, an image or a flowchart. The output has three fields: **Definition**, **Emphasis & Caution** and **Things to Avoid**.

The system uses Qwen3-8B with four LoRA experts trained on Text, Image, FlowChart and General data. An MLP router selects two experts for each requirement. The decoder combines their logits using the normalized routing probabilities at each generation step.

## Quick start

Verify the dataset and split assignments with Python 3.10–3.12. This check uses the files tracked in Git and runs on CPU without model weights or release downloads.

```bash
git clone https://github.com/aszz007/Req2Inst.git
cd Req2Inst
python scripts/evaluation/verify_splits.py
```

The [verification script](scripts/evaluation/verify_splits.py) prints a JSON report. Look for `"status": "PASS"`, `"total_rows": 4972` and `"cross_split_leaks": 0`. This checks the repository partitions and their isolation keys. Model evaluation is a separate step.

## Data and downloads

Each requirement belongs to one modality. General pools the three modalities within each partition, so its counts are the totals.

| Dataset | Train | Validation | Test | Total |
| --- | ---: | ---: | ---: | ---: |
| [Text](datasets/text.zip) | 1,978 | 247 | 247 | 2,472 |
| [Image](datasets/image/) | 800 | 100 | 100 | 1,000 |
| [FlowChart](datasets/flowcharts/) | 1,200 | 150 | 150 | 1,500 |
| **General** | **3,978** | **497** | **497** | **4,972** |

| Resource | Access |
| --- | --- |
| Text, Image and FlowChart datasets | [Dataset files and preparation](datasets/README.md) · [Exact split assignments](datasets/splits.csv) · [Split audit](datasets/split_audit.json) |
| Model weights | [Four LoRA adapters and MLP router checkpoint](https://github.com/aszz007/Req2Inst/releases/download/v1.0.0/weights-main-multi-expert.zip) · [Baseline and experiment weights](docs/data-and-artifacts.md#release-downloads) |
| Experiment outputs | [Per-sample predictions](https://github.com/aszz007/Req2Inst/releases/download/v1.0.0/predictions-all.zip) · [Evaluation caches](https://github.com/aszz007/Req2Inst/releases/download/v1.0.0/eval-caches-all.zip) |
| Human evaluation | [Questionnaire, ratings and case studies](https://zenodo.org/records/24889963) · [Protocol and analysis](docs/human-evaluation.md) |

[GitHub Release v1.0.0](https://github.com/aszz007/Req2Inst/releases/tag/v1.0.0) provides 13 ZIP archives. Download only the files you need and verify them using [SHA256SUMS.txt](https://github.com/aszz007/Req2Inst/releases/download/v1.0.0/SHA256SUMS.txt). See the [file manifest](artifacts/manifest.json) for exact sizes and checksums.

The [dataset guide](datasets/README.md) explains how to obtain the original images and render the flowcharts. Pretrained [base models](docs/reproducibility.md#base-models) are distributed by their upstream providers.

## Generate instructions

For a first text example, [install the dependencies](docs/reproducibility.md#installation), prepare Qwen3-8B and download the main expert archive. Save a requirement such as “Allow users to filter open issues by assignee” in `inputs/text/example.txt`.

Follow the [extraction and inference commands](docs/data-and-artifacts.md#use-the-released-experts) to run weighted Top-2 routing. The script writes `instructions_<timestamp>.json` under `outputs/generated_instructions/`. For visual inputs, see [image and flowchart preprocessing](docs/reproducibility.md#inference-after-training).

## Reproduce the experiments

The [reproduction guide](docs/reproducibility.md) covers model paths, raw assets and individual experiment stages. Once those prerequisites are ready, run the grouped comparison from the repository root in a fresh work directory.

```bash
python scripts/evaluation/run_comparison.py prepare --work outputs/comparison
python scripts/evaluation/run_comparison.py all --work outputs/comparison
```

The first command prepares the partitions. The second trains the experts and baselines, fits the router on validation data and evaluates on the held-out test set. It requires GPU resources. Keep downloaded archives separate from this run.

| To inspect | Start here |
| --- | --- |
| Prompt construction and configuration | [Prompt templates](docs/prompts.md) · [Model settings](config/settings.py) |
| Training, routing and evaluation | [Comparison script](scripts/evaluation/run_comparison.py) · [Experiment mapping](docs/reproducibility.md#experiment-scripts) |
| Predictions, scores and paired tests | [Output paths](docs/data-and-artifacts.md#files-under-the-comparison-work-directory) · [Statistical analysis](scripts/evaluation/statistical_analysis.py) |

## License and citation

The source code is available under the [Apache License 2.0](LICENSE). Third-party datasets and pretrained models retain their upstream terms. See [CITATION.cff](CITATION.cff) for citation information.
