# Req2Inst

**Req2Inst: Toward Task Instruction Generation for Crowdsourcing from Multimodal Software Requirements**

Req2Inst generates crowdsourcing task instructions from text requirements, images and flowcharts. It uses four LoRA experts (Text, Image, FlowChart and General) on Qwen3-8B. An MLP router selects two experts for each input and combines their output logits to generate the task definition, cautions and actions to avoid.

## Data and downloads

The dataset contains 4,972 requirements across three modalities. General pools them within each partition. The fixed split contains 3,978 training, 497 validation and 497 test examples.

| Resource | Access |
| --- | --- |
| Text, Image and FlowChart datasets | [Dataset files and preparation](datasets/README.md) · [Exact split assignments](datasets/splits.csv) · [Split audit](datasets/split_audit.json) |
| Model weights | [Four experts and MLP router](https://github.com/aszz007/Req2Inst/releases/download/v1.0.0/weights-main-multi-expert.zip) · [Baseline and experiment weights](docs/data-and-artifacts.md#release-downloads) |
| Experiment outputs | [Per-sample predictions](https://github.com/aszz007/Req2Inst/releases/download/v1.0.0/predictions-all.zip) · [Evaluation caches](https://github.com/aszz007/Req2Inst/releases/download/v1.0.0/eval-caches-all.zip) |
| Human evaluation | [Questionnaire, ratings and case studies](https://zenodo.org/records/24889963) · [Protocol and analysis](docs/human-evaluation.md) |

[GitHub Release v1.0.0](https://github.com/aszz007/Req2Inst/releases/tag/v1.0.0) provides 13 ZIP archives. Download only the files you need and verify them using [SHA256SUMS.txt](https://github.com/aszz007/Req2Inst/releases/download/v1.0.0/SHA256SUMS.txt). See the [file manifest](artifacts/manifest.json) for exact sizes and checksums.

## Reproduce the experiments

- **Use the trained experts.** Follow the [download and inference guide](docs/data-and-artifacts.md#use-the-released-experts). Obtain the [pretrained base models](docs/reproducibility.md#base-models) separately.
- **Run the grouped comparison.** Follow the [installation and reproduction steps](docs/reproducibility.md) to verify the split, train the models and evaluate on Test.
- **Explore other experiments.** See the [experiment scripts](docs/reproducibility.md#experiment-scripts) and [prompt templates](docs/prompts.md).

## License and citation

The source code is available under the [Apache License 2.0](LICENSE). Third-party datasets and pretrained models retain their upstream terms. See [CITATION.cff](CITATION.cff) for citation information.
