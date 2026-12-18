# Datasets and output files

The [dataset guide](../datasets/README.md) lists input formats, asset sources and checksums. Use the fixed row assignments in [splits.csv](../datasets/splits.csv). General pools the same rows within each partition.

| Partition | Text | Image | FlowChart | General |
| --- | ---: | ---: | ---: | ---: |
| Train | 1,978 | 800 | 1,200 | 3,978 |
| Validation | 247 | 100 | 150 | 497 |
| Test | 247 | 100 | 150 | 497 |

Run `python scripts/evaluation/verify_splits.py` to verify isolation. Use `python scripts/preprocessing/build_flowchart_json_from_puml.py --verify-only` to compare stored nodes and edges with the diagram sources.

## Release downloads

[Req2Inst v1.0.0](https://github.com/aszz007/Req2Inst/releases/tag/v1.0.0) contains 802 files in 13 independent ZIPs. Allow about 22.8 GB to keep both the downloads (10.65 GB) and extracted files (12.07 GB). Choose only the archives you need. The [manifest](../artifacts/manifest.json) lists exact byte counts, SHA-256 digests, download URLs and the tagged source commit.

| Download | MB | Files | Extracted directory | Contents |
| --- | ---: | ---: | --- | --- |
| [eval-caches-all.zip](https://github.com/aszz007/Req2Inst/releases/download/v1.0.0/eval-caches-all.zip) | 19.8 | 112 | `03_eval_caches/` | Split inputs, references, metrics, routing and resource records |
| [predictions-all.zip](https://github.com/aszz007/Req2Inst/releases/download/v1.0.0/predictions-all.zip) | 8.7 | 82 | `02_predictions/` | Per-sample outputs and routing records |
| [weights-adapted-moa.zip](https://github.com/aszz007/Req2Inst/releases/download/v1.0.0/weights-adapted-moa.zip) | 684.7 | 2 | `01_weights/03_adapted_moa/` | Adapted MoA checkpoint and training record |
| [weights-exp4-text-hyperparams.zip](https://github.com/aszz007/Req2Inst/releases/download/v1.0.0/weights-exp4-text-hyperparams.zip) | 871.5 | 120 | `01_weights/05_exp4_text_hyperparams/` | 10 Text configurations |
| [weights-exp5-data-scaling-full-ft-part1.zip](https://github.com/aszz007/Req2Inst/releases/download/v1.0.0/weights-exp5-data-scaling-full-ft-part1.zip) | 1,301.8 | 24 | `01_weights/06_exp5_data_scaling/full_finetuning/` | 10% and 25% subsets |
| [weights-exp5-data-scaling-full-ft-part2.zip](https://github.com/aszz007/Req2Inst/releases/download/v1.0.0/weights-exp5-data-scaling-full-ft-part2.zip) | 1,303.3 | 24 | `01_weights/06_exp5_data_scaling/full_finetuning/` | 50% and 75% subsets |
| [weights-exp5-data-scaling-multi-expert.zip](https://github.com/aszz007/Req2Inst/releases/download/v1.0.0/weights-exp5-data-scaling-multi-expert.zip) | 927.0 | 48 | `01_weights/06_exp5_data_scaling/multi_expert/` | 10%, 25%, 50% and 75% subsets |
| [weights-exp5-data-scaling-task-specific.zip](https://github.com/aszz007/Req2Inst/releases/download/v1.0.0/weights-exp5-data-scaling-task-specific.zip) | 1,157.9 | 60 | `01_weights/06_exp5_data_scaling/task_specific/` | 10%, 25%, 50%, 75% and 100% subsets |
| [weights-exp7-flowchart-hyperparams-part1.zip](https://github.com/aszz007/Req2Inst/releases/download/v1.0.0/weights-exp7-flowchart-hyperparams-part1.zip) | 540.0 | 72 | `01_weights/07_exp7_flowchart_hyperparams/` | 6 FlowChart configurations (r = 16, 32) |
| [weights-exp7-flowchart-hyperparams-part2.zip](https://github.com/aszz007/Req2Inst/releases/download/v1.0.0/weights-exp7-flowchart-hyperparams-part2.zip) | 1,251.4 | 72 | `01_weights/07_exp7_flowchart_hyperparams/` | 6 FlowChart configurations (r = 8, 48, 64, 96) |
| [weights-main-multi-expert.zip](https://github.com/aszz007/Req2Inst/releases/download/v1.0.0/weights-main-multi-expert.zip) | 936.9 | 49 | `01_weights/01_main_multi_expert/` | Text, Image, FlowChart, General and MLP router |
| [weights-peft-baselines.zip](https://github.com/aszz007/Req2Inst/releases/download/v1.0.0/weights-peft-baselines.zip) | 40.8 | 96 | `01_weights/04_peft_baselines/` | Prompt Tuning and P-Tuning v2 across four domains |
| [weights-single-lora-baselines.zip](https://github.com/aszz007/Req2Inst/releases/download/v1.0.0/weights-single-lora-baselines.zip) | 1,608.2 | 41 | `01_weights/02_single_lora_baselines/` | Task-Specific, Unified, Budget-Matched and Modality-ID |

Each `part1` and `part2` is a standalone ZIP. Extract both parts into the same destination for the complete series.

### Verify and extract

Save [SHA256SUMS.txt](https://github.com/aszz007/Req2Inst/releases/download/v1.0.0/SHA256SUMS.txt) and selected ZIPs in `outputs/downloads/v1.0.0/`. Compare the SHA-256 digest of each ZIP with its entry in the checksum list before extraction. For example, from the repository root, use `Get-FileHash outputs/downloads/v1.0.0/predictions-all.zip -Algorithm SHA256` in PowerShell or `sha256sum outputs/downloads/v1.0.0/predictions-all.zip` on Linux.

Extract each verified ZIP into `outputs/releases/v1.0.0/`, preserving its internal paths. For example, to inspect predictions and evaluation results, run the following commands.

```bash
python -m zipfile -e outputs/downloads/v1.0.0/predictions-all.zip outputs/releases/v1.0.0
python -m zipfile -e outputs/downloads/v1.0.0/eval-caches-all.zip outputs/releases/v1.0.0
```

The files appear under `02_predictions/` and `03_eval_caches/`. Keep this directory separate from the work directory used for a [new comparison](reproducibility.md).

### Use the released experts

Download [weights-main-multi-expert.zip](https://github.com/aszz007/Req2Inst/releases/download/v1.0.0/weights-main-multi-expert.zip) and verify it as described above. After [installation](reproducibility.md#installation), use the [standalone Qwen3-8B path](reproducibility.md#local-model-paths). Save a text requirement as `inputs/text/example.txt` and run the following commands from the repository root.

```bash
python -m zipfile -e outputs/downloads/v1.0.0/weights-main-multi-expert.zip outputs/releases/v1.0.0
python scripts/inference/generate_instructions.py --input-dir inputs --routing-strategy top2_weighted --adapters-dir outputs/releases/v1.0.0/01_weights/01_main_multi_expert --router-checkpoint outputs/releases/v1.0.0/01_weights/01_main_multi_expert/mlp_router/router_mlp_best.pt --output-format json
```

Check `outputs/generated_instructions/` for the timestamped JSON output. For text-only inference, keep the input directory free of images and flowcharts.

## Files under the comparison work directory

The paths below are relative to `outputs/comparison/` after a [new run](reproducibility.md#run-the-comparison). The release ZIPs use the directory names in the [download table](#release-downloads).

| Path | Contents |
| --- | --- |
| `Data/` | Input rows, separate references and split verification information |
| `Adapters/` | Expert and single-adapter checkpoints |
| `MLP/Router.pt` | Trained MLP router checkpoint |
| `MLP/Manifest.json` | Grouped router train, validation and independent Test inputs |
| `MLP/DevReferences.json` | References for router development |
| `MLP/TestReferences.json` | Held-out references for scoring |
| `MLP/Predictions.json` | Per-method Test outputs keyed by sample ID |
| `MLP/Scores.json` | Test metrics for the paired comparisons |
| `Table4.json` | Paired statistical comparisons |
| `Predictions.json` | Combined per-sample outputs from the evaluation stage |
| `Results.json` | Aggregate metrics and training budgets |
