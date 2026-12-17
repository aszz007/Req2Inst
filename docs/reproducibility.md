# Reproducing the grouped comparison

Follow [installation and asset preparation](../README.md) from the repository root. Extract the FlowChart PNGs, prepare the Image assets and place Qwen3-8B, Qwen3-VL-8B-Instruct and roberta-large under `base_models/` before preparation.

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
