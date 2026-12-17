# Datasets and output files

The [dataset guide](../datasets/README.md) lists input formats, asset sources and checksums. Use the fixed row assignments in [splits.csv](../datasets/splits.csv). General pools the same rows within each partition.

| Partition | Text | Image | FlowChart | General |
| --- | ---: | ---: | ---: | ---: |
| Train | 1,978 | 800 | 1,200 | 3,978 |
| Validation | 247 | 100 | 150 | 497 |
| Test | 247 | 100 | 150 | 497 |

Run `python scripts/evaluation/verify_splits.py` to verify isolation. Use `python scripts/preprocessing/build_flowchart_json_from_puml.py --verify-only` to compare stored nodes and edges with the diagram sources.

## Files under the comparison work directory

| Path | Contents |
| --- | --- |
| `Data/` | Input rows, separate references and split verification information |
| `Adapters/` | Expert and single-adapter checkpoints |
| `MLP/Manifest.json` | Grouped router train, validation and independent Test inputs |
| `MLP/DevReferences.json` | References for router development |
| `MLP/TestReferences.json` | Held-out references for scoring |
| `MLP/Predictions.json` | Per-method Test outputs keyed by sample ID |
| `MLP/Scores.json` | Test metrics for the paired comparisons |
| `Table4.json` | Paired statistical comparisons |
| `Results.json` | Aggregate metrics and training budgets |
