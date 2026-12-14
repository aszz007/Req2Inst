# Req2Inst

**Req2Inst: Toward Task Instruction Generation for Crowdsourcing from Multimodal Software Requirements**

Req2Inst is a research framework for transforming heterogeneous software requirements into clear and standardized task instructions for crowdsourced software development. It handles requirements expressed as text, images, and flowcharts, and converts them into a consistent instruction format intended to reduce ambiguity for crowdsourcing workers.

## Inputs and Output

Req2Inst considers three forms of requirement input:

- **Text requirements:** natural-language descriptions of intended software behavior.
- **Image requirements:** visual specifications such as user-interface screenshots and other image-based task contexts.
- **Flowchart requirements:** diagrams that describe procedural steps, execution flows, and logical dependencies.

Each generated instruction follows the same three-part structure:

- **Definition:** describes the task objective and expected output.
- **Emphasis & Caution:** highlights important constraints and considerations during task execution.
- **Things to Avoid:** identifies common mistakes and undesirable behaviors that should be prevented.

## Research materials

- [Human evaluation questionnaire, results and case study](https://zenodo.org/records/24889963) on Zenodo (DOI `10.5281/zenodo.24889963`).
- [Text data](datasets/text.zip), [exact split assignments](datasets/splits.csv) and [visual input formats](datasets/README.md).
- [FlowChart dataset](datasets/flowcharts/) with 1,500 PNGs in 10 topics, [PlantUML sources](datasets/activity-diagrams.zip) and [file hashes](datasets/flowcharts/manifest.csv). See the [version and split notes](datasets/README.md#flowchart) before using historical labels.

## Repository layout

- `config/`: runtime paths and model, training, and inference settings.
- `models/`: language and vision model wrappers and prompt templates.
- `scripts/inference/`: command-line entrypoints for instruction generation and input recognition.
- `scripts/evaluation/`: metrics and experiment entrypoints.
- `src/`: instruction generation, routing, training, baselines, preprocessing, and shared utilities.
- `docs/`: reproducibility and local artifact guidance.
- `requirements.txt`: project dependency specification; it is not an exact environment lock.

## Installation

Create an isolated Python environment from the repository root:

```bash
python -m venv .venv
```

Activate it with the command for your platform.

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Linux or macOS:

```bash
source .venv/bin/activate
```

Then install the dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Use the PyTorch build appropriate for the target operating system and accelerator. The repository does not provide model files or trained checkpoints.

## Usage

The main entrypoint is `scripts/inference/generate_instructions.py`. After installing the dependencies, inspect its command-line interface with:

```bash
python scripts/inference/generate_instructions.py --help
```

To process the default local input structure and write JSON output:

```bash
python scripts/inference/generate_instructions.py --input-dir inputs --output-format json
```

The auxiliary recognition entrypoint accepts a local image or diagram file or directory:

```bash
python scripts/inference/recognize_inputs.py --help
python scripts/inference/recognize_inputs.py --input path/to/image.jpg --type image
```

These commands load the model runtime during startup. Actual inference requires compatible local models and any required local weights or checkpoints configured for the repository.

## Local inputs

The `inputs/` directory is local and ignored by Git. Use the following structure:

```text
inputs/
  text/   # .txt requirement files
  image/  # local .jpg or .png image requirements
  flowchart/    # local .jpg or .png diagram requirements
```

If `inputs/` does not exist, the main entrypoint creates these subdirectories and asks the user to add files. Do not commit confidential, copyrighted, or otherwise non-redistributable inputs.

## Data, models, and artifacts

Beyond the materials listed above, visual datasets, base models, model weights, checkpoints, user inputs, generated outputs, logs, and inference caches are local resources and are not distributed with this repository. They remain subject to their respective licenses and usage terms.

Generated files are written under `outputs/` and are ignored by Git. Cache-backed experiment modes require the corresponding predictions to be generated locally first. The repository does not claim that a source checkout alone provides a complete reproduction environment.

See [Data and artifact policy](docs/data-and-artifacts.md) and [Reproducibility guidance](docs/reproducibility.md).

## Documentation

The documentation index is available at [docs/README.md](docs/README.md).

## Citation

Citation metadata is provided in [CITATION.cff](CITATION.cff). It identifies the manuscript as a preferred citation without asserting publication status or a DOI.

## License

Req2Inst source code is licensed under the [Apache License 2.0](LICENSE). Third-party dependencies, models, datasets, checkpoints, inputs, and generated artifacts remain subject to their own licenses and terms.
