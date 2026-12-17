"""Choose offline image recognition by dataset source or explicit input location."""

import csv
from pathlib import Path

MANIFEST = Path(__file__).resolve().parents[2] / "datasets/image/manifest.csv"


def group_files(files, kind, version="auto", manifest=MANIFEST):
    if kind == "flowchart":
        if version == "blip2":
            raise ValueError("FlowChart recognition requires qwen3")
        return {"qwen3": files}
    if version != "auto":
        return {version: files}
    sources = {}
    if manifest.is_file():
        with manifest.open(encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                sources[row["filename"].casefold()] = row["source_type"]
    groups = {}
    for path in files:
        name = path.name.casefold()
        source = sources.get(name)
        ui = source in {"design2code", "webpage_capture"}
        if source is None:
            ui = (path.parent.name.casefold() in {"ui", "design2code", "webpage_capture"}
                  or name.startswith(("ui_", "design2code_", "webpage_capture_")))
        groups.setdefault("qwen3" if ui else "blip2", []).append(path)
    return groups
