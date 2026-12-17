"""Check PlantUML graph structure without generating model inputs or labels."""

from __future__ import annotations

import argparse
import csv
import io
import json
import re
import sys
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

AUX_LANE = "System (Auxiliary)"
CANONICAL_KEYS = ("system_boundary", "actors", "nodes", "edges", "overall_description")


def parse_swimlane_puml(source: str, overall_description: str | None = None) -> dict:
    """Parse a swimlane PlantUML activity diagram into canonical 5-field FlowChart JSON."""
    actors: list[dict] = []
    nodes: list[dict] = []
    edges: list[dict] = []
    stack: list = []
    pending: list[dict] = []
    title = ""
    lane = ""

    def emit(node_type: str, label: str, **extra) -> str:
        node_id = f"N{len(nodes)}"
        kind = extra.pop("kind", "auxiliary" if node_type == "action" and lane == AUX_LANE else "primary")
        is_ref = bool(extra.pop("is_ref", False))
        co_actors = extra.pop("co_actors", [])
        node = {
            "id": node_id,
            "type": node_type,
            "actor": lane,
            "label": label,
            "kind": kind,
            "is_ref": is_ref,
        }
        if co_actors:
            node["co_actors"] = co_actors
        nodes.append(node)
        for link in pending:
            src_id = link["from"]
            edge = {"from": src_id, "to": node_id}
            if "condition" in link:
                edge["condition"] = link["condition"]
                edge["type"] = "branch"
            else:
                src_actor = nodes[int(src_id[1:])]["actor"]
                edge["type"] = "sequence" if src_actor == lane else "handoff"
            edges.append(edge)
        pending[:] = [{"from": node_id}]
        return node_id

    loops = []
    for line in map(str.strip, source.splitlines()):
        if not line or line.startswith(("@", "skinparam ")):
            continue
        if line.startswith("title "):
            title = line[6:].rsplit(" (", 1)[0].strip()
        elif line.startswith("|"):
            lane = line.strip("|")
            if lane != AUX_LANE:
                actors.append({"name": lane, "role_status": "active"})
        elif line.startswith("#"):
            status_label = line.split(":", 1)[1].rstrip(";")
            actors[-1]["role_status"] = {
                "Co-actor only": "co_actor_only",
                "No linked use case": "unlinked",
            }[status_label]
        elif line == "start":
            emit("start", "Start")
        elif line == "stop":
            emit("end", "End")
        elif line == "repeat":
            loops.append((len(nodes), len(stack)))
        elif line.startswith("repeat while"):
            match = re.fullmatch(r"repeat while \((.+)\) is \(yes\) not \(no\)", line)
            if not loops or not match:
                raise ValueError("Invalid repeat condition")
            first, depth = loops.pop()
            if first >= len(nodes) or depth != len(stack):
                raise ValueError("Invalid repeat body")
            key = emit("decision", match.group(1))
            edges.append({"from": key, "to": nodes[first]["id"], "type": "branch", "condition": "yes"})
            pending[0]["condition"] = "no"
        elif line.startswith("if ("):
            match = re.fullmatch(r"if \((.*)\) then \(yes\)", line)
            if not match:
                raise ValueError(f"Unexpected decision line: {line}")
            key = emit("decision", match.group(1))
            stack.append(key)
            pending[0]["condition"] = "yes"
        elif line == "else (no)":
            key = stack.pop()
            stack.append(pending.copy())
            pending[:] = [{"from": key, "condition": "no"}]
        elif line == "endif":
            pending.extend(stack.pop())
        elif line.startswith(":"):
            label = line[1:-1]
            attrs: dict = {}
            if label.endswith(">>"):
                label, tag = label.rsplit(" <<", 1)
                attrs["kind"] = tag[:-2]
            elif lane == AUX_LANE:
                attrs["kind"] = "auxiliary"
            if label.endswith(" (ref)"):
                label = label[:-6]
                attrs["is_ref"] = True
            if r"\n(co-actors: " in label:
                label, names = label.split(r"\n(co-actors: ")
                attrs["co_actors"] = names[:-1].split(", ")
            emit("action", label, **attrs)
        else:
            raise ValueError(f"Unsupported PlantUML line: {line}")

    if loops:
        raise ValueError("Unclosed repeat block")
    if stack:
        raise ValueError("Unclosed conditional block in PlantUML source")

    summary = (overall_description or "").strip() or f"Swimlane workflow for {title}."
    return {
        "system_boundary": {"name": title, "is_present": bool(title)},
        "actors": actors,
        "nodes": nodes,
        "edges": edges,
        "overall_description": summary,
    }


def _load_puml_sources(puml_zip: Path) -> dict[str, str]:
    sources: dict[str, str] = {}
    with zipfile.ZipFile(puml_zip) as zf:
        for name in sorted(zf.namelist()):
            if name.lower().endswith(".puml"):
                stem = Path(name).stem
                sources[stem] = zf.read(name).decode("utf-8-sig")
    return sources


def verify_graphs(puml_zip: Path, dataset_zip: Path) -> int:
    puml_sources = _load_puml_sources(puml_zip)
    if len(puml_sources) != 1500:
        raise ValueError(f"Expected 1,500 .puml sources in {puml_zip}, found {len(puml_sources)}")

    with zipfile.ZipFile(dataset_zip) as zf:
        with io.TextIOWrapper(zf.open("flowchart_dataset.csv"), encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))

    if len(rows) != 1500:
        raise ValueError(f"Expected 1,500 rows in {dataset_zip}, found {len(rows)}")

    seen = set()
    for row in rows:
        header = row["Header"].strip()
        if header in seen or header not in puml_sources:
            raise ValueError(f"Duplicate or missing source for {header}")
        seen.add(header)
        existing = json.loads(row["Description"])
        graph = parse_swimlane_puml(puml_sources[header], existing.get("overall_description"))
        if graph != existing:
            raise ValueError(f"Graph mismatch: {header}")
    print(f"PASS: {len(rows)} diagram structures checked")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--puml-zip", type=Path, default=REPO_ROOT / "datasets/activity-diagrams.zip")
    parser.add_argument("--dataset-zip", type=Path, default=REPO_ROOT / "datasets/flowcharts/flowchart_dataset.zip")
    args = parser.parse_args()
    raise SystemExit(verify_graphs(args.puml_zip, args.dataset_zip))
