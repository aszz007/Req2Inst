"""Deterministically parse swimlane FlowChart PlantUML sources into structured FlowChart JSON.

Converts all 1,500 PlantUML `.puml` activity-diagram sources in
`datasets/activity-diagrams.zip` into the canonical 5-field FlowChart JSON schema:
  `system_boundary`, `actors`, `nodes`, `edges`, `overall_description`.

Can either verify existing `datasets/flowcharts/flowchart_dataset.zip` against
`datasets/activity-diagrams.zip` (`--verify-only`) or rebuild
`flowchart_dataset.zip` preserving each row's `Header`, `overall_description`,
and `Instruction`.
"""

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
    """Parse a serial swimlane PlantUML activity diagram into canonical 5-field FlowChart JSON."""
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


def rebuild_or_verify(puml_zip: Path, dataset_zip: Path, verify_only: bool = False) -> int:
    puml_sources = _load_puml_sources(puml_zip)
    if len(puml_sources) != 1500:
        raise ValueError(f"Expected 1,500 .puml sources in {puml_zip}, found {len(puml_sources)}")

    with zipfile.ZipFile(dataset_zip) as zf:
        with io.TextIOWrapper(zf.open("flowchart_dataset.csv"), encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))

    if len(rows) != 1500:
        raise ValueError(f"Expected 1,500 rows in {dataset_zip}, found {len(rows)}")

    updated_rows = []
    mismatches = 0
    for row in rows:
        header = row["Header"].strip()
        if header not in puml_sources:
            raise KeyError(f"Missing .puml source for {header}")
        existing = json.loads(row["Description"])
        overall_desc = (existing.get("overall_description") or "").strip()
        fc_json = parse_swimlane_puml(puml_sources[header], overall_description=overall_desc)
        assert tuple(fc_json.keys()) == CANONICAL_KEYS
        serialized = json.dumps(fc_json, ensure_ascii=False, separators=(",", ":"))

        if verify_only:
            if existing != fc_json:
                mismatches += 1
        else:
            updated_rows.append(
                {
                    "Header": header,
                    "Description": serialized,
                    "Instruction": row["Instruction"].strip(),
                }
            )

    if verify_only:
        if mismatches:
            print(f"FAIL: {mismatches}/1500 FlowChart JSON entries differ from .puml sources", file=sys.stderr)
            return 1
        print("PASS: All 1,500 FlowChart JSON entries match datasets/activity-diagrams.zip exactly.")
        return 0

    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=["Header", "Description", "Instruction"], lineterminator="\n")
    writer.writeheader()
    writer.writerows(updated_rows)
    with zipfile.ZipFile(dataset_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("flowchart_dataset.csv", buf.getvalue().encode("utf-8-sig"))
    print(f"Rebuilt {dataset_zip} with 1,500 canonical 5-field FlowChart JSON entries ({dataset_zip.stat().st_size} bytes).")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--puml-zip",
        type=Path,
        default=REPO_ROOT / "datasets" / "activity-diagrams.zip",
        help="Path to datasets/activity-diagrams.zip",
    )
    parser.add_argument(
        "--dataset-zip",
        type=Path,
        default=REPO_ROOT / "datasets" / "flowcharts" / "flowchart_dataset.zip",
        help="Path to datasets/flowcharts/flowchart_dataset.zip",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Verify that flowchart_dataset.zip matches the .puml sources without modifying files",
    )
    args = parser.parse_args()
    return rebuild_or_verify(args.puml_zip, args.dataset_zip, verify_only=args.verify_only)


if __name__ == "__main__":
    raise SystemExit(main())
