"""CPU-only parser tests. Run with python tests/test_flowchart_json_schema.py -v."""
import csv
import io
import json
import re
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
AUX = "System (Auxiliary)"
KEYS = ["system_boundary", "actors", "nodes", "edges", "overall_description"]


def load(name, path):
    spec = spec_from_file_location(name, ROOT / path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# Load the actual source modules, bypassing the model package's eager GPU imports.
template = load("template", "models/prompt_templates/flowchart_template.py")
Template = template.FlowChartInstructionTemplate
deps = {name: Mock() for name in (
    "torch", "torch.nn", "torch.nn.functional", "transformers", "peft", "config.settings",
    "models.prompt_templates.image_template", "src.utils.logger")}
deps["models.prompt_templates.flowchart_template"] = template
with patch.dict(sys.modules, deps), patch.object(sys, "path", sys.path.copy()):
    vision = load("vision", "models/vision_model.py")
    sys.modules["models.vision_model"] = vision
    recognize = load("recognize", "scripts/preprocessing/raw_to_interim/flowchart/recognize_flowchart.py")
builder = load("builder", "scripts/preprocessing/build_interim_dataset/flowchart/match_and_build.py").DatasetBuilder
model = vision.VisionModel.__new__(vision.VisionModel)


def compact(source):
    """Interpret only the serial PlantUML subset. No sidecar or reference data."""
    actors, nodes, edges, stack = [], [], [], []
    pending = []
    title = ""
    lane = ""

    def emit(typ, label, **extra):
        key = f"N{len(nodes)}"
        nodes.append(dict(id=key, type=typ, label=label, actor=lane, **extra))
        for link in pending:
            edges.append({**link, "to": key})
        pending[:] = [{"from": key}]
        return key

    for line in map(str.strip, source.splitlines()):
        if not line or line.startswith(("@", "skinparam ")):
            continue
        if line.startswith("title "):
            title = line[6:].rsplit(" (", 1)[0]
        elif line.startswith("|"):
            lane = line.strip("|")
            if lane != AUX:
                actors.append(dict(name=lane, role_status="active"))
        elif line.startswith("#"):
            actors[-1]["role_status"] = {"Co-actor only": "co_actor_only",
                                          "No linked use case": "unlinked"}[line.split(":")[1][:-1]]
        elif line == "start":
            emit("start", "Start")
        elif line == "stop":
            emit("end", "End")
        elif line.startswith("if ("):
            question = re.fullmatch(r"if \((.*)\) then \(yes\)", line)[1]
            key = emit("decision", question)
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
            attrs = {}
            if label.endswith(">>"):
                label, tag = label.rsplit(" <<", 1)
                attrs["kind"] = tag[:-2]
            elif lane == AUX:
                attrs["kind"] = "auxiliary"
            if label.endswith(" (ref)"):
                label = label[:-6]
                attrs["is_ref"] = True
            if r"\n(co-actors: " in label:
                label, names = label.split(r"\n(co-actors: ")
                attrs["co_actors"] = names[:-1].split(", ")
            emit("action", label, **attrs)
        else:
            raise AssertionError(line)
    assert not stack
    return dict(system_boundary=dict(name=title, is_present=True), actors=actors, nodes=nodes,
                edges=edges, overall_description=f"The workflow covers {title}.")


def sample(body=":Order;"):
    return compact("title Orders (booking_system_simple_1)\n|Buyer|\nstart\n" + body + "\nstop")


class SchemaTests(unittest.TestCase):
    def parse(self, value):
        raw = json.dumps(value, separators=(",", ":")) if isinstance(value, dict) else value
        result = model._parse_flowchart_response(raw, "offline.png")
        self.assertTrue(result["success"], result.get("error"))
        data = json.loads(result["description"])
        self.assertEqual(list(data), KEYS)
        return data

    def test_flowchart_entry_points(self):
        general = load("general_template", "models/prompt_templates/general_template.py")
        router = load("expert_router", "src/routing/expert_router.py").ExpertRouter()
        with patch.dict(sys.modules, {**deps, "src.instruction_generation": Mock()}), \
                patch.object(sys, "path", sys.path.copy()):
            inference = load("inference", "scripts/inference/generate_instructions.py")
        graph = self.parse(sample())
        with tempfile.TemporaryDirectory(dir=ROOT / "tests") as tmp:
            file = Path(tmp) / "case.json"
            for keys in (KEYS, ["nodes", "edges"]):
                data = {k: graph[k] for k in keys}
                self.assertEqual(general.GeneralInstructionTemplate.detect_input_type(data), "flowchart")
                for obj in (data, {"description": json.dumps(data)}, {"Description": data}):
                    file.write_text(json.dumps(obj), encoding="utf8")
                    item = inference.load_json_input(file)
                    self.assertEqual(item["type"], "flowchart")
                    self.assertEqual(json.loads(item["content"]), data)
                    self.assertEqual(router.route(item).expert_name, "flowchart_expert")

    def test_sequence_and_defaults(self):
        raw = sample(":Order;\n|Seller|\n:Ship;")
        raw.pop("actors")
        raw.pop("system_boundary")
        data = self.parse(raw)
        self.assertEqual(data["actors"], [])
        self.assertEqual(data["system_boundary"], {"name": "", "is_present": False})
        self.assertEqual([e["type"] for e in data["edges"]], ["sequence", "handoff", "sequence"])
        self.assertTrue(all(n["kind"] == "primary" and not n["is_ref"] for n in data["nodes"]))
        raw["title"] = "Orders (booking_system_simple_1)"
        raw["actors"] = ["Buyer", {"name": "Seller"}, AUX]
        self.assertEqual(self.parse(raw)["system_boundary"]["name"], "Orders")
        raw["system_boundary"] = "Other (US)"
        self.assertEqual(self.parse(raw)["system_boundary"]["name"], "Other (US)")
        self.assertEqual(len(self.parse(raw)["actors"]), 2)

    def test_lanes(self):
        raw = sample(":Order;".replace(";", r"\n(co-actors: Agent);") +
                     "\n|Agent|\n#E8EFF7:Co-actor only;\n|Admin|\n#E8EFF7:No linked use case;")
        data = self.parse(raw)
        self.assertEqual([a["role_status"] for a in data["actors"]], ["active", "co_actor_only", "unlinked"])
        self.assertEqual(data["nodes"][1]["label"], "Order")

    def test_merges_and_refs(self):
        raw = sample(""":Order;
:Verify (ref) <<required>>;
:Pay <<required>>;
if (Gift needed?) then (yes)
:Gift <<optional>>;
else (no)
endif
if (Verify needed?) then (yes)
:Verify (ref) <<optional>>;
else (no)
endif
|Agent|
:Verify;""")
        raw["edges"].reverse()
        data = self.parse(raw)
        self.assertEqual(sum(n["is_ref"] for n in data["nodes"]), 2)
        self.assertEqual(sum(e["type"] == "branch" for e in data["edges"]), 4)

    def test_auxiliary(self):
        raw = sample(""":Order;
|System (Auxiliary)|
if (Perform auxiliary system operations?) then (yes)
:Log;
if (Notify needed?) then (yes)
:Notify <<optional>>;
else (no)
endif
else (no)
endif""")
        raw["nodes"][3].pop("kind")
        data = self.parse(raw)
        self.assertEqual(data["nodes"][3]["kind"], "auxiliary")
        self.assertEqual(sum(n["type"] == "action" for n in data["nodes"]), 3)

    def test_nested_join_and_printed_tags(self):
        raw = sample(""":Order;
if (Wrap needed?) then (yes)
:Wrap <<optional>>;
if (Card needed?) then (yes)
:Card <<optional>>;
else (no)
endif
else (no)
endif
:Check <<required>>;
|Clerk|
:Audit;""")
        raw["nodes"][-3] = dict(raw["nodes"][-3], label="Audit (ref) «required»")
        raw["nodes"][1]["label"] = "Order\n(co-actors: Clerk)"
        raw["nodes"].reverse()
        raw["edges"].reverse()
        out = self.parse(raw)
        self.assertTrue(any(n["label"] == "Audit" and n["is_ref"] for n in out["nodes"]))
        self.assertEqual(sum(e["type"] == "branch" for e in out["edges"]), 4)

    def test_retry_budget(self):
        for streaming in (False, True):
            engine = vision.VisionModel.__new__(vision.VisionModel)
            engine.flowchart_gen_config = {"max_new_tokens": 1024, "temperature": 0.3}
            engine._build_messages = Mock()
            engine._prepare_inputs = Mock()
            engine._cleanup_gpu = Mock()
            generate = Mock(side_effect=['{"nodes":[', json.dumps(sample())])
            engine._generate_standard = engine._generate_streaming = generate
            self.assertTrue(engine.recognize_flowchart("mock.png", streaming=streaming)["success"])
            self.assertEqual([c.kwargs["gen_config"]["max_new_tokens"]
                              for c in generate.call_args_list], [1024, 2048])
            self.assertEqual(engine.flowchart_gen_config["max_new_tokens"], 1024)

    def test_repair(self):
        raw = json.dumps(sample())
        self.assertEqual(self.parse(raw[:-1]), self.parse("~~~json\n" + raw + "\n~~~"))
        partial = raw.split("The workflow")[0] + 'escaped \\" { ['
        self.assertEqual(self.parse(partial)["overall_description"], "")
        self.assertEqual(len(self.parse(raw.split(', "overall_description"')[0][:-1])["edges"]), 2)
        self.assertFalse(model._parse_flowchart_response(raw.split('"to": "N2')[0])["success"])

    def test_invalid(self):
        for field, value in [("id", "N0"), ("type", "loop"), ("label", "  "), ("actor", ""),
                             ("is_ref", "false"), ("label", "Co-actor only")]:
            raw = sample()
            raw["nodes"][1][field] = value
            self.assertFalse(model._parse_flowchart_response(json.dumps(raw))["success"])
        for change in ("dangling", "empty", "disconnected"):
            raw = sample()
            if change == "dangling":
                raw["edges"][0]["to"] = "unknown"
            elif change == "empty":
                raw["edges"].clear()
            else:
                raw["edges"].pop()
            self.assertFalse(model._parse_flowchart_response(json.dumps(raw))["success"])
        raw = sample(":Order;\nif (Gift needed?) then (yes)\n:Gift <<optional>>;\nelse (no)\nendif")
        raw["edges"] = [e for e in raw["edges"] if e.get("condition") != "no"]
        self.assertIn("yes/no", model._parse_flowchart_response(json.dumps(raw))["error"])

    def test_templates_and_builder(self):
        example = Template.get_recognition_prompt().split("Example:\n")[1]
        data = self.parse(example)
        self.assertIn("error", json.loads(builder().prepare_json_string({"nodes": []})))
        self.assertEqual(json.loads(builder().prepare_json_string(data)), data)
        wrapped = dict(description=json.dumps(data), success=True)
        self.assertEqual(json.loads(builder().prepare_json_string(wrapped)), data)
        for arg in (data, json.dumps(data)):
            prompt = Template.build_prompt(arg)
            parsed = Template.extract_key_elements(arg)
            self.assertNotIn('"position"', prompt)
            self.assertIn('"edges"', prompt)
            self.assertEqual(parsed["nodes"], data["nodes"])
            self.assertEqual(parsed["actors"], ["Buyer"])

    def test_retry_edge_and_modality_tag(self):
        with patch.object(sys, "path", [str(ROOT), *sys.path]):
            from src.experiments.prompts import prompt
        raw = sample()
        action, end = raw["nodes"][1:3]
        raw["nodes"].insert(2, dict(id="D", type="decision", actor="Buyer", label="Retry?"))
        raw["edges"][-1:] = [
            {"from": action["id"], "to": "D"},
            {"from": "D", "to": action["id"], "condition": "yes"},
            {"from": "D", "to": end["id"], "condition": "no"},
        ]
        graph = self.parse(raw)
        self.assertEqual(graph["edges"][-2]["to"], action["id"])
        row = {"domain": "flowchart", "input": json.dumps(graph)}
        self.assertIn("[FLOWCHART]", prompt(row, unified=True, tagged=True))

    def test_paths_and_resume(self):
        with tempfile.TemporaryDirectory(dir=ROOT / 'tests') as folder, redirect_stdout(io.StringIO()):
            root = Path(folder)
            (root / "nested").mkdir()
            paths = [root / "booking_system_complex_5.png", root / "nested/content_management_simple_001.PNG"]
            for path in paths:
                path.write_bytes(b"fixture")
                info = recognize.extract_metadata_from_path(path)
                self.assertEqual(info["domain"], path.stem.rsplit("_", 2)[0])
                self.assertEqual(info["complexity"], path.stem.rsplit("_", 2)[1])
            self.assertEqual(builder().get_all_images(root), {p.stem for p in paths})
            out = root / "results.json"
            def run():
                return recognize.batch_recognize_flowchart(root, output_file=out, resume=True)
            with patch.object(recognize, "VisionModel") as factory:
                fn = factory.return_value.recognize_flowchart
                fn.side_effect = [model._parse_flowchart_response(json.dumps(sample())), KeyboardInterrupt()]
                with self.assertRaises(KeyboardInterrupt):
                    run()
                self.assertEqual(len(json.loads(out.read_text())), 1)
                fn.side_effect = [{"success": False}, model._parse_flowchart_response(json.dumps(sample()))]
                self.assertFalse(run()[-1]["success"])
                self.assertTrue(run()[-1]["success"])
                factory.reset_mock()
                self.assertEqual(len(run()), 2)
                factory.assert_not_called()
                paths[0].write_bytes(b"changed")
                fn.side_effect = [model._parse_flowchart_response(json.dumps(sample()))]
                run()
                fn.assert_called_once()
            self.assertEqual(len(builder().load_json_results(out)), 2)
            dest = root / "built.csv"
            builder().build_csv_dataset(root, out, dest, root / "errors.json", strict=True)
            with dest.open(encoding="utf-8-sig", newline="") as handle:
                records = list(csv.DictReader(handle))
            self.assertEqual(len(records), 2)
            self.assertTrue(all(list(json.loads(row["Description"])) == KEYS for row in records))


    def test_published_schema(self):
        import zipfile
        with zipfile.ZipFile(ROOT / "datasets/flowcharts/flowchart_dataset.zip") as archive:
            with io.TextIOWrapper(archive.open("flowchart_dataset.csv"), encoding="utf-8-sig") as stream:
                rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 1500)
        for row in rows:
            graph = json.loads(row["Description"])
            self.assertEqual(list(graph), KEYS)
            self.assertTrue(graph["nodes"] and graph["edges"])


if __name__ == "__main__":
    unittest.main()
