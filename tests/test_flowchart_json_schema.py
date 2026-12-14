"""CPU-only parser tests. Run with python tests/test_flowchart_json_schema.py -v."""
import csv
import io
import json
import re
import sys
import tempfile
import unittest
from collections import Counter, defaultdict
from contextlib import redirect_stdout
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
PUML = ROOT.parent / "FlowchartConversion/puml"
DATA = ROOT.parent / "OldPipeRerun/Data"
AUX = "System (Auxiliary)"
KEYS = ["system_boundary", "actors", "use_cases", "relationships", "nodes", "edges", "overall_description"]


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


def triples(data):
    return {(e["type"], e["from"], e["to"]) for e in data["relationships"]}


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
            for keys in (KEYS, ["nodes", "edges"], ["actors", "use_cases", "relationships"]):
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
        self.assertEqual(triples(data), {("association", a, "Order") for a in ("Buyer", "Agent")})
        self.assertEqual(len(data["use_cases"]), 1)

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
        self.assertEqual({e for e in triples(data) if e[0] != "association"}, {
            ("include", "Order", "Verify"), ("include", "Order", "Pay"),
            ("extend", "Gift", "Pay"), ("extend", "Verify", "Pay")})
        self.assertNotIn(("association", "Buyer", "Verify"), triples(data))
        self.assertEqual(len(data["use_cases"]), 4)
        self.assertEqual(sum(e["type"] == "branch" for e in data["edges"]), 4)
        self.assertEqual(model._derive_flowchart_semantics(data)["relationships"], data["relationships"])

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
        self.assertEqual(triples(data), {("association", "Buyer", "Order")})
        self.assertEqual(len(data["use_cases"]), 3)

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
        self.assertIn(("include", "Order", "Audit"), triples(out))
        self.assertIn(("association", "Clerk", "Order"), triples(out))
        self.assertIn(("extend", "Card", "Wrap"), triples(out))
        self.assertNotIn(("association", "Buyer", "Audit"), triples(out))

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
        old = {k: v for k, v in data.items() if k not in ("nodes", "edges")}
        old["actors"] = [{"name": "Buyer", "position": "left"}]
        for value in (data, old, {"nodes": data["nodes"], "edges": data["edges"]}):
            self.assertEqual(json.loads(builder().prepare_json_string(value)), value)
            wrapped = dict(description=json.dumps(value), success=True)
            self.assertEqual(json.loads(builder().prepare_json_string(wrapped)), value)
            for arg in (value, json.dumps(value)):
                prompt = Template.build_prompt(arg)
                parsed = Template.extract_key_elements(arg)
                self.assertNotIn('"position"', prompt)
                if "nodes" in value:
                    self.assertIn('"edges"', prompt)
                    self.assertEqual(parsed["nodes"], value["nodes"])
                if "actors" in value:
                    self.assertEqual(parsed["actors"], ["Buyer"])
                    self.assertEqual(parsed["associations"][0]["to"], "Order")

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
            builder().build_csv_dataset(root, out, dest, root / "errors.json")
            with dest.open(encoding="utf-8-sig", newline="") as handle:
                records = list(csv.DictReader(handle))
            self.assertEqual(len(records), 2)
            self.assertTrue(all(list(json.loads(row["Description"])) == KEYS for row in records))

    @unittest.skipUnless(PUML.is_dir() and DATA.is_dir(), "Local conversion and old inputs required")
    def test_full_regression(self):
        files = sorted(PUML.glob("*.puml"))
        self.assertEqual(len(files), 1500)
        stems = {p.stem for p in files}
        gold = {}
        for split in ("train", "val", "test"):
            for row in json.loads((DATA / split / "Inputs.json").read_text("utf-8-sig")):
                # Historical inputs retain their original namespace. Match by
                # the stable sample stem without changing the archived rows.
                stem = row["row_id"].partition(":")[2]
                if stem in stems:
                    self.assertNotIn(stem, gold)
                    gold[stem] = json.loads(row["input"])
        self.assertEqual(set(gold), stems)
        totals = defaultdict(Counter)
        stats = Counter()
        missed = defaultdict(list)
        longest = (0, "")
        for path in files:
            with self.subTest(stem=path.stem):
                source = compact(path.read_text("utf-8-sig"))
                longest = max(longest, (len(json.dumps(source, separators=(",", ":"))), path.stem))
                data = self.parse(source)
                self.assertEqual(data["actors"], source["actors"])
                self.assertEqual(len(data["nodes"]), len(source["nodes"]))
                self.assertEqual(len(data["edges"]), len(source["edges"]))
                self.assertEqual(json.loads(builder().prepare_json_string(
                    dict(success=True, description=data))), data)
                stats["parsed"] += 1
                stats["sequential"] += int(not any(n["type"] == "decision" for n in source["nodes"]))
                isolated = {n["label"] for n in source["nodes"] if n["actor"] == AUX
                            and n["type"] == "action" and not n.get("is_ref")}
                stats["auxiliary_actions"] += len(isolated)
                self.assertNotIn(AUX, [a["name"] for a in data["actors"]])
                for k, b, t in triples(data):
                    if k == "association":
                        self.assertNotEqual(b, AUX)
                        self.assertNotIn(t, isolated)
                    if k == "extend":
                        self.assertNotIn(b, isolated)
                        self.assertNotIn(t, isolated)
                original = gold[path.stem]
                for key in ("actors", "use_cases", "association", "include", "extend"):
                    def extract(obj):
                        if key in ("actors", "use_cases"):
                            return [a["name"] if isinstance(a, dict) else a for a in obj[key]]
                        return [(e["from"], e["to"]) for e in obj["relationships"] if e["type"] == key]
                    raw = extract(original)
                    expected, actual = set(raw), set(extract(data))
                    totals[key].update(raw=len(raw), gold=len(expected), predicted=len(actual),
                                       matched=len(expected & actual), extra=len(actual - expected),
                                       missing=len(expected - actual), exact=int(actual == expected))
                    if key == "association":
                        linked = {case for _, case in expected}
                        for _, case in actual - expected:
                            self.assertNotIn(case, linked)
                            kind = next(c["kind"] for c in data["use_cases"] if c["name"] == case)
                            stats["extra_association_" + kind] += 1
                    if key == "extend":
                        aux_options = {n["label"] for n in source["nodes"]
                                       if n["actor"] == AUX and n.get("kind") == "optional"}
                        stats["excluded_aux_extend"] += sum(opt in aux_options for opt, _ in expected - actual)
                    if expected != actual:
                        missed[key].append((path.stem, sorted(expected - actual), sorted(actual - expected)))
                    if key in ("actors", "use_cases"):
                        self.assertEqual(expected, actual)
                for n in source["nodes"]:
                    if n.get("kind") == "optional" and n["actor"] == AUX:
                        stats["aux_optional"] += 1
        self.assertEqual(stats["parsed"], 1500)
        self.assertEqual(stats["sequential"], 217)
        self.assertEqual(stats["auxiliary_actions"], 2839)
        self.assertEqual(stats["excluded_aux_extend"], stats["aux_optional"])
        self.assertEqual(totals["association"]["matched"], 13244)
        self.assertGreaterEqual(totals["include"]["matched"], 1150)
        self.assertEqual(totals["extend"]["matched"], 719)
        self.assertEqual(totals["extend"]["extra"], 0)
        print("\nRegression:", dict(stats), "longest compact fixture (chars):", longest)
        for key, counts in totals.items():
            print(key, dict(counts), "examples:", missed[key][:2])


if __name__ == "__main__":
    unittest.main()
