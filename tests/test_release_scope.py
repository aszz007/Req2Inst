"""Offline checks for the paper comparison."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.evaluation.verify_splits import verify_all
from scripts.preprocessing.build_flowchart_json_from_puml import parse_swimlane_puml
from src.experiments import split
from src.experiments.evaluation import assemble

ROOT = Path(__file__).resolve().parents[1]


class ComparisonScope(unittest.TestCase):
    def test_split_audit(self):
        folder = ROOT / "datasets"
        audit = json.loads((folder / "split_audit.json").read_text())
        actual = verify_all(folder)
        self.assertEqual(actual["cross_split_leaks"], 0)
        self.assertEqual(actual["checked_isolation_keys"], audit["isolation_keys"])

    def test_complex_chart_forward_branches(self):
        from scripts.preprocessing.generate_flowcharts import Chart, Step, diagram_source

        chart = Chart("checkout", "ecommerce", "complex", "group", "train",
                      lanes=["Buyer"], steps=[Step("Pay", "Buyer"),
                                             Step("Receipt", "Buyer", kind="optional")])
        graph = parse_swimlane_puml(diagram_source(chart))
        self.assertEqual([n["type"] for n in graph["nodes"]],
                         ["start", "action", "decision", "action", "end"])
        exits = {e["condition"]: e["to"] for e in graph["edges"] if e["from"] == "N2"}
        self.assertEqual(exits, {"yes": "N3", "no": "N4"})
        self.assertTrue(all(int(e["from"][1:]) < int(e["to"][1:]) for e in graph["edges"]))

    def test_reject_changed_inputs(self):
        with patch.object(split, "read", return_value={"dataset_signature": "old"}), patch.object(
            split, "dataset_signature", return_value="new"
        ):
            with self.assertRaisesRegex(ValueError, "fresh"):
                split.require_current(ROOT / "datasets", ROOT)

    def test_router_isolation(self):
        rows = [dict(row_id=str(i), source_id=str(i // 2), group_id=str(i), split="val") for i in range(8)]
        train, valid = split.split_router_groups(rows)
        self.assertTrue(train and valid)
        self.assertFalse({r["source_id"] for r in train} & {r["source_id"] for r in valid})
        rows[0]["split"] = "test"
        with self.assertRaises(ValueError):
            split.split_router_groups(rows)

    def test_reject_incomplete_predictions(self):
        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder)
            (work / "MLP").mkdir()
            data = dict(purpose="evaluation", selected=dict(mode="logit", temperature=1.0),
                        outputs={k: [] for k in ("specific", "weighted_top2", "equal_top2",
                                                 "hard_by_domain", "learned_top1", "general_only")})
            (work / "MLP/Predictions.json").write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "Test IDs"):
                assemble(work, [{"row_id": "text:1"}])
