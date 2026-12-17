"""Offline tests with synthetic data. No model download or GPU required."""

import unittest


from src.experiments.evaluation import holm, paired
from src.experiments.prompts import prompt, records
from src.experiments.split import components
from src.experiments.training import matching_schedule


class ComparisonTest(unittest.TestCase):
    def test_transitive_group(self):
        rows = [
            {"row_id": f"text:test:{i}", "domain": "text", "input": x, "source_id": y}
            for i, (x, y) in enumerate(
                [("add user", "1"), ("delete user", "1"), ("DELETE USER", "2"), ("save", "3")]
            )
        ]
        groups = components(rows, None)
        self.assertEqual(sorted(map(len, groups.values())), [1, 3])

    def test_prompts(self):
        row = {"domain": "text", "input": "Save the file."}
        self.assertNotEqual(prompt(row), prompt(row, True))
        self.assertIn("[TEXT]", prompt(row, True, True))
        with self.assertRaises(ValueError):
            records("test", "general", False)

    def test_exact_budget(self):
        sizes = [3, 4, 5]
        schedule = matching_schedule(sizes, 40, 10)
        self.assertEqual(len(schedule), 10)
        self.assertEqual(sum(sizes[i] for i in schedule), 40)

    def test_cluster_and_holm(self):
        result = paired([0.0, 0.1, -0.1], [1, 2, 3], "small")
        self.assertIsNone(result["cluster_p"])
        self.assertIsNone(result["source_ci95"])
        items = [{"p": 0.01}, {"p": 0.04}, {"p": None}]
        holm(items)
        self.assertEqual([r.get("holm_p") for r in items], [0.02, 0.04, None])
