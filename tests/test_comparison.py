"""Offline tests with synthetic data. No model download or GPU required."""

import unittest
from types import SimpleNamespace

import torch

from src.experiments.consensus import candidate
from src.experiments.decode import Path, policies
from src.experiments.evaluation import holm, paired
from src.experiments.fusion import consensus
from src.experiments.prompts import prompt, records
from src.experiments.ranker import pair_log_probs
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

    def test_unordered_probabilities(self):
        p = pair_log_probs(torch.zeros((2, 4))).exp()
        self.assertTrue(torch.allclose(p, torch.full((2, 6), 1 / 6)))

    def test_token_mixture(self):
        a = torch.tensor([[4.0, 0.0], [4.0, 0.0]])
        b = a.flip(1)
        w = policies([a, b], ["A1-equal", "A1S"], {"weights": [0.8, 0.2]}, torch.zeros(4, 2), [0, 0])
        self.assertAlmostEqual(w[0, 0].item(), 0.5, places=6)
        self.assertTrue(torch.allclose(w[1], (0.8 * a[1].softmax(0) + 0.2 * b[1].softmax(0))))

    def test_stop(self):
        b = SimpleNamespace(
            stop_ids={2},
            cap=512,
            boundaries={1},
            decode=lambda ids: "Definition: X\n</think>\nDefinition: Y",
            clean=lambda ids: "Y",
        )
        path = Path()
        for _ in range(511):
            path.add(1, 0, b)
        self.assertFalse(path.stop)
        path.add(1, 0, b)
        self.assertEqual(path.stop, "max_new_tokens")

    def test_consensus(self):
        roles = ["top1", "expert"] + ["beam"] * 4 + ["samplemix"] * 8 + ["samplea"] * 6 + ["sampleb"] * 2
        pool = [
            candidate(f"Definition: draw {i}\nEmphasis & Caution: label\nThings to Avoid: overlap", role)
            for i, role in enumerate(roles)
        ]
        out, _ = consensus(pool, {"weights": [0.5, 0.5]})
        self.assertEqual(out[0], out[1])
        self.assertIn(out[2], [x["text"] for x in pool])

    def test_cluster_and_holm(self):
        result = paired([0.0, 0.1, -0.1], [1, 2, 3], "small")
        self.assertIsNone(result["cluster_p"])
        self.assertIsNone(result["source_ci95"])
        items = [{"p": 0.01}, {"p": 0.04}, {"p": None}]
        holm(items)
        self.assertEqual([r.get("holm_p") for r in items], [0.02, 0.04, None])
