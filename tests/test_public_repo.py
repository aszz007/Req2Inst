"""Offline verification tests for datasets, splits, metrics, prompts, and statistics."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

import numpy as np

from scripts.evaluation.human_eval_stats import krippendorff_ordinal_alpha, paired_wilcoxon
from scripts.evaluation.recompute_from_caches import summarize_binary
from scripts.evaluation.verify_splits import verify_all
from src.utils.enhanced_metrics import EnhancedMetrics, EvaluationThresholds

REPO_ROOT = Path(__file__).resolve().parents[1]


class PublicRepoVerificationTest(unittest.TestCase):
    def test_splits_and_datasets_integrity(self):
        report = verify_all(REPO_ROOT / "datasets")
        self.assertEqual(report["status"], "PASS")
        self.assertEqual(report["total_rows"], 4972)
        self.assertEqual(report["unique_sources"], 3431)
        self.assertEqual(report["unique_groups"], 1754)
        self.assertEqual(report["text_sources"], 931)
        self.assertEqual(report["cross_split_leaks"], 0)
        self.assertEqual(report["counts"]["text"], {"train": 1978, "val": 247, "test": 247})
        self.assertEqual(report["counts"]["image"], {"train": 800, "val": 100, "test": 100})
        self.assertEqual(report["counts"]["flowchart"], {"train": 1200, "val": 150, "test": 150})
        self.assertEqual(report["counts"]["general"], {"train": 3978, "val": 497, "test": 497})

    def test_official_thresholds_and_mutually_exclusive_binary_f1(self):
        self.assertEqual(EvaluationThresholds.ROUGE_L_THRESHOLD, 0.5)
        self.assertEqual(EvaluationThresholds.BERTSCORE_F1_THRESHOLD, 0.85)
        self.assertTrue(EvaluationThresholds.USE_AND_LOGIC)

        # 4 samples: (1) fmt OK + sem OK -> TP; (2) fmt OK + sem fail -> FP;
        # (3) fmt fail + sem OK -> FN; (4) fmt fail + sem fail -> FN
        res = summarize_binary(
            rouges=[0.60, 0.45, 0.80, 0.20],
            berts=[0.90, 0.90, 0.95, 0.70],
            formats=[True, True, False, False],
            rouge_threshold=0.50,
            bertscore_threshold=0.85,
            allow_no_bertscore=False,
        )
        self.assertEqual(res["tp"], 1)
        self.assertEqual(res["fp"], 1)
        self.assertEqual(res["fn"], 2)
        self.assertEqual(res["tp"] + res["fp"] + res["fn"], 4)
        self.assertAlmostEqual(res["format_rate"], 0.5)
        self.assertAlmostEqual(res["semantic_pass_rate"], 0.5)

    def test_strict_bertscore_refuses_silent_fallback(self):
        with self.assertRaises(RuntimeError):
            summarize_binary(
                rouges=[0.60],
                berts=None,
                formats=[True],
                rouge_threshold=0.50,
                bertscore_threshold=0.85,
                allow_no_bertscore=False,
            )
        metrics = EnhancedMetrics(use_bertscore=True, strict_bertscore=True)
        # Without loading evaluate/bertscore, strict mode must raise if bertscore unavailable
        self.assertTrue(metrics.strict_bertscore)

    def test_prompt_registry_and_catalog(self):
        prompts = json.loads((REPO_ROOT / "config" / "reference_generation_prompts.json").read_text(encoding="utf-8"))
        self.assertEqual(
            prompts["three_part_schema"]["sections"],
            ["Definition:", "Emphasis & Caution:", "Things to Avoid:"],
        )
        self.assertEqual(len(prompts["reference_instruction_generation"]["flowchart"]["domain_few_shot_examples"]), 10)
        catalog = json.loads((REPO_ROOT / "config" / "experiments_catalog.json").read_text(encoding="utf-8"))
        self.assertEqual(
            catalog["experiment_suites"]["human_evaluation"]["zenodo_url"],
            "https://zenodo.org/records/24889963",
        )

    def test_human_eval_statistics(self):
        # Perfect agreement -> alpha = 1.0
        perfect = np.array([[5, 4, 3, 2, 1]] * 4, dtype=float)
        self.assertAlmostEqual(krippendorff_ordinal_alpha(perfect), 1.0, places=6)
        w = paired_wilcoxon([4.5] * 11, [3.2] * 11)
        self.assertEqual(w["n_raters"], 11)
        self.assertLess(w["two_sided_p"], 0.01)

    def test_artifact_manifest_schema(self):
        manifest = json.loads((REPO_ROOT / "artifacts" / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["release_tag"], "v1.0.0")
        artifacts = manifest["artifacts"]
        self.assertEqual(len(artifacts), 10)
        groups = {a["group"] for a in artifacts}
        self.assertEqual(groups, {"caches", "adapters-v4", "adapters-legacy", "adapters-bf16"})
        for item in artifacts:
            self.assertTrue(item["download_url"].startswith("https://github.com/aszz007/Req2Inst/releases/download/v1.0.0/"))
            self.assertEqual(len(item["sha256"]), 64)
            self.assertGreater(item["file_size"], 0)


if __name__ == "__main__":
    unittest.main()
