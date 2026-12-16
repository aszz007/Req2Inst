"""Offline synthetic verification tests for splits, routing isolation, fusion, configs, metrics, and manifests."""

from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from config.settings import (
    ALL_LINEAR_TARGET_MODULES,
    ATTENTION_TARGET_MODULES,
    get_lora_config,
    get_router_config,
    get_training_config,
)
from scripts.evaluation.experiments.exp10_weighted_output import equal_top2_routes, top2_routes
from scripts.evaluation.human_eval_stats import krippendorff_ordinal_alpha, paired_wilcoxon
from scripts.evaluation.recompute_from_caches import summarize_binary
from scripts.evaluation.verify_splits import verify_all
from src.baselines.inference_utils import (
    load_feature_cache,
    load_predictions_cache,
    save_feature_cache,
    save_predictions_cache,
    split_router_groups,
)
from src.routing.weighted_output import combine_scores, normalize_route
from src.training.data_loader import (
    EXPECTED_SPLIT_COUNTS,
    load_official_splits,
    split_dataset_by_table,
    split_dataset_for_expert,
)
from src.training.lora_trainer import LoRATrainer
from src.utils.enhanced_metrics import EnhancedMetrics, EvaluationThresholds

REPO_ROOT = Path(__file__).resolve().parents[1]


def _write_synthetic_splits(path: Path, rows: list[dict[str, str]]) -> Path:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["row_id", "domain", "source_id", "group_id", "split"])
        writer.writeheader()
        writer.writerows(rows)
    return path


class PublicRepoVerificationTest(unittest.TestCase):
    def test_splits_and_datasets_integrity(self):
        report = verify_all(REPO_ROOT / "datasets")
        self.assertEqual(report["status"], "PASS")
        self.assertEqual(report["total_rows"], 4972)
        self.assertEqual(report["unique_sources"], 3431)
        self.assertEqual(report["unique_groups"], 1754)
        self.assertEqual(report["text_sources"], 931)
        self.assertEqual(report["cross_split_leaks"], 0)
        self.assertEqual(report["counts"], EXPECTED_SPLIT_COUNTS)

    def test_fixed_split_order_invariance_and_full_vs_subset_modes(self):
        with tempfile.TemporaryDirectory() as tmp:
            split_file = _write_synthetic_splits(
                Path(tmp) / "splits.csv",
                [
                    {"row_id": "text:C:1", "domain": "text", "source_id": "text:C:s1", "group_id": "g1", "split": "train"},
                    {"row_id": "text:C:2", "domain": "text", "source_id": "text:C:s1", "group_id": "g1", "split": "train"},
                    {"row_id": "text:C:3", "domain": "text", "source_id": "text:C:s2", "group_id": "g2", "split": "val"},
                    {"row_id": "text:C:4", "domain": "text", "source_id": "text:C:s3", "group_id": "g3", "split": "test"},
                    {"row_id": "image:10", "domain": "image", "source_id": "coco:10", "group_id": "g4", "split": "train"},
                    {"row_id": "image:11", "domain": "image", "source_id": "coco:11", "group_id": "g5", "split": "val"},
                    {"row_id": "image:12", "domain": "image", "source_id": "coco:12", "group_id": "g6", "split": "test"},
                    {"row_id": "flowchart:a_0", "domain": "flowchart", "source_id": "plantuml:a_0", "group_id": "g7", "split": "train"},
                    {"row_id": "flowchart:b_0", "domain": "flowchart", "source_id": "plantuml:b_0", "group_id": "g8", "split": "val"},
                    {"row_id": "flowchart:c_0", "domain": "flowchart", "source_id": "plantuml:c_0", "group_id": "g9", "split": "test"},
                ],
            )
            text_rows = [
                {"row_id": "text:C:4", "input": "x4", "output": "y4"},
                {"row_id": "text:C:2", "input": "x2", "output": "y2"},
                {"row_id": "text:C:1", "input": "x1", "output": "y1"},
                {"row_id": "text:C:3", "input": "x3", "output": "y3"},
            ]
            tr1, va1, te1 = split_dataset_for_expert(text_rows, "text", splits_csv=split_file, require_complete=True)
            tr2, va2, te2 = split_dataset_for_expert(list(reversed(text_rows)), "text", splits_csv=split_file, require_complete=True)
            self.assertEqual([r["row_id"] for r in tr1], ["text:C:1", "text:C:2"])
            self.assertEqual([r["row_id"] for r in va1], ["text:C:3"])
            self.assertEqual([r["row_id"] for r in te1], ["text:C:4"])
            self.assertEqual((tr1, va1, te1), (tr2, va2, te2))

            # Full mode must reject an incomplete subset; subset mode permits it
            subset = text_rows[:2]
            with self.assertRaises(ValueError):
                split_dataset_for_expert(subset, "text", splits_csv=split_file, require_complete=True)
            s_tr, s_va, s_te = split_dataset_for_expert(subset, "text", splits_csv=split_file, require_complete=False)
            self.assertEqual(len(s_tr) + len(s_va) + len(s_te), 2)

            # General merge must equal exact partition-wise union of the three domains and preserve metadata
            all_rows = text_rows + [
                {"row_id": "image:10", "input": "i10", "output": "o10"},
                {"row_id": "image:11", "input": "i11", "output": "o11"},
                {"row_id": "image:12", "input": "i12", "output": "o12"},
                {"row_id": "flowchart:a_0", "input": "f0", "output": "fo0"},
                {"row_id": "flowchart:b_0", "input": "f1", "output": "fo1"},
                {"row_id": "flowchart:c_0", "input": "f2", "output": "fo2"},
            ]
            g_tr, g_va, g_te = split_dataset_for_expert(all_rows, "general", splits_csv=split_file, require_complete=True)
            self.assertEqual((len(g_tr), len(g_va), len(g_te)), (4, 3, 3))
            for part in (g_tr, g_va, g_te):
                for rec in part:
                    self.assertTrue(rec["domain"] in {"text", "image", "flowchart"})
                    self.assertTrue(rec["row_id"] and rec["source_id"] and rec["group_id"])

    def test_fixed_split_rejects_bad_ids_duplicates_conflicts_and_leaks(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            # 1. Missing splits table
            with self.assertRaises(FileNotFoundError):
                load_official_splits(tmp_path / "missing.csv")

            # 2. Cross-partition source_id leakage in splits.csv
            leaked_src_csv = _write_synthetic_splits(
                tmp_path / "leaked_src.csv",
                [
                    {"row_id": "text:C:1", "domain": "text", "source_id": "text:C:s1", "group_id": "g1", "split": "train"},
                    {"row_id": "text:C:2", "domain": "text", "source_id": "text:C:s1", "group_id": "g2", "split": "test"},
                ],
            )
            with self.assertRaises(ValueError):
                load_official_splits(leaked_src_csv)

            # 3. Cross-partition group_id leakage in splits.csv
            leaked_grp_csv = _write_synthetic_splits(
                tmp_path / "leaked_grp.csv",
                [
                    {"row_id": "text:C:1", "domain": "text", "source_id": "text:C:s1", "group_id": "g1", "split": "train"},
                    {"row_id": "text:C:2", "domain": "text", "source_id": "text:C:s2", "group_id": "g1", "split": "val"},
                ],
            )
            with self.assertRaises(ValueError):
                load_official_splits(leaked_grp_csv)

            valid_csv = _write_synthetic_splits(
                tmp_path / "valid.csv",
                [
                    {"row_id": "text:C:1", "domain": "text", "source_id": "text:C:s1", "group_id": "g1", "split": "train"},
                    {"row_id": "text:C:2", "domain": "text", "source_id": "text:C:s2", "group_id": "g2", "split": "val"},
                    {"row_id": "text:C:3", "domain": "text", "source_id": "text:C:s3", "group_id": "g3", "split": "test"},
                ],
            )
            # Missing / empty row_id -> ValueError (no random fallback)
            with self.assertRaises(ValueError):
                split_dataset_by_table([{"input": "a", "output": "b"}], splits_csv=valid_csv, require_complete=False)
            with self.assertRaises(ValueError):
                split_dataset_by_table([{"row_id": "  ", "input": "a"}], splits_csv=valid_csv, require_complete=False)
            # Unknown row_id -> KeyError
            with self.assertRaises(KeyError):
                split_dataset_by_table([{"row_id": "text:C:999"}], splits_csv=valid_csv, require_complete=False)
            # Duplicate row_id -> ValueError
            with self.assertRaises(ValueError):
                split_dataset_by_table(
                    [{"row_id": "text:C:1"}, {"row_id": "text:C:1"}],
                    splits_csv=valid_csv,
                    require_complete=False,
                )
            # Conflicting split on record -> ValueError
            with self.assertRaises(ValueError):
                split_dataset_by_table(
                    [{"row_id": "text:C:1", "split": "test"}],
                    splits_csv=valid_csv,
                    require_complete=False,
                )

    def test_router_group_isolation_and_cache_version_guards(self):
        # Test records rejected from router train/val
        with self.assertRaises(ValueError):
            split_router_groups(
                [
                    {"row_id": "text:C:1", "source_id": "s1", "group_id": "g1", "split": "val"},
                    {"row_id": "text:C:2", "source_id": "s2", "group_id": "g2", "split": "test"},
                ]
            )

        # Duplicated specialized + General records deduplicated and kept group-isolated
        val_records = [
            {"row_id": "text:C:1", "source_id": "s1", "group_id": "g1", "split": "val"},
            {"row_id": "text:C:2", "source_id": "s1", "group_id": "g1", "split": "val"},
            {"row_id": "text:C:1", "source_id": "s1", "group_id": "g1", "split": "val"},  # duplicate General view
            {"row_id": "image:10", "source_id": "s2", "group_id": "g2", "split": "val"},
            {"row_id": "image:11", "source_id": "s3", "group_id": "g3", "split": "val"},
            {"row_id": "flowchart:a_0", "source_id": "s4", "group_id": "g4", "split": "val"},
        ]
        r_tr, r_va = split_router_groups(val_records, val_ratio=0.25, seed=42)
        self.assertEqual(len(r_tr) + len(r_va), 5)  # 6 rows minus 1 duplicate
        self.assertEqual({r["group_id"] for r in r_tr} & {r["group_id"] for r in r_va}, set())
        self.assertEqual({r["source_id"] for r in r_tr} & {r["source_id"] for r in r_va}, set())

        # Cache isolation by data version, split, sample IDs, and model version
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            feats = np.ones((2, 8), dtype=np.float32)
            labels = np.array([0, 1], dtype=np.int64)
            f_path = save_feature_cache(
                tmp_path / "test_feats.npz",
                feats,
                dataset_version="v1",
                split="test",
                model_version="m1",
                row_ids=["r1", "r2"],
                labels=labels,
            )
            # Refuses loading test cache for router training
            with self.assertRaises(ValueError):
                load_feature_cache(
                    f_path,
                    expected_dataset_version="v1",
                    expected_split="test",
                    expected_model_version="m1",
                    expected_row_ids=["r1", "r2"],
                    for_router_training=True,
                )
            # Refuses mismatched model_version or sample IDs
            with self.assertRaises(ValueError):
                load_feature_cache(
                    f_path,
                    expected_dataset_version="v1",
                    expected_split="test",
                    expected_model_version="m2",
                    expected_row_ids=["r1", "r2"],
                )
            with self.assertRaises(ValueError):
                load_feature_cache(
                    f_path,
                    expected_dataset_version="v1",
                    expected_split="test",
                    expected_model_version="m1",
                    expected_row_ids=["r1", "r3"],
                )
            ok = load_feature_cache(
                f_path,
                expected_dataset_version="v1",
                expected_split="test",
                expected_model_version="m1",
                expected_row_ids=["r1", "r2"],
            )
            self.assertEqual(ok["row_ids"], ["r1", "r2"])

            # Prediction cache isolation
            save_predictions_cache(
                [{"index": 0, "row_id": "r1", "input": "i", "prediction": "p", "reference": "ref"}],
                "lora_moe",
                "text",
                {},
                tmp_path,
                "pred.json",
                dataset_version="v1",
                split="test",
                model_version="m1",
            )
            with self.assertRaises(ValueError):
                load_predictions_cache(
                    tmp_path,
                    "pred.json",
                    expected_split="val",
                    for_router_training=True,
                    strict=True,
                )
            self.assertIsNone(
                load_predictions_cache(
                    tmp_path,
                    "pred.json",
                    expected_dataset_version="v1",
                    expected_split="test",
                    expected_model_version="wrong_model",
                    expected_row_ids=["r1"],
                    strict=False,
                )
            )

    def test_top2_weight_normalization_and_logit_fusion(self):
        probs = np.array([[0.60, 0.20, 0.05, 0.15]], dtype=np.float32)
        weighted = top2_routes(probs, temperature=1.0)
        equal = equal_top2_routes(weighted)
        self.assertEqual([e for e, _ in weighted[0]], ["text", "image"])
        self.assertAlmostEqual(weighted[0][0][1], 0.75, places=6)
        self.assertAlmostEqual(weighted[0][1][1], 0.25, places=6)
        self.assertAlmostEqual(sum(w for _, w in weighted[0]), 1.0, places=6)
        self.assertEqual(equal[0], [("text", 0.5), ("image", 0.5)])

        norm = normalize_route([("general", 3.0), ("text", 1.0)])
        self.assertEqual(norm, [("general", 0.75), ("text", 0.25)])
        with self.assertRaises(ValueError):
            normalize_route([("text", 0.5), ("text", 0.5)])  # duplicate experts

        # Verify logit fusion vs probability mixture produce distinct argmax on calibrated logits
        z1 = torch.tensor([[10.0, 9.0, 0.0]])
        z2 = torch.tensor([[0.0, 4.0, 5.0]])
        w = torch.tensor([[[0.5]], [[0.5]]])
        fused_logit = combine_scores([z1, z2], w, "logit")
        fused_prob = combine_scores([z1, z2], w, "probability")
        self.assertEqual(int(fused_logit.argmax(-1).item()), 1)  # (9+4)/2=6.5 > (10+0)/2=5.0
        self.assertEqual(int(fused_prob.argmax(-1).item()), 0)   # softmax(z1)[0] > softmax(z2)[2] tie-break

    def test_official_thresholds_and_mutually_exclusive_binary_f1(self):
        self.assertEqual(EvaluationThresholds.ROUGE_L_THRESHOLD, 0.5)
        self.assertEqual(EvaluationThresholds.BERTSCORE_F1_THRESHOLD, 0.85)
        self.assertTrue(EvaluationThresholds.USE_AND_LOGIC)

        # Boundary checks: exact 0.50 & 0.85 -> TP; 0.4999 or 0.8499 -> FP; format fail -> FN
        res = summarize_binary(
            rouges=[0.50, 0.4999, 0.80, 0.80, 0.20],
            berts=[0.85, 0.90, 0.8499, 0.95, 0.70],
            formats=[True, True, True, False, False],
            rouge_threshold=0.50,
            bertscore_threshold=0.85,
            allow_no_bertscore=False,
        )
        self.assertEqual(res["tp"], 1)
        self.assertEqual(res["fp"], 2)
        self.assertEqual(res["fn"], 2)
        self.assertEqual(res["tp"] + res["fp"] + res["fn"], 5)
        self.assertAlmostEqual(res["format_rate"], 0.6)
        self.assertAlmostEqual(res["semantic_pass_rate"], 0.4)
        self.assertAlmostEqual(res["precision"], 1 / 3)
        self.assertAlmostEqual(res["recall"], 1 / 3)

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
        self.assertTrue(metrics.strict_bertscore)

    def test_official_training_config_passthrough(self):
        lora_default = get_lora_config("conservative")
        self.assertEqual((lora_default.rank, lora_default.alpha, lora_default.dropout), (64, 128, 0.05))
        self.assertEqual(lora_default.target_modules, list(ALL_LINEAR_TARGET_MODULES))

        lora_bm = get_lora_config("budget_matched")
        self.assertEqual((lora_bm.rank, lora_bm.alpha), (256, 512))
        lora_mid = get_lora_config("modality_id")
        self.assertEqual((lora_mid.rank, lora_mid.alpha), (64, 128))
        lora_attn = get_lora_config("attention_only")
        self.assertEqual(lora_attn.target_modules, list(ATTENTION_TARGET_MODULES))

        tcfg = get_training_config()
        self.assertEqual(tcfg.batch_size * tcfg.gradient_accumulation_steps, 16)
        self.assertEqual(tcfg.num_epochs, 10)
        self.assertEqual(tcfg.learning_rate, 2e-4)
        self.assertEqual(tcfg.optimizer, "adamw_torch_fused")
        self.assertEqual(tcfg.lr_scheduler_type, "cosine")
        self.assertEqual(tcfg.warmup_ratio, 0.1)
        self.assertTrue(tcfg.bf16 and tcfg.tf32)
        self.assertEqual(tcfg.inference_dtype, "float16")
        self.assertEqual(
            tcfg.early_stopping_patience_by_expert,
            {"text": 3, "general": 3, "image": 4, "flowchart": 4},
        )

        rcfg = get_router_config()
        self.assertEqual((rcfg.optimizer, rcfg.learning_rate, rcfg.top_k, rcfg.fusion_mode), ("adamw", 5e-4, 2, "logit"))

        # Instantiate LoRATrainer without loading any model to verify real config pass-through
        trainer = LoRATrainer(expert_type="text")
        self.assertFalse(trainer.use_4bit)
        self.assertEqual((trainer.lora_rank, trainer.lora_alpha, trainer.lora_dropout), (64, 128, 0.05))
        self.assertEqual(trainer.target_modules, list(ALL_LINEAR_TARGET_MODULES))
        mb, ga = trainer._get_batch_config()
        self.assertEqual(mb * ga, 16)
        self.assertEqual(trainer._get_early_stopping_patience(), 3)
        fc_trainer = LoRATrainer(expert_type="flowchart")
        self.assertEqual(fc_trainer._get_early_stopping_patience(), 4)
        self.assertEqual(fc_trainer._get_batch_config()[0] * fc_trainer._get_batch_config()[1], 16)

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
            self.assertTrue(
                item["download_url"].startswith("https://github.com/aszz007/Req2Inst/releases/download/v1.0.0/")
            )
            self.assertEqual(len(item["sha256"]), 64)
            self.assertGreater(item["file_size"], 0)


if __name__ == "__main__":
    unittest.main()
