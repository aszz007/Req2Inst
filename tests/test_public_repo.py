"""Offline synthetic verification tests for splits, routing isolation, fusion, configs, metrics, and manifests."""

from __future__ import annotations

import csv
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape as xml_escape

import numpy as np
import torch

from config.settings import (
    ALL_LINEAR_TARGET_MODULES,
    ATTENTION_TARGET_MODULES,
    get_lora_config,
    get_router_config,
    get_training_config,
)
from scripts.evaluation.convert_human_eval_excel import (
    convert_long_table,
    convert_wide_workbooks,
    read_table_rows,
)
from scripts.evaluation.experiments.exp10_weighted_output import equal_top2_routes, top2_routes
from scripts.evaluation.human_eval_stats import analyze_json_input, krippendorff_ordinal_alpha, paired_wilcoxon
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


def _write_minimal_xlsx(path: Path, sheet_name: str, rows: list[list[object]]) -> Path:
    """Write a minimal valid OOXML .xlsx file using only Python stdlib (synthetic test helper)."""
    def _col_ref(idx: int) -> str:
        out = ""
        n = idx + 1
        while n > 0:
            n, rem = divmod(n - 1, 26)
            out = chr(65 + rem) + out
        return out

    row_xml_parts = []
    for r_idx, row in enumerate(rows, start=1):
        cells = []
        for c_idx, val in enumerate(row):
            if val is None:
                continue
            ref = f"{_col_ref(c_idx)}{r_idx}"
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                cells.append(f'<c r="{ref}"><v>{val}</v></c>')
            else:
                cells.append(f'<c r="{ref}" t="inlineStr"><is><t>{xml_escape(str(val))}</t></is></c>')
        row_xml_parts.append(f'<row r="{r_idx}">{"".join(cells)}</row>')

    sheet_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        f'<sheetData>{"".join(row_xml_parts)}</sheetData></worksheet>'
    )
    wb_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        f'<sheets><sheet name="{xml_escape(sheet_name)}" sheetId="1" r:id="rId1"/></sheets></workbook>'
    )
    rels_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" '
        'Target="worksheets/sheet1.xml"/></Relationships>'
    )
    ct_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/xl/workbook.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
        '<Override PartName="/xl/worksheets/sheet1.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
        '</Types>'
    )
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", ct_xml)
        zf.writestr("xl/workbook.xml", wb_xml)
        zf.writestr("xl/_rels/workbook.xml.rels", rels_xml)
        zf.writestr("xl/worksheets/sheet1.xml", sheet_xml)
    return path


class PublicRepoVerificationTest(unittest.TestCase):
    def test_splits_and_datasets_integrity(self):
        report = verify_all(REPO_ROOT / "datasets")
        self.assertEqual(report["status"], "PASS")
        self.assertEqual(report["total_rows"], 4972)
        self.assertEqual(report["unique_sources"], 3431)
        self.assertEqual(report["unique_groups"], 1754)
        self.assertEqual(report["text_sources"], 931)
        self.assertEqual(
            report["image_sources"],
            {"design2code": 484, "webpage_capture": 16, "coco": 500},
        )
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
        self.assertEqual((fc_trainer.lora_rank, fc_trainer.lora_alpha), (96, 192))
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

    def test_human_eval_excel_converter_synthetic_and_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            # 1. Synthetic long-format .xlsx with extra PII-like columns that MUST be dropped
            long_rows = [
                ["rater_id", "method", "item_id", "dimension", "score", "contact_email", "submitted_at", "region"],
            ]
            methods = ["Req2Inst", "LoRA (Task-Specific)"]
            dims = ["Clarity", "Completeness", "Usability"]
            raters = ["synthetic_person_B", "synthetic_person_A", "synthetic_person_C"]
            items = ["item_001", "item_002"]
            # Reverse order for second method to verify identical canonical rater ordering is enforced
            for m_idx, method in enumerate(methods):
                r_iter = list(reversed(raters)) if m_idx == 1 else raters
                for r in r_iter:
                    base = 4.0 if method == "Req2Inst" else 3.0
                    offset = {"synthetic_person_B": 0.5, "synthetic_person_A": 0.0, "synthetic_person_C": 1.0}[r]
                    for it in items:
                        for d in dims:
                            score = min(5.0, base + offset)
                            long_rows.append([r, method, it, d, score, f"{r}@example.invalid", "2026-01-01", "RegionX"])

            xlsx_long = _write_minimal_xlsx(tmp_path / "synthetic_long.xlsx", "Ratings", long_rows)
            parsed_long = read_table_rows(xlsx_long, sheet="Ratings")
            payload = convert_long_table(parsed_long, reference_method="Req2Inst")

            # Verify strict anonymization: zero raw respondent strings or dropped metadata in serialized JSON
            serialized = json.dumps(payload)
            self.assertNotIn("example.invalid", serialized)
            self.assertNotIn("synthetic_person_", serialized)
            self.assertNotIn("RegionX", serialized)
            self.assertEqual(payload["dropped_non_allowlisted_columns"], 3)
            self.assertEqual(payload["rater_ids"], ["rater_01", "rater_02", "rater_03"])
            # Rater order must match first-seen order [B (+0.5), A (+0.0), C (+1.0)] for BOTH methods
            self.assertEqual(payload["rater_means"]["Req2Inst"]["Clarity"], [4.5, 4.0, 5.0])
            self.assertEqual(payload["rater_means"]["LoRA (Task-Specific)"]["Clarity"], [3.5, 3.0, 4.0])

            # Feed directly into human_eval_stats.py
            stats = analyze_json_input(payload)
            self.assertIn("Req2Inst_vs_LoRA (Task-Specific)", stats["wilcoxon_tests"])
            self.assertEqual(set(stats["krippendorff_ordinal_alpha"].keys()), set(dims))

            # 2. Synthetic wide-format .xlsx workbooks via example field mapping
            mapping = json.loads(
                (REPO_ROOT / "config" / "human_eval_field_mapping.example.json").read_text(encoding="utf-8")
            )
            rm_xlsx = _write_minimal_xlsx(
                tmp_path / "synthetic_rater_means.xlsx",
                "Means",
                [
                    [
                        "anonymous_rater_id", "contact_email", "region",
                        "template_clarity", "template_completeness", "template_usability",
                        "zeroshot_clarity", "zeroshot_completeness", "zeroshot_usability",
                        "lora_ts_clarity", "lora_ts_completeness", "lora_ts_usability",
                        "req2inst_clarity", "req2inst_completeness", "req2inst_usability",
                    ],
                    ["P1", "drop1@example.invalid", "R1", 3.0, 2.8, 2.7, 3.6, 3.5, 3.4, 4.1, 4.0, 3.9, 4.6, 4.5, 4.5],
                    ["P2", "drop2@example.invalid", "R2", 3.2, 2.9, 2.8, 3.7, 3.6, 3.5, 4.2, 4.1, 4.0, 4.7, 4.6, 4.6],
                ],
            )
            k_xlsx = _write_minimal_xlsx(
                tmp_path / "synthetic_krip.xlsx",
                "Items",
                [
                    ["anonymous_rater_id", "item_id", "Clarity", "Completeness", "Usability", "notes"],
                    ["P1", "item_01", 5, 4, 5, "drop-note"],
                    ["P1", "item_02", 4, 5, 4, "drop-note"],
                    ["P2", "item_01", 5, 5, 5, "drop-note"],
                    ["P2", "item_02", 4, 4, 4, "drop-note"],
                ],
            )
            wide_payload = convert_wide_workbooks(
                read_table_rows(rm_xlsx, sheet="Means"),
                mapping,
                krippendorff_rows=read_table_rows(k_xlsx, sheet="Items"),
            )
            wide_text = json.dumps(wide_payload)
            self.assertNotIn("example.invalid", wide_text)
            self.assertNotIn("drop-note", wide_text)
            self.assertEqual(wide_payload["rater_ids"], ["rater_01", "rater_02"])
            self.assertEqual(wide_payload["dropped_non_allowlisted_columns"], {"rater_means_sheet": 2, "krippendorff_sheet": 1})
            wide_stats = analyze_json_input(wide_payload)
            self.assertEqual(len(wide_stats["method_summary"]), 4)

            # 3. Validation checks: invalid dimension, missing score, out-of-range score, duplicate row
            bad_dim = [dict(parsed_long[0], dimension="Fluency")]
            with self.assertRaises(ValueError):
                convert_long_table(bad_dim)

            bad_missing = [dict(parsed_long[0], score=None)] + list(parsed_long[1:])
            with self.assertRaises(ValueError):
                convert_long_table(bad_missing)

            bad_range = [dict(parsed_long[0], score=6.0)] + list(parsed_long[1:])
            with self.assertRaises(ValueError):
                convert_long_table(bad_range)

            dup_rows = list(parsed_long) + [dict(parsed_long[0])]
            with self.assertRaises(ValueError):
                convert_long_table(dup_rows)

            # Duplicate rater in wide sheet
            dup_wide = read_table_rows(rm_xlsx, sheet="Means")
            dup_wide.append(dict(dup_wide[0]))
            with self.assertRaises(ValueError):
                convert_wide_workbooks(dup_wide, mapping)

    def test_artifact_manifest_schema(self):
        manifest = json.loads((REPO_ROOT / "artifacts" / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["release_tag"], "v1.0.0")
        self.assertEqual(manifest["latest_release_tag"], "v1.0.2")
        release_tags = {r["tag"] for r in manifest.get("releases", [])}
        self.assertEqual(release_tags, {"v1.0.0", "v1.0.1", "v1.0.2"})
        artifacts = manifest["artifacts"]
        self.assertEqual(len(artifacts), 16)
        v100_items = [a for a in artifacts if a.get("release_tag") == "v1.0.0"]
        v101_items = [a for a in artifacts if a.get("release_tag") == "v1.0.1"]
        v102_items = [a for a in artifacts if a.get("release_tag") == "v1.0.2"]
        self.assertEqual(len(v100_items), 10)
        self.assertEqual(len(v101_items), 5)
        self.assertEqual(len(v102_items), 1)
        self.assertEqual(v102_items[0]["artifact_name"], "caches-round1-bf16-matched-specific-8ep-routingdev.zip")
        groups = {a["group"] for a in artifacts}
        self.assertEqual(groups, {"caches", "adapters-v4", "adapters-legacy", "adapters-bf16", "datasets-historical"})
        for item in artifacts:
            tag = item["release_tag"]
            self.assertTrue(
                item["download_url"].startswith(f"https://github.com/aszz007/Req2Inst/releases/download/{tag}/")
            )
            self.assertEqual(len(item["sha256"]), 64)
            self.assertGreater(item["file_size"], 0)

    def test_manuscript_preprocessing_augmentation_and_rubric(self):
        from src.preprocessing.text_preprocessing import (
            AugmentationQualityFilter,
            BackTranslator,
            TextDataAugmenter,
            TextRankExtractor,
            preprocess_requirement_text,
        )

        text = (
            "The system shall authenticate users with username and password before granting access. "
            "All authentication attempts must be logged for security auditing. "
            "Invalid login credentials shall trigger an error message without revealing which field failed. "
            "The system supports password reset via verified email tokens."
        )
        condensed = TextRankExtractor().extract(text, top_k=2)
        self.assertTrue(condensed and len(condensed) < len(text))
        parsed = preprocess_requirement_text(text, top_k_sentences=2)
        self.assertIn("dependency_analysis", parsed)
        self.assertTrue(parsed["dependency_analysis"]["core_elements"])

        base_rows = [
            {"source_id": "s1", "Low_Requirements": "The system shall authenticate users before granting access."},
            {"source_id": "s2", "Low_Requirements": "The application shall store audit logs securely."},
            {"source_id": "s3", "Low_Requirements": "The platform shall validate input data before processing."},
        ]
        aug = TextDataAugmenter(
            perturbation_ratio=0.2,
            seed=42,
            back_translator=BackTranslator(translator_fn=lambda s: f"Paraphrased: {s}"),
        )
        out = aug.augment_dataset(base_rows, target_size=6)
        self.assertEqual(len(out), 6)
        self.assertEqual(sum(1 for r in out if r["is_augmented"] == "true"), 3)
        self.assertTrue(all(r["source_id"] in {"s1", "s2", "s3"} for r in out))

        retained, discarded = AugmentationQualityFilter.filter_reviewed_rows(
            [
                {"source_id": "s1", "S_sem": 2, "S_ling": 2, "S_rel": 2},
                {"source_id": "s2", "S_sem": 2, "S_ling": 1, "S_rel": 2},
                {"source_id": "s3", "S_sem": 1, "S_ling": 1, "S_rel": 2},
            ],
            threshold=5,
        )
        self.assertEqual([r["source_id"] for r in retained], ["s1", "s2"])
        self.assertEqual([r["source_id"] for r in discarded], ["s3"])
        with self.assertRaises(ValueError):
            AugmentationQualityFilter.evaluate_scores(3, 2, 2)

    def test_manuscript_vision_routing_baselines_and_human_eval_doc(self):
        from config.settings import get_vision_model_config
        from models.prompt_templates.image_template import ImageInstructionTemplate
        from src.baselines.zero_shot import APIZeroShotGenerator
        from src.instruction_generation.quality_validator import QualityValidator
        from src.routing.moe_model import MoEModel

        self.assertEqual(get_vision_model_config("blip2").get_model_name(), "BLIP-2 (Salesforce/blip2-opt-2.7b)")
        self.assertEqual(get_lora_config("flowchart").rank, 96)
        self.assertEqual(get_lora_config("flowchart").alpha, 192)

        from models.prompt_templates.general_template import GeneralInstructionTemplate

        ui_json = {
            "description": "Login webpage",
            "details": {"page_modules": ["header", "login form"], "ui_components": ["input", "button"], "scene": "login portal"},
        }
        ui_prompt = ImageInstructionTemplate.build_ui_prompt(ui_json)
        self.assertIn("page_modules", ui_prompt)
        self.assertIn("frontend software engineering", ui_prompt)
        self.assertEqual(ImageInstructionTemplate.build_prompt(ui_json), ui_prompt)
        self.assertEqual(GeneralInstructionTemplate.detect_input_type(ui_json), "image")
        self.assertIn("frontend UI implementation", GeneralInstructionTemplate.build_prompt(ui_json, force_type="image"))

        # Manuscript Section 3.2 example omits optional 'In this task,' prefix and must score 1.0 format validity
        manuscript_example = (
            "Definition: Implement a user authentication function that verifies the username and password before granting access to the system.\n"
            "Emphasis & Caution: Ensure that both credentials are verified and that system access is granted only after successful authentication.\n"
            "Things to Avoid: Avoid bypassing username or password verification or granting system access before successful authentication."
        )
        vres = QualityValidator().validate_instruction(manuscript_example)
        self.assertTrue(vres.is_valid)
        self.assertEqual(vres.format_score, 1.0)

        # Table 2 external zero-shot API generator dry-run across all 4 models
        for model_id in APIZeroShotGenerator.MANUSCRIPT_API_MODELS.values():
            out = APIZeroShotGenerator(model_id).generate("The system shall log errors.", dry_run=True)
            self.assertIn("Definition:", out)
            self.assertIn("Things to Avoid:", out)

        # MoEModel routing strategy validation
        moe = MoEModel(routing_strategy="top2_weighted")
        self.assertEqual(moe.routing_strategy, "top2_weighted")
        with self.assertRaises(ValueError):
            MoEModel(routing_strategy="invalid_strategy")

        # Human evaluation doc must list all 11 anonymized raters and contain zero email addresses
        he_doc = (REPO_ROOT / "docs" / "human-evaluation.md").read_text(encoding="utf-8")
        for pid in [f"P{i:02d}" for i in range(1, 12)]:
            self.assertIn(pid, he_doc)
        self.assertNotIn("@", he_doc)


if __name__ == "__main__":
    unittest.main()
