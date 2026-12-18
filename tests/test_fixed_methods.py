import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from scripts.evaluation.experiments.exp5_data_efficiency_analysis import SCALES, bind_scale, scale_subset
from scripts.evaluation.experiments.exp9_routing_strategy import ALL_TYPES, routing_summary
from scripts.inference.vision_sources import group_files
from src.experiments import prompts
from src.experiments.moa import batches


class ComparisonTests(unittest.TestCase):
    def test_scales(self):
        rows = [dict(row_id=f"{d}:{i}", domain=d) for d in ("image", "text", "flowchart") for i in range(8)]
        previous = set()
        for percent in SCALES:
            ids = scale_subset(rows, percent)
            self.assertEqual(ids, scale_subset(rows[::-1], percent))
            self.assertTrue(previous < set(ids))
            previous = set(ids)
            for d in ("image", "text", "flowchart"):
                self.assertEqual(sum(i.startswith(d) for i in ids), 8 * percent // 100)
        with TemporaryDirectory() as tmp:
            bind_scale(Path(tmp), lambda part: rows if part == "train" else [], 25)
            with self.assertRaises(ValueError):
                bind_scale(Path(tmp), lambda part: rows if part == "train" else [], 50)

    def test_train_filter_only(self):
        rows = [dict(row_id=d, domain=d, input=d) for d in ("text", "image", "flowchart")]
        with patch.object(prompts, "references", return_value={r["domain"]: "x" for r in rows}), \
                patch.object(prompts, "partition", return_value=rows), patch.object(prompts, "prompt", return_value="p"):
            def count(part, expert):
                return len(prompts.records(part, expert, False, train_ids={"text"}))
            self.assertEqual(count("train", "general"), 1)
            self.assertEqual(count("train", "image"), 0)
            self.assertEqual(count("val", "general"), 3)

    def test_hard_uses_source_on_pooled_test(self):
        rows = [dict(id=str(i), domain=d) for i, d in enumerate(("text", "text", "flowchart", "image"))]
        scores = {r["id"]: dict(zip(ALL_TYPES, (1., .5, .25, 0.))) for r in rows}
        result = routing_summary(rows, scores)["strategies"]
        self.assertEqual(result["Hard Routing"]["per_domain"]["general"], 2.75 / 4)
        self.assertEqual(result["General-Only"]["per_domain"]["general"], 0.)
        with self.assertRaises(ValueError):
            routing_summary(rows + rows[:1], scores)

    def test_joint_schedule(self):
        rows = [dict(row_id=f"{d}:{i}", domain=d) for d in ("image", "text", "flowchart") for i in range(800)]
        schedule = batches(rows, 800, False)
        self.assertEqual(len(schedule), 300)
        self.assertTrue(all(len(batch) == 16 for batch in schedule))

    def test_visual_baselines_not_pooled(self):
        from src.experiments.evaluation import summarise
        metric = dict(tp=1, fp=0, fn=0, rouge=1., bert_f1=1., format_pass=True)
        rows = [dict(domain=d, metrics={"weighted_top2": metric}) for d in ("image", "flowchart", "text")]
        for row in rows[:2]:
            row["metrics"].update(DirectVLM=metric, ZeroShotJSON=metric)
        reports = summarise(rows)
        self.assertEqual([(r["method"], r["n"]) for r in reports if r["domain"] == "General"],
                         [("weighted_top2", 3)])
        self.assertEqual(sum(r["method"] == "DirectVLM" for r in reports), 2)

    def test_visual_sources(self):
        with TemporaryDirectory() as tmp:
            manifest = Path(tmp) / "manifest.csv"
            manifest.write_text("filename,source_type\na.jpg,coco\nb.png,design2code\nc.png,webpage_capture\n")
            paths = list(map(Path, ("a.jpg", "b.png", "c.png", "ui/test.png")))
            self.assertEqual(group_files(paths, "image", manifest=manifest),
                             {"blip2": paths[:1], "qwen3": paths[1:]})
            self.assertEqual(group_files(paths, "flowchart"), {"qwen3": paths})
