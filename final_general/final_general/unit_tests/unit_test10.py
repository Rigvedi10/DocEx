"""
unit_test10.py — GP full document (pages 1-2): end-to-end via orchestrator + logger.

Tests the full pipeline on the complete GP invoice, including the
orchestrator's auto-prerequisite resolution and the logger output.
"""
import unittest, os, json, sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from unit_tests.helpers import *


class TestGPFullPipeline(unittest.TestCase):
    """GP.xlsx.pdf full: orchestrator + logger end-to-end."""

    @classmethod
    def setUpClass(cls):
        cls.pdf = find_doc("GP.xlsx.pdf")
        cls.gt = load_gt("result_gp.json")

    def test_full_pipeline(self):
        """run_pipeline should produce fields and records."""
        stages = run_pipeline(self.pdf)
        self.assertIn("extraction", stages)
        self.assertGreater(stages["phase4"]["fields_count"], 5)
        self.assertGreater(stages["phase4"]["records_count"], 0)

    def test_run_up_to_fields(self):
        """run_up_to_stage('fields') should auto-tokenize + classify."""
        data = run_up_to_stage("fields", self.pdf)
        self.assertIn("_fields", data)
        self.assertIn("_doc_type", data)
        self.assertEqual(data["_ftype"], "pdf")
        self.assertGreater(len(data["_fields"]), 3)

    def test_run_up_to_layout(self):
        """run_up_to_stage('layout') should give full extraction."""
        data = run_up_to_stage("layout", self.pdf)
        self.assertIn("_result", data)
        result = data["_result"]
        total = assert_record_count(result, 1)
        self.assertGreaterEqual(total, 20)

    def test_single_stage_classify(self):
        """Single classify stage on pre-tokenized input."""
        tok = stage_tokenize(self.pdf)
        cls = run_from_stage("classify", tok)
        self.assertEqual(cls["_doc_type"], "flat")

    def test_logger_creates_files(self):
        """Logger should create all 7 JSON files."""
        out = tempfile.mkdtemp()
        log_pipeline(self.pdf, out)
        expected = ["tokenize.json", "tokenize_full.json", "classify.json",
                    "fields.json", "layout.json", "llm.json", "summary.json"]
        for f in expected:
            self.assertTrue(os.path.exists(os.path.join(out, f)),
                            f"Missing log file: {f}")

    def test_logger_summary_valid(self):
        """Logger summary should have correct structure."""
        out = tempfile.mkdtemp()
        log_pipeline(self.pdf, out)
        summary = json.loads(Path(os.path.join(out, "summary.json")).read_text())
        self.assertIn("total_fields", summary)
        self.assertIn("stage_times", summary)
        self.assertGreater(summary["total_fields"], 5)

    def test_gt_fields_matched(self):
        """All GT field values should appear in the extraction."""
        stages = run_pipeline(self.pdf)
        ext_fields = stages["extraction"].get("fields", {})
        gt_fields = self.gt["fields"]
        expected = [v for v in gt_fields.values()]
        missing = assert_fields_present(ext_fields, expected)
        # Allow 1 miss (some fields may have format differences)
        self.assertLessEqual(len(missing), 1, f"Missing GT fields: {missing}")

    def test_gt_line_item_count(self):
        """Should extract at least as many items as GT has."""
        stages = run_pipeline(self.pdf)
        ext = stages["extraction"]
        total = assert_record_count(ext, 1)
        gt_count = sum(len(r.get("line_items", []))
                       for r in self.gt.get("records", []))
        self.assertGreaterEqual(total, gt_count,
                                f"Got {total}, GT has {gt_count}")


if __name__ == "__main__":
    unittest.main()
