"""
unit_test3.py — Grainger pages 10-12: mid-document PO blocks.

Tests that block extraction works correctly in the middle of the document
where blocks inherit column headers from earlier pages.
"""
import unittest, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from unit_tests.helpers import *


class TestGraingerMidPages(unittest.TestCase):
    """Grainger pages 10-12: mid-document block continuity."""

    @classmethod
    def setUpClass(cls):
        cls.td = pdf_page_slice(find_doc("grainger.pdf"), 9, 12)

    def test_structure_detected(self):
        pages = [TokenPage(p) for p in self.td["pages"]]
        structure = analyze_structure(pages)
        self.assertIn(structure.doc_type, ("block_repeat", "flat"))

    def test_has_records(self):
        result = run_and_log(self.td, "grainger_mid")
        total = assert_record_count(result, 1)
        self.assertGreater(total, 0, "Should extract at least one data row")

    def test_words_present_on_each_page(self):
        for pg in self.td["pages"]:
            self.assertGreater(len(pg["words"]), 10,
                               f"Page {pg['page']} has too few words")

    def test_table_detection(self):
        """At least one page should have a detectable table header."""
        found = False
        for pg in self.td["pages"]:
            p = TokenPage(pg)
            ty = detect_table_start_y(p)
            if ty < p.image_h * 0.9:
                found = True
                break
        self.assertTrue(found, "No table header detected on any page")


if __name__ == "__main__":
    unittest.main()
