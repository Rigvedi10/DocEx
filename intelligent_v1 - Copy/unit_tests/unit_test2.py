"""
unit_test2.py — Grainger pages 2-4: first PO blocks.

Tests block-repeat structure detection and extraction on the opening
data pages of the Grainger summary bill.
"""
import unittest, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from unit_tests.helpers import *


class TestGraingerPages2to4(unittest.TestCase):
    """Grainger pages 2-4: first PO block boundaries + data rows."""

    @classmethod
    def setUpClass(cls):
        cls.pdf = find_doc("grainger.pdf")
        cls.gt = load_gt("result_grainger.json")
        cls.td = pdf_page_slice(cls.pdf, 1, 4)  # pages 2-4

    def test_has_three_pages(self):
        self.assertEqual(len(self.td["pages"]), 3)

    def test_classify_structure(self):
        """3 pages of PO blocks should be detected as block_repeat."""
        pages = [TokenPage(p) for p in self.td["pages"]]
        structure = analyze_structure(pages)
        self.assertEqual(structure.doc_type, "block_repeat")
        self.assertGreater(structure.block_count, 0)

    def test_blocks_extracted(self):
        """Should extract at least 2 PO blocks from 3 pages."""
        result = run_and_log(self.td, "grainger_p2_4")
        block_count = len(result.get("records", []))
        self.assertGreaterEqual(block_count, 2)

    def test_blocks_have_sections(self):
        """Each block should have section_1 or section_2 data."""
        result = run_and_log(self.td, "grainger_p2_4")
        for rec in result.get("records", []):
            has_data = ("section_1" in rec or "section_2" in rec
                        or "block_fields" in rec)
            self.assertTrue(has_data, f"Block {rec.get('block_id')} has no data")

    def test_block_ids_are_numbers(self):
        """Block IDs should be PO numbers (numeric strings)."""
        result = run_and_log(self.td, "grainger_p2_4")
        for rec in result.get("records", []):
            bid = rec.get("block_id", "")
            self.assertTrue(bid.isdigit(), f"Block ID {bid!r} is not numeric")


if __name__ == "__main__":
    unittest.main()
