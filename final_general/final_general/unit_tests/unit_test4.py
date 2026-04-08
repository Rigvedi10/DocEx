"""
unit_test4.py — Grainger pages 29-31: last PO blocks.

Tests extraction at the end of a block-repeat document where
the final blocks and totals appear.
"""
import unittest, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from unit_tests.helpers import *


class TestGraingerLastPages(unittest.TestCase):
    """Grainger pages 29-31: final blocks."""

    @classmethod
    def setUpClass(cls):
        cls.td = pdf_page_slice(find_doc("grainger.pdf"), 28, 31)

    def test_has_pages(self):
        self.assertEqual(len(self.td["pages"]), 3)

    def test_extraction_produces_records(self):
        result = run_and_log(self.td, "grainger_end")
        total = assert_record_count(result, 0)
        self.assertGreater(total, 0, "Final pages should still have data rows")

    def test_no_empty_pages(self):
        for pg in self.td["pages"]:
            self.assertGreater(len(pg["words"]), 5,
                               f"Page {pg['page']} appears empty")

    def test_amounts_present(self):
        """Final pages should contain dollar amounts."""
        import re
        amount_re = re.compile(r'^\$?[\d,]+\.\d{2}$')
        found = False
        for pg in self.td["pages"]:
            if any(amount_re.match(w) for w in pg["words"]):
                found = True
                break
        self.assertTrue(found, "No amounts found on final pages")


if __name__ == "__main__":
    unittest.main()
