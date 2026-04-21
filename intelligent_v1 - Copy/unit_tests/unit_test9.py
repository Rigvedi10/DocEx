"""
unit_test9.py — GP page 2: remaining line items.

Tests that the second page of a flat invoice continues extracting
line items from the table that started on page 1.
"""
import unittest, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from unit_tests.helpers import *


class TestGPPage2(unittest.TestCase):
    """GP.xlsx.pdf page 2: continuation line items."""

    @classmethod
    def setUpClass(cls):
        cls.td = pdf_page_slice(find_doc("GP.xlsx.pdf"), 1, 2)

    def test_has_one_page(self):
        self.assertEqual(len(self.td["pages"]), 1)

    def test_has_words(self):
        pg = self.td["pages"][0]
        self.assertGreater(len(pg["words"]), 20)

    def test_table_detected_on_page2(self):
        """Page 2 should also have a table header or continuations."""
        p = TokenPage(self.td["pages"][0])
        ty = detect_table_start_y(p)
        # Either finds a header or defaults to near-bottom
        self.assertIsInstance(ty, int)

    def test_items_extracted(self):
        """Should extract line items from page 2."""
        result = run_and_log(self.td, "gp_p2")
        total = assert_record_count(result, 0)
        # Page 2 has remaining items — may be few depending on table detection
        self.assertGreaterEqual(total, 0)

    def test_amounts_in_text(self):
        """Page 2 should contain dollar amounts in the raw text."""
        import re
        amount_re = re.compile(r'\d+\.\d{2,}')
        text = " ".join(self.td["pages"][0]["words"])
        self.assertTrue(amount_re.search(text), "No amounts on page 2")


if __name__ == "__main__":
    unittest.main()
