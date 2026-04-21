"""
unit_test6.py — Cash pages 3-4: middle transactions.

Tests that the repeating page header is handled and middle-of-document
transaction rows are extracted correctly.
"""
import unittest, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from unit_tests.helpers import *


class TestCashPages3to4(unittest.TestCase):
    """Cash pages 3-4: mid-document transactions."""

    @classmethod
    def setUpClass(cls):
        cls.td = pdf_page_slice(find_doc("Cash 10.31.25.pdf"), 2, 4)

    def test_has_two_pages(self):
        self.assertEqual(len(self.td["pages"]), 2)

    def test_table_header_detected_per_page(self):
        """Each page should detect the column header row."""
        for pg in self.td["pages"]:
            p = TokenPage(pg)
            ty = detect_table_start_y(p)
            self.assertLess(ty, p.image_h * 0.9,
                            f"Page {pg['page']}: no table header found")

    def test_items_extracted(self):
        """Should extract transaction rows from both pages."""
        result = run_and_log(self.td, "cash_p3_4")
        total = assert_record_count(result, 2)
        self.assertGreaterEqual(total, 2)

    def test_dates_in_data(self):
        """Transaction rows should contain date-like values."""
        import re
        date_re = re.compile(r'^\d{1,2}/\d{1,2}/\d{4}$')
        result = run_and_log(self.td, "cash_p3_4")
        found_date = False
        for sec in result.get("records", []):
            for item in sec.get("line_items", []):
                if any(date_re.match(str(v)) for v in item.values()):
                    found_date = True
                    break
        self.assertTrue(found_date, "No dates found in transaction rows")


if __name__ == "__main__":
    unittest.main()
