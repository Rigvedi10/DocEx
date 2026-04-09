"""
unit_test7.py — Cash pages 5-6: last transactions + closing balance.

Tests that late-page transactions with continuation details from
previous pages are still correctly extracted.
"""
import unittest, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from unit_tests.helpers import *


class TestCashPages5to6(unittest.TestCase):
    """Cash pages 5-6: final statement pages."""

    @classmethod
    def setUpClass(cls):
        cls.td = pdf_page_slice(find_doc("Cash 10.31.25.pdf"), 4, 6)
        cls.gt = load_gt("cash.json")

    def test_items_extracted(self):
        """Should extract transactions from the final statement pages."""
        result = run_and_log(self.td, "cash_p5_6")
        total = assert_record_count(result, 1)
        self.assertGreater(total, 0)

    def test_closing_balance_visible(self):
        """The closing balance line should be present in the raw text."""
        all_text = ""
        for pg in self.td["pages"]:
            all_text += " ".join(pg["words"]) + " "
        self.assertIn("199,773.07", all_text)

    def test_known_amounts_present(self):
        """Specific GT amounts from pages 5-6 should be in extracted data."""
        result = run_and_log(self.td, "cash_p5_6")
        all_vals = set()
        for sec in result.get("records", []):
            if isinstance(sec, dict):
                for item in sec.get("line_items", []):
                    for v in item.values():
                        all_vals.add(norm(str(v)))
        # 13,858.25 (MELLON LOCKBOX #500574) is on page 5
        self.assertIn("13858.25", all_vals)


if __name__ == "__main__":
    unittest.main()
