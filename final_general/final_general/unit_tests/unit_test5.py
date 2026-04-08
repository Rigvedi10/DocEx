"""
unit_test5.py — Cash pages 1-2: header fields + first transactions.

Tests that the generic flat extractor handles the bank statement
header region and extracts transaction rows from the table.
"""
import unittest, re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from unit_tests.helpers import *


class TestCashPages1to2(unittest.TestCase):
    """Cash pages 1-2: header + first transactions."""

    @classmethod
    def setUpClass(cls):
        cls.td = pdf_page_slice(find_doc("Cash 10.31.25.pdf"), 0, 2)
        cls.gt = load_gt("cash.json")

    def test_classify_as_flat(self):
        """Bank statements are handled as flat documents (no hardcoded type)."""
        self.assertEqual(classify_document(self.td), "flat")

    def test_header_fields_found(self):
        """At least country and period dates should be in extracted fields."""
        pages = [TokenPage(p) for p in self.td["pages"]]
        fields = {}
        for p in pages:
            fields.update(extract_all_fields(p))
        hdr = self.gt["statement_header"]
        # These are reliably extracted via colon-label or gap-split
        expected = [hdr["country"], hdr["statement_period"]["from"]]
        missing = assert_fields_present(fields, expected)
        self.assertEqual(missing, [], f"Missing: {missing}")

    def test_table_detected_correctly(self):
        """Table header should NOT be 'Account name IGLOO...' (that's a field row)."""
        p = TokenPage(self.td["pages"][0])
        ty = detect_table_start_y(p)
        toks = p.tokens_at_y(ty, tol=20)
        header_text = " ".join(w for _, w, _ in toks).upper()
        self.assertNotIn("IGLOO", header_text)
        self.assertNotIn("LOCKBOX", header_text)

    def test_transactions_extracted(self):
        """Should extract at least 3 transaction rows from pages 1-2."""
        result = run_and_log(self.td, "cash_p1_2")
        total = assert_record_count(result, 3)
        self.assertGreaterEqual(total, 3)

    def test_transaction_amounts_present(self):
        """Known amounts from GT should appear in extracted items."""
        result = run_and_log(self.td, "cash_p1_2")
        all_vals = set()
        for sec in result.get("records", []):
            if isinstance(sec, dict):
                for item in sec.get("line_items", []):
                    for v in item.values():
                        all_vals.add(norm(str(v)))
        # First transaction: 263,506.90
        self.assertIn("263506.90", all_vals)


if __name__ == "__main__":
    unittest.main()
