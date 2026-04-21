"""
unit_test8.py — GP page 1: invoice header + first line items.

Tests field extraction and table detection on the first page of
the GP commercial invoice (flat document).
"""
import unittest, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from unit_tests.helpers import *


class TestGPPage1(unittest.TestCase):
    """GP.xlsx.pdf page 1: header fields and table start."""

    @classmethod
    def setUpClass(cls):
        cls.td = pdf_page_slice(find_doc("GP.xlsx.pdf"), 0, 1)
        cls.gt = load_gt("result_gp.json")

    def test_classify_flat(self):
        self.assertEqual(classify_document(self.td), "flat")

    def test_header_fields(self):
        """Key GP header values should be extracted."""
        pages = [TokenPage(p) for p in self.td["pages"]]
        fields = extract_all_fields(pages[0])
        gt_f = self.gt["fields"]
        expected = [gt_f["payment_term"], gt_f["term_of_sale"],
                    gt_f["country_of_origin"]]
        missing = assert_fields_present(fields, expected)
        self.assertEqual(missing, [], f"Missing: {missing}")

    def test_table_detected(self):
        """Table header row should be found (PO # / Item # / Description...)."""
        p = TokenPage(self.td["pages"][0])
        ty = detect_table_start_y(p)
        toks = p.tokens_at_y(ty, tol=20)
        header = " ".join(w for _, w, _ in toks).upper()
        self.assertIn("ITEM", header)

    def test_line_items_on_page1(self):
        """Page 1 should have at least 10 line items."""
        p = TokenPage(self.td["pages"][0])
        ty = detect_table_start_y(p)
        items = extract_line_items_table(p, ty)
        self.assertGreaterEqual(len(items), 10)

    def test_items_have_po_numbers(self):
        """Extracted items should contain 6-digit PO numbers."""
        p = TokenPage(self.td["pages"][0])
        ty = detect_table_start_y(p)
        items = extract_line_items_table(p, ty)
        import re
        has_po = any(re.search(r'\b46\d{4}\b', str(v))
                     for item in items for v in item.values())
        self.assertTrue(has_po, "No PO numbers found in items")


if __name__ == "__main__":
    unittest.main()
