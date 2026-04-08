"""
unit_test1.py — Grainger page 1: header fields extraction.

Tests that the field extractor correctly pulls summary fields from
the Grainger summary bill's first page (account number, dates, totals).
"""
import unittest, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from unit_tests.helpers import *


class TestGraingerPage1Fields(unittest.TestCase):
    """Grainger page 1: header region with account info and summary amounts."""

    @classmethod
    def setUpClass(cls):
        cls.pdf = find_doc("grainger.pdf")
        cls.gt = load_gt("result_grainger.json")
        cls.td = pdf_page_slice(cls.pdf, 0, 1)  # page 1 only

    def test_tokenize_has_words(self):
        """Page 1 should have words and boxes."""
        pg = self.td["pages"][0]
        self.assertGreater(len(pg["words"]), 50)
        self.assertEqual(len(pg["words"]), len(pg["boxes"]))

    def test_classify_not_block_repeat_single_page(self):
        """A single page can't be block-repeat (needs >=2 pages for anchors)."""
        doc_type = classify_document(self.td)
        self.assertEqual(doc_type, "flat")

    def test_fields_extracted(self):
        """Key GT field values should appear in extracted fields."""
        pages = [TokenPage(p) for p in self.td["pages"]]
        fields = extract_all_fields(pages[0])
        expected = [
            self.gt["fields"]["account_number"],  # 804433613
            self.gt["fields"]["date_from"],        # 01/01/2026
            self.gt["fields"]["date_to"],          # 01/15/2026
        ]
        missing = assert_fields_present(fields, expected)
        self.assertEqual(missing, [], f"Missing fields: {missing}")

    def test_field_count_minimum(self):
        """Should extract at least 5 header fields from page 1."""
        pages = [TokenPage(p) for p in self.td["pages"]]
        fields = extract_all_fields(pages[0])
        self.assertGreaterEqual(len(fields), 5)

    def test_page_lines_readable(self):
        """page_lines should produce readable text from tokens."""
        lines = page_lines(self.td["pages"][0])
        text = " ".join(lines).upper()
        self.assertIn("ACCOUNT", text)


if __name__ == "__main__":
    unittest.main()
