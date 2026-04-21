"""
test_transforms.py — Tests for each Transform type with sample inputs.
"""

import pytest
from intelligent_v1.general_pipeline.models import Transform
from intelligent_v1.general_pipeline.orchestrator import _apply_transform


class TestRegexCapture:
    def test_captures_group_0(self):
        t = Transform(type="regex_capture", source_key="x",
                      config={"pattern": r"INV-(\d+)", "group": 0})
        assert _apply_transform("INV-12345", t) == "INV-12345"

    def test_captures_group_1(self):
        t = Transform(type="regex_capture", source_key="x",
                      config={"pattern": r"INV-(\d+)", "group": 1})
        assert _apply_transform("INV-12345", t) == "12345"

    def test_no_match_returns_original(self):
        t = Transform(type="regex_capture", source_key="x",
                      config={"pattern": r"^NOPE$", "group": 0})
        assert _apply_transform("INV-12345", t) == "INV-12345"


class TestDateParse:
    def test_us_to_iso(self):
        t = Transform(type="date_parse", source_key="x",
                      config={"input_format": "%m/%d/%Y",
                              "output_format": "%Y-%m-%d"})
        assert _apply_transform("01/15/2026", t) == "2026-01-15"

    def test_iso_to_us(self):
        t = Transform(type="date_parse", source_key="x",
                      config={"input_format": "%Y-%m-%d",
                              "output_format": "%m/%d/%Y"})
        assert _apply_transform("2026-01-15", t) == "01/15/2026"

    def test_invalid_date_returns_original(self):
        t = Transform(type="date_parse", source_key="x",
                      config={"input_format": "%m/%d/%Y",
                              "output_format": "%Y-%m-%d"})
        assert _apply_transform("not-a-date", t) == "not-a-date"


class TestLookupTable:
    def test_lookup_hit(self):
        t = Transform(type="lookup_table", source_key="x",
                      config={"map": {"US": "United States", "CA": "Canada"}})
        assert _apply_transform("US", t) == "United States"

    def test_lookup_miss_returns_original(self):
        t = Transform(type="lookup_table", source_key="x",
                      config={"map": {"US": "United States"}})
        assert _apply_transform("UK", t) == "UK"


class TestArithmetic:
    def test_simple_multiply(self):
        t = Transform(type="arithmetic", source_key="x",
                      config={"expression": "value * 1.1"})
        result = float(_apply_transform("100", t))
        assert abs(result - 110.0) < 0.01

    def test_invalid_expression_returns_original(self):
        t = Transform(type="arithmetic", source_key="x",
                      config={"expression": "invalid syntax!!"})
        assert _apply_transform("100", t) == "100"


class TestSlice:
    def test_slice_first_10(self):
        t = Transform(type="slice", source_key="x",
                      config={"start": 0, "end": 10})
        assert _apply_transform("ABCDEFGHIJKLMNOP", t) == "ABCDEFGHIJ"

    def test_slice_from_3(self):
        t = Transform(type="slice", source_key="x",
                      config={"start": 3})
        assert _apply_transform("ABCDEFG", t) == "DEFG"

    def test_slice_empty(self):
        t = Transform(type="slice", source_key="x",
                      config={"start": 0, "end": 0})
        assert _apply_transform("ABC", t) == ""
