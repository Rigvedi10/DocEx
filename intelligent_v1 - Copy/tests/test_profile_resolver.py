"""
test_profile_resolver.py — 8 tests covering all 4 resolution levels + edge cases.
"""

import pytest
from intelligent_v1.layout.profile_resolver import resolve_profile, ResolutionStrategy
from intelligent_v1.general_pipeline.models import LayoutProfile
from intelligent_v1.general_pipeline.store import ProfileStore


@pytest.fixture
def store():
    """Fresh ProfileStore with known profiles for testing."""
    s = ProfileStore()
    s.put(LayoutProfile(party_id="acme_corp", profile_id="acme_v1",
                         doc_info_type="INVOICE"))
    s.put(LayoutProfile(party_id="beta_inc", profile_id="beta_v1",
                         doc_info_type="PO"))
    s.put(LayoutProfile(party_id="_default", profile_id="default_inv",
                         doc_info_type="INVOICE"))
    return s


class TestExactMatch:
    def test_party_and_doctype_match(self, store):
        """Level 1: party_id + doc_info_type match."""
        r = resolve_profile("acme_corp", "INVOICE", store)
        assert r.strategy == ResolutionStrategy.EXACT_MATCH
        assert r.profile.party_id == "acme_corp"
        assert r.confidence_penalty == 0.0

    def test_party_match_different_doctype(self, store):
        """Level 2: party matches but doc_info_type doesn't → PARTY_DOCTYPE."""
        r = resolve_profile("acme_corp", "STATEMENT", store)
        assert r.strategy == ResolutionStrategy.PARTY_DOCTYPE
        assert r.profile.party_id == "acme_corp"


class TestPartyDoctype:
    def test_party_only_no_doctype(self, store):
        """Level 2: party_id matches, doc_info_type is None."""
        r = resolve_profile("beta_inc", None, store)
        assert r.strategy == ResolutionStrategy.PARTY_DOCTYPE
        assert r.profile.party_id == "beta_inc"
        assert r.confidence_penalty == 0.0


class TestDoctypeDefault:
    def test_no_party_but_doctype_matches_default(self, store):
        """Level 3: unknown party, _default profile for doc_info_type exists."""
        r = resolve_profile(None, "INVOICE", store)
        assert r.strategy == ResolutionStrategy.DOCTYPE_DEFAULT
        assert r.profile.party_id == "_default"
        assert r.confidence_penalty == 0.0

    def test_unknown_party_no_doctype(self, store):
        """Unknown party + no doc_info_type → AI fallback."""
        r = resolve_profile("unknown_corp", None, store)
        assert r.strategy == ResolutionStrategy.AI_FALLBACK
        assert r.profile is None


class TestAIFallback:
    def test_both_none(self, store):
        """Both party_id and doc_info_type are None → AI fallback."""
        r = resolve_profile(None, None, store)
        assert r.strategy == ResolutionStrategy.AI_FALLBACK
        assert r.profile is None
        assert r.confidence_penalty == 0.20

    def test_unknown_party_unknown_doctype_no_default(self):
        """No matching profile at all."""
        s = ProfileStore()
        s.put(LayoutProfile(party_id="acme_corp", profile_id="acme_v1",
                             doc_info_type="INVOICE"))
        r = resolve_profile("totally_unknown", "WEIRD", s)
        assert r.strategy == ResolutionStrategy.AI_FALLBACK
        assert r.confidence_penalty == 0.20

    def test_empty_store(self):
        """Empty store always falls back."""
        empty = ProfileStore()
        r = resolve_profile("any", "any", empty)
        assert r.strategy == ResolutionStrategy.AI_FALLBACK
        assert r.profile is None
        assert r.confidence_penalty == 0.20
