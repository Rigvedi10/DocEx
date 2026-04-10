"""
test_profile_api.py — Tests for Screen 3 (Profile Builder) API.

Tests:
  - Profile listing and retrieval
  - Mapping CRUD (add, patch, delete, replace)
  - Human-origin protection (no AI downgrade)
  - Promote logic (merge rules)
  - Clone functionality
"""

import pytest
from intelligent_v1.general_pipeline.store import profile_store
from intelligent_v1.general_pipeline.models import (
    PartyProfile, FieldMapping, MappingOrigin,
)


class TestProfileList:
    def test_empty_list(self, client):
        r = client.get("/api/profiles")
        assert r.status_code == 200
        assert r.json() == []

    def test_lists_profiles(self, client, sample_profile):
        r = client.get("/api/profiles")
        profiles = r.json()
        assert len(profiles) == 1
        assert profiles[0]["party_id"] == "acme_corp"
        assert profiles[0]["mapping_count"] == 2
        assert profiles[0]["ai_count"] == 1
        assert profiles[0]["human_count"] == 1


class TestProfileGet:
    def test_get_profile(self, client, sample_profile):
        r = client.get("/api/profiles/acme_corp")
        assert r.status_code == 200
        assert r.json()["party_id"] == "acme_corp"
        assert len(r.json()["mappings"]) == 2

    def test_get_not_found(self, client):
        r = client.get("/api/profiles/unknown")
        assert r.status_code == 404


class TestAddMapping:
    def test_add_human_mapping(self, client, sample_profile):
        r = client.post("/api/profiles/acme_corp/mappings", json={
            "source_key": "new_field",
            "canonical_key": "new_canonical",
            "confidence_threshold": 0.99,
        })
        assert r.status_code == 201
        assert r.json()["origin"] == "human"
        assert r.json()["source_key"] == "new_field"

    def test_add_duplicate_returns_409(self, client, sample_profile):
        r = client.post("/api/profiles/acme_corp/mappings", json={
            "source_key": "inv_num",  # already exists
            "canonical_key": "invoice_number",
        })
        assert r.status_code == 409

    def test_add_to_new_party_creates_profile(self, client):
        r = client.post("/api/profiles/brand_new/mappings", json={
            "source_key": "f1",
            "canonical_key": "field_1",
        })
        assert r.status_code == 201
        assert profile_store.get("brand_new") is not None


class TestPatchMapping:
    def test_patch_canonical_key(self, client, sample_profile):
        r = client.patch("/api/profiles/acme_corp/mappings/inv_num", json={
            "canonical_key": "invoice_id",
        })
        assert r.status_code == 200
        assert r.json()["canonical_key"] == "invoice_id"
        # Origin should be unchanged
        assert r.json()["origin"] == "ai"

    def test_patch_not_found(self, client, sample_profile):
        r = client.patch("/api/profiles/acme_corp/mappings/nope", json={
            "canonical_key": "x",
        })
        assert r.status_code == 404

    def test_patch_profile_not_found(self, client):
        r = client.patch("/api/profiles/unknown/mappings/x", json={
            "canonical_key": "y",
        })
        assert r.status_code == 404


class TestDeleteMapping:
    def test_delete_mapping(self, client, sample_profile):
        r = client.delete("/api/profiles/acme_corp/mappings/inv_num")
        assert r.status_code == 204
        profile = profile_store.get("acme_corp")
        assert len(profile.mappings) == 1

    def test_delete_not_found(self, client, sample_profile):
        r = client.delete("/api/profiles/acme_corp/mappings/nope")
        assert r.status_code == 404


class TestReplaceMappings:
    def test_replace_all(self, client, sample_profile):
        r = client.put("/api/profiles/acme_corp/mappings", json=[
            {"source_key": "a", "canonical_key": "b",
             "confidence_threshold": 0.8, "origin": "ai"},
        ])
        assert r.status_code == 200
        assert len(r.json()["mappings"]) == 1

    def test_replace_rejects_human_downgrade(self, client, sample_profile):
        # "vendor" is origin=HUMAN — cannot downgrade to AI
        r = client.put("/api/profiles/acme_corp/mappings", json=[
            {"source_key": "vendor", "canonical_key": "vendor_name",
             "confidence_threshold": 0.8, "origin": "ai"},
        ])
        assert r.status_code == 409
        assert "HUMAN to AI" in r.json()["detail"]


class TestPromote:
    def test_promote_new_profile(self, client):
        r = client.post("/api/profiles/new_party/promote", json={
            "approved_mappings": [
                {"source_key": "f1", "canonical_key": "field_1",
                 "confidence_threshold": 0.9, "origin": "ai"},
            ],
        })
        assert r.status_code == 200
        assert r.json()["party_id"] == "new_party"
        assert len(r.json()["mappings"]) == 1

    def test_promote_skips_human_mappings(self, client, sample_profile):
        # "vendor" is HUMAN — promote should NOT overwrite it
        r = client.post("/api/profiles/acme_corp/promote", json={
            "approved_mappings": [
                {"source_key": "vendor", "canonical_key": "CHANGED",
                 "confidence_threshold": 0.5, "origin": "ai"},
            ],
        })
        assert r.status_code == 200
        vendor = next(m for m in r.json()["mappings"]
                      if m["source_key"] == "vendor")
        assert vendor["canonical_key"] == "vendor_name"  # unchanged
        assert vendor["origin"] == "human"

    def test_promote_updates_ai_mappings(self, client, sample_profile):
        r = client.post("/api/profiles/acme_corp/promote", json={
            "approved_mappings": [
                {"source_key": "inv_num", "canonical_key": "invoice_id",
                 "confidence_threshold": 0.99, "origin": "ai"},
            ],
        })
        inv = next(m for m in r.json()["mappings"]
                   if m["source_key"] == "inv_num")
        assert inv["canonical_key"] == "invoice_id"
        assert inv["confidence_threshold"] == 0.99


class TestClone:
    def test_clone_profile(self, client, sample_profile):
        r = client.post("/api/profiles/acme_corp/clone/acme_v2")
        assert r.status_code == 201
        assert r.json()["party_id"] == "acme_v2"
        # All cloned mappings should be AI origin
        for m in r.json()["mappings"]:
            assert m["origin"] == "ai"

    def test_clone_source_not_found(self, client):
        r = client.post("/api/profiles/nope/clone/new")
        assert r.status_code == 404

    def test_clone_target_exists(self, client, sample_profile):
        # Create target first
        profile_store.put(PartyProfile(party_id="existing"))
        r = client.post("/api/profiles/acme_corp/clone/existing")
        assert r.status_code == 409
