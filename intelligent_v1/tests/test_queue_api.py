"""
test_queue_api.py — Tests for Screen 2 (Review Queue) API.

Tests:
  - Queue listing with filters, sorting, computed fields
  - Badge computation (new_party, layout_changed, low_confidence)
  - Queue stats endpoint
  - Quick-approve happy path and rejection below threshold
"""

import pytest
from datetime import datetime, timedelta

from intelligent_v1.general_pipeline.store import job_store, profile_store
from intelligent_v1.general_pipeline.models import (
    ReviewJob, ReviewStatus, FieldMapping, MappingOrigin, PartyProfile,
)


class TestQueueList:
    def test_empty_queue(self, client):
        r = client.get("/api/queue")
        assert r.status_code == 200
        assert r.json() == []

    def test_lists_pending_jobs(self, client, sample_job):
        r = client.get("/api/queue")
        assert r.status_code == 200
        jobs = r.json()
        assert len(jobs) == 1
        assert jobs[0]["job_id"] == "test-job-001"
        assert jobs[0]["status"] == "pending"

    def test_computed_fields_present(self, client, sample_job):
        r = client.get("/api/queue")
        job = r.json()[0]
        assert "time_remaining_seconds" in job
        assert "avg_confidence" in job
        assert "is_overdue" in job
        assert job["time_remaining_seconds"] > 0
        assert job["is_overdue"] is False

    def test_overdue_detection(self, client, overdue_job):
        r = client.get("/api/queue")
        job = r.json()[0]
        assert job["is_overdue"] is True
        assert job["time_remaining_seconds"] == 0

    def test_avg_confidence_computed(self, client, sample_job):
        r = client.get("/api/queue")
        job = r.json()[0]
        # (0.95 + 0.90 + 0.70) / 3 = 0.85
        assert abs(job["avg_confidence"] - 0.85) < 0.01

    def test_filter_by_party(self, client, sample_job):
        r = client.get("/api/queue?party_id=acme_corp")
        assert len(r.json()) == 1
        r2 = client.get("/api/queue?party_id=unknown")
        assert len(r2.json()) == 0

    def test_filter_by_status(self, client, sample_job):
        r = client.get("/api/queue?status=approved")
        assert len(r.json()) == 0

    def test_sorted_by_sla(self, client, sample_job, overdue_job):
        r = client.get("/api/queue")
        jobs = r.json()
        assert len(jobs) == 2
        # Overdue job has earlier deadline → should be first
        assert jobs[0]["job_id"] == "test-job-overdue"


class TestBadges:
    def test_new_party_badge(self, client):
        job = ReviewJob(
            job_id="new-party-job", party_id=None, document_id="doc-1",
            status=ReviewStatus.PENDING,
            sla_deadline=datetime.now() + timedelta(hours=1),
        )
        job_store.put(job)
        r = client.get("/api/queue")
        assert "new_party" in r.json()[0]["badges"]

    def test_layout_changed_badge(self, client, sample_job, sample_profile):
        # sample_job has document_id="doc-fingerprint-abc" which IS in the profile
        r = client.get("/api/queue")
        assert "layout_changed" not in r.json()[0]["badges"]

        # New job with unknown fingerprint
        job2 = ReviewJob(
            job_id="layout-job", party_id="acme_corp",
            document_id="never-seen-before",
            status=ReviewStatus.PENDING,
            sla_deadline=datetime.now() + timedelta(hours=1),
        )
        job_store.put(job2)
        r2 = client.get("/api/queue")
        layout_job = next(j for j in r2.json() if j["job_id"] == "layout-job")
        assert "layout_changed" in layout_job["badges"]

    def test_low_confidence_badge(self, client, low_confidence_job):
        r = client.get("/api/queue")
        assert "low_confidence" in r.json()[0]["badges"]


class TestQueueStats:
    def test_empty_stats(self, client):
        r = client.get("/api/queue/stats")
        assert r.json() == {"pending": 0, "overdue": 0,
                             "avg_sla_remaining_seconds": 0.0}

    def test_stats_with_jobs(self, client, sample_job, overdue_job):
        r = client.get("/api/queue/stats")
        stats = r.json()
        assert stats["pending"] == 2
        assert stats["overdue"] == 1


class TestQuickApprove:
    def test_quick_approve_success(self, client, sample_job):
        # avg = 0.85, threshold = 0.85 → should pass
        r = client.post("/api/queue/test-job-001/quick-approve")
        assert r.status_code == 200
        assert r.json()["status"] == "approved"
        # Verify job status changed in store
        job = job_store.get("test-job-001")
        assert job.status == ReviewStatus.APPROVED

    def test_quick_approve_below_threshold(self, client, low_confidence_job):
        r = client.post("/api/queue/test-job-low/quick-approve")
        assert r.status_code == 403
        assert "below threshold" in r.json()["detail"]

    def test_quick_approve_not_found(self, client):
        r = client.post("/api/queue/nonexistent/quick-approve")
        assert r.status_code == 404

    def test_quick_approve_already_approved(self, client, sample_job):
        client.post("/api/queue/test-job-001/quick-approve")
        r = client.post("/api/queue/test-job-001/quick-approve")
        assert r.status_code == 400

    def test_quick_approve_creates_profile(self, client, sample_job):
        client.post("/api/queue/test-job-001/quick-approve")
        profile = profile_store.get("acme_corp")
        assert profile is not None
        assert len(profile.mappings) == 3
