"""
store.py — Singleton in-memory stores for review jobs and party profiles.

Both stores are dict-backed for simplicity. In production, swap for a
database-backed implementation with the same interface.
"""

from datetime import datetime
from typing import Optional

from .models import ReviewJob, ReviewStatus, PartyProfile, FieldMapping


class JobStore:
    """In-memory store for ReviewJob objects, keyed by job_id."""

    def __init__(self):
        self._jobs: dict[str, ReviewJob] = {}

    def put(self, job: ReviewJob):
        self._jobs[job.job_id] = job

    def get(self, job_id: str) -> Optional[ReviewJob]:
        return self._jobs.get(job_id)

    def list(self, status: Optional[ReviewStatus] = None,
             party_id: Optional[str] = None) -> list[ReviewJob]:
        jobs = list(self._jobs.values())
        if status:
            jobs = [j for j in jobs if j.status == status]
        if party_id:
            jobs = [j for j in jobs if j.party_id == party_id]
        return sorted(jobs, key=lambda j: j.sla_deadline)

    def update_status(self, job_id: str, status: ReviewStatus) -> bool:
        job = self._jobs.get(job_id)
        if not job:
            return False
        job.status = status
        return True

    def count_by_status(self, status: ReviewStatus) -> int:
        return sum(1 for j in self._jobs.values() if j.status == status)

    def clear(self):
        self._jobs.clear()


class ProfileStore:
    """In-memory store for PartyProfile objects, keyed by party_id."""

    def __init__(self):
        self._profiles: dict[str, PartyProfile] = {}

    def put(self, profile: PartyProfile):
        self._profiles[profile.party_id] = profile

    def get(self, party_id: str) -> Optional[PartyProfile]:
        return self._profiles.get(party_id)

    def list(self) -> list[PartyProfile]:
        return list(self._profiles.values())

    def delete(self, party_id: str) -> bool:
        if party_id in self._profiles:
            del self._profiles[party_id]
            return True
        return False

    def clear(self):
        self._profiles.clear()


# ── Singleton instances ───────────────────────────────────────────────────────

job_store = JobStore()
profile_store = ProfileStore()
