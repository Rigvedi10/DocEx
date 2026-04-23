"""
store.py — Singleton stores for review jobs and party/layout profiles.

ProfileStore persists LayoutProfile objects to disk as JSON files in
layout/profile_layouts/. Each file contains the full profile: anchor
mappings with bounding boxes, confidences, transforms, min_confidences, etc.

Files are named: {party_id}_{doc_info_type}_{file_type}.json
Loaded automatically on startup.
"""

import json
from datetime import datetime
from pathlib import Path
from typing import Optional

from .models import ReviewJob, ReviewStatus, PartyProfile, FieldMapping, LayoutProfile
from ..logger.trace import trace

PROFILE_DIR = Path(__file__).resolve().parent.parent / "layout" / "profile_layouts"


class JobStore:
    """In-memory store for ReviewJob objects, keyed by job_id."""

    @trace
    def __init__(self):
        self._jobs: dict[str, ReviewJob] = {}

    @trace
    def put(self, job: ReviewJob):
        self._jobs[job.job_id] = job

    @trace
    def get(self, job_id: str) -> Optional[ReviewJob]:
        return self._jobs.get(job_id)

    @trace
    def list(self, status: Optional[ReviewStatus] = None,
             party_id: Optional[str] = None) -> list[ReviewJob]:
        jobs = list(self._jobs.values())
        if status:
            jobs = [j for j in jobs if j.status == status]
        if party_id:
            jobs = [j for j in jobs if j.party_id == party_id]
        return sorted(jobs, key=lambda j: j.sla_deadline)

    @trace
    def update_status(self, job_id: str, status: ReviewStatus) -> bool:
        job = self._jobs.get(job_id)
        if not job:
            return False
        job.status = status
        return True

    @trace
    def count_by_status(self, status: ReviewStatus) -> int:
        return sum(1 for j in self._jobs.values() if j.status == status)

    @trace
    def clear(self):
        self._jobs.clear()


class ProfileStore:
    """Store for PartyProfile / LayoutProfile objects.

    LayoutProfile objects are persisted to layout/profile_layouts/ as JSON.
    Plain PartyProfile objects are in-memory only.
    On init, loads all .json files from the profile directory."""

    @trace
    def __init__(self):
        self._profiles: dict[str, PartyProfile] = {}
        self._load_from_disk()

    @trace
    def _load_from_disk(self):
        """Load all LayoutProfile JSON files from profile_layouts/."""
        PROFILE_DIR.mkdir(parents=True, exist_ok=True)
        for f in PROFILE_DIR.glob("*.json"):
            try:
                data = json.loads(f.read_text(encoding="utf-8"))
                # Only load files that have LayoutProfile structure
                if "profile_id" in data and "party_id" in data:
                    lp = LayoutProfile(**data)
                    self._profiles[lp.party_id] = lp
            except Exception:
                continue

    @trace
    def _save_to_disk(self, profile):
        """Persist a LayoutProfile to disk."""
        if not isinstance(profile, LayoutProfile):
            return
        PROFILE_DIR.mkdir(parents=True, exist_ok=True)
        slug = f"{profile.party_id}_{profile.doc_info_type or 'any'}_{profile.file_type or 'any'}"
        slug = slug.replace(" ", "_").lower()
        path = PROFILE_DIR / f"{slug}.json"
        path.write_text(profile.model_dump_json(indent=2), encoding="utf-8")

    @trace
    def put(self, profile: PartyProfile):
        """Store a profile in memory. If it's a LayoutProfile, also save to disk."""
        self._profiles[profile.party_id] = profile
        if isinstance(profile, LayoutProfile):
            self._save_to_disk(profile)

    @trace
    def get(self, party_id: str) -> Optional[PartyProfile]:
        return self._profiles.get(party_id)

    @trace
    def list(self) -> list[PartyProfile]:
        return list(self._profiles.values())

    @trace
    def delete(self, party_id: str) -> bool:
        if party_id in self._profiles:
            del self._profiles[party_id]
            return True
        return False

    @trace
    def clear(self):
        self._profiles.clear()


# ── Singleton instances ───────────────────────────────────────────────────────

job_store = JobStore()
profile_store = ProfileStore()
