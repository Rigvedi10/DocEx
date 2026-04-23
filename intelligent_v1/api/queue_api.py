"""
queue_api.py — Screen 2: Review Queue API.

Provides a prioritized queue of pending review jobs sorted by SLA deadline.
Supports filtering, stats polling, and quick-approve for high-confidence jobs.

Mounted at /api/queue in main.py.
"""

from datetime import datetime
from typing import Optional

from fastapi import APIRouter, HTTPException, Query

from ..general_pipeline.models import (
    ReviewStatus, ReviewJobSummary, QueueStats, ErrorResponse,
)
from ..general_pipeline.store import job_store, profile_store
from ..layout.promotion import promote_profile
from ..logger.trace import trace

router = APIRouter(prefix="/api/queue", tags=["Screen 2 — Review Queue"])

# Configurable threshold for quick-approve
QUICK_APPROVE_THRESHOLD = 0.85


@trace
def _avg_confidence(job) -> float:
    """Mean confidence across all AI mappings on a job."""
    if not job.ai_mappings:
        return 0.0
    return sum(m.confidence_threshold for m in job.ai_mappings) / len(job.ai_mappings)


@trace
def _compute_badges(job) -> list[str]:
    """Compute server-side badges for a job.

    - 'layout_changed': party known but doc fingerprint is new
    - 'new_party':      party_id is None
    - 'low_confidence':  avg confidence < 0.60
    """
    badges = []

    if job.party_id is None:
        badges.append("new_party")
    else:
        profile = profile_store.get(job.party_id)
        if profile:
            # Check if this document's fingerprint is recognized
            doc_fp = job.document_id  # use document_id as fingerprint proxy
            if doc_fp not in profile.document_fingerprints:
                badges.append("layout_changed")

    if _avg_confidence(job) < 0.60:
        badges.append("low_confidence")

    return badges


@trace
def _job_to_summary(job) -> ReviewJobSummary:
    """Convert a ReviewJob to a ReviewJobSummary with computed fields."""
    now = datetime.now()
    remaining = (job.sla_deadline - now).total_seconds()
    badges = _compute_badges(job)
    # Merge computed badges with any pre-existing ones
    all_badges = list(set(job.badges + badges))

    return ReviewJobSummary(
        job_id=job.job_id,
        party_id=job.party_id,
        document_id=job.document_id,
        status=job.status,
        badges=all_badges,
        sla_deadline=job.sla_deadline,
        received_at=job.received_at,
        time_remaining_seconds=max(0, int(remaining)),
        avg_confidence=round(_avg_confidence(job), 4),
        is_overdue=remaining < 0,
    )


@router.get("", response_model=list[ReviewJobSummary])
@trace
def list_queue(
    status: ReviewStatus = Query(default=ReviewStatus.PENDING,
                                  description="Filter by status"),
    party_id: Optional[str] = Query(default=None,
                                     description="Filter by party"),
):
    """Screen 2 — List review jobs sorted by SLA deadline (most urgent first).

    Each item includes computed fields:
      - time_remaining_seconds: seconds until SLA deadline
      - avg_confidence: mean confidence across all AI mappings
      - is_overdue: whether the SLA has passed
      - badges: server-computed tags (layout_changed, new_party, low_confidence)
    """
    jobs = job_store.list(status=status, party_id=party_id)
    return [_job_to_summary(j) for j in jobs]


@router.get("/stats", response_model=QueueStats)
@trace
def queue_stats():
    """Screen 2 — Dashboard header stats for the review queue.

    Returns pending count, overdue count, and average SLA remaining.
    Used by polling widgets to show queue health at a glance.
    """
    now = datetime.now()
    pending = job_store.list(status=ReviewStatus.PENDING)
    overdue = [j for j in pending if j.sla_deadline < now]

    remaining = [(j.sla_deadline - now).total_seconds() for j in pending]
    avg_remaining = sum(remaining) / len(remaining) if remaining else 0.0

    return QueueStats(
        pending=len(pending),
        overdue=len(overdue),
        avg_sla_remaining_seconds=round(avg_remaining, 1),
    )


@router.post("/{job_id}/quick-approve")
@trace
def quick_approve(job_id: str):
    """Screen 2 — Quick-approve a job without opening Screen 1.

    Only allowed when the average AI confidence is >= the configurable
    threshold (default 0.85). Accepts all AI mappings and promotes them
    to the party's profile using the same logic as Screen 1 submit.

    Returns 403 if confidence is below threshold.
    Returns 404 if job not found.
    """
    job = job_store.get(job_id)
    if not job:
        raise HTTPException(404, detail=f"Job not found: {job_id}")

    if job.status != ReviewStatus.PENDING:
        raise HTTPException(
            400,
            detail=f"Job already {job.status.value}",
        )

    avg = _avg_confidence(job)
    if avg < QUICK_APPROVE_THRESHOLD:
        raise HTTPException(
            403,
            detail=(f"Average confidence {avg:.2f} is below threshold "
                    f"{QUICK_APPROVE_THRESHOLD}. Open Screen 1 for manual review."),
        )

    # Accept all AI mappings and promote to profile
    job.status = ReviewStatus.APPROVED
    job_store.put(job)

    profile = None
    if job.party_id and job.ai_mappings:
        profile = promote_profile(
            party_id=job.party_id,
            approved_mappings=job.ai_mappings,
            document_fingerprint=job.document_id,
        )

    return {
        "status": "approved",
        "job_id": job_id,
        "avg_confidence": round(avg, 4),
        "profile_updated": profile is not None,
    }
