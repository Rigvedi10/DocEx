# intelligent_v1 — Document extraction pipeline.
#
# Subpackages:
#   general_pipeline/  — Core stages 1-8
#   validation/        — Stage 7.5 validation subsystem
#   schema/            — Canonical schema definitions + storage
#   layout/            — Profile resolution, building, promotion
#   api/               — FastAPI endpoints (Screens 1-3 + validation)
#
# Backward-compatible re-exports so existing imports still work:

from .general_pipeline.models import *
from .general_pipeline.store import job_store, profile_store
from .general_pipeline.event_bus import event_bus
from .general_pipeline.tokenizer import detect_file_type, pdf_to_tokens, page_lines
from .general_pipeline.classifier import classify_document, TokenPage
from .general_pipeline.orchestrator import run_pipeline, run_up_to_stage, STAGES
from .general_pipeline.human_review import (
    create_session, get_session, list_sessions, update_field,
    bulk_accept, approve_session, reject_session, get_final_extraction,
)
from .general_pipeline.llm_phases import Tokens, make_client
from .schema.schema import CanonicalSchema, CanonicalField, schema_store
from .layout.profile_resolver import resolve_profile, ResolutionStrategy
from .layout.profile_builder import map_to_schema, build_profile_from_review
from .layout.promotion import promote_profile
from .validation.rule_registry import rule_registry, hook_registry
