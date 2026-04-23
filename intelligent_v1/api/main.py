"""
main.py — FastAPI application entrypoint.

Mounts all API routers:
  - api.py        → /extract, /review  (Screen 1 — Mapping Review)
  - queue_api.py  → /api/queue         (Screen 2 — Review Queue)
  - profile_api.py→ /api/profiles      (Screen 3 — Profile Builder)

Usage:
    uvicorn intelligent_v1.main:app --reload --port 8000
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

# Import the existing Screen 1 app to extract its routes
from .api import app as screen1_app
from .queue_api import router as queue_router
from .profile_api import router as profile_router
from .frontend_api import router as frontend_router
from .live_api import router as live_router
from ..logger.trace import trace

app = FastAPI(
    title="Intelligent Document Extraction Pipeline",
    version="5.0",
    description=(
        "Universal document extraction with human-in-the-loop review.\n\n"
        "**Screen 1** — Mapping Review: per-field accept/reject/edit\n"
        "**Screen 2** — Review Queue: SLA-sorted job list with quick-approve\n"
        "**Screen 3** — Profile Builder: CRUD for party layout profiles"
    ),
)
app.add_middleware(CORSMiddleware, allow_origins=["*"],
                   allow_methods=["*"], allow_headers=["*"])

# Mount Screen 1 routes (from existing api.py)
for route in screen1_app.routes:
    if hasattr(route, "path") and route.path not in ("/openapi.json", "/docs",
                                                      "/docs/oauth2-redirect",
                                                      "/redoc"):
        app.routes.append(route)

# Mount Screen 2 and 3 routers
app.include_router(queue_router)
app.include_router(profile_router)

# Frontend adapter endpoints — matches the React frontend's expected contract
app.include_router(frontend_router)

# Production live-service endpoint: POST a document, get canonical JSON
# back (or a pending-review session id when a field drops below the
# confidence threshold defined in live_api.py).
app.include_router(live_router)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("intelligent_v1.main:app", host="0.0.0.0", port=8000, reload=True)
