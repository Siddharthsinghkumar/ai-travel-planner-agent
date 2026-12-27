"""Small, opt-in static origin for the Render single-process deployment."""

from __future__ import annotations

import mimetypes
import os
from pathlib import Path

from fastapi import HTTPException
from fastapi.responses import FileResponse


REPO_ROOT = Path(__file__).resolve().parents[1]
FRONTEND_DIST = REPO_ROOT / "frontend-levasion" / "dist"
SPA_ROUTES = frozenset({"/", "/planner", "/profile", "/checkout", "/account/verify", "/account/reset"})
PUBLIC_ROOT_FILES = frozenset({"/index.html", "/favicon.svg", "/icons.svg"})


def serve_frontend_enabled() -> bool:
    return os.getenv("SERVE_FRONTEND", "").strip().lower() in {"1", "true", "yes", "on"}


def validate_frontend_dist() -> Path:
    """Return the bundled build, failing clearly when Render is mispackaged."""

    root = FRONTEND_DIST.resolve()
    index = _safe_file(root, "/index.html") if root.is_dir() else None
    if index is None:
        raise RuntimeError(
            "SERVE_FRONTEND=1 requires the production frontend build at "
            f"{FRONTEND_DIST} (missing index.html)"
        )
    return root


def _safe_file(root: Path, request_path: str) -> Path | None:
    relative = request_path.lstrip("/")
    if not relative or "\\" in relative:
        return None
    parts = relative.split("/")
    if any(not part or part.startswith(".") for part in parts):
        return None
    # The Vite build's public surface is assets plus the two explicitly
    # referenced root icons.  Never expose arbitrary files copied into dist,
    # especially dotenv files or source maps.
    if not (relative.startswith("assets/") or f"/{relative}" in PUBLIC_ROOT_FILES):
        return None
    if relative.endswith(".map"):
        return None
    candidate = (root / relative).resolve()
    try:
        candidate.relative_to(root)
    except ValueError:
        return None
    return candidate if candidate.is_file() else None


def frontend_response(path: str, *, root: Path | None = None) -> FileResponse:
    root = (root or validate_frontend_dist()).resolve()
    requested = path if path.startswith("/") else f"/{path}"
    if requested in SPA_ROUTES:
        candidate = _safe_file(root, "/index.html")
        if candidate is None:
            raise HTTPException(status_code=404, detail="Not found")
    else:
        candidate = _safe_file(root, requested)
        if candidate is None:
            raise HTTPException(status_code=404, detail="Not found")

    response = FileResponse(candidate, media_type=mimetypes.guess_type(candidate.name)[0])
    if candidate.name == "index.html" or not requested.startswith("/assets/"):
        response.headers["Cache-Control"] = "no-cache"
    else:
        response.headers["Cache-Control"] = "public, max-age=31536000, immutable"
    return response
