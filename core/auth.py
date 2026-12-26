"""Minimal authenticated-principal seam for protected API surfaces.

This module intentionally provides a small, pluggable dependency layer:
- one canonical principal object
- one canonical required-auth dependency
- one optional-auth dependency (for mixed public/protected endpoints)
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import secrets
from typing import Dict, Optional
from urllib.parse import urlsplit

from fastapi import HTTPException, Request, Security, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel

from core.env_config import get_env_bool, get_env_str
from core.config import TESTING

logger = logging.getLogger(__name__)

_bearer = HTTPBearer(auto_error=False)

_auth_banner_emitted = False


def _ensure_auth_banner() -> None:
    global _auth_banner_emitted
    if _auth_banner_emitted:
        return
    _auth_banner_emitted = True
    if not TESTING:
        if get_env_bool("AUTH_DISABLE", False):
            logger.critical("AUTH_DISABLE set but TESTING is OFF — AUTH_DISABLE ignored outside TESTING=1")
        if get_env_bool("AUTH_DISABLE_ADMIN", False):
            logger.critical("AUTH_DISABLE_ADMIN set but TESTING is OFF — AUTH_DISABLE_ADMIN ignored outside TESTING=1")


def _is_auth_disabled(testing_only: bool = True) -> bool:
    if testing_only and not TESTING:
        _ensure_auth_banner()
        return False
    return get_env_bool("AUTH_DISABLE", False)


class AuthenticatedPrincipal(BaseModel):
    principal_id: str
    auth_source: str = "static_bearer"


class OptionalPrincipalDiagnostics(BaseModel):
    principal: Optional[AuthenticatedPrincipal] = None
    token_present: bool = False
    token_valid: bool = False
    auth_rejected: bool = False
    auth_error: Optional[str] = None
    auth_error_message: Optional[str] = None


def _unauthorized(detail: str = "Authentication required.") -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail=detail,
        headers={"WWW-Authenticate": "Bearer"},
    )


def _tokens_from_json(raw: str) -> Dict[str, str]:
    try:
        data = json.loads(raw)
    except Exception:
        return {}
    if not isinstance(data, dict):
        return {}
    mapping: Dict[str, str] = {}
    ambiguous_tokens: set[str] = set()
    for principal_id, token in data.items():
        p = str(principal_id or "").strip()
        t = str(token or "").strip()
        if not p or not t or t in ambiguous_tokens:
            continue
        previous = mapping.get(t)
        if previous is not None and previous != p:
            mapping.pop(t, None)
            ambiguous_tokens.add(t)
            continue
        mapping[t] = p
    return mapping


def _tokens_from_csv(raw: str) -> Dict[str, str]:
    """Parse AUTH_BEARER_TOKENS as `principal_a:token_a,principal_b:token_b`."""
    mapping: Dict[str, str] = {}
    ambiguous_tokens: set[str] = set()
    for chunk in str(raw or "").split(","):
        item = chunk.strip()
        if not item:
            continue
        principal, sep, token = item.partition(":")
        if sep != ":":
            continue
        p = principal.strip()
        t = token.strip()
        # A colon is the CSV field separator; accepting one in the token
        # makes malformed entries ambiguous.  Duplicate token values for
        # different principals must fail closed rather than silently granting
        # whichever principal happened to appear last.
        if not p or not t or ":" in t or t in ambiguous_tokens:
            continue
        previous = mapping.get(t)
        if previous is not None and previous != p:
            mapping.pop(t, None)
            ambiguous_tokens.add(t)
            continue
        mapping[t] = p
    return mapping


def _merge_token_maps(*maps: Dict[str, str]) -> Dict[str, str]:
    """Merge configured token maps, removing cross-source ambiguities."""

    merged: Dict[str, str] = {}
    ambiguous_tokens: set[str] = set()
    for current in maps:
        for token, principal in current.items():
            if token in ambiguous_tokens:
                continue
            previous = merged.get(token)
            if previous is not None and previous != principal:
                merged.pop(token, None)
                ambiguous_tokens.add(token)
                continue
            merged[token] = principal
    return merged


def _token_to_principal() -> Dict[str, str]:
    # Preferred explicit mappings
    json_map = _tokens_from_json(get_env_str("AUTH_BEARER_TOKENS_JSON", "") or "")
    csv_map = _tokens_from_csv(get_env_str("AUTH_BEARER_TOKENS", "") or "")
    merged = _merge_token_maps(json_map, csv_map)

    # Minimal single-token fallback for local/dev hardening rollout
    single = (get_env_str("AUTH_TOKEN", "") or "").strip()
    if single:
        principal = (get_env_str("AUTH_DEFAULT_PRINCIPAL_ID", "default_principal") or "default_principal").strip()
        merged = _merge_token_maps(merged, {single: principal})
    return merged


def _resolve_principal_for_token(token: str) -> Optional[str]:
    token_value = str(token or "").strip()
    if not token_value:
        return None
    for known_token, principal_id in _token_to_principal().items():
        if secrets.compare_digest(token_value, known_token):
            return principal_id
    return None


def _normalized_origin(raw: str) -> Optional[str]:
    """Normalize a browser Origin without accepting credentials or paths."""
    value = str(raw or "").strip().rstrip("/")
    parsed = urlsplit(value)
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.hostname
        or parsed.username
        or parsed.password
        or parsed.path not in {"", "/"}
        or parsed.query
        or parsed.fragment
    ):
        return None
    try:
        port = parsed.port
    except ValueError:
        return None
    host = parsed.hostname.lower()
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    return f"{parsed.scheme.lower()}://{host}{f':{port}' if port is not None else ''}"


def _account_csrf_origins(request: Request) -> set[str]:
    """Return origins allowed to mutate a cookie-authenticated account session."""
    allowed: set[str] = set()
    request_origin = _normalized_origin(f"{request.url.scheme}://{request.url.netloc}")
    if request_origin:
        allowed.add(request_origin)
    for env_name in ("ALLOWED_ORIGINS", "ACCOUNT_EMAIL_ORIGIN"):
        raw = get_env_str(env_name, "") or ""
        for candidate in raw.split(","):
            normalized = _normalized_origin(candidate)
            if normalized:
                allowed.add(normalized)
    return allowed


def enforce_account_csrf(request: Request, session: object) -> None:
    """Require same-origin, session-bound CSRF for cookie mutations."""
    if request.method.upper() in {"GET", "HEAD", "OPTIONS"}:
        return
    supplied = (request.headers.get("X-CSRF-Token") or "").strip()
    cookie_value = (request.cookies.get("levasion_csrf") or "").strip()
    origin = _normalized_origin(request.headers.get("Origin", ""))
    fetch_site = (request.headers.get("Sec-Fetch-Site") or "").strip().lower()
    session_hash = str(getattr(session, "csrf_hash", "") or "").strip()
    if (
        not supplied
        or not cookie_value
        or not origin
        or origin not in _account_csrf_origins(request)
        or fetch_site in {"cross-site", "cross-origin"}
        or not session_hash
        or not hmac.compare_digest(supplied, cookie_value)
        or not hmac.compare_digest(hashlib.sha256(supplied.encode("utf-8")).hexdigest(), session_hash)
    ):
        raise HTTPException(status_code=403, detail="CSRF validation failed")


def _extract_bearer_token(
    request: Request,
    credentials: Optional[HTTPAuthorizationCredentials],
) -> Optional[str]:
    auth_header = (request.headers.get("Authorization") or "").strip()
    if credentials is None:
        if auth_header:
            # Header was supplied but not parsed as valid bearer credentials.
            raise _unauthorized("Invalid authorization header.")
        return None
    token = (credentials.credentials or "").strip()
    if not token:
        raise _unauthorized("Missing bearer token.")
    return token


_TEST_PRINCIPAL = AuthenticatedPrincipal(principal_id="test-user", auth_source="test_bypass")


async def get_optional_principal(
    request: Request,
    credentials: Optional[HTTPAuthorizationCredentials] = Security(_bearer),
) -> Optional[AuthenticatedPrincipal]:
    # Allow auth bypass only when TESTING=1
    if _is_auth_disabled():
        return _TEST_PRINCIPAL
    diagnostics = await get_optional_principal_diagnostics(request, credentials)
    if diagnostics.principal is not None:
        return diagnostics.principal
    if diagnostics.auth_rejected:
        raise _unauthorized(diagnostics.auth_error_message or "Invalid authentication token.")
    return None


async def get_optional_principal_diagnostics(
    request: Request,
    credentials: Optional[HTTPAuthorizationCredentials] = Security(_bearer),
) -> OptionalPrincipalDiagnostics:
    auth_header = (request.headers.get("Authorization") or "").strip()
    if credentials is None:
        if auth_header:
            return OptionalPrincipalDiagnostics(
                principal=None,
                token_present=True,
                token_valid=False,
                auth_rejected=True,
                auth_error="invalid_authorization_header",
                auth_error_message="Invalid authorization header.",
            )
        return OptionalPrincipalDiagnostics()

    token = (credentials.credentials or "").strip()
    if not token:
        return OptionalPrincipalDiagnostics(
            principal=None,
            token_present=True,
            token_valid=False,
            auth_rejected=True,
            auth_error="missing_bearer_token",
            auth_error_message="Missing bearer token.",
        )

    principal_id = _resolve_principal_for_token(token)
    if not principal_id:
        return OptionalPrincipalDiagnostics(
            principal=None,
            token_present=True,
            token_valid=False,
            auth_rejected=True,
            auth_error="invalid_token",
            auth_error_message="Invalid authentication token.",
        )

    return OptionalPrincipalDiagnostics(
        principal=AuthenticatedPrincipal(principal_id=principal_id, auth_source="static_bearer"),
        token_present=True,
        token_valid=True,
        auth_rejected=False,
        auth_error=None,
        auth_error_message=None,
    )


async def get_current_principal(
    request: Request,
    principal: Optional[AuthenticatedPrincipal] = Security(get_optional_principal),
) -> AuthenticatedPrincipal:
    # Account cookies are intentionally scoped to saved member resources only.
    # They never unlock pilot search, booking, jobs, or other bearer surfaces.
    # Resolve them here (rather than broadening the generic bearer seam) so
    # existing dependency overrides and invite auth behavior remain intact.
    if request.url.path.startswith("/me/") and request.cookies.get("levasion_session"):
        from api.routes_account import get_account_principal

        return await get_account_principal(request)
    if principal is None:
        raise _unauthorized()
    return principal


async def get_search_principal(
    request: Request,
    credentials: Optional[HTTPAuthorizationCredentials] = Security(_bearer),
) -> Optional[AuthenticatedPrincipal]:
    """Resolve search auth, requiring an invite only for the pilot release gate.

    Keeping this separate from the generic optional dependency lets public/dev
    mode remain backwards compatible while making every planner route fail
    closed in the canonical pilot runtime.
    """
    diagnostics = await get_optional_principal_diagnostics(request, credentials)
    gate_enabled = get_env_bool("PILOT_RELEASE_GATE", default=False)
    # The pilot gate is an explicit auth contract even under TESTING=1; the
    # test-only bypass must not make a production-shaped gate porous.
    if _is_auth_disabled() and not gate_enabled:
        return _TEST_PRINCIPAL
    if diagnostics.principal is not None:
        return diagnostics.principal
    if not gate_enabled:
        if diagnostics.auth_rejected:
            raise _unauthorized(diagnostics.auth_error_message or "Invalid authentication token.")
        return None
    request.state.search_auth_error = "invalid_invite" if diagnostics.auth_rejected else "invite_required"
    return None


def enforce_search_principal(request: Request, principal: Optional[AuthenticatedPrincipal]) -> None:
    """Raise the pilot invite denial after FastAPI has validated the request body."""
    if not get_env_bool("PILOT_RELEASE_GATE", default=False) or principal is not None:
        return
    code = str(getattr(request.state, "search_auth_error", "invite_required"))
    if code == "invalid_invite":
        message = "That pilot invite is invalid or expired. Enter a valid invite to continue."
    else:
        code = "invite_required"
        message = "A pilot invite is required before searching."
    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail={"error": code, "message": message},
        headers={"WWW-Authenticate": "Bearer"},
    )
