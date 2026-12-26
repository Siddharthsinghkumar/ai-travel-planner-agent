"""First-party account lifecycle with cookie sessions and capability tokens.

Pilot invite bearer tokens intentionally remain a separate auth plane. These
routes never turn an invite into an account session and account cookies never
unlock invite-gated search or booking endpoints.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import os
import re
import secrets
import threading
import uuid
from datetime import datetime, timedelta
from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from pydantic import BaseModel, ConfigDict, Field, field_validator
from agents.database import SessionLocal
from core.account_email import AccountEmailSender, EmailDeliveryDisabled
from core.account_models import Account, AccountSession, AccountToken
from core.auth import AuthenticatedPrincipal, enforce_account_csrf
from core.env_config import get_env_bool, get_env_int


SESSION_COOKIE = "levasion_session"
CSRF_COOKIE = "levasion_csrf"
TOKEN_PURPOSE_VERIFY = "verify"
TOKEN_PURPOSE_RESET = "reset"
SESSION_TTL_SECONDS = 60 * 60 * 24 * 7
TOKEN_TTL_SECONDS = 60 * 60
EMAIL_RE = re.compile(r"^[^\s@]+@[^\s@]+\.[^\s@]+$")
_rate_lock = threading.Lock()
_rate_windows: dict[str, list[float]] = {}


def _now() -> datetime:
    return datetime.utcnow()


def _hash_opaque(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _new_opaque() -> tuple[str, str]:
    token = secrets.token_urlsafe(32)
    return token, _hash_opaque(token)


def _password_hash(password: str) -> str:
    salt = os.urandom(16)
    digest = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=2**14, r=8, p=1, dklen=32)
    return "scrypt$16384$8$1${}${}".format(
        base64.urlsafe_b64encode(salt).decode("ascii").rstrip("="),
        base64.urlsafe_b64encode(digest).decode("ascii").rstrip("="),
    )


def _password_matches(password: str, encoded: str) -> bool:
    try:
        scheme, n, r, p, salt_text, digest_text = encoded.split("$", 5)
        if scheme != "scrypt":
            return False
        def padding(value: str) -> str:
            return value + "=" * (-len(value) % 4)
        salt = base64.urlsafe_b64decode(padding(salt_text))
        expected = base64.urlsafe_b64decode(padding(digest_text))
        actual = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=int(n), r=int(r), p=int(p), dklen=len(expected))
        return hmac.compare_digest(actual, expected)
    except (TypeError, ValueError, UnicodeError):
        return False


def _normalize_email(value: str) -> str:
    email = str(value or "").strip().casefold()
    if len(email) > 320 or not EMAIL_RE.fullmatch(email):
        raise ValueError("Enter a valid email address")
    return email


def _validate_password(value: str) -> str:
    password = str(value or "")
    if len(password) < 12 or len(password) > 256:
        raise ValueError("Password must be between 12 and 256 characters")
    return password


class SignupRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    email: str
    password: str

    @field_validator("email")
    @classmethod
    def email_value(cls, value: str) -> str:
        return _normalize_email(value)

    @field_validator("password")
    @classmethod
    def password_value(cls, value: str) -> str:
        return _validate_password(value)


class LoginRequest(SignupRequest):
    pass


class TokenRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    token: str = Field(min_length=20, max_length=512)


class ResetRequest(TokenRequest):
    password: str

    @field_validator("password")
    @classmethod
    def password_value(cls, value: str) -> str:
        return _validate_password(value)


class ForgotRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    email: str

    @field_validator("email")
    @classmethod
    def email_value(cls, value: str) -> str:
        return _normalize_email(value)


class ChangePasswordRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    current_password: str
    new_password: str

    @field_validator("new_password")
    @classmethod
    def password_value(cls, value: str) -> str:
        return _validate_password(value)


def _generic_recovery_response() -> dict[str, str]:
    return {"message": "If an account can receive mail, instructions will be sent shortly."}


def _rate_limit(key: str, *, limit: int, window: int) -> None:
    now = datetime.utcnow().timestamp()
    with _rate_lock:
        values = [stamp for stamp in _rate_windows.get(key, []) if stamp > now - window]
        if len(values) >= limit:
            _rate_windows[key] = values
            raise HTTPException(status_code=429, detail="Too many account attempts. Try again later.")
        values.append(now)
        _rate_windows[key] = values


def _attempt_limits(request: Request, email: str | None = None) -> None:
    limit = max(1, get_env_int("ACCOUNT_RATE_LIMIT_PER_WINDOW", 8))
    window = max(1, get_env_int("ACCOUNT_RATE_LIMIT_WINDOW_SECONDS", 900))
    client = request.client.host if request.client else "unknown"
    _rate_limit(f"ip:{client}", limit=limit, window=window)
    if email:
        _rate_limit(f"email:{email}", limit=limit, window=window)


def _token_attempt_limit(request: Request) -> None:
    client = request.client.host if request.client else "unknown"
    _rate_limit(
        f"token-ip:{client}",
        limit=max(1, get_env_int("ACCOUNT_TOKEN_RATE_LIMIT_PER_WINDOW", 12)),
        window=max(1, get_env_int("ACCOUNT_RATE_LIMIT_WINDOW_SECONDS", 900)),
    )


def _sender(request: Request) -> AccountEmailSender:
    configured = getattr(request.app.state, "account_email_sender", None)
    if configured is not None:
        return configured
    configured = AccountEmailSender()
    request.app.state.account_email_sender = configured
    return configured


def _session_cookie(response: Response, session_token: str, csrf_token: str, *, max_age: int) -> None:
    secure = get_env_bool("ACCOUNT_COOKIE_SECURE", False)
    response.set_cookie(SESSION_COOKIE, session_token, max_age=max_age, httponly=True, secure=secure, samesite="lax", path="/")
    response.set_cookie(CSRF_COOKIE, csrf_token, max_age=max_age, httponly=False, secure=secure, samesite="lax", path="/")


def _clear_cookies(response: Response) -> None:
    response.delete_cookie(SESSION_COOKIE, path="/")
    response.delete_cookie(CSRF_COOKIE, path="/")


def _csrf_check(request: Request, session: AccountSession) -> None:
    enforce_account_csrf(request, session)


def _load_session(request: Request) -> tuple[AccountSession, Account] | None:
    raw = request.cookies.get(SESSION_COOKIE, "").strip()
    if not raw:
        return None
    db = SessionLocal()
    try:
        session = db.query(AccountSession).filter(AccountSession.token_hash == _hash_opaque(raw)).first()
        if session is None or session.revoked_at is not None or session.expires_at <= _now():
            return None
        account = db.query(Account).filter(Account.id == session.account_id).first()
        if account is None:
            return None
        db.expunge(session)
        db.expunge(account)
        return session, account
    finally:
        db.close()


async def get_account_principal(request: Request) -> AuthenticatedPrincipal:
    loaded = _load_session(request)
    if loaded is None:
        raise HTTPException(status_code=401, detail="Authentication required.")
    session, account = loaded
    enforce_account_csrf(request, session)
    return AuthenticatedPrincipal(principal_id=account.id, auth_source="account_session")


def build_account_router() -> APIRouter:
    router = APIRouter(prefix="/auth", tags=["account"])

    @router.post("/signup", status_code=status.HTTP_202_ACCEPTED)
    def signup(payload: SignupRequest, request: Request):
        _attempt_limits(request, payload.email)
        sender = _sender(request)
        if not sender.enabled:
            raise HTTPException(status_code=503, detail="Account email is not configured.")
        db = SessionLocal()
        try:
            account = db.query(Account).filter(Account.email == payload.email).first()
            if account is None:
                account = Account(id=str(uuid.uuid4()), email=payload.email, password_hash=_password_hash(payload.password))
                db.add(account)
                db.flush()
            elif account.is_verified:
                return _generic_recovery_response()
            else:
                account.password_hash = _password_hash(payload.password)
            db.query(AccountToken).filter(
                AccountToken.account_id == account.id,
                AccountToken.purpose == TOKEN_PURPOSE_VERIFY,
                AccountToken.used_at.is_(None),
            ).update({AccountToken.used_at: _now()})
            raw, hashed = _new_opaque()
            db.add(AccountToken(account_id=account.id, purpose=TOKEN_PURPOSE_VERIFY, token_hash=hashed, expires_at=_now() + timedelta(seconds=TOKEN_TTL_SECONDS)))
            sender.send_verification(account.email, raw)
            db.commit()
            return {"message": "Check your email to verify your account."}
        except EmailDeliveryDisabled:
            db.rollback()
            raise HTTPException(status_code=503, detail="Account email is not configured.")
        finally:
            db.close()

    @router.post("/verify")
    def verify(payload: TokenRequest, request: Request):
        _token_attempt_limit(request)
        db = SessionLocal()
        try:
            row = db.query(AccountToken).filter(AccountToken.token_hash == _hash_opaque(payload.token), AccountToken.purpose == TOKEN_PURPOSE_VERIFY).first()
            if row is None or row.used_at is not None or row.expires_at <= _now():
                raise HTTPException(status_code=400, detail="Verification token is invalid or expired.")
            account = db.query(Account).filter(Account.id == row.account_id).first()
            if account is None:
                raise HTTPException(status_code=400, detail="Verification token is invalid or expired.")
            row.used_at = _now()
            account.is_verified = True
            db.commit()
            return {"message": "Account verified. You can now sign in."}
        finally:
            db.close()

    @router.post("/login")
    def login(payload: LoginRequest, request: Request, response: Response):
        _attempt_limits(request, payload.email)
        db = SessionLocal()
        try:
            account = db.query(Account).filter(Account.email == payload.email).first()
            if account is None or not _password_matches(payload.password, account.password_hash):
                raise HTTPException(status_code=401, detail="Invalid email or password.")
            if not account.is_verified:
                raise HTTPException(status_code=403, detail="Verify your email before signing in.")
            raw, hashed = _new_opaque()
            csrf, csrf_hash = _new_opaque()
            session = AccountSession(account_id=account.id, token_hash=hashed, csrf_hash=csrf_hash, expires_at=_now() + timedelta(seconds=SESSION_TTL_SECONDS))
            db.add(session)
            db.commit()
            _session_cookie(response, raw, csrf, max_age=SESSION_TTL_SECONDS)
            return {"account": {"id": account.id, "email": account.email, "verified": True}}
        finally:
            db.close()

    @router.get("/session")
    def session(request: Request):
        loaded = _load_session(request)
        if loaded is None:
            return {"authenticated": False, "account": None}
        _, account = loaded
        return {"authenticated": True, "account": {"id": account.id, "email": account.email, "verified": bool(account.is_verified)}}

    @router.post("/logout", status_code=status.HTTP_204_NO_CONTENT)
    def logout(request: Request, response: Response):
        loaded = _load_session(request)
        if loaded is not None:
            session_row, _ = loaded
            _csrf_check(request, session_row)
            db = SessionLocal()
            try:
                db.query(AccountSession).filter(AccountSession.id == session_row.id).update({AccountSession.revoked_at: _now()})
                db.commit()
            finally:
                db.close()
        _clear_cookies(response)
        return None

    @router.post("/password/forgot", status_code=status.HTTP_202_ACCEPTED)
    def forgot(payload: ForgotRequest, request: Request):
        _attempt_limits(request, payload.email)
        sender = _sender(request)
        if not sender.enabled:
            raise HTTPException(status_code=503, detail="Password recovery is not configured.")
        db = SessionLocal()
        try:
            account = db.query(Account).filter(Account.email == payload.email).first()
            if account is not None:
                db.query(AccountToken).filter(AccountToken.account_id == account.id, AccountToken.purpose == TOKEN_PURPOSE_RESET, AccountToken.used_at.is_(None)).update({AccountToken.used_at: _now()})
                raw, hashed = _new_opaque()
                db.add(AccountToken(account_id=account.id, purpose=TOKEN_PURPOSE_RESET, token_hash=hashed, expires_at=_now() + timedelta(seconds=TOKEN_TTL_SECONDS)))
                sender.send_reset(account.email, raw)
                db.commit()
            return _generic_recovery_response()
        except EmailDeliveryDisabled:
            db.rollback()
            raise HTTPException(status_code=503, detail="Password recovery is not configured.")
        finally:
            db.close()

    @router.post("/password/reset")
    def reset_password(payload: ResetRequest, request: Request, response: Response):
        _token_attempt_limit(request)
        db = SessionLocal()
        try:
            row = db.query(AccountToken).filter(AccountToken.token_hash == _hash_opaque(payload.token), AccountToken.purpose == TOKEN_PURPOSE_RESET).first()
            if row is None or row.used_at is not None or row.expires_at <= _now():
                raise HTTPException(status_code=400, detail="Reset token is invalid or expired.")
            account = db.query(Account).filter(Account.id == row.account_id).first()
            if account is None:
                raise HTTPException(status_code=400, detail="Reset token is invalid or expired.")
            account.password_hash = _password_hash(payload.password)
            row.used_at = _now()
            db.query(AccountSession).filter(AccountSession.account_id == account.id, AccountSession.revoked_at.is_(None)).update({AccountSession.revoked_at: _now()})
            db.commit()
            _clear_cookies(response)
            return {"message": "Password reset. You can now sign in."}
        finally:
            db.close()

    @router.post("/password/change")
    def change_password(payload: ChangePasswordRequest, request: Request, response: Response, principal: AuthenticatedPrincipal = Depends(get_account_principal)):
        loaded = _load_session(request)
        if loaded is None:
            raise HTTPException(status_code=401, detail="Authentication required.")
        session_row, account = loaded
        _csrf_check(request, session_row)
        if not _password_matches(payload.current_password, account.password_hash):
            raise HTTPException(status_code=401, detail="Current password is incorrect.")
        db = SessionLocal()
        try:
            account_row = db.query(Account).filter(Account.id == principal.principal_id).first()
            if account_row is None:
                raise HTTPException(status_code=401, detail="Authentication required.")
            account_row.password_hash = _password_hash(payload.new_password)
            db.query(AccountSession).filter(AccountSession.account_id == principal.principal_id, AccountSession.revoked_at.is_(None)).update({AccountSession.revoked_at: _now()})
            db.commit()
            _clear_cookies(response)
            return {"message": "Password changed. Sign in again."}
        finally:
            db.close()

    return router
