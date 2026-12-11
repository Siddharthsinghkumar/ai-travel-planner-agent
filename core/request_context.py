# core/request_context.py

from contextvars import ContextVar
from typing import Optional

_request_id_ctx: ContextVar[Optional[str]] = ContextVar("request_id", default=None)
_principal_id_ctx: ContextVar[Optional[str]] = ContextVar("principal_id", default=None)


def set_request_id(request_id: str):
    _request_id_ctx.set(request_id)


def get_request_id() -> Optional[str]:
    return _request_id_ctx.get()


def set_principal_id(principal_id: Optional[str]):
    return _principal_id_ctx.set(str(principal_id).strip() if principal_id else None)


def reset_principal_id(token) -> None:
    _principal_id_ctx.reset(token)


def get_principal_id() -> Optional[str]:
    return _principal_id_ctx.get()
