"""Small, explicit SMTP boundary for account verification and recovery mail."""

from __future__ import annotations

import smtplib
import ssl
from dataclasses import dataclass
from email.message import EmailMessage
from typing import Protocol
from urllib.parse import urlsplit

from core.config import TESTING
from core.env_config import get_env_bool, get_env_int, get_env_str


class EmailDeliveryDisabled(RuntimeError):
    """Raised when account email has not been explicitly configured."""


class EmailTransport(Protocol):
    def send(self, *, sender: str, recipient: str, subject: str, text: str) -> None: ...


@dataclass(frozen=True)
class SMTPSettings:
    host: str
    port: int
    username: str
    password: str
    sender: str
    origin: str
    starttls: bool

    @property
    def enabled(self) -> bool:
        return bool(self.host and self.sender and self.origin)


def _trusted_origin(raw: str) -> str:
    value = str(raw or "").strip().rstrip("/")
    parsed = urlsplit(value)
    allowed = parsed.scheme == "https" or (TESTING and parsed.scheme == "http" and parsed.hostname in {"localhost", "127.0.0.1"})
    if not allowed or not parsed.netloc or parsed.username or parsed.password or parsed.query or parsed.fragment or parsed.path not in {"", "/"}:
        raise RuntimeError("ACCOUNT_EMAIL_ORIGIN must be a trusted https origin")
    return value


def smtp_settings() -> SMTPSettings:
    origin_raw = get_env_str("ACCOUNT_EMAIL_ORIGIN", "") or ""
    origin = _trusted_origin(origin_raw) if origin_raw else ""
    return SMTPSettings(
        host=get_env_str("ACCOUNT_SMTP_HOST", "") or "",
        port=max(1, get_env_int("ACCOUNT_SMTP_PORT", 587)),
        username=get_env_str("ACCOUNT_SMTP_USERNAME", "") or "",
        password=get_env_str("ACCOUNT_SMTP_PASSWORD", "", strip=False) or "",
        sender=get_env_str("ACCOUNT_SMTP_FROM", "") or "",
        origin=origin,
        starttls=get_env_bool("ACCOUNT_SMTP_STARTTLS", True),
    )


class SMTPTransport:
    def __init__(self, settings: SMTPSettings):
        self.settings = settings

    def send(self, *, sender: str, recipient: str, subject: str, text: str) -> None:
        message = EmailMessage()
        message["From"] = sender
        message["To"] = recipient
        message["Subject"] = subject
        message.set_content(text)
        context = ssl.create_default_context()
        with smtplib.SMTP(self.settings.host, self.settings.port, timeout=10) as smtp:
            smtp.ehlo()
            if self.settings.starttls:
                smtp.starttls(context=context)
                smtp.ehlo()
            if self.settings.username:
                smtp.login(self.settings.username, self.settings.password)
            smtp.send_message(message)


class AccountEmailSender:
    def __init__(self, transport: EmailTransport | None = None, settings: SMTPSettings | None = None):
        self.settings = settings or smtp_settings()
        self.transport = transport or SMTPTransport(self.settings)

    @property
    def enabled(self) -> bool:
        return bool(get_env_bool("ACCOUNT_EMAIL_ENABLED", False) and self.settings.enabled)

    def _send(self, recipient: str, subject: str, text: str) -> None:
        if not self.enabled:
            raise EmailDeliveryDisabled("account email is not configured")
        self.transport.send(sender=self.settings.sender, recipient=recipient, subject=subject, text=text)

    def send_verification(self, recipient: str, token: str) -> None:
        self._send(
            recipient,
            "Verify your L'ÉVASION account",
            f"Verify your account here: {self.settings.origin}/account/verify#token={token}\n",
        )

    def send_reset(self, recipient: str, token: str) -> None:
        self._send(
            recipient,
            "Reset your L'ÉVASION password",
            f"Reset your password here: {self.settings.origin}/account/reset#token={token}\n",
        )
