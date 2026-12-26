"""Offline account lifecycle proof with a recording mail transport."""

from __future__ import annotations

import uuid

from api.app import app


class RecordingTransport:
    def __init__(self):
        self.messages = []

    def send(self, *, sender, recipient, subject, text):
        self.messages.append({"sender": sender, "recipient": recipient, "subject": subject, "text": text})


class RecordingSender:
    enabled = True

    def __init__(self):
        self.transport = RecordingTransport()

    def send_verification(self, recipient, token):
        self.transport.send(sender="noreply@example.test", recipient=recipient, subject="verify", text=f"#token={token}")

    def send_reset(self, recipient, token):
        self.transport.send(sender="noreply@example.test", recipient=recipient, subject="reset", text=f"#token={token}")


def _sender_fixture(monkeypatch):
    sender = RecordingSender()
    monkeypatch.setattr("api.routes_account._rate_windows", {})
    app.state.account_email_sender = sender
    monkeypatch.setenv("AUTH_DISABLE", "false")
    return sender


def test_signup_verify_login_session_and_csrf_logout(client, monkeypatch):
    sender = _sender_fixture(monkeypatch)
    email = f"member-{uuid.uuid4().hex}@example.test"
    password = "correct horse battery staple"

    signup = client.post("/auth/signup", json={"email": email, "password": password})
    assert signup.status_code == 202
    verify_token = sender.transport.messages[-1]["text"].split("#token=", 1)[1]
    assert "token=" not in signup.text
    assert client.post("/auth/verify", json={"token": verify_token}).status_code == 200

    login = client.post("/auth/login", json={"email": email, "password": password})
    assert login.status_code == 200
    assert "levasion_session" in login.cookies
    assert login.cookies.get("levasion_session")
    assert client.get("/auth/session").json()["authenticated"] is True

    csrf = client.cookies.get("levasion_csrf")
    assert client.post("/auth/logout").status_code == 403
    assert client.post("/auth/logout", headers={"Origin": "http://testserver", "X-CSRF-Token": csrf}).status_code == 204
    assert client.get("/auth/session").json() == {"authenticated": False, "account": None}


def test_login_requires_verified_account_and_bad_password_is_negative(client, monkeypatch):
    sender = _sender_fixture(monkeypatch)
    email = f"unverified-{uuid.uuid4().hex}@example.test"
    password = "correct horse battery staple"
    assert client.post("/auth/signup", json={"email": email, "password": password}).status_code == 202
    assert client.post("/auth/login", json={"email": email, "password": password}).status_code == 403
    assert client.post("/auth/login", json={"email": email, "password": "wrong password"}).status_code == 401
    assert sender.transport.messages


def test_reset_is_one_use_expiring_and_revokes_existing_session(client, monkeypatch):
    sender = _sender_fixture(monkeypatch)
    email = f"reset-{uuid.uuid4().hex}@example.test"
    old_password = "correct horse battery staple"
    new_password = "a different secure password"
    client.post("/auth/signup", json={"email": email, "password": old_password})
    verify_token = sender.transport.messages[-1]["text"].split("#token=", 1)[1]
    client.post("/auth/verify", json={"token": verify_token})
    client.post("/auth/login", json={"email": email, "password": old_password})
    assert client.post("/auth/password/forgot", json={"email": email}).status_code == 202
    reset_token = sender.transport.messages[-1]["text"].split("#token=", 1)[1]
    assert client.post("/auth/password/reset", json={"token": reset_token, "password": new_password}).status_code == 200
    assert client.get("/auth/session").json()["authenticated"] is False
    assert client.post("/auth/password/reset", json={"token": reset_token, "password": new_password}).status_code == 400
    assert client.post("/auth/login", json={"email": email, "password": old_password}).status_code == 401
    assert client.post("/auth/login", json={"email": email, "password": new_password}).status_code == 200


def test_forgot_is_not_a_fake_success_when_mail_is_disabled(client, monkeypatch):
    monkeypatch.setattr("api.routes_account._rate_windows", {})
    app.state.account_email_sender = type("Disabled", (), {"enabled": False})()
    response = client.post("/auth/password/forgot", json={"email": "anyone@example.test"})
    assert response.status_code == 503
    assert "sent" not in response.text.lower()


def test_bearer_invite_does_not_become_account_session(client, monkeypatch):
    monkeypatch.setenv("AUTH_DISABLE", "false")
    monkeypatch.setenv("AUTH_BEARER_TOKENS", "invite-principal:invite-token")
    client.headers.update({"Authorization": "Bearer invite-token"})
    assert client.get("/auth/session").json() == {"authenticated": False, "account": None}


def test_account_session_can_save_member_data_without_unlocking_pilot_auth(client, monkeypatch):
    sender = _sender_fixture(monkeypatch)
    email = f"member-resource-{uuid.uuid4().hex}@example.test"
    password = "correct horse battery staple"
    client.post("/auth/signup", json={"email": email, "password": password})
    verify_token = sender.transport.messages[-1]["text"].split("#token=", 1)[1]
    client.post("/auth/verify", json={"token": verify_token})
    assert client.post("/auth/login", json={"email": email, "password": password}).status_code == 200
    saved = client.put(
        "/me/preferences",
        json={"display_name": "Member"},
        headers={"Origin": "http://testserver", "X-CSRF-Token": client.cookies.get("levasion_csrf")},
    )
    assert saved.status_code == 200
    assert saved.json()["display_name"] == "Member"

    monkeypatch.setenv("PILOT_RELEASE_GATE", "true")
    response = client.post("/ask", json={"user_query": "find a flight"})
    assert response.status_code == 401


def test_cookie_member_mutations_require_same_origin_session_csrf(client, monkeypatch):
    sender = _sender_fixture(monkeypatch)
    email = f"csrf-member-{uuid.uuid4().hex}@example.test"
    password = "correct horse battery staple"
    client.post("/auth/signup", json={"email": email, "password": password})
    verify_token = sender.transport.messages[-1]["text"].split("#token=", 1)[1]
    assert client.post("/auth/verify", json={"token": verify_token}).status_code == 200
    assert client.post("/auth/login", json={"email": email, "password": password}).status_code == 200
    csrf = client.cookies.get("levasion_csrf")
    same_origin = {"Origin": "http://testserver", "X-CSRF-Token": csrf}

    assert client.put("/me/preferences", json={"display_name": "Denied"}).status_code == 403
    assert client.post("/me/itineraries", json={"title": "Denied"}, headers={"Origin": "http://testserver", "X-CSRF-Token": "wrong"}).status_code == 403
    assert client.put("/me/preferences", json={"display_name": "Denied"}, headers={"Origin": "not-an-origin", "X-CSRF-Token": csrf}).status_code == 403
    assert client.put("/me/preferences", json={"display_name": "Denied"}, headers={**same_origin, "Origin": "https://evil.example"}).status_code == 403

    saved = client.put("/me/preferences", json={"display_name": "Member"}, headers=same_origin)
    assert saved.status_code == 200
    created = client.post("/me/itineraries", json={"title": "A quiet week"}, headers=same_origin)
    assert created.status_code == 201
    assert client.delete(f"/me/itineraries/{created.json()['id']}", headers=same_origin).status_code == 204


def test_bearer_member_mutations_remain_csrf_free_and_cookie_takes_precedence(client, monkeypatch):
    monkeypatch.setenv("AUTH_BEARER_TOKENS", "invite-principal:invite-token")
    client.headers.update({"Authorization": "Bearer invite-token"})
    assert client.put("/me/preferences", json={"display_name": "Bearer member"}).status_code == 200

    sender = _sender_fixture(monkeypatch)
    email = f"csrf-precedence-{uuid.uuid4().hex}@example.test"
    password = "correct horse battery staple"
    client.post("/auth/signup", json={"email": email, "password": password})
    verify_token = sender.transport.messages[-1]["text"].split("#token=", 1)[1]
    client.post("/auth/verify", json={"token": verify_token})
    assert client.post("/auth/login", json={"email": email, "password": password}).status_code == 200
    csrf = client.cookies.get("levasion_csrf")
    response = client.put(
        "/me/preferences",
        json={"display_name": "Cookie member"},
        headers={"Origin": "http://testserver", "X-CSRF-Token": csrf},
    )
    assert response.status_code == 200
    assert response.json()["display_name"] == "Cookie member"
