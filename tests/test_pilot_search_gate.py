"""Focused invite gate tests; planner/provider calls are always stubbed."""

def _payload():
    return {"user_query": "DEL to BOM", "date": "2030-06-01"}


def test_pilot_gate_rejects_missing_and_invalid_invites_before_planner(client, monkeypatch):
    monkeypatch.setenv("PILOT_RELEASE_GATE", "1")
    monkeypatch.setenv("AUTH_BEARER_TOKENS", "pilot-a:valid-invite")
    called = False

    async def planner_must_not_run(*_args, **_kwargs):
        nonlocal called
        called = True
        raise AssertionError("planner must not run before invite admission")

    monkeypatch.setattr("api.app.planner_agent.plan_trip", planner_must_not_run)
    missing = client.post("/ask", json=_payload())
    invalid = client.post("/ask", json=_payload(), headers={"Authorization": "Bearer expired-invite"})
    assert missing.status_code == 401
    assert missing.json()["detail"]["error"] == "invite_required"
    assert invalid.status_code == 401
    assert invalid.json()["detail"]["error"] == "invalid_invite"
    assert called is False


def test_pilot_gate_allows_valid_invite_and_preserves_empty_body_422(client, monkeypatch):
    monkeypatch.setenv("PILOT_RELEASE_GATE", "1")
    monkeypatch.setenv("AUTH_BEARER_TOKENS", "pilot-a:valid-invite")
    async def fake_plan(*_args, **kwargs):
        if kwargs.get("stream"):
            async def stream():
                yield "[DONE_JSON]{\"result_status\":\"success\"}"
            return stream()
        return {"result_status": "success"}

    monkeypatch.setattr("api.app.planner_agent.plan_trip", fake_plan)
    malformed = client.post("/ask", json={})
    assert malformed.status_code == 422
    accepted = client.post("/ask", json=_payload(), headers={"Authorization": "Bearer valid-invite"})
    assert accepted.status_code == 200


def test_v2_planner_alias_has_same_gate(client, monkeypatch):
    monkeypatch.setenv("PILOT_RELEASE_GATE", "1")
    monkeypatch.setenv("AUTH_BEARER_TOKENS", "pilot-a:valid-invite")
    called = False

    async def must_not_run(*_args, **_kwargs):
        nonlocal called
        called = True
        raise AssertionError("v2 planner must not run before invite admission")

    monkeypatch.setattr("api.app.v2_agent.ainvoke", must_not_run)
    response = client.post("/v2/ask", json={"query": "DEL to BOM"})
    assert response.status_code == 401
    assert response.json()["detail"]["error"] == "invite_required"
    assert called is False
