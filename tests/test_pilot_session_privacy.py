from agents import planner_agent


def test_pilot_gate_skips_new_raw_session_history(monkeypatch):
    monkeypatch.setenv("PILOT_RELEASE_GATE", "1")

    def fail_if_opened():
        raise AssertionError("pilot must not open the session-history database")

    monkeypatch.setattr(planner_agent, "DB_AVAILABLE", True)
    monkeypatch.setattr(planner_agent, "SessionLocal", fail_if_opened)
    planner_agent.save_session("raw query", {}, {}, "raw response")


def test_non_pilot_behavior_still_writes_session_history(monkeypatch):
    monkeypatch.delenv("PILOT_RELEASE_GATE", raising=False)
    events = []

    class FakeSession:
        def add(self, row): events.append(("add", row.user_query, row.final_response))
        def commit(self): events.append(("commit",))
        def rollback(self): events.append(("rollback",))
        def close(self): events.append(("close",))

    monkeypatch.setattr(planner_agent, "DB_AVAILABLE", True)
    monkeypatch.setattr(planner_agent, "SessionLocal", lambda: FakeSession())
    planner_agent.save_session("query", {}, {}, "response")
    assert events == [("add", "query", "response"), ("commit",), ("close",)]
