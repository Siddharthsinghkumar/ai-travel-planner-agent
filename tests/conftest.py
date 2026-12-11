# core/conftest.py
import pytest
from fastapi.testclient import TestClient
from api.app import app
@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


@pytest.fixture(autouse=True)
def reset_planner_llm_state():
    """
    Reset global LLM circuit breaker state before each test.
    """
    from agents import planner_agent

    planner_agent._llm_failures = 0
    planner_agent.LLM_CIRCUIT_OPEN = False


@pytest.fixture(autouse=True)
def disable_real_llm(monkeypatch):
    """
    Prevent real LLM calls during tests.
    """

    async def fake_generate(*args, **kwargs):
        return "fake-llm-response"

    monkeypatch.setattr("agents.planner_agent.generate", fake_generate)


# conftest.py (append or merge into your existing file)
import asyncio  # noqa: E402 — conftest imports after existing header

async def _fake_stream_generator():
    yield "Searching flights...\n"
    await asyncio.sleep(0)
    yield "Found options...\n"
    await asyncio.sleep(0)
    for t in ["Stream", " ", "token", "."]:
        yield t

async def _fake_generate(prompt: str, system: str = "", model: str = None, stream: bool = False, **kwargs):
    if stream:
        return _fake_stream_generator()
    return "non-stream response"

@pytest.fixture(autouse=True)
def patch_llm_router(monkeypatch):
    monkeypatch.setattr("agents.llm_router.generate", _fake_generate)
    yield


@pytest.fixture
def pilot_allowance_db(tmp_path, monkeypatch):
    """File-backed SQLite allowance state with a limit of 2 for order 6 tests."""
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    import agents.database as db
    import core.pilot_allowance as allowance

    db_path = tmp_path / "pilot_allowance.db"
    engine = create_engine(
        f"sqlite:///{db_path}",
        connect_args={"check_same_thread": False, "timeout": 30},
        pool_pre_ping=True,
    )
    session_factory = sessionmaker(bind=engine, autocommit=False, autoflush=False)
    monkeypatch.setattr(db, "_engine", engine)
    monkeypatch.setattr(db, "_SessionLocal", session_factory)
    db.PilotProviderAllowance.__table__.create(bind=engine, checkfirst=True)
    monkeypatch.setattr(allowance, "_schema_ready", True)
    monkeypatch.setenv("PILOT_SERPAPI_MONTHLY_ATTEMPT_LIMIT", "2")
    try:
        yield engine, db_path
    finally:
        engine.dispose()