"""Local, provider-free coverage for scripts/deploy_smoke.sh."""

from __future__ import annotations

import json
import os
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "deploy_smoke.sh"


class _SmokeHandler(BaseHTTPRequestHandler):
    requests: list[tuple[str, str, str]] = []
    planner_status = 200
    planner_html = True
    ask_status = 422
    transient_get_failures = 0

    def log_message(self, *_args):
        return

    def do_GET(self):  # noqa: N802
        self.__class__.requests.append(("GET", self.path, ""))
        if self.__class__.transient_get_failures and self.path in {"/health/live", "/health/ready", "/planner"}:
            self.__class__.transient_get_failures -= 1
            self.send_response(503)
            self.end_headers()
            self.wfile.write(b"warming")
            return
        status = self.planner_status if self.path == "/planner" else 200 if self.path in {"/health/live", "/health/ready"} else 404
        self.send_response(status)
        if self.path == "/planner" and self.planner_html:
            self.send_header("Content-Type", "text/html; charset=utf-8")
        self.end_headers()
        self.wfile.write(b"<!doctype html><html></html>" if self.path == "/planner" and self.planner_html else b"{}")

    def do_POST(self):  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length).decode()
        self.__class__.requests.append(("POST", self.path, body))
        status = self.ask_status if self.path == "/ask" else 404
        self.send_response(status)
        self.end_headers()
        self.wfile.write(b"{}")


def _run_smoke(**env_overrides):
    _SmokeHandler.requests = []
    _SmokeHandler.planner_status = env_overrides.pop("planner_status", 200)
    _SmokeHandler.planner_html = env_overrides.pop("planner_html", True)
    _SmokeHandler.ask_status = env_overrides.pop("ask_status", 422)
    _SmokeHandler.transient_get_failures = env_overrides.pop("transient_get_failures", 0)
    server = ThreadingHTTPServer(("127.0.0.1", 0), _SmokeHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        env = os.environ.copy()
        env.update({"BASE_URL": f"http://127.0.0.1:{server.server_port}", **env_overrides})
        return subprocess.run([str(SCRIPT)], env=env, text=True, capture_output=True, timeout=15)
    finally:
        server.shutdown()
        thread.join(timeout=3)


def test_default_smoke_is_public_and_provider_free():
    result = _run_smoke()
    assert result.returncode == 0, result.stderr + result.stdout
    paths = [path for _method, path, _body in _SmokeHandler.requests]
    assert paths == ["/health/live", "/health/ready", "/planner", "/ask"]
    assert "/health/deep" not in paths
    assert json.loads(_SmokeHandler.requests[-1][2]) == {}
    assert "booking" not in result.stdout.lower()


def test_fixture_mode_accepts_synthetic_search_contract_without_logging_payload():
    result = _run_smoke(SMOKE_MODE="fixture", ask_status=200)
    assert result.returncode == 0, result.stderr + result.stdout
    assert json.loads(_SmokeHandler.requests[-1][2])["user_query"] == "fixture smoke"
    assert "fixture smoke" not in result.stdout


def test_safe_get_probes_retry_transient_warmup_without_retrying_post():
    result = _run_smoke(transient_get_failures=2)
    assert result.returncode == 0, result.stderr + result.stdout
    methods = [method for method, _path, _body in _SmokeHandler.requests]
    assert methods.count("POST") == 1
    assert methods.count("GET") == 5


def test_bad_spa_route_fails_and_does_not_probe_hidden_diagnostic_route():
    result = _run_smoke(planner_status=404)
    assert result.returncode != 0
    assert "SPA /planner" in result.stdout
    assert "/health/deep" not in [path for _method, path, _body in _SmokeHandler.requests]


def test_json_200_on_planner_is_rejected_as_a_misroute():
    result = _run_smoke(planner_html=False)
    assert result.returncode != 0
    assert "HTML document" in result.stdout


def test_provider_mode_requires_explicit_operator_flag_without_http_calls():
    result = _run_smoke(SMOKE_MODE="provider")
    assert result.returncode == 2
    assert "SMOKE_ALLOW_PROVIDER=1" in result.stdout
    assert _SmokeHandler.requests == []


def test_provider_mode_uses_explicit_route_and_date_with_local_fixture():
    result = _run_smoke(
        SMOKE_MODE="provider",
        SMOKE_ALLOW_PROVIDER="1",
        SMOKE_ORIGIN="blr",
        SMOKE_DESTINATION="DEL",
        SMOKE_DATE="2099-02-03",
        ask_status=200,
    )
    assert result.returncode == 0, result.stderr + result.stdout
    payload = json.loads(_SmokeHandler.requests[-1][2])
    assert (payload["origin"], payload["destination"], payload["date"]) == ("BLR", "DEL", "2099-02-03")
    assert "BLR" not in result.stdout


def test_fixture_mode_is_loopback_only():
    result = subprocess.run(
        [str(SCRIPT)],
        env={**os.environ, "BASE_URL": "https://staging.example.test", "SMOKE_MODE": "fixture"},
        text=True,
        capture_output=True,
        timeout=15,
    )
    assert result.returncode == 2
    assert "loopback" in result.stdout
