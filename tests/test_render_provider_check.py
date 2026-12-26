"""Keyless local contract tests for scripts/render_provider_check.sh."""

from __future__ import annotations

import json
import os
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "render_provider_check.sh"
TOKEN = "operator-token-that-must-not-leak"


class _ProviderHandler(BaseHTTPRequestHandler):
    scenario = "success"
    requests: list[tuple[str, str | None]] = []

    def log_message(self, *_args):
        return

    def do_GET(self):  # noqa: N802
        token = self.headers.get("X-Admin-Token")
        self.__class__.requests.append((self.path, token))
        if token != TOKEN:
            self.send_response(403)
            self.end_headers()
            return
        if self.scenario == "transport" and self.path == "/llm/options":
            self.connection.close()
            return
        if self.scenario == "unauthorized":
            self.send_response(403)
            self.end_headers()
            return
        if self.path == "/llm/options":
            body = {
                # Mirrors api.app.llm_options() / LLMOptionsResponseContract's
                # provider fields; the checker intentionally consumes only the
                # stable readiness booleans.
                "provider_status": {
                    "gemini": {
                        "configured": True,
                        "initialized": True,
                        "usable": True,
                        "init_reason": None,
                    }
                },
                "llm_modes": ["cloud_only"],
                "cloud_providers": ["gemini"],
                "defaults": {"llm_mode": "cloud_only", "cloud_provider": "gemini"},
                "cloud_usable": True,
                "cloud_enabled_by_config": True,
                "provider_switch_enabled": False,
                "usable_cloud_providers": ["gemini"],
                "effective_default_provider": "gemini",
                "effective_mode": "cloud_only",
                "backend_availability": {"cloud": True, "ollama": False},
                "config_authority": {},
            }
        elif self.path == "/health/keys":
            active = self.scenario != "missing-serpapi"
            # Mirrors _sanitize_health_key_status(): only these fields are
            # exposed, never key values, fingerprints, quota, or errors.
            body = {
                "serpapi": [
                    {"index": 1, "active": active, "state": "active" if active else "exhausted"}
                ],
                "gemini": [{"index": 1, "active": True, "state": "active"}],
            }
        else:
            self.send_response(404)
            self.end_headers()
            return
        if self.scenario == "malformed":
            body = {"not": "the contract"}
        elif self.scenario == "unusable" and self.path == "/llm/options":
            body["provider_status"]["gemini"]["usable"] = False
            body["cloud_usable"] = False
        payload = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


def _run(scenario: str, *, base_url: str | None = None):
    _ProviderHandler.scenario = scenario
    _ProviderHandler.requests = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), _ProviderHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        env = os.environ.copy()
        env.update(
            {
                "BASE_URL": base_url or f"http://127.0.0.1:{server.server_port}",
                "ADMIN_TOKEN_VALUE": TOKEN,
            }
        )
        return subprocess.run([str(SCRIPT)], env=env, text=True, capture_output=True, timeout=10)
    finally:
        server.shutdown()
        thread.join(timeout=3)


def test_success_reads_only_two_authenticated_diagnostics_without_leaking_token():
    result = _run("success")
    assert result.returncode == 0, result.stderr + result.stdout
    assert [path for path, _token in _ProviderHandler.requests] == ["/llm/options", "/health/keys"]
    assert all(token == TOKEN for _path, token in _ProviderHandler.requests)
    assert TOKEN not in result.stdout + result.stderr


def test_missing_or_unusable_provider_fails_without_provider_calls():
    for scenario in ("missing-serpapi", "unusable"):
        result = _run(scenario)
        assert result.returncode == 1
        assert "FAIL" in result.stderr
        assert TOKEN not in result.stdout + result.stderr


def test_unauthorized_and_transport_failure_fail_closed():
    for scenario in ("unauthorized", "transport"):
        result = _run(scenario)
        assert result.returncode == 1
        assert TOKEN not in result.stdout + result.stderr


def test_malformed_response_fails_closed():
    result = _run("malformed")
    assert result.returncode == 1
    assert "response shape" in result.stderr


def test_external_cleartext_target_is_rejected_before_network_access():
    result = _run("success", base_url="http://example.test")
    assert result.returncode == 2
    assert "HTTPS origin" in result.stderr
    assert _ProviderHandler.requests == []
