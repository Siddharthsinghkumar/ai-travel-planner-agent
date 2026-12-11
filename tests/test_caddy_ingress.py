"""Provider-free contract tests for the production Caddy ingress.

Covers the two defects the local production fixture found:

1. ``/planner`` (and every other SPA route) was served as a bare ``404`` when the
   ``/srv`` mount resolved to an empty directory, because ``FRONTEND_DIST_DIR``
   defaulted to the *relative* ``./frontend-levasion/dist`` and Compose resolves
   relative paths against its project directory.
2. The public diagnostic denials never ran: ``respond`` sat outside the ``route``
   block, so Caddy's directive sorting placed the API ``reverse_proxy`` first and
   ``/docs``, ``/redoc`` and ``/openapi.json`` were served to the public network.

Nothing here talks to the network, Docker Hub, or an LLM provider. The Compose
checks only run the local ``docker compose config`` parser and are skipped when
the Docker CLI is unavailable.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
CADDYFILE = REPO_ROOT / "deploy" / "Caddyfile"
PROD_OVERLAY = REPO_ROOT / "deploy" / "compose.prod.yml"
BASE_COMPOSE = REPO_ROOT / "docker-compose.yml"

DIAGNOSTIC_PATHS = (
    "/health/deep",
    "/health/keys",
    "/metrics",
    "/llm/options",
    "/docs",
    "/redoc",
    "/openapi.json",
)


def _caddyfile_text() -> str:
    return CADDYFILE.read_text(encoding="utf-8")


def _route_block(text: str) -> str:
    """Return the body of the site's top-level ``route { ... }`` block."""

    start = text.index("\troute {")
    depth = 0
    for index in range(start, len(text)):
        char = text[index]
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[start : index + 1]
    raise AssertionError("unterminated route block in deploy/Caddyfile")


def test_site_address_is_env_driven_and_never_a_hardcoded_host():
    text = _caddyfile_text()
    assert "\n{$TRAVEL_DOMAIN} {\n" in text
    assert "TRAVEL_DOMAIN" in text.split("{$TRAVEL_DOMAIN} {")[0]


def test_spa_root_and_fallback_served_from_srv():
    route = _route_block(_caddyfile_text())
    assert "root * /srv" in route
    assert "try_files {path} /index.html" in route
    assert "file_server" in route


def test_planner_is_not_routed_to_the_api():
    route = _route_block(_caddyfile_text())
    api_matcher_line = next(line for line in route.splitlines() if line.strip().startswith("@api path"))
    assert "/planner" not in api_matcher_line
    # /health* must still reach the API through Caddy.
    assert "/health*" in api_matcher_line


def test_public_diagnostics_are_denied_with_the_documented_matchers():
    route = _route_block(_caddyfile_text())
    assert "@debug_public" in route and "path /debug/*" in route
    assert "not remote_ip private_ranges" in route
    for path in DIAGNOSTIC_PATHS:
        assert path in route, path
    assert "respond @debug_public 403" in route
    assert "respond @diagnostic_public 403" in route


def test_deny_rules_run_before_the_api_proxy():
    """Regression guard: ``respond`` must be inside ``route`` and ordered first."""

    route = _route_block(_caddyfile_text())
    debug_deny = route.index("respond @debug_public 403")
    diagnostic_deny = route.index("respond @diagnostic_public 403")
    proxy = route.index("reverse_proxy @api api:8000")
    assert debug_deny < proxy
    assert diagnostic_deny < proxy
    # The old shape put respond outside the route block, where Caddy's directive
    # sorting ran the proxy first and the deny rules were dead code.
    outside_route = _caddyfile_text().replace(route, "")
    assert "respond @" not in outside_route


def test_api_proxy_targets_the_compose_service_not_loopback():
    route = _route_block(_caddyfile_text())
    code_lines = [line.strip() for line in route.splitlines() if not line.strip().startswith("#")]
    assert not any("127.0.0.1" in line for line in code_lines)
    assert "reverse_proxy @api api:8000 {" in code_lines
    assert "flush_interval -1" in route


# --------------------------------------------------------------------------- #
# Compose overlay contracts (local parser only)
# --------------------------------------------------------------------------- #

DOCKER = shutil.which("docker")
requires_docker = pytest.mark.skipif(DOCKER is None, reason="docker CLI not available")


def _fixture_env(tmp_path: Path, *, frontend_dist: Path | None) -> Path:
    """Write a disposable interpolation file with no real credentials."""

    dist = frontend_dist if frontend_dist is not None else tmp_path / "frontend-dist"
    api_env = tmp_path / "api.env"
    api_env.write_text("LLM_MODE=ollama_only\nUSE_CLOUD_LLM=0\n", encoding="utf-8")
    secret = tmp_path / "secret"
    secret.write_text("fixture-only-value\n", encoding="utf-8")
    env_file = tmp_path / "compose.env"
    lines = [
        f"API_ENV_FILE={api_env}",
        f"POSTGRES_PASSWORD_FILE={secret}",
        f"GRAFANA_ADMIN_USER_FILE={secret}",
        f"GRAFANA_ADMIN_PASSWORD_FILE={secret}",
        f"BACKUP_DIR={tmp_path / 'backups'}",
        "DATABASE_URL=postgresql://fixture:synthetic-value@postgres:5432/fixture_db",
        "POSTGRES_USER=fixture",
        "POSTGRES_DB=fixture_db",
        "API_IMAGE=ghcr.io/example/llm-travel-agent@sha256:" + "a" * 64,
        "TRAVEL_DOMAIN=ci.example.test",
        "TLS_ACME_EMAIL=ci@example.test",
    ]
    if frontend_dist is not None:
        lines.append(f"FRONTEND_DIST_DIR={dist}")
    env_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return env_file


def _compose(*extra: str, env_file: Path, project_dir: Path | None = None) -> subprocess.CompletedProcess:
    args = [DOCKER, "compose", "--env-file", str(env_file), "-p", "ci-caddy-ingress"]
    if project_dir is not None:
        args += ["--project-directory", str(project_dir)]
    args += ["-f", str(BASE_COMPOSE), "-f", str(PROD_OVERLAY), *extra]
    return subprocess.run(args, cwd=REPO_ROOT, capture_output=True, text=True, timeout=120)


@requires_docker
def test_frontend_dist_dir_is_required(tmp_path):
    env_file = _fixture_env(tmp_path, frontend_dist=None)
    result = _compose("config", "--quiet", env_file=env_file)
    assert result.returncode != 0
    assert "FRONTEND_DIST_DIR" in (result.stderr + result.stdout)
    # The same command with --project-directory deploy must fail the same way
    # instead of silently resolving ./frontend-levasion/dist under deploy/.
    result = _compose("config", "--quiet", env_file=env_file, project_dir=REPO_ROOT / "deploy")
    assert result.returncode != 0
    assert "FRONTEND_DIST_DIR" in (result.stderr + result.stdout)


@requires_docker
def test_resolved_srv_mount_is_the_absolute_frontend_dist(tmp_path):
    dist = (tmp_path / "frontend-dist").resolve()
    dist.mkdir()
    env_file = _fixture_env(tmp_path, frontend_dist=dist)
    for project_dir in (None, REPO_ROOT / "deploy"):
        result = _compose("config", "--format", "json", env_file=env_file, project_dir=project_dir)
        assert result.returncode == 0, result.stderr
        caddy = json.loads(result.stdout)["services"]["caddy"]
        sources = {volume["target"]: volume["source"] for volume in caddy["volumes"]}
        assert sources["/srv"] == str(dist)


@requires_docker
def test_only_caddy_publishes_host_ports(tmp_path):
    dist = (tmp_path / "frontend-dist").resolve()
    dist.mkdir()
    env_file = _fixture_env(tmp_path, frontend_dist=dist)
    result = _compose("--profile", "monitoring", "config", "--format", "json", env_file=env_file)
    assert result.returncode == 0, result.stderr
    services = json.loads(result.stdout)["services"]
    published = {
        name: sorted(str(port["published"]) for port in service.get("ports") or [])
        for name, service in services.items()
        if service.get("ports")
    }
    assert published == {"caddy": ["443", "80"]}
    for name in ("api", "postgres", "prometheus", "grafana"):
        assert name in services, name
        assert not services[name].get("ports"), name


@requires_docker
def test_api_runs_the_pinned_image_and_keeps_no_host_port(tmp_path):
    dist = (tmp_path / "frontend-dist").resolve()
    dist.mkdir()
    env_file = _fixture_env(tmp_path, frontend_dist=dist)
    result = _compose("config", "--format", "json", env_file=env_file)
    assert result.returncode == 0, result.stderr
    api = json.loads(result.stdout)["services"]["api"]
    assert api["image"].startswith("ghcr.io/example/llm-travel-agent@sha256:")
    assert "build" not in api or api["build"] in (None, {})
    assert "8000" in [str(port) for port in api.get("expose") or []]
