from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_render_preflight_is_keyless_and_passes() -> None:
    result = subprocess.run(
        [sys.executable, "scripts/render_preflight.py", "--docker-context"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "provider or database calls" in result.stdout
    assert "OPENAI_KEY_1" not in result.stdout

    blueprint = (ROOT / "render.yaml").read_text(encoding="utf-8")
    assert "PILOT_SERPAPI_MONTHLY_ATTEMPT_LIMIT\n        value: '4'" in blueprint
    assert "PILOT_TRAVELER_MONTHLY_ATTEMPT_LIMIT\n        value: '4'" in blueprint


def test_render_preflight_rejects_synthetic_worker_blueprint() -> None:
    with tempfile.TemporaryDirectory() as directory:
        invalid = Path(directory) / "render.yaml"
        invalid.write_text("services:\n  - type: worker\n", encoding="utf-8")
        result = subprocess.run(
            [sys.executable, "scripts/render_preflight.py", "--blueprint", str(invalid)],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
    assert result.returncode == 1
    assert "service must be type web" in result.stderr


def test_render_preflight_rejects_non_mapping_yaml_without_crashing() -> None:
    with tempfile.TemporaryDirectory() as directory:
        invalid = Path(directory) / "render.yaml"
        invalid.write_text("- just-a-list\n", encoding="utf-8")
        result = subprocess.run(
            [sys.executable, "scripts/render_preflight.py", "--blueprint", str(invalid)],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
    assert result.returncode == 1
    assert "exactly one service" in result.stderr
    assert "Traceback" not in result.stderr


def test_render_preflight_rejects_free_tier_max_shutdown_delay() -> None:
    with tempfile.TemporaryDirectory() as directory:
        invalid = Path(directory) / "render.yaml"
        invalid.write_text(
            (ROOT / "render.yaml").read_text(encoding="utf-8").replace(
                "    envVars:\n", "    maxShutdownDelaySeconds: 30\n    envVars:\n", 1
            ),
            encoding="utf-8",
        )
        result = subprocess.run(
            [sys.executable, "scripts/render_preflight.py", "--blueprint", str(invalid)],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
    assert result.returncode == 1
    assert "maxShutdownDelaySeconds" in result.stderr
