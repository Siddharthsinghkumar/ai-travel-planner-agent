"""Contract tests for the release gates in `.github/workflows/ci.yml`.

These tests only parse and lint the workflow file (plus a `bash -n`/offline run
of `scripts/ci_validate_compose.sh`). No GitHub API, no secrets, no image push,
no registry access. They pin what a release candidate depends on:

* every blocking gate (secret scan, Compose validation, image scan, SBOM,
  promotion) stays blocking - none of them may become advisory;
* `image-scan` and `image-sbom` analyse the *same immutable digest* that
  `image-build` pushed, and `promote` retags that same digest (no rebuild, no
  tag drift);
* `promote` only runs when every gate succeeded and sits behind the
  `production` environment.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKFLOW_PATH = REPO_ROOT / ".github" / "workflows" / "ci.yml"
COMPOSE_VALIDATOR = REPO_ROOT / "scripts" / "ci_validate_compose.sh"

# Jobs that must never be downgraded to "advisory".
GATE_JOBS = (
    "lint",
    "semgrep-async-db",
    "fast-tests",
    "slow-tests",
    "frontend-levasion",
    "import-check",
    "pip-audit",
    "npm-audit",
    "secret-scan",
    "compose-config",
    "dev-image-gates",
    "image-build",
    "image-scan",
    "image-sbom",
    "auto-merge",
    "promote",
)

# Known non-gates / advisory jobs. zap-baseline is a baseline web scan that is
# allowed to fail; ragas-eval is a mock evaluation without continue-on-error, so
# it still gates auto-merge (documented here, not a release gate of its own).
ADVISORY_JOBS = ("zap-baseline",)

IMAGE_REF = "${{ env.IMAGE_REPOSITORY }}"
DIGEST_REF = "${{ needs.image-build.outputs.digest }}"
DIGEST_ADDRESSED_REF = f"{IMAGE_REF}@{DIGEST_REF}"
DEV_ONLY = "github.ref == 'refs/heads/dev'"


def _normalise(value: object) -> str:
    """Collapse folded/multi-line YAML expressions into single-space text."""
    return " ".join(str(value).split())


@pytest.fixture(scope="module")
def workflow() -> dict:
    with WORKFLOW_PATH.open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


@pytest.fixture(scope="module")
def jobs(workflow: dict) -> dict:
    return workflow["jobs"]


def _needs(job: dict) -> list[str]:
    needs = job.get("needs") or []
    if isinstance(needs, str):
        return [needs]
    return list(needs)


def _steps(job: dict) -> list[dict]:
    return job.get("steps") or []


def _step_using(job: dict, uses_prefix: str) -> dict:
    for step in _steps(job):
        if str(step.get("uses", "")).startswith(uses_prefix):
            return step
    raise AssertionError(f"no step uses {uses_prefix!r}; steps={[s.get('name') for s in _steps(job)]}")


def _step_named(job: dict, name_part: str) -> dict:
    for step in _steps(job):
        if name_part.lower() in str(step.get("name", "")).lower():
            return step
    raise AssertionError(f"no step named like {name_part!r}; steps={[s.get('name') for s in _steps(job)]}")


def _run_text(job: dict, name_part: str) -> str:
    step = _step_named(job, name_part)
    assert "run" in step, f"{name_part!r} should be a run step"
    return str(step["run"])


# --------------------------------------------------------------------------- #
# Job graph
# --------------------------------------------------------------------------- #
def test_expected_jobs_exist(workflow: dict, jobs: dict) -> None:
    # PyYAML resolves the bare `on:` key to the boolean True (YAML 1.1), so read
    # the trigger block tolerantly rather than pinning the parser's quirk.
    triggers = workflow.get("on", workflow.get(True))
    assert isinstance(triggers, dict), "workflow must declare an explicit trigger block"
    assert triggers["push"]["branches"] == ["main", "dev"]
    assert set(workflow) >= {"permissions", "jobs"}
    missing = [name for name in (*GATE_JOBS, *ADVISORY_JOBS, "ragas-eval") if name not in jobs]
    assert not missing, f"workflow is missing expected jobs: {missing}"


def test_every_need_references_an_existing_job(jobs: dict) -> None:
    dangling = {
        (name, need): need
        for name, job in jobs.items()
        for need in _needs(job)
        if need not in jobs
    }
    assert not dangling, f"jobs depend on undefined jobs: {sorted(dangling)}"


def test_only_the_documented_advisory_job_is_continue_on_error(jobs: dict) -> None:
    advisory = {name for name, job in jobs.items() if job.get("continue-on-error") is True}
    assert advisory == set(ADVISORY_JOBS), (
        f"only {sorted(ADVISORY_JOBS)} may be advisory, found {sorted(advisory)}"
    )
    for name in GATE_JOBS:
        value = jobs[name].get("continue-on-error")
        assert value in (None, False), f"release gate {name} must not set continue-on-error={value!r}"


# --------------------------------------------------------------------------- #
# Blocking secret scan
# --------------------------------------------------------------------------- #
def test_secret_scan_is_blocking_and_redacted(jobs: dict) -> None:
    job = jobs["secret-scan"]
    assert job.get("continue-on-error") in (None, False)
    assert "if" not in job, "secret-scan must not be conditional: a skipped scan is a silent skip"
    scripts = " ".join(_normalise(step.get("run", "")) for step in _steps(job))
    assert "--redact" in scripts, "gitleaks must run with --redact so matches never reach the log"
    assert "--exit-code 1" in scripts, "gitleaks must return non-zero on findings"
    assert "set -euo pipefail" in scripts, "the scan script must fail fast"
    assert "zricethezav/gitleaks:v8.24.3" in scripts, "gitleaks must be pinned to a fixed version"
    assert "exit 0" not in scripts, "the scan script must not contain an explicit success escape hatch"


def test_secret_scan_uses_an_explicit_commit_range(jobs: dict) -> None:
    scripts = _run_text(jobs["secret-scan"], "scan")
    step_env = _step_named(jobs["secret-scan"], "scan").get("env") or {}
    assert step_env["PUSH_BEFORE"] == "${{ github.event.before }}"
    assert step_env["PUSH_SHA"] == "${{ github.sha }}"
    assert step_env["EVENT_NAME"] == "${{ github.event_name }}"
    assert "PUSH_BEFORE" in scripts and "PUSH_SHA" in scripts
    assert "${PUSH_BEFORE}..${PUSH_SHA}" in scripts, "incremental pushes must scan before..after"
    assert '"${EVENT_NAME}" = "workflow_dispatch"' in scripts
    assert "git fetch --no-tags origin main:refs/remotes/origin/main" in scripts
    assert "git merge-base" in scripts
    assert "refs/heads/release/*" in scripts
    assert "git rev-list --count" in scripts
    assert "dispatch release range is unexpectedly empty" in scripts
    assert "release HEAD is unrelated to origin/main" in scripts
    # New branches must still produce a real, bounded range: not "scan nothing"
    # (silent skip) and not "scan all history" (permanently red on the old
    # frontend/.env incident). The pushed ref itself has to be excluded from the
    # "other remote branches" set, otherwise the range collapses to all history.
    assert "git rev-list" in scripts, "new-branch pushes must derive a bounded range"
    assert "git for-each-ref" in scripts and 'refs/remotes/origin/${PUSH_REF}' in scripts
    assert step_env.get("PUSH_REF") == "${{ github.ref_name }}"


# --------------------------------------------------------------------------- #
# Compose validation gate
# --------------------------------------------------------------------------- #
def test_compose_config_runs_the_validator_script(jobs: dict) -> None:
    job = jobs["compose-config"]
    assert job.get("continue-on-error") in (None, False)
    scripts = " ".join(_normalise(step.get("run", "")) for step in _steps(job))
    assert "scripts/ci_validate_compose.sh" in scripts


def test_dev_image_gates_are_blocking_local_evidence_only(jobs: dict) -> None:
    job = jobs["dev-image-gates"]
    assert job.get("continue-on-error") in (None, False)
    condition = _normalise(job.get("if", ""))
    assert condition == "github.event_name == 'push' && github.ref == 'refs/heads/dev'"
    assert "pull_request" not in condition
    steps = _steps(job)
    build = _step_using(job, "docker/build-push-action")
    assert build["with"]["load"] is True
    assert build["with"]["push"] is False
    assert "${{ env.LOCAL_IMAGE }}" in str(build["with"]["tags"])
    assert not any("docker/login-action" in str(step.get("uses", "")) for step in steps)
    trivy = _step_using(job, "aquasecurity/trivy-action")
    sbom = _step_using(job, "anchore/sbom-action")
    assert trivy["with"]["image-ref"] == "${{ env.LOCAL_IMAGE }}"
    assert sbom["with"]["image"] == "${{ env.LOCAL_IMAGE }}"
    assert str(trivy["with"]["exit-code"]) == "1"
    assert sbom["with"]["format"] == "cyclonedx-json"
    assert _step_named(job, "Upload dev Trivy scan artifact").get("if") == "always()"
    assert _step_named(job, "Upload dev image SBOM artifact").get("if") == "always()"


def test_compose_validator_script_parses() -> None:
    assert COMPOSE_VALIDATOR.is_file(), "scripts/ci_validate_compose.sh is missing"
    bash = shutil.which("bash")
    if bash is None:  # pragma: no cover - bash is present wherever this repo runs
        pytest.skip("bash not available")
    result = subprocess.run(
        [bash, "-n", str(COMPOSE_VALIDATOR)],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr


def test_compose_validator_asserts_the_production_invariants() -> None:
    script = COMPOSE_VALIDATOR.read_text(encoding="utf-8")
    assert "config --format json" in script, "the validator must inspect the resolved model"
    assert "--profile monitoring" in script, "prometheus/grafana overlays must be resolved too"
    assert "only caddy may publish host ports" in script
    assert "API_IMAGE" in script, "the validator must assert the api image comes from API_IMAGE"
    assert "expect_config_failure API_IMAGE" in script, "missing API_IMAGE must fail closed"
    assert "expect_config_failure TRAVEL_DOMAIN" in script


@pytest.mark.skipif(
    not shutil.which("bash") or not shutil.which("docker"),
    reason="docker CLI + bash required for the offline Compose validation",
)
def test_compose_validator_runs_offline() -> None:
    docker_ok = subprocess.run(
        [shutil.which("docker") or "docker", "info"],
        capture_output=True,
        text=True,
        timeout=120,
    )
    if docker_ok.returncode != 0:
        pytest.skip("docker daemon not reachable")
    result = subprocess.run(
        [shutil.which("bash") or "bash", str(COMPOSE_VALIDATOR)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert result.returncode == 0, result.stderr
    assert "only caddy publishes host ports" in result.stdout
    assert "unset API_IMAGE" in result.stdout


# --------------------------------------------------------------------------- #
# Image build / scan / SBOM share one immutable digest
# --------------------------------------------------------------------------- #
def test_image_build_publishes_outputs(jobs: dict) -> None:
    job = jobs["image-build"]
    assert job["outputs"]["digest"] == "${{ steps.build.outputs.digest }}"
    assert "image" not in job["outputs"], "secret-derived image names must not cross job outputs"
    build = _step_using(job, "docker/build-push-action")
    assert build["id"] == "build"
    assert build["with"]["push"] is True
    assert _normalise(build["with"]["tags"]) == (
        "${{ steps.meta.outputs.image }}:staging-${{ github.sha }}"
    ), "the staging tag must carry the tested git SHA and the pinned image name"


def test_image_scan_and_sbom_depend_only_on_image_build(jobs: dict) -> None:
    assert _needs(jobs["image-scan"]) == ["image-build"]
    assert _needs(jobs["image-sbom"]) == ["image-build"]


def test_image_scan_is_blocking_on_critical_and_high(jobs: dict) -> None:
    job = jobs["image-scan"]
    assert job["env"]["IMAGE_REPOSITORY"] == "${{ secrets.DOCKERHUB_USERNAME }}/llm-travel-agent"
    assert job.get("continue-on-error") in (None, False)
    trivy = _step_using(job, "aquasecurity/trivy-action")
    assert trivy["with"]["image-ref"] == DIGEST_ADDRESSED_REF
    assert str(trivy["with"]["exit-code"]) == "1"
    assert trivy["with"]["severity"] == "CRITICAL,HIGH"
    assert trivy["with"]["ignore-unfixed"] is True
    upload = _step_using(job, "actions/upload-artifact")
    assert upload.get("if") == "always()", "scan evidence must be uploaded even when the gate fails"


def test_image_sbom_is_generated_for_the_same_digest(jobs: dict) -> None:
    job = jobs["image-sbom"]
    assert job["env"]["IMAGE_REPOSITORY"] == "${{ secrets.DOCKERHUB_USERNAME }}/llm-travel-agent"
    assert job.get("continue-on-error") in (None, False)
    sbom = _step_using(job, "anchore/sbom-action")
    assert sbom["with"]["image"] == DIGEST_ADDRESSED_REF
    assert sbom["with"]["format"] == "cyclonedx-json"
    upload = _step_using(job, "actions/upload-artifact")
    assert upload["with"]["name"] == "image-sbom-cyclonedx"
    assert upload.get("if") == "always()", "SBOM evidence must be uploaded even when the job fails"


def test_scan_sbom_and_promote_address_the_identical_digest(jobs: dict) -> None:
    trivy_ref = _step_using(jobs["image-scan"], "aquasecurity/trivy-action")["with"]["image-ref"]
    sbom_ref = _step_using(jobs["image-sbom"], "anchore/sbom-action")["with"]["image"]
    assert _normalise(trivy_ref) == DIGEST_ADDRESSED_REF
    assert _normalise(sbom_ref) == DIGEST_ADDRESSED_REF
    assert _normalise(trivy_ref) == _normalise(sbom_ref), "scan and SBOM must analyse the same digest"
    promote_script = _run_text(jobs["promote"], "Promote scanned digest")
    assert '"$IMAGE_REPOSITORY@${{ needs.image-build.outputs.digest }}"' in promote_script
    assert "needs.image-build.outputs.image" not in promote_script


# --------------------------------------------------------------------------- #
# Promotion and auto-merge
# --------------------------------------------------------------------------- #
def test_promote_requires_every_gate(jobs: dict) -> None:
    needs = _needs(jobs["promote"])
    for gate in ("image-build", "image-scan", "image-sbom", "auto-merge"):
        assert gate in needs, f"promote must need {gate}"
    job = jobs["promote"]
    assert job.get("environment") == "production"
    assert job.get("continue-on-error") in (None, False)
    condition = _normalise(job.get("if", ""))
    assert "always()" not in condition, "promote must not use always(): skipped gates must skip promotion"
    for gate in ("image-build", "image-scan", "image-sbom", "auto-merge"):
        assert f"needs.{gate}.result == 'success'" in condition
    assert DEV_ONLY in condition


def test_promote_retags_instead_of_rebuilding(jobs: dict) -> None:
    job = jobs["promote"]
    used = [str(step.get("uses", "")) for step in _steps(job)]
    assert not any("build-push-action" in uses for uses in used), "promote must not rebuild the image"
    scripts = " ".join(_normalise(step.get("run", "")) for step in _steps(job))
    assert "imagetools create" in scripts
    assert '--tag "$IMAGE_REPOSITORY:latest"' in scripts
    assert "needs.image-build.outputs.image" not in scripts
    assert "docker build " not in scripts and "buildx build" not in scripts


def test_auto_merge_requires_the_release_gates(jobs: dict) -> None:
    needs = _needs(jobs["auto-merge"])
    for gate in ("image-scan", "image-sbom", "frontend-levasion", "secret-scan", "compose-config"):
        assert gate in needs, f"auto-merge must need {gate}"
    scripts = " ".join(_normalise(step.get("run", "")) for step in _steps(jobs["auto-merge"]))
    assert "git merge-base --is-ancestor origin/main origin/dev" in scripts


def test_registry_jobs_have_explicit_release_paths(jobs: dict) -> None:
    """Registry work is dev-push gated, with an explicit release dispatch exception."""
    dev_push = (
        "github.event_name == 'push' && github.ref == 'refs/heads/dev' && "
        "vars.CI_RELEASE_AUTOMATION == 'enabled'"
    )
    manual_release = (
        "github.event_name == 'workflow_dispatch' && "
        "startsWith(github.ref, 'refs/heads/release/') && "
        "inputs.run_image_gates == true"
    )
    for name in ("image-build", "image-scan", "image-sbom"):
        condition = _normalise(jobs[name].get("if", ""))
        assert dev_push in condition, f"{name} must support owner-enabled dev pushes"
        assert manual_release in condition, f"{name} must support only explicit release dispatches"
        assert "pull_request" not in condition

    for name in ("promote", "auto-merge"):
        condition = _normalise(jobs[name].get("if", ""))
        assert condition.startswith(dev_push), f"{name} should be restricted to dev pushes"
        assert "workflow_dispatch" not in condition
