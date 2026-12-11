"""Static safety contract for the release workflow.

These tests intentionally do not contact GitHub, Docker Hub, or a production
environment. They protect the event and approval guards that make remote runs
safe to request.
"""

from pathlib import Path

import yaml


WORKFLOW = Path(__file__).parents[1] / ".github" / "workflows" / "ci.yml"


def _workflow() -> dict:
    data = yaml.safe_load(WORKFLOW.read_text())
    # PyYAML 1.1 interprets the YAML 1.2 key ``on`` as boolean True.
    return data.get("on", data.get(True)), data["jobs"]


def test_pr_and_dispatch_triggers_are_present_and_scoped() -> None:
    triggers, _ = _workflow()
    assert triggers["pull_request"] == {"branches": ["dev"]}
    dispatch = triggers["workflow_dispatch"]
    assert dispatch["inputs"]["run_image_gates"]["default"] is False
    assert dispatch["inputs"]["run_image_gates"]["type"] == "boolean"


def test_workflow_token_permissions_are_read_only_by_default() -> None:
    data = yaml.safe_load(WORKFLOW.read_text())
    permissions = data["permissions"]
    assert permissions == {"contents": "read"}


def test_publishing_jobs_are_owner_guarded_and_event_scoped() -> None:
    _, jobs = _workflow()
    auto_merge_if = jobs["auto-merge"]["if"]
    promote_if = jobs["promote"]["if"]
    for condition in (auto_merge_if, promote_if):
        assert "github.event_name == 'push'" in condition
        assert "github.ref == 'refs/heads/dev'" in condition
        assert "vars.CI_RELEASE_AUTOMATION == 'enabled'" in condition
    assert "vars.CI_PRODUCTION_PROMOTION == 'enabled'" in promote_if
    assert "github.event_name == 'workflow_dispatch'" not in auto_merge_if
    assert "github.event_name == 'workflow_dispatch'" not in promote_if


def test_manual_image_path_is_release_only_and_explicit() -> None:
    _, jobs = _workflow()
    for name in ("image-build", "image-scan", "image-sbom"):
        condition = jobs[name]["if"]
        assert "github.event_name == 'workflow_dispatch'" in condition
        assert "startsWith(github.ref, 'refs/heads/release/')" in condition
        assert "inputs.run_image_gates == true" in condition
    assert "staging-${{ github.sha }}" in WORKFLOW.read_text()

