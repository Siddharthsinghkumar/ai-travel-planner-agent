from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest


SCRIPT = Path(__file__).parents[1] / "scripts" / "create_pilot_invites.py"
SPEC = importlib.util.spec_from_file_location("create_pilot_invites", SCRIPT)
assert SPEC and SPEC.loader
invites = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(invites)


def test_build_mapping_is_unique_and_parser_compatible(monkeypatch):
    values = iter(("synthetic-token-0001", "synthetic-token-0002"))
    monkeypatch.setattr(invites.secrets, "token_urlsafe", lambda _size: next(values))

    mapping = invites.build_mapping(2, principal_prefix="pilot")

    assert mapping == "pilot-0001:synthetic-token-0001,pilot-0002:synthetic-token-0002\n"
    assert invites._tokens_from_csv(mapping) == {
        "synthetic-token-0001": "pilot-0001",
        "synthetic-token-0002": "pilot-0002",
    }


def test_write_mapping_is_mode_600_and_never_overwrites(tmp_path):
    path = tmp_path / "invites.env"
    invites.write_mapping("pilot-0001:synthetic-token-0001\n", path)

    assert path.read_text() == "pilot-0001:synthetic-token-0001\n"
    assert os.stat(path).st_mode & 0o777 == 0o600
    with pytest.raises(invites.InviteProvisioningError, match="already exists"):
        invites.write_mapping("replacement\n", path)
    assert path.read_text() == "pilot-0001:synthetic-token-0001\n"


def test_rejects_worktree_path_and_invalid_inputs(tmp_path):
    with pytest.raises(invites.InviteProvisioningError, match="outside"):
        invites.write_mapping("synthetic\n", SCRIPT.parent / "should-not-write")
    with pytest.raises(invites.InviteProvisioningError, match="count"):
        invites.build_mapping(0)
    with pytest.raises(invites.InviteProvisioningError, match="count"):
        invites.build_mapping(invites.MAX_INVITES + 1)
    with pytest.raises(invites.InviteProvisioningError, match="principal prefix"):
        invites.build_mapping(1, principal_prefix="bad:prefix")


def test_main_does_not_print_token(monkeypatch, tmp_path, capsys):
    token = "synthetic-token-not-for-invite-output"
    monkeypatch.setattr(invites.secrets, "token_urlsafe", lambda _size: token)
    output = tmp_path / "mapping.env"

    assert invites.main(["--count", "1", "--output", str(output)]) == 0
    captured = capsys.readouterr()
    assert token not in captured.out
    assert token not in captured.err


def test_documented_script_invocation_works_without_pythonpath(tmp_path):
    output = tmp_path / "mapping.env"
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)

    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--count", "1", "--output", str(output)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )

    assert result.returncode == 0, result.stderr + result.stdout
    assert output.exists()
    assert os.stat(output).st_mode & 0o777 == 0o600
    token = output.read_text(encoding="utf-8").strip().split(":", 1)[1]
    assert token
    assert token not in result.stdout
    assert token not in result.stderr
