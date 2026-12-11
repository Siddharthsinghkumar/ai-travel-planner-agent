import os
import hashlib
import subprocess
from pathlib import Path


ROOT = Path(__file__).parents[1]
SCRIPT = ROOT / "deploy" / "backup" / "pg_restore_test.sh"
COMPOSE_RESTORE = ROOT / "deploy" / "backup" / "compose_pg_restore_test.sh"
COMPOSE_BACKUP = ROOT / "deploy" / "backup" / "compose_pg_backup.sh"


def fake_pg_tools(tmp_path: Path) -> Path:
    bindir = tmp_path / "bin"
    bindir.mkdir()
    (bindir / "psql").write_text(
        """#!/usr/bin/env bash
set -euo pipefail
args="$*"
if [[ "$args" == *pg_database* ]]; then
  [[ "${FAKE_EXISTING:-0}" == 1 ]] && echo 1
elif [[ "$args" == *'FROM pg_tables'* ]]; then
  printf 'alpha\\nmarker\\n'
elif [[ "$args" == *'pilot_restore_marker'* ]]; then
  echo known-marker
elif [[ "$args" == *'COUNT(*) FROM "alpha"'* ]]; then
  if [[ "$args" == *'llm_travel_restore_test'* && "${FAKE_MISMATCH:-0}" == 1 ]]; then echo 3; else echo 2; fi
elif [[ "$args" == *'COUNT(*) FROM "marker"'* ]]; then
  echo 1
fi
""",
        encoding="utf-8",
    )
    for name in ("createdb", "dropdb", "pg_restore"):
        (bindir / name).write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
    for path in bindir.iterdir():
        path.chmod(0o755)
    return bindir


def invoke(tmp_path: Path, **extra):
    backup = tmp_path / "fixture.dump"
    backup.write_text("fixture", encoding="utf-8")
    checksum = hashlib.sha256(backup.read_bytes()).hexdigest()
    (tmp_path / "fixture.dump.manifest").write_text(
        f"backup_sha256={checksum}\nalpha\t2\nmarker\t1\n", encoding="utf-8"
    )
    env = os.environ.copy()
    env.update(
        {
            "PATH": f"{fake_pg_tools(tmp_path)}:{env['PATH']}",
            "PGUSER": "fixture-user",
            "PGPASSWORD": "fixture-password",
            "PGDATABASE": "fixture-source",
            **extra,
        }
    )
    return subprocess.run([str(SCRIPT), str(backup)], env=env, capture_output=True, text=True)


def test_existing_scratch_is_never_dropped_by_default(tmp_path):
    result = invoke(tmp_path, FAKE_EXISTING="1")
    assert result.returncode == 3
    assert "already exists" in result.stderr


def test_restore_fails_against_bad_restored_fixture(tmp_path):
    result = invoke(tmp_path, FAKE_MISMATCH="1")
    assert result.returncode == 1
    assert "row count mismatch" in result.stderr
    assert "backup-bound snapshot" in result.stdout


# ---------------------------------------------------------------------------
# Compose wrappers: the pre-flight contract is checked without Docker.
# Every case below bails out before any `docker compose` call, so the tests
# stay hermetic on machines without a running daemon.
# ---------------------------------------------------------------------------


def compose_invoke(script: Path, args=(), **env_extra):
    env = os.environ.copy()
    # Keep an inherited COMPOSE_* from leaking into the assertions.
    for key in ("COMPOSE_ENV_FILE", "COMPOSE_FILE", "COMPOSE_PROJECT_NAME", "BACKUP_DIR"):
        env.pop(key, None)
    env.update(env_extra)
    return subprocess.run(
        [str(script), *args], env=env, capture_output=True, text=True, cwd=ROOT
    )


def write_dump_pair(tmp_path: Path, *, corrupt: bool = False) -> Path:
    backup = tmp_path / "fixture.dump"
    backup.write_bytes(b"fixture-dump")
    digest = hashlib.sha256(backup.read_bytes()).hexdigest()
    (tmp_path / "fixture.dump.manifest").write_text(
        f"backup_sha256={digest}\ndatabase=fixture_db\nalpha\t2\nmarker\t1\n",
        encoding="utf-8",
    )
    if corrupt:
        backup.write_bytes(b"fixture-dump-tampered")
    return backup


def test_compose_restore_requires_a_backup_argument(tmp_path):
    result = compose_invoke(COMPOSE_RESTORE, COMPOSE_ENV_FILE=str(tmp_path / "compose.env"))
    assert result.returncode == 2
    assert "Usage:" in result.stderr


def test_compose_restore_requires_the_backup_bound_manifest(tmp_path):
    backup = tmp_path / "orphan.dump"
    backup.write_bytes(b"fixture-dump")
    result = compose_invoke(
        COMPOSE_RESTORE,
        [str(backup)],
        COMPOSE_ENV_FILE=str(tmp_path / "compose.env"),
    )
    assert result.returncode == 2
    assert "backup-bound manifest not found" in result.stderr


def test_compose_restore_requires_marker_value_when_marker_table_is_set(tmp_path):
    backup = write_dump_pair(tmp_path)
    (tmp_path / "compose.env").write_text("POSTGRES_DB=fixture_db\n", encoding="utf-8")
    result = compose_invoke(
        COMPOSE_RESTORE,
        [str(backup)],
        COMPOSE_ENV_FILE=str(tmp_path / "compose.env"),
        EXPECTED_MARKER_TABLE="marker",
    )
    assert result.returncode == 2
    assert "EXPECTED_MARKER_VALUE is required" in result.stderr


def test_compose_restore_rejects_unsafe_sql_identifiers(tmp_path):
    backup = write_dump_pair(tmp_path)
    (tmp_path / "compose.env").write_text("POSTGRES_DB=fixture_db\n", encoding="utf-8")
    result = compose_invoke(
        COMPOSE_RESTORE,
        [str(backup)],
        COMPOSE_ENV_FILE=str(tmp_path / "compose.env"),
        SCRATCH_DB="scratch;DROP DATABASE fixture_db",
    )
    assert result.returncode == 2
    assert "unsafe SQL identifier" in result.stderr


def test_compose_restore_refuses_tampered_dump_against_manifest(tmp_path):
    backup = write_dump_pair(tmp_path, corrupt=True)
    (tmp_path / "compose.env").write_text("POSTGRES_DB=fixture_db\n", encoding="utf-8")
    result = compose_invoke(
        COMPOSE_RESTORE,
        [str(backup)],
        COMPOSE_ENV_FILE=str(tmp_path / "compose.env"),
    )
    assert result.returncode == 1
    assert "checksum mismatch" in result.stderr


def test_compose_restore_requires_compose_env_file(tmp_path):
    backup = write_dump_pair(tmp_path)
    result = compose_invoke(
        COMPOSE_RESTORE,
        [str(backup)],
        COMPOSE_ENV_FILE=str(tmp_path / "absent-compose.env"),
    )
    assert result.returncode == 2
    assert "compose env file not found" in result.stderr


def test_compose_backup_requires_compose_env_file(tmp_path):
    result = compose_invoke(
        COMPOSE_BACKUP,
        COMPOSE_ENV_FILE=str(tmp_path / "absent-compose.env"),
        BACKUP_DIR=str(tmp_path / "backups"),
    )
    assert result.returncode == 2
    assert "compose env file not found" in result.stderr


def test_compose_backup_rejects_bad_retain_count(tmp_path):
    env_file = tmp_path / "compose.env"
    env_file.write_text("POSTGRES_DB=fixture_db\n", encoding="utf-8")
    result = compose_invoke(
        COMPOSE_BACKUP,
        COMPOSE_ENV_FILE=str(env_file),
        BACKUP_DIR=str(tmp_path / "backups"),
        RETAIN_COUNT="fourteen",
    )
    assert result.returncode == 2
    assert "RETAIN_COUNT must be a positive integer" in result.stderr
