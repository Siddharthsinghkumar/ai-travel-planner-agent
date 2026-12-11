#!/usr/bin/env python3
"""Create an offline AUTH_BEARER_TOKENS mapping for pilot travelers.

The output is deliberately a server-side secret file.  This command never
prints token values and refuses to overwrite an existing file or write inside
the repository worktree.
"""

from __future__ import annotations

import argparse
import os
import re
import secrets
import sys
from pathlib import Path
from typing import Sequence

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from core.auth import _tokens_from_csv  # noqa: E402


DEFAULT_PRINCIPAL_PREFIX = "traveler"
TOKEN_BYTES = 32
# Keep the generated AUTH_BEARER_TOKENS value comfortably below typical
# process-environment limits and aligned with the intended small pilot.
MAX_INVITES = 200
_PRINCIPAL_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")


class InviteProvisioningError(ValueError):
    """Raised when invite provisioning input is unsafe or invalid."""


def _worktree_root() -> Path:
    """Return this checkout's root, independent of the caller's cwd."""

    return Path(__file__).resolve().parent.parent


def _safe_output_path(raw_path: str | os.PathLike[str]) -> Path:
    path = Path(raw_path).expanduser()
    if not path.is_absolute():
        path = Path.cwd() / path
    path = path.resolve(strict=False)
    root = _worktree_root()
    try:
        path.relative_to(root)
    except ValueError:
        return path
    raise InviteProvisioningError("output path must be outside the git worktree")


def _validate_count(count: int) -> int:
    if isinstance(count, bool) or not isinstance(count, int) or not 1 <= count <= MAX_INVITES:
        raise InviteProvisioningError(f"count must be an integer from 1 to {MAX_INVITES}")
    return count


def _validate_prefix(prefix: str) -> str:
    if not _PRINCIPAL_RE.fullmatch(prefix):
        raise InviteProvisioningError(
            "principal prefix must contain only letters, digits, '.', '_' or '-' "
            "and start with a letter or digit"
        )
    return prefix


def build_mapping(count: int, *, principal_prefix: str = DEFAULT_PRINCIPAL_PREFIX) -> str:
    """Generate and validate a parser-compatible CSV mapping in memory."""

    count = _validate_count(count)
    principal_prefix = _validate_prefix(principal_prefix)
    entries: list[str] = []
    for number in range(1, count + 1):
        principal = f"{principal_prefix}-{number:04d}"
        token = secrets.token_urlsafe(TOKEN_BYTES)
        if not _PRINCIPAL_RE.fullmatch(principal):
            raise InviteProvisioningError("generated principal ID is invalid")
        if not token or ":" in token or "," in token or len(token) < 16:
            raise InviteProvisioningError("generated token is not compatible with the auth parser")
        entries.append(f"{principal}:{token}")

    mapping = ",".join(entries)
    parsed = _tokens_from_csv(mapping)
    if len(parsed) != count:
        raise InviteProvisioningError("generated mapping failed AUTH_BEARER_TOKENS parser validation")
    return mapping + "\n"


def write_mapping(mapping: str, output_path: str | os.PathLike[str]) -> Path:
    """Write mapping once, with restrictive permissions and no replacement."""

    path = _safe_output_path(output_path)
    if not path.parent.is_dir():
        raise InviteProvisioningError("output parent directory does not exist")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    try:
        fd = os.open(path, flags, 0o600)
    except FileExistsError as exc:
        raise InviteProvisioningError("output file already exists; refusing to overwrite") from exc
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            handle.write(mapping)
            handle.flush()
            os.fsync(handle.fileno())
    except Exception:
        # Do not remove a file after creation: preserving evidence is safer
        # than risking deletion of a path unexpectedly replaced by a race.
        raise
    return path


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, required=True, help=f"number of traveler invites (1-{MAX_INVITES})")
    parser.add_argument("--output", required=True, help="new secret mapping file outside this git worktree")
    parser.add_argument("--principal-prefix", default=DEFAULT_PRINCIPAL_PREFIX)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    try:
        args = _parser().parse_args(argv)
        mapping = build_mapping(args.count, principal_prefix=args.principal_prefix)
        path = write_mapping(mapping, args.output)
    except (InviteProvisioningError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(f"created {args.count} invite mappings at {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
