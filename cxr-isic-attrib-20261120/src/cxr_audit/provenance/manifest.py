"""Run manifests and git state (SPECIFICATION.md §14.2 "Provenance requirements").

A manifest lists every artifact with its byte size and SHA-256, the parent-artifact hashes, the configuration
section hashes, the git commit and dirty-tree state, the command and the status. A dirty tree makes a run
ineligible for reporting; outside a git checkout (or without git) the state is ``"unknown"``, never ``False``.
Standard library only.
"""

from __future__ import annotations

import os
import platform
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from cxr_audit._stub import stub
from cxr_audit.provenance.hashing import sha256_file
from cxr_audit.provenance.status import utc_now, write_json_atomic

UNKNOWN = "unknown"
MANIFEST_SCHEMA = "cxr_audit.run_manifest/1"


def _git(args: Sequence[str], cwd: Path) -> str | None:
    try:
        done = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, timeout=60, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout.strip() if done.returncode == 0 else None


def git_state(repo: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    """``{"commit", "dirty", "branch"}``; each is ``"unknown"`` when git or the repository is unavailable.

    ``dirty`` counts modified, staged and untracked (not ignored) files, so uncommitted code makes it ``True``.
    """

    if repo is None:
        from cxr_audit.config import repo_root

        repo = repo_root()
    cwd = Path(repo)
    if not cwd.is_dir():
        return {"commit": UNKNOWN, "dirty": UNKNOWN, "branch": UNKNOWN}
    top = _git(["rev-parse", "--show-toplevel"], cwd)
    commit = _git(["rev-parse", "HEAD"], cwd) if top else None
    if not top or not commit:
        return {"commit": UNKNOWN, "dirty": UNKNOWN, "branch": UNKNOWN}
    porcelain = _git(["status", "--porcelain", "--untracked-files=normal"], cwd)
    branch = _git(["rev-parse", "--abbrev-ref", "HEAD"], cwd)
    return {"commit": commit, "dirty": UNKNOWN if porcelain is None else bool(porcelain), "branch": branch or UNKNOWN}


def host_facts() -> dict[str, Any]:
    keys = ("CUDA_VISIBLE_DEVICES", "CUBLAS_WORKSPACE_CONFIG", "OMP_NUM_THREADS", "PYTHONHASHSEED", "PYTORCH_CUDA_ALLOC_CONF")
    return {"python": sys.version.split()[0], "platform": platform.platform(), "machine": platform.machine(),
            "env": {k: os.environ.get(k) for k in keys}}


def artifact_entry(path: str | os.PathLike[str], root: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    p = Path(path)
    rel = p.relative_to(root).as_posix() if root is not None else p.as_posix()
    return {"path": rel, "bytes": p.stat().st_size, "sha256": sha256_file(p)}


def build_manifest(*, run_id: str, stage: str, artifacts: Mapping[str, str | os.PathLike[str]],
                   root: str | os.PathLike[str] | None = None, parents: Mapping[str, str] | None = None,
                   config_hashes: Mapping[str, Any] | None = None, command: Sequence[str] | None = None,
                   status: str = "complete", extra: Mapping[str, Any] | None = None) -> dict[str, Any]:
    return {
        "schema": MANIFEST_SCHEMA,
        "run_id": run_id,
        "stage": stage,
        "status": status,
        "created_utc": utc_now(),
        "artifacts": {name: artifact_entry(path, root) for name, path in sorted(artifacts.items())},
        "parents": dict(sorted((parents or {}).items())),
        "config_hashes": dict(config_hashes or {}),
        "git": git_state(),
        "host": host_facts(),
        "command": list(command) if command is not None else list(sys.argv),
        **dict(extra or {}),
    }


def write_manifest(path: str | os.PathLike[str], manifest: Mapping[str, Any]) -> Path:
    return write_json_atomic(path, dict(manifest))


def reportable(manifest: Mapping[str, Any]) -> bool:
    """A run is reportable only from a clean tree at a known commit (§14.2)."""

    git = manifest.get("git", {})
    return git.get("dirty") is False and git.get("commit") not in (None, UNKNOWN)


def results_freeze(**options: Any) -> dict[str, Any]:
    """S19 ``results-freeze``: the results freeze record (SPECIFICATION.md §14 "Reproducibility and provenance")."""

    stub("S19", "§14.2 Provenance requirements")
