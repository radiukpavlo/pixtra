"""Local S03 inspection input receipts, with bounded byte and link checks."""
from __future__ import annotations

import json
from copy import deepcopy
from hashlib import sha256
from pathlib import Path

import yaml

from cxr_audit.cloud.allowlist import CloudPolicyError
from cxr_audit.provenance.hashing import sha256_file


def require_unlinked(path: Path) -> None:
    path = Path(path)
    if not path.is_absolute():
        raise CloudPolicyError("Dry-run evidence/input paths must be absolute; relative paths are refused")
    if any(part.is_symlink() for part in (path, *path.parents)) or path != path.resolve():
        raise CloudPolicyError("Dry-run evidence/input path is linked; preserve existing files")


class StagingSnapshot:
    """Record bytes actually parsed; private local paths never enter the report.

    This does not lock files, authenticate approvals, or establish full stage
    provenance. Rechecks refuse drift without repairing or removing evidence.
    """

    def __init__(self):
        self._files = []

    def _read(self, path: Path, *, role: str, name: str, parser):
        require_unlinked(path)
        raw = path.read_bytes()
        require_unlinked(path)
        record = {"role": role, "name": name, "bytes": len(raw), "sha256": sha256(raw).hexdigest()}
        self._files.append((path, record))
        return parser(raw.decode("utf-8"))

    def read_json(self, path: Path, *, role: str, name: str):
        return self._read(path, role=role, name=name, parser=json.loads)

    def read_yaml(self, path: Path, *, name: str):
        result = self._read(path, role="configuration", name=name, parser=yaml.safe_load)
        if not isinstance(result, dict):
            raise CloudPolicyError("Dry-run configuration must contain a mapping")
        return result

    def verify(self):
        for path, record in self._files:
            require_unlinked(path)
            if not path.is_file() or path.stat().st_size != record["bytes"] or sha256_file(path) != record["sha256"]:
                raise CloudPolicyError("Dry-run input evidence changed during inspection; preserve existing files")

    def records(self):
        return deepcopy([record for _, record in self._files])
