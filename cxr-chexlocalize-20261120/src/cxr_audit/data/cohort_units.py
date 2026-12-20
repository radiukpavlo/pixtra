"""Local S01 study batches: integrity-checked reuse, never acceptance promotion."""
from __future__ import annotations

import json
import re
from datetime import datetime, timedelta
from pathlib import Path
from uuid import uuid4

from cxr_audit.data.padchest_gr import BindingError
from cxr_audit.provenance.hashing import sha256_file, sha256_json
from cxr_audit.provenance.status import fsync_dir, utc_now, write_json_atomic


def _unlinked(path: Path) -> None:
    path = Path(path)
    if not path.is_absolute():
        raise BindingError("S01 study cache paths must be absolute; relative paths are refused")
    if any(part.is_symlink() for part in (path, *path.parents)) or path != path.resolve():
        raise BindingError("S01 study cache contains a linked path")


def _read(path: Path):
    _unlinked(path)
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError) as exc:
        raise BindingError("S01 study cache evidence is unreadable") from exc


class StudyUnitCache:
    """A single-writer cache bound to the complete ordered admitted source inputs.

    Completed unit directories are immutable. Abandoned UUID partials remain as
    evidence and are never adopted. Hashes detect corruption, not malicious
    coordinated rewriting. No filesystem lock or automatic cleanup is provided.
    """

    def __init__(self, root, *, publication_identity, inputs, unit_size, execution, forbidden):
        if execution is None or execution.stage != "S01":
            raise BindingError("S01 study cache requires a verified S01 execution")
        if type(unit_size) is not int or unit_size < 1:
            raise BindingError("S01 study cache unit size must be a positive integer")
        execution.require_unchanged()
        self.root = Path(root)
        _unlinked(self.root)
        for path in forbidden:
            path = Path(path).resolve()
            resolved = self.root.resolve()
            if resolved == path or resolved.is_relative_to(path) or path.is_relative_to(resolved):
                raise BindingError("S01 study cache overlaps source or candidate paths")
        self.execution = execution
        self.inputs = inputs
        self.unit_size = unit_size
        self.identity = {"schema": "cxr_audit.s01_study_cache/1", "scope": "train_only_computation",
                         "publication_identity": publication_identity, "unit_size": unit_size,
                         "source_count": len(inputs), "source_inputs_sha256": sha256_json(inputs)}
        self.identity_hash = sha256_json(self.identity)
        self.root.mkdir(parents=True, exist_ok=True)
        identity_path = self.root / "identity.json"
        if identity_path.exists() or identity_path.is_symlink():
            if _read(identity_path) != self.identity:
                raise BindingError("S01 study cache identity differs")
        else:
            if any(self.root.iterdir()):
                raise BindingError("S01 study cache has evidence without an identity; preserve and refuse")
            write_json_atomic(identity_path, self.identity)
        self.identity_file_hash = sha256_file(identity_path)
        self.receipts = []
        self.reused = 0
        self.computed = 0
        total = (len(inputs) + unit_size - 1) // unit_size
        expected = {f"unit-{i:06d}" for i in range(total)}
        for item in self.root.iterdir():
            _unlinked(item)
            if item.name == "identity.json":
                continue
            if item.name not in expected and not re.fullmatch(r"unit-[0-9]{6,}\.[0-9a-f]{32}\.partial", item.name):
                raise BindingError("S01 study cache contains an unexpected entry")
            if not item.is_dir():
                raise BindingError("S01 study cache unit must be a directory")

    def _execution_record(self, record):
        expected = {"schema": "cxr_audit.code_execution/1", "scope": "code_identity_only", "stage": "S01",
                    "run_id": self.execution.run_id, "code_commit": self.execution.code_commit, "dirty": False}
        if (not isinstance(record, dict) or set(record) != {*expected, "started_utc", "recorded_utc"}
                or any(record.get(k) != v for k, v in expected.items()) or record["dirty"] is not False):
            raise BindingError("S01 study cache execution identity differs")
        try:
            start, end = [datetime.fromisoformat(record[k])
                          for k in ("started_utc", "recorded_utc")]
            now = datetime.fromisoformat(utc_now())
            if any(value.utcoffset() != timedelta(0) for value in (start, end)) or not start <= end <= now:
                raise ValueError
        except (TypeError, ValueError, AttributeError) as exc:
            raise BindingError("S01 study cache execution timestamps are invalid") from exc

    def _read_unit(self, directory, identity, validate):
        _unlinked(directory)
        if not directory.is_dir() or {p.name for p in directory.iterdir()} != {"payload.json", "receipt.json"}:
            raise BindingError("S01 study cache completed inventory differs")
        receipt = _read(directory / "receipt.json")
        if (not isinstance(receipt, dict)
                or set(receipt) != {"schema", "status", "identity", "payload_sha256", "code_execution"}
                or receipt["schema"] != "cxr_audit.s01_study_unit/1" or receipt["status"] != "COMPUTED_NOT_ACCEPTED"
                or receipt["identity"] != identity):
            raise BindingError("S01 study cache unit identity differs")
        self._execution_record(receipt["code_execution"])
        payload_path = directory / "payload.json"
        _unlinked(payload_path)
        if sha256_file(payload_path) != receipt["payload_sha256"]:
            raise BindingError("S01 study cache payload hash differs")
        payload = _read(payload_path)
        validate(payload)
        return payload, receipt

    def batch(self, index, *, compute, validate):
        self.execution.require_unchanged()
        start = index * self.unit_size
        batch_inputs = self.inputs[start:start + self.unit_size]
        identity = {"cache_identity_sha256": self.identity_hash, "index": index, "start": start,
                    "source_count": len(batch_inputs), "source_inputs_sha256": sha256_json(batch_inputs)}
        target = self.root / f"unit-{index:06d}"
        if target.exists() or target.is_symlink():
            payload, receipt = self._read_unit(target, identity, validate)
            self.reused += 1
        else:
            partial = target.with_name(target.name + "." + uuid4().hex + ".partial")
            partial.mkdir()
            payload = compute()
            if sha256_json(batch_inputs) != identity["source_inputs_sha256"]:
                raise BindingError("S01 study cache inputs changed during computation")
            validate(payload)
            write_json_atomic(partial / "payload.json", payload)
            receipt = {"schema": "cxr_audit.s01_study_unit/1", "status": "COMPUTED_NOT_ACCEPTED",
                       "identity": identity, "payload_sha256": sha256_file(partial / "payload.json"),
                       "code_execution": self.execution.record()}
            write_json_atomic(partial / "receipt.json", receipt)
            payload, receipt = self._read_unit(partial, identity, validate)
            self.execution.require_unchanged()
            if target.exists() or target.is_symlink():
                raise BindingError("S01 study cache unit destination appeared; preserve and refuse")
            _unlinked(target)
            partial.rename(target)
            fsync_dir(self.root)
            self.computed += 1
        self.receipts.append({"unit": target.name, "receipt_sha256": sha256_file(target / "receipt.json"),
                              "payload_sha256": receipt["payload_sha256"], "source_count": len(batch_inputs)})
        return payload

    def verify(self):
        self.execution.require_unchanged()
        _unlinked(self.root)
        if sha256_json(self.inputs) != self.identity["source_inputs_sha256"]:
            raise BindingError("S01 study cache inputs changed during construction")
        _unlinked(self.root / "identity.json")
        if sha256_file(self.root / "identity.json") != self.identity_file_hash:
            raise BindingError("S01 study cache identity changed during construction")
        for item in self.receipts:
            directory = self.root / item["unit"]
            _unlinked(directory)
            if {p.name for p in directory.iterdir()} != {"payload.json", "receipt.json"}:
                raise BindingError("S01 study cache completed inventory differs")
            for name in ("receipt", "payload"):
                path = self.root / item["unit"] / (name + ".json")
                _unlinked(path)
                if sha256_file(path) != item[name + "_sha256"]:
                    raise BindingError("S01 study cache evidence changed during construction")

    def summary(self):
        self.verify()
        return {"schema": "cxr_audit.s01_study_cache_use/1", "scope": "train_only_computation",
                "status": "COMPUTED_NOT_ACCEPTED", "cache_identity_sha256": self.identity_hash,
                "identity_file_sha256": self.identity_file_hash, "unit_size": self.unit_size,
                "units_computed": self.computed, "units_reused": self.reused, "units": self.receipts,
                "code_execution": self.execution.record(), "lost_work_seconds": None,
                "lost_work_status": "UNKNOWN", "full_resume_acceptance": False}
