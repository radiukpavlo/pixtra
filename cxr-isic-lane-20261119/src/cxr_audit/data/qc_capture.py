"""Byte-capture layer for the future S01 computational-QC inspector.

No receipt is published and no observation is authenticated here. Downstream
checks must verify the source DAG, QC/mask/technical dispositions and code pins.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from cxr_audit.cloud.copy_source import _Inputs, _path
from cxr_audit.data.qc_verification import QCInspectionError
from cxr_audit.provenance import acceptance_components as ac
from cxr_audit.provenance.hashing import is_sha256, sha256_json

SCHEMA = "cxr_audit.qc_component_capture/1"
GROUPS = {
    "qc_bundle": {"triage": "qc/triage.parquet", "manual": "qc/manual_review.parquet", "summary": "qc/summary.json"},
    "mask_population": {"records": "chexmask/mask_records_padchest_gr.parquet", "diagnostics": "mask_diagnostics.json",
                        "provenance": "B_padchest_gr.provenance.parquet"},
    "disposition_evidence": {"B": "train/B_padchest_gr.parquet", "Y": "train/Y_padchest_gr.parquet",
                             "exclusions": "cohort_exclusions.parquet", "allocations": "train_allocations.parquet"},
}


def _require(condition: bool) -> None:
    if not condition:
        raise QCInspectionError("QC capture bindings differ; preserve evidence")


def _strict_json(raw: bytes) -> Any:
    def pairs(items):
        result = {}
        for key, value in items:
            _require(key not in result)
            result[key] = value
        return result

    def number(value):
        result = float(value)
        _require(math.isfinite(result))
        return result

    def constant(_):
        raise QCInspectionError("QC capture JSON contains a nonfinite value")

    return json.loads(raw, object_pairs_hook=pairs, parse_float=number, parse_constant=constant)


def _validate_ref(value):
    _require(type(value) is dict and set(value) == {"path", "sha256", "bytes"}
             and type(value["path"]) is str and is_sha256(value["sha256"])
             and type(value["bytes"]) is int and value["bytes"] > 0)
    return _path(value["path"])


def _ref(value, snapshot):
    path = _validate_ref(value)
    return path, snapshot.capture(path, digest=value["sha256"], size=value["bytes"], decode=True)


@dataclass
class CapturedQCInputs:
    """Private captured bytes, never serializable as an admission receipt."""
    descriptor_sha256: str
    candidate_root: Path
    manifest: dict
    files: dict[str, bytes]
    policy_bytes: dict[str, bytes]
    snapshot: _Inputs
    graph: dict

    def verify_unchanged(self) -> None:
        try:
            self.snapshot.verify()
            _inventory(self.candidate_root, self.manifest)
        except (PermissionError, OSError, TypeError, ValueError):
            raise QCInspectionError("QC captured input changed; preserve evidence") from None


def _inventory(root: Path, manifest: dict) -> None:
    expected = set(manifest["files"]) | {"B_padchest_gr.manifest.json", "publication.integrity.json"}
    actual = set()
    for path in root.rglob("*"):
        _path(path)
        _require(path.is_file() or path.is_dir())
        if path.is_file():
            actual.add(path.relative_to(root).as_posix())
    _require(actual == expected)


def load_qc_capture(capture: Path) -> CapturedQCInputs:
    """Capture explicit published training-only bytes; perform no QC acceptance."""
    try:
        snapshot = _Inputs()
        raw = snapshot.capture(_path(capture), decode=True)
        doc = _strict_json(raw)
        _require(type(doc) is dict and set(doc) == {"schema", "scope", "source_graph", "qc_bundle",
                 "policy_inputs", "mask_population", "disposition_evidence"}
                 and doc["schema"] == SCHEMA and doc["scope"] == "padchest_gr/train")
        # Validate all nested shapes before opening even the graph or any referenced file.
        for group, names in {**{k: set(v) for k, v in GROUPS.items()},
                             "policy_inputs": {"cohorts", "mask_binding", "registry"}}.items():
            _require(type(doc[group]) is dict and set(doc[group]) == names)
        _validate_ref(doc["source_graph"])
        for group in (*GROUPS, "policy_inputs"):
            for ref in doc[group].values():
                _validate_ref(ref)
        _, graph_raw = _ref(doc["source_graph"], snapshot)
        graph = _strict_json(graph_raw)
        nodes, _ = ac._nodes(graph)
        roles = {node["role"]: node for node in nodes.values()}
        _require({"s01_candidate", "s01_publication", "s01_source_binding"} <= set(roles))
        node = roles["s01_candidate"]
        candidate, manifest_raw = _ref({k: node[k] for k in ("path", "sha256", "bytes")}, snapshot)
        _require(candidate.name == "B_padchest_gr.manifest.json" and node["sha256"] == graph["source_s01_manifest_sha256"])
        manifest = _strict_json(manifest_raw)
        _require(type(manifest) is dict and manifest.get("schema") == "cxr_audit.s01_B_contract/2"
                 and manifest.get("stage") == "S01" and manifest.get("scope") == "train_only"
                 and manifest.get("status") == "BUILT_NOT_YET_ANALYSIS_ELIGIBLE"
                 and type(manifest.get("files")) is dict)
        root = candidate.parent
        files = {}
        needed = {v for group in GROUPS.values() for v in group.values()} | {
            "normalized_padchest_gr_train.jsonl", "B_padchest_gr.config.json", "B_padchest_gr.schema.json"}
        for name, digest in manifest["files"].items():
            _require(type(name) is str and bool(name) and not Path(name).is_absolute()
                     and not Path(name).drive and ":" not in name and "\\" not in name and all(part not in {".", "..", ""} for part in name.split("/"))
                     and is_sha256(digest))
            payload = snapshot.capture(root / name, digest=digest, decode=name in needed)
            if name in needed:
                files[name] = payload
        publication = roles["s01_publication"]
        path, publication_raw = _ref({k: publication[k] for k in ("path", "sha256", "bytes")}, snapshot)
        _require(path == root / "publication.integrity.json")
        identity = manifest.get("publication_identity")
        _require(type(identity) is dict and is_sha256(manifest.get("publication_identity_sha256"))
                 and sha256_json(identity) == manifest["publication_identity_sha256"])
        _require(_strict_json(publication_raw) == {"schema": "cxr_audit.s01_publication_integrity/1",
                 "manifest_sha256": node["sha256"], "publication_identity_sha256": manifest["publication_identity_sha256"]})
        for group, mapping in GROUPS.items():
            for name, relative in mapping.items():
                path, payload = _ref(doc[group][name], snapshot)
                _require(path == root / relative and payload == files[relative]
                         and doc[group][name]["sha256"] == manifest["files"][relative])
        _require(sha256_json(_strict_json(files["qc/summary.json"])) == sha256_json(manifest.get("qc")))
        _require(sha256_json(_strict_json(files["mask_diagnostics.json"])) == sha256_json(manifest.get("mask_diagnostics")))
        policies = {name: _ref(ref, snapshot)[1] for name, ref in doc["policy_inputs"].items()}
        result = CapturedQCInputs(hashlib.sha256(raw).hexdigest(), root, manifest, files, policies, snapshot, graph)
        result.verify_unchanged()
        return result
    except QCInspectionError:
        raise
    except (PermissionError, OSError, TypeError, ValueError, KeyError, AttributeError, OverflowError):
        raise QCInspectionError("QC capture is incomplete or invalid; preserve evidence") from None
