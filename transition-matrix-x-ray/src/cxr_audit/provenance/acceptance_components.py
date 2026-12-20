"""Local component-DAG inspection; never final acceptance or historical/QC authentication."""
from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

from cxr_audit.provenance.hashing import hash_ids, is_sha256, sha256_file, sha256_json
from cxr_audit.provenance.stage_start import CodeExecution
from cxr_audit.provenance.staging_snapshot import require_unlinked as _require_unlinked
from cxr_audit.provenance.status import fsync_dir

GRAPH_SCHEMA = "cxr_audit.acceptance_component_graph/1"
INSPECTION_SCHEMA = "cxr_audit.acceptance_component_inspection/1"
CANDIDATE = "BUILT_NOT_YET_ANALYSIS_ELIGIBLE"
SCOPE = "padchest_gr/train"
# Dependency roles are exact; only unit dependencies may repeat with distinct node ids.
DEPENDENCIES = {
    "s01_candidate": (), "s01_source_binding": ("s01_candidate",),
    "s01_publication": ("s01_candidate",), "saved_v3_reference": (),
    "fold_comparison": ("s01_candidate", "saved_v3_reference"),
    "fold_reverification": ("fold_comparison",), "s02_identity": ("s01_candidate",),
    "s02_unit": ("s02_identity",), "s02_execution": ("s02_identity", "s02_unit"),
    "s02_manifest": ("s01_candidate", "s02_identity", "s02_execution", "s02_unit"),
}
REMAINING = (
    "historical_reference_provenance_acceptance", "manual_QC_and_required_dispositions",
    "complete_S01_acceptance_and_sealed_partition_adapters", "S02_on_the_fly_acceptance",
    "accepted_frozen_head_producer", "receipt_backed_HMAC_source_adapter_and_repacking",
    "full_SOP05_stage_provenance", "final_shared_acceptance_producer_and_consumers", "HG7_HG8_HG9",
)


class ComponentInspectionError(PermissionError):
    """A component input is incomplete, inconsistent or changed; preserve it."""


FORBIDDEN_PARTITIONS = frozenset({"validation_select", "validation_gate", "test", "rsna", "mimic",
                                  "external_rsna", "external_mimic"})


def _training_path(path: Path) -> None:
    """Reject explicit sealed/external directory routes before any file I/O."""
    path = Path(path)
    _require(not any(part.casefold() in FORBIDDEN_PARTITIONS for part in path.parts),
             "Training-only component inspection refuses sealed or external path segments")
    _require_unlinked(path)


def require_real_input_acceptance() -> None:
    """Shared early hold: call before any real payload access, including cache reuse.

    An inspection result is never an admission receipt. This boundary deliberately
    opens no file and refuses unconditionally until final producers are implemented.
    """
    raise ComponentInspectionError("Real input admission is blocked: final receipt-backed acceptance is unavailable")


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ComponentInspectionError(message)


def _unique(pairs):
    obj = {}
    for key, value in pairs:
        _require(key not in obj, "Component JSON contains repeated fields")
        obj[key] = value
    return obj


def _nonfinite(_):
    raise ComponentInspectionError("Nonfinite JSON value")


def _json(raw: bytes):
    return json.loads(raw, object_pairs_hook=_unique, parse_constant=_nonfinite)


class _Snapshot:
    def __init__(self):
        self.files: dict[Path, tuple[str, int]] = {}

    def capture(self, path: Path, *, digest=None, size=None, decode=False):
        """Hash guarded file bytes; decode=True returns raw bytes without text decoding."""
        _training_path(path)
        _require(path.is_file(), "A component file is absent or nonregular")
        raw = path.read_bytes() if decode else None
        actual = hashlib.sha256(raw).hexdigest() if raw is not None else sha256_file(path)
        nbytes = len(raw) if raw is not None else path.stat().st_size
        _require((digest is None or actual == digest) and (size is None or nbytes == size),
                 "A component file differs from its pinned hash or size")
        _require(path not in self.files or self.files[path] == (actual, nbytes), "A repeated input changed")
        self.files[path] = (actual, nbytes)
        return raw

    def verify(self):
        for path, (digest, size) in self.files.items():
            self.capture(path, digest=digest, size=size)


def _nodes(graph: Any):
    _require(isinstance(graph, dict) and set(graph) == {"schema", "scope", "source_s01_manifest_sha256", "artifacts"}
             and graph["schema"] == GRAPH_SCHEMA and graph["scope"] == SCOPE
             and is_sha256(graph["source_s01_manifest_sha256"]), "Unknown component graph schema, scope or source pin")
    entries = graph["artifacts"]
    _require(isinstance(entries, list) and entries, "Component graph needs declared artifacts")
    nodes, paths, singleton = {}, set(), set()
    for node in entries:
        _require(isinstance(node, dict) and node.get("role") in DEPENDENCIES, "Unknown component role")
        fields = {"id", "role", "path", "sha256", "bytes", "depends_on"}
        if node["role"] == "saved_v3_reference":
            fields.add("source_root")
        _require(set(node) == fields and isinstance(node["id"], str)
                 and re.fullmatch(r"[a-z][a-z0-9_]{0,63}", node["id"]) is not None
                 and node["id"] not in nodes and isinstance(node["path"], str)
                 and is_sha256(node["sha256"]) and type(node["bytes"]) is int and node["bytes"] > 0
                 and isinstance(node["depends_on"], list)
                 and all(isinstance(value, str) for value in node["depends_on"])
                 and len(set(node["depends_on"])) == len(node["depends_on"]), "Invalid or repeated component reference")
        path = Path(node["path"])
        _training_path(path)
        _require(path not in paths, "Two component nodes alias one file")
        paths.add(path)
        if node["role"] != "s02_unit":
            _require(node["role"] not in singleton, "A singleton component role is repeated")
            singleton.add(node["role"])
        if "source_root" in node:
            _require(isinstance(node["source_root"], str), "Invalid historical source root")
            _training_path(Path(node["source_root"]))
        nodes[node["id"]] = node
    _require("s01_candidate" in singleton, "The pinned S01 candidate component is required")
    # Detect unknown references/cycles before any component bytes are opened.
    order, active, complete = [], set(), set()
    def visit(key):
        _require(key in nodes and key not in active, "Component dependency is absent or cyclic")
        if key in complete:
            return
        active.add(key)
        for dependency in nodes[key]["depends_on"]:
            visit(dependency)
        active.remove(key)
        complete.add(key)
        order.append(key)
    for key in nodes:
        visit(key)
    for node in nodes.values():
        roles = [nodes[key]["role"] for key in node["depends_on"]]
        expected = DEPENDENCIES[node["role"]]
        _require(set(roles) == set(expected)
                 and all(roles.count(role) == 1 for role in expected if role != "s02_unit"),
                 "A component has incomplete or unrelated dependency roles")
    return nodes, order


def _component_checks(nodes, order, source_pin, snapshot):
    from cxr_audit.data import fold_verification as fv
    from cxr_audit.data import padchest_canvas as pc

    values, checked = {}, []
    geometry_inputs = None
    canvas_geometry = None
    binding_node = next((node for node in nodes.values() if node["role"] == "s01_source_binding"), None)
    inspect_canvas_geometry = binding_node is not None and any(
        node["role"] == "s02_manifest" for node in nodes.values())
    source_key = next(key for key in order if nodes[key]["role"] == "s01_candidate")
    # The source scope gate precedes every other component file, regardless of node order.
    order = [source_key, *(key for key in order if key != source_key)]
    for key in order:
        node, path = nodes[key], Path(nodes[key]["path"])
        deps = [(nodes[dep], values[dep]) for dep in node["depends_on"]]
        def one(role, deps=deps):
            return next((n, d) for n, d in deps if n["role"] == role)
        role = node["role"]
        _require(path.suffix == ".json", "Declared components must be JSON metadata, never payload files")
        if role == "s01_candidate":
            _require(path.name == "B_padchest_gr.manifest.json", "Unexpected S01 candidate metadata path")
        elif role == "s01_publication":
            _require(path == Path(one("s01_candidate")[0]["path"]).with_name("publication.integrity.json"),
                     "Unexpected S01 publication metadata path")
        elif role.startswith("s02_"):
            if role == "s02_identity":
                _require(path.name == "identity.json", "Unexpected S02 identity metadata path")
            else:
                folder = Path(one("s02_identity")[0]["path"]).parent
                if role == "s02_unit":
                    _require(path.name == "receipt.json" and path.parent.parent == folder
                             and re.fullmatch(r"shard-[0-9]{6,}", path.parent.name) is not None,
                             "Unexpected S02 unit metadata path")
                elif role == "s02_execution":
                    _require(path.parent == folder / "executions" and re.fullmatch(r"[0-9a-f]{64}\.json", path.name) is not None,
                             "Unexpected S02 execution metadata path")
                else:
                    _require(path == folder / "manifest.json", "Unexpected S02 manifest metadata path")
        if role == "s01_source_binding":
            _require(geometry_inputs is not None, "S01 geometry binding preflight is absent")
            component_raw = geometry_inputs["binding_raw"]
        else:
            component_raw = snapshot.capture(path, digest=node["sha256"], size=node["bytes"], decode=True)
        doc = _json(component_raw)
        _require(isinstance(doc, dict), "A component JSON artifact must be an object")
        if role == "s01_candidate":
            _require(node["sha256"] == source_pin and doc.get("schema") == "cxr_audit.s01_B_contract/2"
                     and doc.get("stage") == "S01" and doc.get("scope") == "train_only"
                     and doc.get("status") == CANDIDATE and doc.get("heads_status") == "CANDIDATE_NOT_FROZEN"
                     and isinstance(doc.get("files"), dict) and all(is_sha256(v) for v in doc["files"].values())
                     and isinstance(doc.get("partition_files"), dict) and set(doc["partition_files"]) == {"train"}
                     and type(doc.get("included")) is int and doc["included"] > 0
                     and is_sha256(doc.get("ordered_row_sha256")), "S01 component is outside its pinned unpromoted training scope")
            for name, entry in doc["partition_files"]["train"].items():
                _require(isinstance(entry, dict) and entry.get("sha256") == doc["files"].get("train/" + name),
                         "S01 partition hashes disagree with its file inventory")
            import pyarrow as pa
            import pyarrow.parquet as pq
            import yaml

            from cxr_audit.config import repo_root
            from cxr_audit.data.head_support import verify_training_head_support
            from cxr_audit.data.s01_inventory import verify_s01_inventory

            config_name = "B_padchest_gr.config.json"
            _require(is_sha256(doc["files"].get(config_name)), "S01 configuration sidecar reference is missing")
            config_raw = snapshot.capture(path.parent / config_name, digest=doc["files"][config_name], decode=True)
            config = _json(config_raw)
            identity = doc.get("publication_identity")
            _require(isinstance(config, dict) and isinstance(identity, dict)
                     and identity.get("head_policy_sha256") == doc.get("head_selection_policy_sha256")
                     and sha256_json(config.get("head_selection_policy")) == sha256_json(doc.get("head_selection_policy"))
                     and config.get("head_selection_policy_sha256") == doc.get("head_selection_policy_sha256"),
                     "S01 head policy differs between its manifest, configuration and publication identity")
            classifier_name = "configs/base_model/classifier.yaml"
            classifier_digest = identity.get("configuration_sources", {}).get(classifier_name)
            _require(is_sha256(classifier_digest), "S01 consumed classifier file hash is absent")
            classifier_raw = snapshot.capture(repo_root() / classifier_name, digest=classifier_digest, decode=True)
            classifier = yaml.safe_load(classifier_raw)
            expected_policy = {"min_positive_train_studies": classifier["heads"]["min_positive_train_studies"]}
            if binding_node is not None:
                from cxr_audit.data import detector_geometry as dg

                binding_path = Path(binding_node["path"])
                _require(binding_path.suffix == ".json", "Declared components must be JSON metadata, never payload files")
                _require(binding_node["sha256"] == config.get("bindings_sha256") == identity.get("source_binding_sha256"),
                         "Declared source binding differs from the S01 consumed raw hash")
                binding_raw = snapshot.capture(binding_path, digest=binding_node["sha256"], size=binding_node["bytes"], decode=True)
                registry_name = "registry/semantic_registry.yaml"
                registry_digest = identity.get("configuration_sources", {}).get(registry_name)
                _require(is_sha256(registry_digest), "S01 consumed registry file hash is absent")
                registry_raw = snapshot.capture(repo_root() / registry_name, digest=registry_digest, decode=True)
                dg.verify_geometry_binding(component_raw, config_raw, registry_raw=registry_raw,
                                           binding_raw=binding_raw, classifier_raw=classifier_raw)
                _require(is_sha256(doc["files"].get(dg.REFERENCE)), "S01 native reference geometry hash is absent")
                reference_raw = snapshot.capture(path.parent / dg.REFERENCE, digest=doc["files"][dg.REFERENCE], decode=True)
                geometry_inputs = {"manifest_raw": component_raw, "registry_raw": registry_raw,
                                   "binding_raw": binding_raw, "classifier_raw": classifier_raw,
                                   "payloads": {config_name: config_raw, dg.REFERENCE: reference_raw}}
            normalized = path.parent / pc.NORMALIZED
            _require(is_sha256(doc["files"].get(pc.NORMALIZED)), "S01 normalized training ledger reference is absent")
            normalized_raw = snapshot.capture(normalized, digest=doc["files"][pc.NORMALIZED], decode=True)
            records = [_json(line) for line in normalized_raw.splitlines()]
            if geometry_inputs is not None:
                geometry_inputs["payloads"][pc.NORMALIZED] = normalized_raw
            del normalized_raw
            label_name = "Y_padchest_gr.parquet"
            label_entry = doc["partition_files"]["train"].get(label_name)
            _require(isinstance(label_entry, dict) and label_entry.get("ordered_row_sha256") == doc["ordered_row_sha256"]
                     and type(label_entry.get("rows")) is int and label_entry["rows"] == doc["included"]
                     and is_sha256(label_entry.get("sha256")), "S01 training Y row/hash binding is incomplete")
            label_path = path.parent / "train" / label_name
            label_raw = snapshot.capture(label_path, digest=label_entry["sha256"], decode=True)
            if geometry_inputs is not None:
                geometry_inputs["payloads"]["train/" + label_name] = label_raw
            _training_path(label_path)
            labels = pq.ParquetFile(pa.BufferReader(label_raw)).read(use_pandas_metadata=False)
            verify_training_head_support(doc, records, labels, expected_policy=expected_policy)
            registry_name = "registry/semantic_registry.yaml"
            registry_digest = identity.get("configuration_sources", {}).get(registry_name)
            _require(is_sha256(registry_digest), "S01 consumed registry file hash is absent")
            registry_raw = (snapshot.capture(repo_root() / registry_name, digest=registry_digest, decode=True)
                            if geometry_inputs is None else geometry_inputs["registry_raw"])
            registry = yaml.safe_load(registry_raw)
            schema_name = "B_padchest_gr.schema.json"
            _require(is_sha256(doc["files"].get(schema_name)), "S01 B schema sidecar reference is absent")
            schema_raw = snapshot.capture(path.parent / schema_name, digest=doc["files"][schema_name], decode=True)
            schema_document = _json(schema_raw)
            if geometry_inputs is not None:
                geometry_inputs["payloads"][schema_name] = schema_raw
            b_name = "B_padchest_gr.parquet"
            b_entry = doc["partition_files"]["train"].get(b_name)
            _require(isinstance(b_entry, dict) and is_sha256(b_entry.get("sha256"))
                     and b_entry["sha256"] == doc["files"].get("train/" + b_name)
                     and b_entry.get("ordered_row_sha256") == doc["ordered_row_sha256"]
                     and type(b_entry.get("rows")) is int and b_entry["rows"] == doc["included"],
                     "S01 B partition hash, row count or order binding is incomplete")
            tables = []
            for name in ("train/" + b_name, "B_padchest_gr.provenance.parquet"):
                _require(is_sha256(doc["files"].get(name)), "S01 B or provenance file reference is absent")
                local = path.parent / name
                raw = snapshot.capture(local, digest=doc["files"][name], decode=True)
                if geometry_inputs is not None:
                    geometry_inputs["payloads"][name] = raw
                _training_path(local)
                tables.append(pq.ParquetFile(pa.BufferReader(raw)).read(use_pandas_metadata=False))
            verify_s01_inventory(doc, config, schema_document, records, *tables, registry=registry)
            if inspect_canvas_geometry:
                dg.verify_detector_geometry(**geometry_inputs)
        elif role == "s01_source_binding":
            from cxr_audit.data.detector_geometry import verify_detector_geometry

            if not inspect_canvas_geometry:
                verify_detector_geometry(**geometry_inputs)
        elif role == "s01_publication":
            source, candidate = one("s01_candidate")
            _require(doc == {"schema": "cxr_audit.s01_publication_integrity/1", "manifest_sha256": source["sha256"],
                             "publication_identity_sha256": candidate.get("publication_identity_sha256")}
                     and is_sha256(doc.get("publication_identity_sha256"))
                     and sha256_json(candidate.get("publication_identity")) == doc["publication_identity_sha256"],
                     "S01 publication component differs from its exact source")
        elif role == "saved_v3_reference":
            _require(set(doc) == {"schema", "scope", "origin", "source"}
                     and doc["schema"] == "cxr_audit.saved_v3_folds/1" and doc["scope"] == "train_only"
                     and doc["origin"] == "saved_v3_cohort", "Historical receipt schema/scope differs")
            from cxr_audit.data.padchest_gr import restricted_path
            ref = doc["source"]
            _require(isinstance(ref, dict) and set(ref) == {"path", "sha256", "bytes"}
                     and is_sha256(ref["sha256"]) and type(ref["bytes"]) is int and ref["bytes"] > 0,
                     "Historical source reference is incomplete")
            lexical = Path(node["source_root"]) / ref["path"]
            _training_path(lexical)
            target = restricted_path(Path(node["source_root"]), ref["path"])
            _require(target == lexical, "Historical reference must retain its canonical lexical path")
            snapshot.capture(lexical, digest=ref["sha256"], size=ref["bytes"])
        elif role == "fold_comparison":
            source, candidate = one("s01_candidate")
            reference, refdoc = one("saved_v3_reference")
            allocation = Path(source["path"]).parent / "train_allocations.parquet"
            sidecar_path = allocation.with_suffix(".manifest.json")
            for target in (allocation, sidecar_path):
                digest = candidate["files"].get(target.name)
                _require(is_sha256(digest), "Candidate allocation reference is missing")
                snapshot.capture(target, digest=digest)
            sidecar = _json(snapshot.capture(sidecar_path, decode=True))
            historical = Path(reference["source_root"]) / refdoc["source"]["path"]
            _training_path(allocation)
            current = fv._read_allocations(allocation)
            _training_path(historical)
            prior = fv._read_allocations(historical, historical=True)
            cp, hp, cs, hs = current["patients"], prior["patients"], current["samples"], prior["samples"]
            differences = {"candidate_only_patients": len(cp.keys() - hp.keys()),
                           "reference_only_patients": len(hp.keys() - cp.keys()),
                           "patient_fold_mismatches": sum(cp[p] != hp[p] for p in cp.keys() & hp.keys()),
                           "candidate_only_samples": len(cs.keys() - hs.keys()),
                           "reference_only_samples": len(hs.keys() - cs.keys()),
                           "sample_assignment_mismatches": sum(cs[s] != hs[s] for s in cs.keys() & hs.keys())}
            _require(sidecar.get("schema") == "cxr_audit.train_allocations/1"
                     and sidecar.get("status") == "PROVISIONAL_UNTIL_SAVED_V3_COMPARISON"
                     and sidecar.get("file_sha256") == candidate["files"][allocation.name]
                     and sidecar.get("fold_hash_encoding") == fv.FOLD_ENCODING and sidecar.get("anchor_rule") == fv.ANCHOR_RULE
                     and sidecar.get("ordered_row_sha256") == candidate["ordered_row_sha256"] == current["ordered_row_sha256"]
                     and sidecar.get("fold_manifest_sha256") == candidate.get("fold_manifest_sha256") == current["fold_sha256"]
                     and sidecar.get("rows") == candidate["included"] == len(cs)
                     and type(sidecar.get("patients")) is int and sidecar["patients"] == len(cp)
                     and type(sidecar.get("rows")) is int
                     and [r["sample_id"] for r in current["rows"]] == sorted(cs)
                     and sidecar.get("anchor_assignments_sha256") == sha256_json(current["anchors"]),
                     "Candidate allocations do not match the bound manifests")
            expected = {"schema": "cxr_audit.saved_v3_fold_comparison/1", "stage": "S01", "status": "VERIFIED_MATCH",
                        "analysis_eligible": False, "candidate_manifest_sha256": source["sha256"],
                        "candidate_allocation_sha256": candidate["files"][allocation.name],
                        "reference_receipt_sha256": reference["sha256"], "reference_allocation_sha256": refdoc["source"]["sha256"],
                        "candidate_fold_sha256": current["fold_sha256"], "reference_fold_sha256": prior["fold_sha256"],
                        "candidate_patients": len(cp), "reference_patients": len(hp), "candidate_rows": len(cs), "reference_rows": len(hs),
                        "differences": differences, "decoded_columns": {"candidate": list(fv.COLUMNS), "reference": list(fv.REFERENCE_COLUMNS)},
                        "remaining_requirements": ["historical_reference_provenance_acceptance", "full_stage_provenance", "all_other_S01_acceptance_checks"],
                        "allocation_files_modified": False, "full_stage_provenance_verified": False}
            fv._comparison_identity(doc.get("code_execution"))
            _require(not any(differences.values())
                     and sha256_json({k: v for k, v in doc.items() if k != "code_execution"}) == sha256_json(expected),
                     "Fold component differs from the actual allocation comparison")
        elif role == "fold_reverification":
            component, comparison = one("fold_comparison")
            _require(set(doc) == {"schema", "stage", "status", "analysis_eligible", "upload_authorized",
                                 "full_stage_provenance_verified", "original_code_identity_authenticated",
                                 "comparison_receipt_sha256", "recomputed_comparison", "remaining_requirements"}
                     and doc["schema"] == "cxr_audit.saved_v3_fold_reverification/1" and doc["stage"] == "S01"
                     and doc["status"] == "RECOMPUTED_MATCH" and doc["comparison_receipt_sha256"] == component["sha256"]
                     and all(doc[field] is False for field in ("analysis_eligible", "upload_authorized", "full_stage_provenance_verified",
                                                              "original_code_identity_authenticated")), "Fold reverification is incomplete or promoted")
            nested = doc["recomputed_comparison"]
            fv._comparison_identity(nested.get("code_execution"))
            _require(sha256_json({k: v for k, v in nested.items() if k != "code_execution"})
                     == sha256_json({k: v for k, v in comparison.items() if k != "code_execution"})
                     and doc["remaining_requirements"] == comparison["remaining_requirements"], "Fold reverification binds another component")
        elif role == "s02_identity":
            source, candidate = one("s01_candidate")
            _require(set(doc) == {"schema", "partition", "canvas", "dtype", "percentiles", "shard_size",
                                  "source_manifest_sha256", "source_ordered_row_sha256", "preprocessing_sha256", "adapter_sha256", "code_binding"}
                     and doc.get("schema") == "cxr_audit.padchest_local_cache/1"
                     and doc.get("partition") == "train" and doc.get("canvas") == 512 and doc.get("dtype") == "float32"
                     and doc.get("source_manifest_sha256") == source["sha256"]
                     and doc.get("source_ordered_row_sha256") == candidate["ordered_row_sha256"]
                     and type(doc.get("shard_size")) is int and doc["shard_size"] > 0,
                     "S02 identity binds another source or unsupported cache")
            normalized = Path(source["path"]).parent / pc.NORMALIZED
            digest = candidate["files"].get(pc.NORMALIZED)
            _require(is_sha256(digest), "S01 normalized source reference is absent")
            raw = snapshot.capture(normalized, digest=digest, decode=True)
            records = [_json(line) for line in raw.splitlines()]
            _require(len(records) == candidate["included"]
                     and all(r["meta"]["dataset"] == "padchest_gr" and r["meta"]["split"] == "train" for r in records)
                     and hash_ids(r["meta"]["sample_id"] for r in records) == candidate["ordered_row_sha256"],
                     "Normalized training source differs from its candidate")
            if inspect_canvas_geometry:
                from cxr_audit.data.s02_geometry import S02GeometryInspection

                for field, producer in (("preprocessing_sha256", Path(pc.canvas.__file__)),
                                        ("adapter_sha256", Path(pc.__file__))):
                    _require(is_sha256(doc.get(field)), "S02 consumed producer hash is absent")
                    snapshot.capture(producer, digest=doc[field])
                canvas_geometry = S02GeometryInspection(
                    manifest_raw=geometry_inputs["manifest_raw"],
                    normalized_raw=geometry_inputs["payloads"][pc.NORMALIZED],
                    reference_raw=geometry_inputs["payloads"][dg.REFERENCE], identity_raw=component_raw,
                    preprocessing_sha256=doc["preprocessing_sha256"], adapter_sha256=doc["adapter_sha256"])
            doc = {**doc, "_source_records": records}
        elif role == "s02_unit":
            identity_node, identity = one("s02_identity")
            ident = {k: v for k, v in identity.items() if k != "_source_records"}
            unit_identity = doc.get("identity")
            _require(set(doc) == {"schema", "identity", "included", "excluded", "code_execution", "ordered_row_sha256", "files"}
                     and doc.get("schema") == "cxr_audit.padchest_cache_unit/1" and isinstance(unit_identity, dict)
                     and set(unit_identity) == {"cache_identity_sha256", "index", "start", "source_rows", "source_records_sha256"}
                     and type(unit_identity["index"]) is int and unit_identity["index"] >= 0,
                     "S02 unit receipt schema/identity is incomplete")
            index, size = unit_identity["index"], identity["shard_size"]
            records = identity["_source_records"][index * size:(index + 1) * size]
            expected = {"cache_identity_sha256": sha256_json(ident), "index": index, "start": index * size,
                        "source_rows": len(records), "source_records_sha256": sha256_json(records)}
            _require(records and unit_identity == expected and path == Path(identity_node["path"]).parent / f"shard-{index:06d}" / "receipt.json",
                     "S02 unit binds another source slice or location")
            _require(set(doc.get("files") or {}) == {"canvases.npy", "rows.csv", "geometry.parquet"}, "S02 unit payload inventory is incomplete")
            captured_geometry = {}
            for name, digest in doc["files"].items():
                _require(is_sha256(digest), "S02 unit payload hash is invalid")
                capture_raw = inspect_canvas_geometry and name in {"rows.csv", "geometry.parquet"}
                raw = snapshot.capture(path.parent / name, digest=digest, decode=capture_raw)
                if capture_raw:
                    captured_geometry[name] = raw
            pc._verify_unit(path.parent, expected, records, code_binding=identity.get("code_binding"))
            if inspect_canvas_geometry:
                canvas_geometry.inspect_unit(receipt_raw=component_raw, rows_raw=captured_geometry["rows.csv"],
                                             geometry_raw=captured_geometry["geometry.parquet"])
        elif role in {"s02_execution", "s02_manifest"}:
            identity_node, identity = one("s02_identity")
            ident = {k: v for k, v in identity.items() if k != "_source_records"}
            unit_deps = sorted(((n, d) for n, d in deps if n["role"] == "s02_unit"), key=lambda pair: pair[1]["identity"]["index"])
            units = [{"directory": Path(n["path"]).parent.name, "receipt_sha256": n["sha256"],
                      "included": d["included"], "excluded": len(d["excluded"])} for n, d in unit_deps]
            _require(sha256_json(doc.get("units")) == sha256_json(units) and doc.get("status") == CANDIDATE
                     and all(d["identity"]["index"] == i for i, (_, d) in enumerate(unit_deps)),
                     "S02 component unit inventory is incomplete or reordered")
            _require(sum(d["identity"]["source_rows"] for _, d in unit_deps) == len(identity["_source_records"]),
                     "S02 component execution/manifest units do not cover the complete normalized source")
            if role == "s02_execution":
                _require(doc.get("schema") == "cxr_audit.s02_execution/1"
                         and doc.get("cache_identity_sha256") == sha256_json(ident), "S02 execution binds another cache")
                pc._verify_code_record(doc.get("code_execution"), identity.get("code_binding"))
            else:
                source, candidate = one("s01_candidate")
                execution, session = one("s02_execution")
                included, excluded = sum(u["included"] for u in units), sum(u["excluded"] for u in units)
                _require(path == Path(identity_node["path"]).with_name("manifest.json") and doc.get("stage") == "S02"
                         and doc.get("scope") == "train_only" and doc.get("identity_sha256") == sha256_json(ident)
                         and doc.get("source_manifest_sha256") == source["sha256"]
                         and all(type(doc.get(field)) is int for field in ("source_rows", "included", "excluded", "shards"))
                         and doc.get("source_rows") == candidate["included"] == included + excluded
                         and sum(d["identity"]["source_rows"] for _, d in unit_deps) == candidate["included"]
                         and doc.get("included") == included and doc.get("excluded") == excluded and doc.get("shards") == len(units)
                         and doc.get("analysis_eligible") is False and doc.get("upload_authorized") is False
                         and doc.get("code_execution") == session.get("code_execution")
                         and sha256_json(session.get("units")) == sha256_json(units)
                         and doc.get("execution_receipt") == {"path": Path(execution["path"]).relative_to(path.parent).as_posix(), "sha256": execution["sha256"]},
                         "S02 manifest source, coverage or execution binding differs")
                if inspect_canvas_geometry:
                    canvas_geometry.finish(component_raw)
        values[key] = doc
        checked.append(role)
    return checked


def _publish_new(path: Path, report, verify):
    """Fsynced temporary bytes become visible by an atomic no-overwrite hard link."""
    _training_path(path)
    _require(not path.exists(), "Component inspection output already exists; preserve it")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".component-inspection-", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(report, handle, sort_keys=True, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        verify()
        _training_path(path)
        os.link(temporary, path)
        fsync_dir(path.parent)
    finally:
        Path(temporary).unlink(missing_ok=True)


def inspect_component_graph(*, graph: Path, out: Path, code_execution: CodeExecution) -> dict[str, Any]:
    """Inspect supplied training-only components; emit only aggregate immutable evidence."""
    try:
        _require(isinstance(code_execution, CodeExecution) and code_execution.stage == "S03", "S03 inspection code identity is required")
        code_execution.require_unchanged()
        graph, out = Path(graph), Path(out)
        _training_path(graph)
        _training_path(out)
        _require(not out.exists(), "Component inspection output already exists; preserve it")
        snapshot = _Snapshot()
        raw = snapshot.capture(graph, decode=True)
        document = _json(raw)
        nodes, order = _nodes(document)
        _require(out != graph and all(out != Path(n["path"]) for n in nodes.values()), "Inspection output aliases an input")
        protected_roots = [Path(n["path"]).parent for n in nodes.values() if n["role"] in {"s01_candidate", "s02_identity"}]
        protected_roots += [Path(n["source_root"]) for n in nodes.values() if n["role"] == "saved_v3_reference"]
        _require(not any(out.is_relative_to(folder) for folder in protected_roots), "Inspection output must stay outside immutable source directories")
        checked = _component_checks(nodes, order, document["source_s01_manifest_sha256"], snapshot)
        report = {"schema": INSPECTION_SCHEMA, "scope": SCOPE, "status": "COMPONENTS_INSPECTED_ACCEPTANCE_PENDING",
                  "graph_sha256": hashlib.sha256(raw).hexdigest(), "source_s01_manifest_sha256": document["source_s01_manifest_sha256"],
                  "component_counts": dict(sorted(Counter(checked).items())), "files_hashed": len(snapshot.files),
                  "components": sorted(({"role": n["role"], "sha256": n["sha256"], "bytes": n["bytes"]} for n in nodes.values()),
                                       key=lambda value: (value["role"], value["sha256"])),
                  "analysis_eligible": False, "upload_authorized": False, "real_input_admission": False,
                  "historical_reference_authenticated": False, "component_producer_identity_authenticated": False,
                  "manual_QC_verified": False, "S02_on_the_fly_acceptance_verified": False, "full_stage_provenance_verified": False,
                  "remaining_requirements": list(REMAINING), "code_execution": code_execution.record()}
        def verify():
            snapshot.verify()
            code_execution.require_unchanged()
        _publish_new(out, report, verify)
        return report
    except ComponentInspectionError:
        raise
    except Exception as exc:  # noqa: BLE001 - never echo private paths, IDs or parser text
        raise ComponentInspectionError(f"Component inspection refused ({type(exc).__name__}); preserve inputs and evidence") from None
