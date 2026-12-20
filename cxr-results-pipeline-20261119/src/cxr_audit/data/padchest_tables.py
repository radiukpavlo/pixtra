"""Typed, atomically staged S01 training artifacts; no analysis promotion here."""
from __future__ import annotations

import csv
import io
import json
import math
import os
import re
import zipfile
from collections import Counter, defaultdict
from collections.abc import Callable
from datetime import datetime, timedelta
from numbers import Integral, Real
from pathlib import Path
from typing import Any
from uuid import uuid4

import pyarrow as pa
import pyarrow.parquet as pq

from cxr_audit.config import load_yaml, repo_root
from cxr_audit.data.chexmask import decode_masks, load_masks
from cxr_audit.data.cohort_units import StudyUnitCache
from cxr_audit.data.duplicate_control import (
    PIXEL_HASH_ALGORITHM,
    training_duplicate_summary,
)
from cxr_audit.data.mask_diagnostics import (
    mask_receipt,
    mask_record_schema,
    summarize_masks,
)
from cxr_audit.data.padchest_gr import (
    BindingError,
    Release,
    independent_core_label,
    inspect_image,
    prepare_normalizer,
    source_core_tokens,
    verify_source,
)
from cxr_audit.data.qc_panels import load_qc_policy, triage, write_qc_bundle
from cxr_audit.data.split_policy import load_split_policy
from cxr_audit.data.splits import outer_folds, select_anchors
from cxr_audit.provenance.hashing import hash_ids, sha256_file, sha256_json
from cxr_audit.provenance.stage_start import CodeExecution
from cxr_audit.provenance.status import fsync_dir, utc_now, write_json_atomic
from cxr_audit.semantics.build_b import extract
from cxr_audit.semantics.geometry import load_mask_policy
from cxr_audit.semantics.registry import allowed_evidence, load_registry


def b_schema(*, registry: dict[str, Any] | None = None) -> pa.Schema:
    registry = load_registry() if registry is None else registry
    types = {"string": pa.string(), "bool": pa.bool_(), "int32": pa.int32(), "float64": pa.float64()}
    fields = [pa.field(name, types[spec["dtype"]], nullable=not spec.get("required", False))
              for name, spec in registry["metadata_columns"].items()]
    for feature in registry["features"]:
        fields.extend((pa.field(feature["name"] + "__value", types[feature["dtype"]]),
                       pa.field(feature["name"] + "__state", pa.string(), nullable=False),
                       pa.field(feature["name"] + "__evidence", pa.string())))
    return pa.schema(fields, metadata={b"registry_version": b"4.0.0", b"cohort": b"padchest_gr"})


def write_typed_b(rows: list[dict[str, Any]], path: Path, *, registry: dict[str, Any] | None = None) -> str:
    """Require exact columns, valid states and stable IDs; verify the written table."""
    registry = load_registry() if registry is None else registry
    schema = b_schema(registry=registry)
    ids = [row["sample_id"] for row in rows]
    if ids != sorted(ids) or len(ids) != len(set(ids)):
        raise BindingError("B identifiers must be unique and sorted")
    for row in rows:
        if set(row) != set(schema.names):
            raise BindingError("Typed B columns differ from the registry")
        for field in schema:
            value = row[field.name]
            if value is None:
                if not field.nullable:
                    raise BindingError("Missing required typed value")
                continue
            if pa.types.is_integer(field.type) and (isinstance(value, bool) or not isinstance(value, Integral)):
                raise BindingError("Nonintegral typed count")
            if pa.types.is_floating(field.type) and (isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value)):
                raise BindingError("Invalid typed numeric value")
            if pa.types.is_string(field.type) and not isinstance(value, str):
                raise BindingError("Invalid typed string")
        for name, spec in registry["metadata_columns"].items():
            if spec.get("required") and not row[name]:
                raise BindingError("Missing required metadata")
            if "enum" in spec and row[name] not in spec["enum"]:
                raise BindingError("Unknown metadata enumeration")
        for feature in registry["features"]:
            name = feature["name"]
            state, value = row[name + "__state"], row[name + "__value"]
            if state not in registry["states"] or (state == "OBSERVED") != (value is not None):
                raise BindingError("Semantic state/null contract failed")
            tier = row[name + "__evidence"]
            allowed = allowed_evidence(feature, row["dataset"])
            if tier not in {None, "E5_UNSUPPORTED"} and tier not in allowed:
                raise BindingError("Evidence tier is disallowed for this feature and cohort")
            if state == "OBSERVED" and tier not in allowed:
                raise BindingError("Observed cell lacks admitted evidence")
            if not allowed and (state != "UNSUPPORTED" or tier != "E5_UNSUPPORTED"):
                raise BindingError("Unsupported cohort feature is materialized")
    table = pa.Table.from_pylist(rows, schema=schema)
    pq.write_table(table, path)
    restored = pq.read_table(path)
    if not table.equals(restored, check_metadata=True):
        raise BindingError("Typed B Parquet round trip failed")
    return hash_ids(ids)


def _table(rows: list[dict[str, Any]], schema: pa.Schema, path: Path) -> None:
    table = pa.Table.from_pylist(rows, schema=schema)
    pq.write_table(table, path)
    if not table.equals(pq.read_table(path), check_metadata=True):
        raise BindingError("Sidecar Parquet round trip failed")


def _head_selection_policy() -> dict[str, int]:
    """Snapshot the consumed classifier setting before image access; no fallback."""
    try:
        threshold = load_yaml(repo_root() / "configs/base_model/classifier.yaml")["heads"]["min_positive_train_studies"]
    except (KeyError, TypeError):
        raise BindingError("Invalid S01 head-selection threshold configuration") from None
    if type(threshold) is not int or threshold < 1:
        raise BindingError("S01 head-selection threshold must be a positive integer")
    return {"min_positive_train_studies": threshold}


def _configuration_sources() -> dict[str, str]:
    """Cheap byte identities for repeated checks; policies are parsed only once."""
    sources = {}
    try:
        for name in ("registry/semantic_registry.yaml", "configs/splits.yaml",
                     "configs/base_model/classifier.yaml", "configs/cohorts.yaml",
                     "configs/source_bindings/chexmask.json"):
            path = repo_root() / name
            if (any(p.is_symlink() for p in (path, *path.parents))
                    or path != path.resolve() or not path.is_file()):
                raise BindingError("S01 configuration source is absent, nonregular or linked")
            sources[name] = sha256_file(path)
    except OSError:
        raise BindingError("S01 configuration source cannot be verified") from None
    return sources


def _recover_publication(pending: Path, out: Path, identity: dict[str, Any],
                         code_execution: CodeExecution, source_guard: Callable[[], None]) -> dict[str, Any]:
    """Only recover a fully verified publication boundary; never complete missing work."""
    manifest = pending / "B_padchest_gr.manifest.json"
    integrity = pending / "publication.integrity.json"
    if (not pending.is_dir() or any(path.is_symlink() for path in (pending, *pending.parents))
            or any(path.is_symlink() or not path.is_file() for path in (manifest, integrity))):
        raise BindingError("S01 publication recovery needs a complete regular candidate and integrity receipt")
    report = json.loads(manifest.read_text(encoding="utf-8"))
    if (not isinstance(report, dict) or report.get("schema") != "cxr_audit.s01_B_contract/2" or report.get("stage") != "S01"
            or report.get("scope") != "train_only" or report.get("status") != "BUILT_NOT_YET_ANALYSIS_ELIGIBLE"
            or report.get("heads_status") != "CANDIDATE_NOT_FROZEN"
            or sha256_json(report.get("publication_identity")) != sha256_json(identity)
            or report.get("publication_identity_sha256") != sha256_json(identity)):
        raise BindingError("S01 publication recovery identity or candidate status differs")
    required = {"code_execution.json", "B_padchest_gr.config.json", "B_padchest_gr.schema.json",
                "normalized_padchest_gr_train.jsonl", "train_allocations.parquet", "train_allocations.manifest.json",
                "train/B_padchest_gr.parquet", "train/Y_padchest_gr.parquet", "train/reference_geometry_padchest_gr.parquet"}
    if (not isinstance(report.get("files"), dict) or not required <= report["files"].keys()
            or not isinstance(report.get("partition_files"), dict) or set(report["partition_files"]) != {"train"}
            or not isinstance(report["partition_files"]["train"], dict)
            or set(report["partition_files"]["train"]) != {Path(name).name for name in required if name.startswith("train/")}
            or any(not isinstance(value, dict) for value in report["partition_files"]["train"].values())
            or code_execution.stage != "S01"):
        raise BindingError("S01 publication recovery required artifact inventory is invalid")
    code_file = pending / "code_execution.json"
    if code_file.is_symlink() or not code_file.is_file():
        raise BindingError("S01 publication recovery code record is missing or linked")
    execution = report.get("code_execution")
    if json.loads(code_file.read_text(encoding="utf-8")) != execution:
        raise BindingError("S01 publication recovery code record differs from the manifest")
    try:
        if (not isinstance(execution, dict) or set(execution) != {
                "schema", "scope", "stage", "run_id", "code_commit", "dirty", "started_utc", "recorded_utc"}
                or execution["schema"] != "cxr_audit.code_execution/1"
                or execution["scope"] != "code_identity_only" or execution["dirty"] is not False
                or any(execution[key] != value for key, value in identity["code_binding"].items())):
            raise ValueError
        times = [datetime.fromisoformat(execution[key]) for key in ("started_utc", "recorded_utc")]
        retry_start = datetime.fromisoformat(code_execution.started_utc)
        if any(t.utcoffset() != timedelta(0) for t in [*times, retry_start]) or not times[0] <= times[1] <= retry_start:
            raise ValueError
    except (KeyError, TypeError, ValueError):
        raise BindingError("S01 publication recovery code execution record is invalid") from None
    _publish_candidate(pending, out, report, code_execution, source_guard, recovery=True)
    return report


def _publish_candidate(pending: Path, out: Path, report: dict[str, Any],
                       code_execution: CodeExecution | None = None,
                       source_guard: Callable[[], None] | None = None, *, recovery: bool = False) -> None:
    """Recheck a complete candidate before rename; refuse without repairing evidence."""
    manifest_name = "B_padchest_gr.manifest.json"
    integrity_name = "publication.integrity.json"
    if pending.is_symlink() or not pending.is_dir():
        raise BindingError("S01 candidate publication directory is invalid")
    paths = list(pending.rglob("*"))
    if any(p.is_symlink() or not (p.is_file() or p.is_dir()) for p in paths):
        raise BindingError("S01 candidate publication contains a nonregular entry")
    files = {p.relative_to(pending).as_posix(): p for p in paths if p.is_file()}
    expected_files = set(report["files"]) | {manifest_name}
    if integrity_name in files:
        expected_files.add(integrity_name)
    if set(files) != expected_files:
        raise BindingError("S01 candidate publication file inventory changed")
    if json.loads(files[manifest_name].read_text(encoding="utf-8")) != report:
        raise BindingError("S01 candidate publication manifest changed")
    for partition, payloads in report["partition_files"].items():
        if any(report["files"].get(f"{partition}/{name}") != record["sha256"]
               for name, record in payloads.items()):
            raise BindingError("S01 candidate publication partition hashes disagree")
    integrity = {"schema": "cxr_audit.s01_publication_integrity/1",
                 "manifest_sha256": sha256_file(files[manifest_name]),
                 "publication_identity_sha256": report["publication_identity_sha256"]}
    if integrity_name in files and json.loads(files[integrity_name].read_text(encoding="utf-8")) != integrity:
        raise BindingError("S01 candidate publication integrity receipt differs")
    if recovery and integrity_name not in files:
        raise BindingError("S01 candidate publication integrity receipt is missing")
    for name, path in files.items():
        if name not in {manifest_name, integrity_name} and sha256_file(path) != report["files"][name]:
            raise BindingError("S01 candidate publication payload hash changed")
        with path.open("rb") as handle:
            os.fsync(handle.fileno())
    for directory in sorted((p for p in paths if p.is_dir()), key=lambda p: len(p.parts), reverse=True):
        fsync_dir(directory)
    fsync_dir(pending)
    if out.exists() or out.is_symlink():
        raise BindingError("S01 candidate publication destination already exists")
    if source_guard is not None:
        source_guard()
    if code_execution is not None:
        code_execution.require_unchanged()
    # Written only after payload, source, policy and code checks. It is a hash
    # sidecar, not an acceptance marker; .pending remains ineligible everywhere.
    if integrity_name not in files:
        write_json_atomic(pending / integrity_name, integrity)
    attempt_path = None
    if recovery:
        attempts = out.with_name(out.name + ".publication-recovery")
        if any(path.is_symlink() for path in (attempts, *attempts.parents)) or (attempts.exists() and not attempts.is_dir()):
            raise BindingError("S01 publication recovery event directory is invalid")
        attempt_path = attempts / (uuid4().hex + ".json")
        if attempt_path.exists() or attempt_path.is_symlink():
            raise BindingError("S01 publication recovery event already exists")
        attempt = {"schema": "cxr_audit.s01_publication_recovery/1", "scope": "publication_only",
                   "status": "VALIDATED_PUBLICATION_ATTEMPT", "manifest_sha256": integrity["manifest_sha256"],
                   "code_execution": code_execution.record(), "recorded_utc": utc_now(),
                   "lost_work_seconds": None, "lost_work_status": "UNKNOWN"}
        write_json_atomic(attempt_path, attempt)
    if source_guard is not None:
        source_guard()
    if code_execution is not None:
        code_execution.require_unchanged()
    if out.exists() or out.is_symlink():
        raise BindingError("S01 candidate publication destination already exists")
    pending.rename(out)
    fsync_dir(out.parent)
    if attempt_path is not None:
        write_json_atomic(attempt_path, {**attempt, "status": "PUBLISHED_CANDIDATE", "published_utc": utc_now()})


def build_training_tables(release: Release, out: Path, *,
                          code_execution: CodeExecution | None = None, render_qc: bool = False,
                          recover_publication: bool = False, unit_cache: Path | None = None,
                          unit_size: int = 32, attempt=None) -> dict[str, Any]:
    """Build training artifacts pending masks, saved-fold comparison and full S01 QC.

    An incomplete run is preserved under .pending. Explicit publication recovery
    verifies a complete candidate without rebuilding it; incomplete writes cannot
    be promoted. Sealed splits have count-only receipts, never fabricated rows.
    """
    if unit_cache is not None and recover_publication:
        raise BindingError("Study caching and publication recovery are separate modes")
    if unit_cache is not None and code_execution is None:
        raise BindingError("S01 study cache requires a verified stage execution")
    if recover_publication and code_execution is None:
        raise BindingError("S01 publication recovery requires a verified stage execution")
    configuration_sources = _configuration_sources()
    qc_policy = load_qc_policy()
    split_policy = load_split_policy()
    head_policy = _head_selection_policy()
    head_policy_hash = sha256_json(head_policy)
    mask_policy = load_mask_policy()
    mask_policy_record = {key: getattr(mask_policy, key) for key in ("quality_threshold", "zone_threshold", "side_threshold")}
    runtime = release.binding["runtime"]
    registry = load_registry()
    registry_hash = sha256_json(registry)
    binding_hash = sha256_json(release.binding)
    publication_identity = {
        "schema": "cxr_audit.s01_publication_identity/1",
        "source_binding_sha256": release.binding_sha256, "source_binding_content_sha256": binding_hash,
        "registry_sha256": registry_hash, "split_config_sha256": split_policy.sha256,
        "head_policy_sha256": head_policy_hash, "mask_policy_sha256": sha256_json(mask_policy_record),
        "qc_policy_sha256": sha256_json(qc_policy), "configuration_sources": configuration_sources,
        "render_qc": render_qc,
        "code_binding": ({"stage": code_execution.stage, "run_id": code_execution.run_id,
                          "code_commit": code_execution.code_commit, "dirty": False}
                         if code_execution is not None else None),
    }
    normalize = prepare_normalizer(release.binding, registry=registry)
    core_tokens = source_core_tokens(release.binding, registry["features"])
    # Independent raw-assertion lookup: never reuse the normalizer's map or B.
    core_negative_map = {entry["sentence_en"]: set(entry["labels"])
                         for entry in release.binding["negative_sentence_whitelist"]["entries"]}
    release.source_guard()()
    manifest_path = verify_source(release.root, runtime["image_manifest"])
    receipts = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(receipts, list):
        raise BindingError("Image-frame manifest must be a list")
    images = {}
    for receipt in receipts:
        key = receipt["image_id"]
        if key in images:
            raise BindingError("Duplicate image-frame receipt")
        images[key] = receipt
    if set(images) != {study["ImageID"] for study in release.studies}:
        raise BindingError("Training image-frame inventory differs from the admitted annotations")
    for landmark in runtime.get("landmark_receipts", []):
        verify_source(release.root, landmark)
    out = Path(out)
    pending = out.with_name(out.name + ".pending")
    if (any(path.is_symlink() for path in (out, pending, *out.parents))
            or out.exists() or (pending.exists() and not recover_publication)):
        raise BindingError("Output or preserved partial output already exists or is linked")
    if recover_publication and not pending.is_dir():
        raise BindingError("S01 publication recovery requires an existing preserved candidate")
    mask_source = runtime.get("mask_source")
    source_guard = release.source_guard([
        runtime["image_manifest"], *runtime.get("landmark_receipts", []),
        *([mask_source] if mask_source else []), *(receipt["source"] for receipt in images.values()),
    ])
    checked_sources = source_guard

    def source_guard():
        checked_sources()
        if (_configuration_sources() != configuration_sources
                or sha256_json(registry) != registry_hash or sha256_json(head_policy) != head_policy_hash
                or sha256_json(qc_policy) != publication_identity["qc_policy_sha256"]):
            raise BindingError("S01 publication configuration or identity changed")

    source_guard()
    if recover_publication:
        return _recover_publication(pending, out, publication_identity, code_execution, source_guard)
    if attempt is not None:
        attempt.bind_inputs(release=release, references=[
            *release.source_refs, {**runtime["image_manifest"], "role": "image_frame_manifest"},
            *({**ref, "role": "landmark"} for ref in runtime.get("landmark_receipts", [])),
            *([{**mask_source, "role": "mask"}] if mask_source else []),
            *({**receipt["source"], "role": "image"} for receipt in images.values())],
            configuration_sources=configuration_sources,
            consumed_sections={"head_selection": head_policy, "mask_policy": mask_policy_record,
                               "qc_policy": qc_policy, "registry": registry,
                               "split_salts": {"validation": split_policy.validation_salt, "anchor": split_policy.anchor_salt}})
    mask_rows = load_masks(root=release.root, source=mask_source,
                           image_ids={study["ImageID"] for study in release.studies},
                           decoder_binding=runtime.get("mask_decoder", {}), training_only=True) if mask_source else {}
    collections = ('records', 'rows', 'labels', 'provenance', 'exclusions', 'quarantined', 'reference_geometry', 'duplicate_records', 'mask_records', 'qc_jobs')

    def process_study(study):
        result = {name: [] for name in collections}
        records, rows, labels, provenance, exclusions, quarantined, reference_geometry, duplicate_records, mask_records, qc_jobs = (result[name] for name in collections)
        image_id = study["ImageID"]
        if image_id not in images:
            raise BindingError("Missing image-frame receipt")
        receipt = images[image_id]
        info = inspect_image(release.root, receipt["source"], receipt)
        duplicate_records.append({
            "dataset": "padchest_gr", "split": "train", "sample_id": "padchest_gr/" + image_id,
            "patient_id": "padchest_gr/" + release.master[study["StudyID"]][0]["PatientID"],
            "exact_file_sha256": receipt["source"]["sha256"],
            "decoded_pixel_sha256": info.get("decoded_pixel_sha256"),
            "pixel_hash_algorithm": PIXEL_HASH_ALGORITHM,
            "decode_status": "DECODE_FAILURE" if "excluded" in info else "DECODED",
        })
        if "excluded" in info:
            meta = {"sample_id": "padchest_gr/" + image_id, "dataset": "padchest_gr", "split": "train"}
            qc_jobs.append({"meta": meta, "triage": triage(meta, None, excluded=info["excluded"]),
                            "image_source": receipt["source"], "mask_row": None, "mask_source": mask_source,
                            "boxes": [], "registry_values": {}, "source_refs": release.source_refs,
                            "excluded": info["excluded"]})
            exclusions.append({"source_locator": study["_source_pointer"], "reason": info["excluded"]})
            return result
        refs = [*release.source_refs, {**receipt["source"], "role": "image"},
                {**runtime["image_manifest"], "role": "image_frame_manifest", "source_kind": "image_frame_manifest"}]
        record, unmapped = normalize(study, release.master[study["StudyID"]],
                                           release.projections[image_id], info, refs)
        if mask_source:
            record["source_refs"].append({**mask_source, "role": "mask"})
            record["mask_record"] = decode_masks(mask_rows.get(image_id), width=info["image_width"],
                                                  height=info["image_height"], orientation_verified=info["orientation_verified"], policy=mask_policy)
        row, lineage, label = extract(record, mask_policy=mask_policy, registry=registry)
        mask_records.append(mask_receipt(record, row, lineage, mask_source))
        qc_jobs.append({"meta": record["meta"], "triage": triage(record["meta"], lineage["mask_available"]["mask_qc"]),
                        "image_source": receipt["source"], "mask_row": mask_rows.get(image_id), "mask_source": mask_source,
                        "boxes": sorted({tuple(box) for finding in record["findings"] for box in finding["boxes"]}),
                        "registry_values": row, "source_refs": record["source_refs"], "excluded": None})
        # Reuse the kernel's source finding IDs; do not redefine the core endpoint.
        reference_ids = set(lineage["box_n"]["finding_ids"])
        box_state = row["box_n__state"]
        native_boxes = sorted({tuple(box) for finding in record["findings"]
                               if finding["finding_id"] in reference_ids for box in finding["boxes"]})
        reference_geometry.append({"sample_id": record["meta"]["sample_id"],
                                   "patient_id": record["meta"]["patient_id"],
                                   "image_width": info["image_width"], "image_height": info["image_height"],
                                   "coordinate_frame": "native_xyxy_pixel_edges",
                                   "box_state": box_state,
                                   "official_boxes": native_boxes if box_state == "OBSERVED" else None})
        if record["mask_record"] is not None:
            record["mask_record"] = {k: v for k, v in record["mask_record"].items() if k not in {"left", "right", "heart"}}
        groups = set(record["source_label_groups"])
        recomputed = independent_core_label(study, groups, release.binding["negative_sentence_whitelist"]["entries"],
                                           technical_ok=info["qc_finite"] and info["qc_nonconstant"], core_tokens=core_tokens,
                                           negative_map=core_negative_map)
        if label["value"] != recomputed:
            raise BindingError("Independent core-label recomputation differs")
        sample = record["meta"]["sample_id"]
        records.append(record)
        rows.append(row)
        labels.append({"sample_id": sample, "Y_pcgr_core": label["value"], "Y_pcgr_core__state": label["state"]})
        provenance.extend({"sample_id": sample, "feature": feature,
                           "lineage_json": json.dumps(item, sort_keys=True, allow_nan=False)}
                          for feature, item in lineage.items())
        quarantined.extend(unmapped)
        return result

    def validate_batch(payload, studies):
        if not isinstance(payload, list) or len(payload) != len(studies):
            raise BindingError("S01 study cache batch coverage differs")
        for result, study in zip(payload, studies, strict=True):
            if (not isinstance(result, dict) or set(result) != set(collections)
                    or any(not isinstance(result[name], list) for name in collections)):
                raise BindingError("S01 study cache result schema differs")
            sample = "padchest_gr/" + study["ImageID"]
            excluded = bool(result["exclusions"])
            expected = 0 if excluded else 1
            if (len(result["duplicate_records"]) != 1 or len(result["qc_jobs"]) != 1
                    or len(result["exclusions"]) != (1 if excluded else 0)
                    or any(len(result[name]) != expected for name in ("records", "rows", "labels", "reference_geometry", "mask_records"))):
                raise BindingError("S01 study cache result coverage differs")
            if (result["duplicate_records"][0]["sample_id"] != sample
                    or result["qc_jobs"][0]["meta"]["sample_id"] != sample
                    or any(item["sample_id"] != sample for name in ("rows", "labels", "reference_geometry", "mask_records", "provenance", "quarantined") for item in result[name])
                    or (not excluded and result["records"][0]["meta"]["sample_id"] != sample)
                    or (excluded and (result["exclusions"][0]["source_locator"] != study["_source_pointer"]
                                      or result["provenance"] or result["quarantined"]))):
                raise BindingError("S01 study cache result alignment differs")

    cache = None
    if unit_cache is not None:
        cache_inputs = [{"study": study, "master": release.master[study["StudyID"]],
                         "projection": release.projections[study["ImageID"]], "image": images[study["ImageID"]],
                         "mask": mask_rows.get(study["ImageID"])} for study in release.studies]
        cache = StudyUnitCache(unit_cache, publication_identity=publication_identity, inputs=cache_inputs,
                               unit_size=unit_size, execution=code_execution,
                               forbidden=(release.root, out, pending))
    combined = {name: [] for name in collections}
    batch_size = unit_size if cache is not None else 1
    for start in range(0, len(release.studies), batch_size):
        studies = release.studies[start:start + batch_size]
        if cache is None:
            payload = [process_study(study) for study in studies]
        else:
            payload = cache.batch(start // batch_size, compute=lambda studies=studies: [process_study(study) for study in studies],
                                  validate=lambda payload, studies=studies: validate_batch(payload, studies))
        for result in payload:
            for name in collections:
                combined[name].extend(result[name])
    records, rows, labels, provenance, exclusions, quarantined, reference_geometry, duplicate_records, mask_records, qc_jobs = (combined[name] for name in collections)
    source_groups = {record["meta"]["sample_id"]: set(record["source_label_groups"]) for record in records}
    if not records or len(records) + len(exclusions) != len(release.studies):
        raise BindingError("Training source completeness failed")
    versions = {r["meta"]["dataset_version"] for r in records}
    if len(versions) != 1:
        raise BindingError("Mixed dataset versions")
    for collection in (records,):
        collection.sort(key=lambda r: r["meta"]["sample_id"])
    rows.sort(key=lambda r: r["sample_id"])
    labels.sort(key=lambda r: r["sample_id"])
    reference_geometry.sort(key=lambda r: r["sample_id"])
    mask_records.sort(key=lambda r: r["sample_id"])
    mask_report = summarize_masks(mask_records)
    grouped: dict[str, list[str]] = defaultdict(list)
    for record in records:
        grouped[record["meta"]["patient_id"]].append(record["meta"]["sample_id"])
    anchors = select_anchors(grouped)
    y_by_sample = {row["sample_id"]: row["Y_pcgr_core"] for row in labels}
    folds = outer_folds({patient: y_by_sample[sample] for patient, sample in anchors.items()})
    allocation = [{"sample_id": r["meta"]["sample_id"], "patient_id": r["meta"]["patient_id"], "split": "train",
                   "anchor": anchors[r["meta"]["patient_id"]] == r["meta"]["sample_id"],
                   "outer_fold": folds[r["meta"]["patient_id"]]} for r in records]
    threshold = head_policy["min_positive_train_studies"]
    counts = Counter(group for groups in source_groups.values() for group in groups if group != "Normal")
    heads = sorted((group for group, count in counts.items() if count >= threshold), key=lambda g: (-counts[g], g))
    slugs = {group: "Y_aux_" + re.sub(r"[^a-z0-9]+", "_", group.lower()).strip("_") for group in heads}
    if len(set(slugs.values())) != len(slugs) or any(name == "Y_aux_" for name in slugs.values()):
        raise BindingError("Auxiliary category slugs collide")
    by_sample = {r["meta"]["sample_id"]: r for r in records}
    for label in labels:
        rec = by_sample[label["sample_id"]]
        technical_ok = all(rec["meta"][k] for k in ("qc_decode_ok", "qc_finite", "qc_nonconstant"))
        for group in heads:
            actual = int(group in rec["source_label_groups"]) if technical_ok else None
            label[slugs[group]] = actual
            label[slugs[group] + "__state"] = "OBSERVED" if technical_ok else "QC_BLOCKED"
    duplicate_records.sort(key=lambda r: r["sample_id"])
    duplicate_report = training_duplicate_summary(duplicate_records)
    if _head_selection_policy() != head_policy:
        raise BindingError("Head-selection configuration changed during S01 construction")
    if load_mask_policy() != mask_policy:
        raise BindingError("Mask policy changed during S01 construction")
    if load_split_policy().sha256 != split_policy.sha256:
        raise BindingError("Split configuration changed during S01 construction")
    if sha256_json(registry) != registry_hash or sha256_json(load_registry()) != registry_hash:
        raise BindingError("Semantic registry changed during S01 construction")
    if sha256_json(release.binding) != binding_hash:
        raise BindingError("Source binding changed during S01 construction")
    source_guard()
    if cache is not None:
        cache.verify()
    pending.mkdir(parents=True)
    partition = pending / "train"
    partition.mkdir()
    _table(duplicate_records, pa.schema([
        ("dataset", pa.string()), ("split", pa.string()), ("sample_id", pa.string()), ("patient_id", pa.string()),
        ("exact_file_sha256", pa.string()), ("decoded_pixel_sha256", pa.string()),
        ("pixel_hash_algorithm", pa.string()), ("decode_status", pa.string()),
    ]), pending / "duplicate_inventory_padchest_gr_train.parquet")
    write_json_atomic(pending / "duplicate_inventory_summary.json", duplicate_report)
    row_hash = write_typed_b(rows, partition / "B_padchest_gr.parquet", registry=registry)
    label_fields = [("sample_id", pa.string()), ("Y_pcgr_core", pa.int8()), ("Y_pcgr_core__state", pa.string())]
    for name in slugs.values():
        label_fields.extend(((name, pa.int8()), (name + "__state", pa.string())))
    _table(labels, pa.schema(label_fields), partition / "Y_padchest_gr.parquet")
    verify_auxiliary_export(release, records, partition / "Y_padchest_gr.parquet", slugs, threshold)
    _table(provenance, pa.schema([("sample_id", pa.string()), ("feature", pa.string()),
                                 ("lineage_json", pa.string())]), pending / "B_padchest_gr.provenance.parquet")
    _table(exclusions, pa.schema([("source_locator", pa.string()), ("reason", pa.string())]),
           pending / "cohort_exclusions.parquet")
    _table(quarantined, pa.schema([("sample_id", pa.string()), ("source_locator", pa.string()),
                                   ("sentence_en", pa.string()), ("reason", pa.string())]),
           pending / "unmapped_reference_phrases.parquet")
    _table(allocation, pa.schema([("sample_id", pa.string()), ("patient_id", pa.string()), ("split", pa.string()),
                                  ("anchor", pa.bool_()), ("outer_fold", pa.int8())]),
           pending / "train_allocations.parquet")
    fold_assignments = [{"patient_id": patient, "outer_fold": folds[patient]} for patient in sorted(folds)]
    fold_hash = sha256_json(fold_assignments)
    write_json_atomic(pending / "train_allocations.manifest.json",
                      {"schema": "cxr_audit.train_allocations/1", "split_config_sha256": split_policy.sha256, "status": "PROVISIONAL_UNTIL_SAVED_V3_COMPARISON",
                       "file_sha256": sha256_file(pending / "train_allocations.parquet"),
                       "ordered_row_sha256": row_hash, "fold_manifest_sha256": fold_hash,
                       "fold_hash_encoding": "sha256_json_sorted_patient_id_outer_fold_records",
                       "anchor_rule": "minimum_sha256_anchor-v3|patient_id|sample_id",
                       "anchor_assignments_sha256": sha256_json(anchors), "patients": len(folds), "rows": len(rows)})
    _table(reference_geometry, pa.schema([
        pa.field("sample_id", pa.string(), nullable=False), pa.field("patient_id", pa.string(), nullable=False),
        pa.field("image_width", pa.int32(), nullable=False), pa.field("image_height", pa.int32(), nullable=False),
        pa.field("coordinate_frame", pa.string(), nullable=False), pa.field("box_state", pa.string(), nullable=False),
        pa.field("official_boxes", pa.list_(pa.field("element", pa.list_(pa.field("element", pa.float64()), 4)))),
    ]), partition / "reference_geometry_padchest_gr.parquet")
    # A quarantined training ledger, not the canonical full-cohort normalized ledger.
    with (pending / "normalized_padchest_gr_train.jsonl").open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")
    mask_dir = pending / "chexmask"
    mask_dir.mkdir()
    _table(mask_records, mask_record_schema(), mask_dir / "mask_records_padchest_gr.parquet")
    write_json_atomic(pending / "mask_diagnostics.json", mask_report)
    token_counts = Counter((item["field"], item["token"], item["disposition"]) for record in records
                           for item in record["unregistered_positive_tokens"])
    pending_tokens = sum(disposition == "PENDING_SOURCE_DISPOSITION" for _, _, disposition in token_counts)
    disposition_binding = runtime.get("positive_token_disposition")
    disposition_hash = sha256_json(disposition_binding) if disposition_binding is not None else None
    write_json_atomic(pending / "unregistered_positive_token_inventory.json",
                      {"class": "restricted", "status": "PENDING_SOURCE_DISPOSITION" if pending_tokens else "ACKNOWLEDGED_OUT_OF_SCOPE" if token_counts else "EMPTY",
                       "binding_sha256": release.binding_sha256, "disposition_sha256": disposition_hash,
                       "items": [{"field": field, "token": token, "count": count, "disposition": disposition}
                                 for (field, token, disposition), count in sorted(token_counts.items())]})
    write_json_atomic(pending / "B_padchest_gr.schema.json",
                      {"registry_version": "4.0.0", "fields": [{"name": f.name, "type": str(f.type), "nullable": f.nullable}
                                                             for f in b_schema(registry=registry)]})
    write_json_atomic(pending / "B_padchest_gr.config.json",
                      {"dataset_version": versions.pop(), "supported_features": runtime["supported_features"],
                       "bindings_sha256": release.binding_sha256, "split_config_sha256": split_policy.sha256, "registry_sha256": sha256_json(registry),
                       "mask_policy": mask_policy_record, "mask_policy_sha256": sha256_json(mask_policy_record),
                       "head_selection_policy": head_policy, "head_selection_policy_sha256": head_policy_hash})
    qc_report = write_qc_bundle(qc_jobs, root=release.root, out=pending / "qc", policy=qc_policy, render=render_qc)
    if load_qc_policy() != qc_policy:
        raise BindingError("QC configuration changed during S01 construction")
    execution_record = code_execution.record() if code_execution is not None else None
    if execution_record is not None:
        write_json_atomic(pending / "code_execution.json", execution_record)
    if cache is not None:
        write_json_atomic(pending / "study_cache_use.json", cache.summary())
    payloads = ("B_padchest_gr.parquet", "Y_padchest_gr.parquet", "reference_geometry_padchest_gr.parquet")
    partition_files = {"train": {
        name: {"sha256": sha256_file(partition / name), "ordered_row_sha256": row_hash, "rows": len(rows)}
        for name in payloads
    }}
    head_definitions = [{"id": "Y_pcgr_core", "kind": "core", "reference_feature": "opacity_core",
                         "source_category": None}]
    head_definitions += [{"id": slugs[group], "kind": "auxiliary", "source_category": group,
                          "positive_train_studies": counts[group]} for group in heads]
    report = {"schema": "cxr_audit.s01_B_contract/2", "stage": "S01",
              "status": "BUILT_NOT_YET_ANALYSIS_ELIGIBLE", "scope": "train_only",
              "code_execution": execution_record,
              "publication_identity": publication_identity,
              "publication_identity_sha256": sha256_json(publication_identity),
              "training_source_contract_sha256": sha256_json(runtime["training_source_contract"]),
              "source_partition_status": "BOUND_TRAIN_ONLY_SOURCES",
              "split_config_sha256": split_policy.sha256, "split_config_hash_encoding": "sha256_file_bytes",
              "partition_files": partition_files, "head_definitions": head_definitions,
              "heads_status": "CANDIDATE_NOT_FROZEN",
              "head_selection_policy": head_policy, "head_selection_policy_sha256": head_policy_hash,
              "mask_policy_sha256": sha256_json(mask_policy_record),
              "registry_sha256": sha256_json(registry), "registry_hash_encoding": "sha256_json_loaded_registry",
              "fold_manifest_sha256": fold_hash, "head_order": ["Y_pcgr_core", *slugs.values()],
              "reference_geometry": {"file": "train/reference_geometry_padchest_gr.parquet", "class": "restricted",
                                     "coordinate_frame": "native_xyxy_pixel_edges", "ordered_row_sha256": row_hash,
                                     "normalized_source": "normalized_padchest_gr_train.jsonl",
                                     "canvas_transform_status": "PENDING_S02"},
              "duplicate_inventory": duplicate_report,
              "mask_diagnostics": mask_report, "qc": qc_report,
              "included": len(rows), "excluded": len(exclusions), "sealed_studies": release.sealed_counts,
              "quarantined_negative_sentences": len(quarantined), "unregistered_positive_token_types": len(token_counts),
              "undisposed_positive_token_types": pending_tokens, "positive_token_disposition_sha256": disposition_hash,
              "ordered_row_sha256": row_hash,
              "ordered_row_hash_encoding": "utf8_newline_join_no_trailing_newline",
              "outer_folds_status": "PROVISIONAL_UNTIL_SAVED_V3_COMPARISON",
              "core_label_counts": dict(Counter(str(row["Y_pcgr_core"]) for row in labels)),
              "auxiliary_head_counts": {slugs[g]: counts[g] for g in heads},
              "checks_passed": ["independent_auxiliary_labels", "source_hashes", "training_firewall", "source_completeness", "independent_core_label",
                                "typed_B_round_trip", "sidecar_round_trips", "patient_grouping", "training_duplicate_inventory", "training_mask_diagnostics",
                                "source_snapshot_before_publication"],
              "pending_checks": (["positive_token_inventory_disposition"] if pending_tokens else []) + ["real_mask_QC_diagnostics", "duplicate_control", "resume_acceptance",
                                 "saved_v3_fold_comparison", "sealed_partition_manifests", "full_stage_provenance", "full_QC_panels_and_manual_review", "full_S01_acceptance"],
              "files": {p.relative_to(pending).as_posix(): sha256_file(p) for p in sorted(pending.rglob("*")) if p.is_file()}}
    write_json_atomic(pending / "B_padchest_gr.manifest.json", report)
    def publication_guard():
        source_guard()
        if cache is not None:
            cache.verify()

    _publish_candidate(pending, out, report, code_execution, publication_guard)
    return report


def verify_auxiliary_export(release: Release, records: list[dict[str, Any]], labels_path: Path,
                            slugs: dict[str, str], threshold: int) -> None:
    """Reopen verified source bytes with a separate positional CSV parser; compare exported Y.

    This path uses neither Release.master nor normalized source_label_groups to derive
    expected labels/head selection. The admitted master is training-only.
    """
    runtime = release.binding["runtime"]
    source = verify_source(release.root, runtime["sources"]["patient_mapping"])
    wanted = {r["meta"]["study_id"]: r for r in records}
    if len(wanted) != len(records):
        raise BindingError("Independent label check found duplicate study joins")
    expected: dict[str, set[str]] = defaultdict(set)

    def scan(handle):
        reader = csv.reader(handle)
        header = next(reader)
        required = ("StudyID", "ImageID", "PatientID", "split", "label_group")
        if any(header.count(k) != 1 for k in required):
            raise BindingError("Independent master schema is ambiguous")
        index = {k: header.index(k) for k in required}
        for values in reader:
            if len(values) != len(header):
                raise BindingError("Independent master row shape differs")
            sid = values[index["StudyID"]]
            if sid not in release.master or values[index["split"]] != "train":
                raise BindingError("Independent master is outside the training source contract")
            if sid not in wanted:
                continue
            meta = wanted[sid]["meta"]
            if (values[index["split"]] != "train" or values[index["ImageID"]] != meta["image_id"]
                    or "padchest_gr/" + values[index["PatientID"]] != meta["patient_id"]):
                raise BindingError("Independent auxiliary-label source join differs")
            group = values[index["label_group"]]
            if not group:
                raise BindingError("Independent master has an empty category")
            expected[sid].add(group)

    if runtime.get("master_member"):
        with zipfile.ZipFile(source) as archive:
            member = runtime["master_member"]
            if archive.namelist().count(member) != 1:
                raise BindingError("Independent master ZIP member is ambiguous")
            with archive.open(member) as raw, io.TextIOWrapper(raw, encoding="utf-8-sig", newline="") as handle:
                scan(handle)
    else:
        with source.open(encoding="utf-8-sig", newline="") as handle:
            scan(handle)
    if set(expected) != set(wanted):
        raise BindingError("Independent master study coverage differs")
    counts = Counter(g for groups in expected.values() for g in groups if g != "Normal")
    expected_heads = sorted((g for g, n in counts.items() if n >= threshold), key=lambda g: (-counts[g], g))
    if list(slugs) != expected_heads:
        raise BindingError("Independent auxiliary head selection differs")
    saved = pq.read_table(labels_path).to_pylist()
    by_sample = {r["meta"]["sample_id"]: r for r in records}
    if [r["sample_id"] for r in saved] != sorted(by_sample):
        raise BindingError("Independent exported label row alignment differs")
    for label in saved:
        record = by_sample[label["sample_id"]]
        ok = all(record["meta"][k] for k in ("qc_decode_ok", "qc_finite", "qc_nonconstant"))
        for group, column in slugs.items():
            value = int(group in expected[record["meta"]["study_id"]]) if ok else None
            state = "OBSERVED" if ok else "QC_BLOCKED"
            if label.get(column) != value or label.get(column + "__state") != state:
                raise BindingError("Independent auxiliary-label recomputation differs")
