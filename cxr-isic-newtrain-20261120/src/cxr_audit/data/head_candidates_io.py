"""Captured-input S01 candidate-head inspection; all actual admission remains blocked."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from cxr_audit.config import repo_root
from cxr_audit.data.fold_verification import _publish_comparison
from cxr_audit.data.head_candidates import build_head_candidate_inventory
from cxr_audit.data.padchest_gr import BindingError
from cxr_audit.provenance.acceptance_components import _json, _Snapshot, _training_path
from cxr_audit.provenance.hashing import is_sha256
from cxr_audit.stageio.contract import load_registry


def _require(ok: bool, message: str) -> None:
    if not ok:
        raise BindingError(message)


def _path(path: Path) -> Path:
    path = Path(path).absolute()
    _require(not any(part.casefold().startswith(".env") or part.casefold() in
                     {".netrc", "netrc", "secrets", "credentials"} for part in path.parts),
             "Head inspection refuses credential or environment routes")
    _training_path(path)
    _require(not any(part.endswith((".pending", ".partial")) for part in path.parts),
             "Head inspection refuses unpublished input/output routes")
    return path


def inspect_training_heads(*, candidate_manifest: Path, out: Path, code_execution,
                           category_relationship: Path | None = None,
                           taxonomy_source: Path | None = None) -> dict[str, Any]:
    """Publish a NEW aggregate candidate inventory, never heads.frozen.yaml.

    Hash/link checks are bounded observations, not an atomic filesystem snapshot.
    Original annotation provenance and interpretation are explicitly unauthenticated.
    """
    try:
        return _inspect(candidate_manifest=candidate_manifest, out=out, code_execution=code_execution,
                        category_relationship=category_relationship, taxonomy_source=taxonomy_source)
    except BindingError:
        raise
    except Exception as exc:  # noqa: BLE001 - local parser errors can contain private paths/rows
        raise BindingError(f"S01 head inspection failed ({type(exc).__name__}); inputs and partial evidence preserved") from None


def _inspect(*, candidate_manifest, out, code_execution, category_relationship, taxonomy_source):
    code_execution.require_unchanged()
    source_path, out = _path(candidate_manifest), _path(out)
    _require(source_path.name == "B_padchest_gr.manifest.json", "Head inspection needs the published S01 manifest")
    _require(out.name == "head_candidate_inventory.json" and not out.exists(),
             "Head inspection writes only a new head_candidate_inventory.json")
    _require((category_relationship is None) == (taxonomy_source is None),
             "Category relationship and exact taxonomy bytes must be supplied together")
    extra = [_path(x) for x in (category_relationship, taxonomy_source) if x is not None]
    _require(all(not out.is_relative_to(path.parent) for path in (source_path, *extra)),
             "Head inventory output must be outside all immutable input directories")
    _require(category_relationship is None or Path(category_relationship).suffix == ".json",
             "Category relationship must be JSON metadata")
    snapshot = _Snapshot()
    raw = snapshot.capture(source_path, decode=True)
    source = _json(raw)
    _require(isinstance(source, dict) and source.get("schema") == "cxr_audit.s01_B_contract/2"
             and source.get("stage") == "S01" and source.get("scope") == "train_only"
             and source.get("status") == "BUILT_NOT_YET_ANALYSIS_ELIGIBLE"
             and source.get("heads_status") == "CANDIDATE_NOT_FROZEN"
             and isinstance(source.get("partition_files"), dict) and set(source["partition_files"]) == {"train"},
             "Head inspection refuses non-training or promoted S01 descriptors before payload reads")
    _require(all(k not in source or source[k] is False for k in
                 ("analysis_eligible", "upload_authorized", "final_acceptance_verified")),
             "Head inspection refuses promoted source admission claims")
    files = source.get("files")
    _require(isinstance(files, dict), "Head inspection needs captured S01 file hashes")
    normalized_name, label_name = "normalized_padchest_gr_train.jsonl", "train/Y_padchest_gr.parquet"
    _require(all(is_sha256(files.get(name)) for name in (normalized_name, label_name)),
             "Head inspection normalized/Y source hashes are absent")
    label_ref = source["partition_files"]["train"].get("Y_padchest_gr.parquet")
    _require(isinstance(label_ref, dict) and label_ref.get("sha256") == files[label_name]
             and type(label_ref.get("rows")) is int and label_ref["rows"] == source.get("included")
             and label_ref.get("ordered_row_sha256") == source.get("ordered_row_sha256"),
             "Head inspection typed Y sidecar differs from source population")
    config_hashes = source.get("publication_identity", {}).get("configuration_sources", {})
    names = ("configs/base_model/classifier.yaml", "registry/semantic_registry.yaml")
    _require(all(is_sha256(config_hashes.get(name)) for name in names), "Head inspection consumed configuration hashes absent")
    config_raw = snapshot.capture(repo_root() / names[0], digest=config_hashes[names[0]], decode=True)
    snapshot.capture(repo_root() / names[1], digest=config_hashes[names[1]])
    expected_policy = {"min_positive_train_studies": yaml.safe_load(config_raw)["heads"]["min_positive_train_studies"]}
    normalized_raw = snapshot.capture(source_path.parent / normalized_name, digest=files[normalized_name], decode=True)
    records = [_json(line) for line in normalized_raw.splitlines()]
    label_raw = snapshot.capture(source_path.parent / label_name, digest=files[label_name], decode=True)
    labels = pq.read_table(pa.BufferReader(label_raw))
    relationship_raw = snapshot.capture(extra[0], decode=True) if extra else None
    taxonomy_raw = snapshot.capture(extra[1], decode=True) if extra else None
    report = build_head_candidate_inventory(manifest_raw=raw, records=records, labels=labels,
                                            expected_policy=expected_policy, registry=load_registry(),
                                            relationship_raw=relationship_raw, taxonomy_raw=taxonomy_raw)
    report["code_execution"] = code_execution.record()
    report["normalized_source_sha256"] = files[normalized_name]
    report["labels_sha256"] = files[label_name]
    report["configuration_source_sha256"] = {name: config_hashes[name] for name in names}
    snapshot.verify()
    _publish_comparison(out, report, code_execution, {p: digest for p, (digest, _) in snapshot.files.items()})
    return report
