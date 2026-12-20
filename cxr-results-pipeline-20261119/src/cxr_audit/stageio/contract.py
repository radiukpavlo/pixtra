"""Reader of the S01 B-table contract v2 (``cxr_audit.s01_B_contract/2``; stream 1 at 8d00d8b, coordination request
of 19 October 2026, 00:02; SPECIFICATION.md §6, §12.4, §14) for S12-S17, and a writer of synthetic fixtures to it.

Outcome payloads are physically separated by partition (Codex review of 8eb71c6, finding 3): under
``contracts/<partition>/`` lie ``B_<dataset>.parquet`` (23 metadata fields, then ``<feature>__value``, ``__state``
and ``__evidence`` per registry feature in registry order), ``Y_<dataset>.parquet`` (``sample_id``, then
``<head>``/``<head>__state`` in the manifest ``head_order``) and the restricted ``reference_geometry_<dataset>.parquet``
(official rectangles in the native frame). The non-outcome files stay in ``contracts/``: the master manifest
``B_<dataset>.manifest.json`` (status, encodings, registry hash, head order, fold hash and, per partition, each
payload's SHA-256, ordered-row hash and row count) and ``train_allocations.parquet`` (``sample_id``, ``patient_id``,
``split``, ``anchor``, ``outer_fold``; label-independent) with ``train_allocations.manifest.json``.

What the reader enforces before a single value is used:

* the build status (a real run refuses ``BUILT_NOT_YET_ANALYSIS_ELIGIBLE`` and provisional folds; a
  ``SYNTHETIC_FIXTURE`` is read only with ``allow_synthetic=True``), the versioned hash encodings and the registry
  hash (``sha256_json`` of the loaded registry); a manifest that binds a combined outcome file is refused;
* the partition's outcome gate (``provenance.gating``) **before** that partition's payload is hashed or opened; a
  request never opens another partition's file, so selecting train rows never materializes sealed values;
* the payload hash, its ordered-row hash, the column set and order, unique ascending ``sample_id``, every row's split
  equal to the file's partition, the eight state codes, "only ``OBSERVED`` has a non-null value" (an ``OBSERVED``
  non-finite value is a hard error), and evidence within the feature's cohort sources; Y and the reference geometry
  must follow the row order of the same partition's B (compared through the manifest's ordered-row hash, so B is
  not reopened);
* for the allocations: the file hash, unique ascending rows, one anchor per patient and one fold per train patient,
  and the fold manifest hash recomputed from the table and equal in both manifests.

Values become float64 arrays with NaN at unobserved entries for arithmetic only; the state table is kept beside them
and ``M = (state == OBSERVED)``. Joins are by exact ``sample_id`` with duplicates and set mismatches refused.

Implementation readings (to confirm with stream 1): the accepted build status ``ANALYSIS_ELIGIBLE`` and the accepted
fold status ``VERIFIED`` (both still pending S01 acceptance); RSNA rows form the ``external_rsna`` partition; the
per-partition payload layout and the manifest's ``partition_files`` block above (stream 1's v2 build still writes one
combined file, which this reader refuses).
"""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

from cxr_audit.provenance.gating import require_partition_access
from cxr_audit.provenance.hashing import hash_ids, is_sha256, sha256_file, sha256_json
from cxr_audit.semantics.geometry import _rectangles
from cxr_audit.stageio.layout import OUTCOME_KINDS, Layout, read_json, write_json

CONTRACT_SCHEMA = "cxr_audit.s01_B_contract/2"
ALLOCATIONS_SCHEMA = "cxr_audit.train_allocations/1"
REGISTRY_HASH_ENCODING = "sha256_json_loaded_registry"
ROW_HASH_ENCODING = "utf8_newline_join_no_trailing_newline"
FOLD_HASH_ENCODING = "sha256_json_sorted_patient_id_outer_fold_records"
NATIVE_FRAME = "native_xyxy_pixel_edges"
STATES = ("OBSERVED", "UNCERTAIN", "NOT_MENTIONED", "UNSUPPORTED", "NOT_LOCALIZABLE", "NOT_APPLICABLE", "QC_BLOCKED",
          "CONFLICT")
OBSERVED = "OBSERVED"
NOT_APPLICABLE = "NOT_APPLICABLE"     # structural: outside the block-C availability denominator (K17)
# The four row-level core-geometry states of S01 ``reference_geometry`` (Stream 1 typed geometry; the same set as
# ``cloud.typed_transport``): only OBSERVED holds a box list, possibly empty; the other three hold null.
BOX_STATES = ("OBSERVED", "NOT_LOCALIZABLE", "UNCERTAIN", "QC_BLOCKED")
SYNTHETIC_STATUS = "SYNTHETIC_FIXTURE"
SYNTHETIC_FOLDS = "SYNTHETIC"
ELIGIBLE_STATUSES = ("ANALYSIS_ELIGIBLE",)
REFUSED_STATUSES = ("BUILT_NOT_YET_ANALYSIS_ELIGIBLE",)
VERIFIED_FOLDS = "VERIFIED"
PROVISIONAL_FOLDS = "PROVISIONAL_UNTIL_SAVED_V3_COMPARISON"
METADATA = ("sample_id", "dataset", "dataset_version", "patient_id", "study_id", "image_id", "split", "projection",
            "image_width", "image_height", "stored_bit_depth", "qc_decode_ok", "qc_finite", "qc_nonconstant",
            "qc_orientation_verified", "mask_available", "mask_dice_rca_mean", "mask_qc_pass", "mask_ctr_proxy",
            "age_years", "sex", "acquisition_year", "source_class")
GEOMETRY_COLUMNS = ("sample_id", "patient_id", "image_width", "image_height", "coordinate_frame", "box_state",
                    "official_boxes")
PADCHEST_PARTITIONS = ("train", "validation_select", "validation_gate", "test")
PARTITIONS = (*PADCHEST_PARTITIONS, "external_rsna", "external_mimic")
BLOCKS = {"finding_assertion": "A", "anatomy_location": "B", "box_geometry": "C", "mask_geometry": "D"}
TRANSITION_ROLES = ("candidate", "candidate_secondary")
RECEIPT_SCHEMA = "cxr_audit.reader_receipt/1"
RAW_FILE_DIGEST_ENCODING = "sha256_file_raw_bytes"
MANIFEST_DIGEST_ENCODING = "sha256_json_validated_manifest_object"    # a parsed object, never its raw bytes
RECEIPT_ATOMICITY = "HASH_THEN_PARSE_SEPARATE_READS"                  # the file is hashed and parsed in separate opens


class ContractError(ValueError):
    """The contract files break the S01 contract, or a reader precondition fails."""


# --- registry ------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class FeatureSpec:
    name: str
    family: str
    block: str | None
    dtype: str                      # bool | float64 | int32
    kind: str                       # bool | fraction | count | other (the transition's target kinds)
    unit: str
    target_transform: str
    transition_role: str
    rule_role: str
    primary_family: str | None
    evidence_sources: Mapping[str, Any]
    display_name: str | None = None
    display_unit: str | None = None
    display_levels: Any = None
    dependencies: tuple[str, ...] = ()
    tautology_for: tuple[str, ...] = ()            # heads this feature restates (D38 exclusions)
    pcgr_tokens: tuple[str, ...] = ()              # exact PadChest-GR labels the feature asserts (D14 categories)
    pcgr_location_tokens: tuple[str, ...] | None = None   # set for a location feature (its PadChest-GR tokens)
    domain: tuple[float | None, float | None] | None = None  # registry ``domain`` (None for ``null_only``; §9.5)

    @property
    def transition_target(self) -> bool:
        return self.transition_role in TRANSITION_ROLES and self.kind in ("bool", "fraction", "count") \
            and self.target_transform not in ("none", "None")


@dataclass(frozen=True)
class Registry:
    version: str
    sha256: str                     # sha256_json of the loaded registry (the S01 manifest's encoding)
    features: tuple[FeatureSpec, ...]
    primary_target_set: tuple[str, ...]
    primary_families: Mapping[str, tuple[str, ...]]

    def __getitem__(self, name: str) -> FeatureSpec:
        for f in self.features:
            if f.name == name:
                return f
        raise KeyError(name)

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(f.name for f in self.features)


def _domain(raw: Any) -> tuple[float | None, float | None] | None:
    if not isinstance(raw, (list, tuple)):
        return None                                     # ``null_only`` or absent
    if len(raw) != 2:
        raise ContractError(f"a registry domain has two bounds, not {raw!r}")
    return tuple(None if v is None else float(v) for v in raw)


def _kind(dtype: str, unit: str) -> str:
    if dtype == "bool":
        return "bool"
    if dtype == "int32":
        return "count"
    if dtype == "float64" and unit == "fraction":
        return "fraction"
    return "other"


def load_registry(path: str | os.PathLike[str] | None = None) -> Registry:
    """The feature registry (``registry/semantic_registry.yaml``) in registry order, merged with its block defaults."""

    import yaml

    if path is None:
        from cxr_audit.config import repo_root

        path = repo_root() / "registry" / "semantic_registry.yaml"
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    feats = []
    for rec in raw["features"]:
        dtype, unit = str(rec.get("dtype")), str(rec.get("unit", "none"))
        feats.append(FeatureSpec(
            name=str(rec["name"]), family=str(rec.get("family")), block=BLOCKS.get(str(rec.get("family"))),
            dtype=dtype, kind=_kind(dtype, unit), unit=unit, target_transform=str(rec.get("target_transform")),
            transition_role=str(rec.get("transition_role")), rule_role=str(rec.get("rule_role")),
            primary_family=rec.get("primary_family"), evidence_sources=dict(rec.get("evidence_sources") or {}),
            display_name=rec.get("display_name"), display_unit=rec.get("display_unit"),
            display_levels=rec.get("display_levels"), dependencies=tuple(rec.get("dependencies") or ()),
            tautology_for=tuple(rec.get("tautology_for") or ()), pcgr_tokens=tuple(rec.get("pcgr_tokens") or ()),
            pcgr_location_tokens=None if rec.get("pcgr_location_tokens") is None
            else tuple(rec["pcgr_location_tokens"]), domain=_domain(rec.get("domain"))))
    fams = {str(k): tuple(v) for k, v in (raw.get("primary_families") or {}).items()}
    return Registry(version=str(raw["registry_version"]), sha256=sha256_json(raw), features=tuple(feats),
                    primary_target_set=tuple(raw.get("primary_target_set") or ()), primary_families=fams)


# --- reader receipts -----------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class SourceReceipt:
    """What :func:`read_allocations` or :func:`read_y_table` verified about one source file, built by that reader
    from values it already holds, only after its last check passed (a refused read yields none).

    ``file_sha256`` is the raw-file digest the reader compared with the manifest entry named by
    ``file_sha256_bound_by``; ``ordered_row_sha256`` the digest of the parsed rows, compared with the entry named by
    ``ordered_row_checked_against`` (for Y that is the B entry: the Y entry's own row digest is not checked);
    ``manifest_sha256_json`` and ``allocation_manifest_sha256_json`` the ``sha256_json`` of the parsed manifest
    objects the reader validated (no raw manifest digest exists). The file is hashed and parsed in separate opens
    (``atomicity``). A receipt records the reader's checks; it is not a capability, an atomic parsed-value proof or an
    independent authentication: an in-process caller could construct or reattach a self-consistent one."""

    schema: str
    source: str                                   # allocations | Y
    dataset: str
    partition: str | None                         # None for allocations
    file: str                                     # run-root-relative posix path
    file_sha256: str
    file_sha256_bound_by: str
    file_digest_encoding: str
    rows: int
    ordered_row_sha256: str
    ordered_row_checked_against: str
    row_hash_encoding: str
    manifest_sha256_json: str
    manifest_digest_encoding: str
    allocation_manifest_sha256_json: str | None   # None for Y
    fold_manifest_sha256: str | None              # None for Y
    fold_hash_encoding: str | None                # None for Y
    head_order: tuple[str, ...]                   # () for allocations
    atomicity: str

    def to_dict(self) -> dict[str, Any]:
        """Owned plain JSON values (the head order as a list)."""

        out = {f: getattr(self, f) for f in self.__dataclass_fields__}
        out["head_order"] = list(self.head_order)
        return out


# --- tables --------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class BTable:
    """Reference table B of one dataset, restricted to the gated partitions that were requested."""

    dataset: str
    sample_ids: tuple[str, ...]
    patient_ids: np.ndarray
    partitions: np.ndarray
    features: tuple[FeatureSpec, ...]
    values: np.ndarray              # n x p float64, NaN unless OBSERVED (arithmetic only)
    states: np.ndarray              # n x p state codes
    manifest: Mapping[str, Any] = field(default_factory=dict)

    @property
    def M(self) -> np.ndarray:
        return self.states == OBSERVED

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(f.name for f in self.features)

    @property
    def kinds(self) -> tuple[str, ...]:
        return tuple(f.kind for f in self.features)

    def rows(self, sample_ids: Sequence[str]) -> BTable:
        """The rows of ``sample_ids`` in that order (exact join; duplicates and absent identifiers refused)."""

        idx = _join_index(self.sample_ids, sample_ids, "B")
        return replace(self, sample_ids=tuple(sample_ids), patient_ids=self.patient_ids[idx],
                       partitions=self.partitions[idx], values=self.values[idx], states=self.states[idx])

    def select(self, names: Sequence[str]) -> BTable:
        pos = {n: j for j, n in enumerate(self.names)}
        missing = [n for n in names if n not in pos]
        if missing:
            raise ContractError(f"features not in B: {missing}")
        cols = [pos[n] for n in names]
        return replace(self, features=tuple(self.features[j] for j in cols), values=self.values[:, cols],
                       states=self.states[:, cols])

    def partition(self, name: str) -> BTable:
        ids = [s for s, p in zip(self.sample_ids, self.partitions, strict=True) if p == name]
        return self.rows(ids)


@dataclass(frozen=True)
class YTable:
    dataset: str
    sample_ids: tuple[str, ...]
    partitions: np.ndarray
    heads: tuple[str, ...]
    values: np.ndarray              # n x h float64 0/1, NaN unless OBSERVED
    states: np.ndarray
    receipts: tuple[SourceReceipt, ...] = ()      # one per requested partition, from read_y_table; carried by rows()

    def rows(self, sample_ids: Sequence[str]) -> YTable:
        idx = _join_index(self.sample_ids, sample_ids, "Y")
        return replace(self, sample_ids=tuple(sample_ids), partitions=self.partitions[idx], values=self.values[idx],
                       states=self.states[idx])

    def head(self, name: str) -> np.ndarray:
        return self.values[:, self.heads.index(name)]


@dataclass(frozen=True)
class Allocations:
    sample_ids: tuple[str, ...]
    patient_ids: np.ndarray
    split: np.ndarray
    anchor: np.ndarray
    outer_fold: np.ndarray          # int, -1 outside train
    receipts: tuple[SourceReceipt, ...] = ()      # one, from read_allocations; carried by rows()

    def rows(self, sample_ids: Sequence[str]) -> Allocations:
        idx = _join_index(self.sample_ids, sample_ids, "allocations")
        return replace(self, sample_ids=tuple(sample_ids), patient_ids=self.patient_ids[idx], split=self.split[idx],
                       anchor=self.anchor[idx], outer_fold=self.outer_fold[idx])


@dataclass(frozen=True)
class ReferenceGeometry:
    """Official rectangles in the native frame (restricted); ``boxes`` is None unless ``box_state`` is OBSERVED."""

    sample_ids: tuple[str, ...]
    width: np.ndarray
    height: np.ndarray
    box_state: np.ndarray
    boxes: tuple[tuple[tuple[float, float, float, float], ...] | None, ...]

    def of(self, sample_id: str) -> tuple[tuple[float, float, float, float], ...] | None:
        return self.boxes[self.sample_ids.index(sample_id)]


def selection_identity(table: Allocations | YTable) -> dict[str, Any]:
    """A table's full-source receipts and, separately, the identity of the rows actually selected (derived from its
    current ``sample_ids``, never cached): ``{"receipts", "n", "selected_ordered_row_sha256"}``."""

    return {"receipts": [r.to_dict() for r in table.receipts], "n": len(table.sample_ids),
            "selected_ordered_row_sha256": hash_ids(table.sample_ids)}


def check_receipts(table: Allocations | YTable, *, source: str, layout: Layout, dataset: str,
                   selected_ids: Sequence[str], partitions: Sequence[str] | None = None) -> None:
    """The typed receipt envelope of a table a consumer is about to use, against values the consumer already holds
    (no file, manifest or data read): the schema, source, dataset, encodings and digest shapes of every receipt; for
    allocations exactly one receipt, ``partition`` None, the layout's allocations path and fold fields; for Y one
    receipt per requested partition in request order, the layout's Y paths and the table's head order; and the
    selected rows exactly ``selected_ids`` in order. It checks the envelope only: it cannot detect a self-consistent
    forged receipt and value pair, and it proves no atomicity or snapshot coherence across readers."""

    receipts = getattr(table, "receipts", None)
    if not isinstance(receipts, tuple) or not receipts or not all(isinstance(r, SourceReceipt) for r in receipts):
        raise ContractError(f"{source}: no verified reader receipt")
    expect = {"schema": RECEIPT_SCHEMA, "source": source, "dataset": dataset,
              "file_digest_encoding": RAW_FILE_DIGEST_ENCODING, "row_hash_encoding": ROW_HASH_ENCODING,
              "manifest_digest_encoding": MANIFEST_DIGEST_ENCODING, "atomicity": RECEIPT_ATOMICITY}
    for r in receipts:
        wrong = sorted(k for k, v in expect.items() if getattr(r, k) != v)
        if wrong:
            raise ContractError(f"{source}: the reader receipt differs in {wrong}")
        if not (all(is_sha256(x) for x in (r.file_sha256, r.ordered_row_sha256, r.manifest_sha256_json))
                and type(r.rows) is int and r.rows >= 0):
            raise ContractError(f"{source}: the reader receipt digests or row count are malformed")
    root = Path(layout.root)
    if source == "allocations":
        r = receipts[0]
        mname = layout.contract(dataset, "allocations_manifest").name
        if (len(receipts) != 1 or r.partition is not None
                or r.file != layout.contract(dataset, "allocations").relative_to(root).as_posix()
                or r.file_sha256_bound_by != f"{mname}:file_sha256"
                or r.ordered_row_checked_against != f"{mname}:ordered_row_sha256"
                or not is_sha256(r.allocation_manifest_sha256_json) or not is_sha256(r.fold_manifest_sha256)
                or r.fold_hash_encoding != FOLD_HASH_ENCODING or r.head_order != ()):
            raise ContractError("allocations: the reader receipt is not the allocations envelope")
        if r.rows < len(table.sample_ids):
            raise ContractError("allocations: source rows are fewer than the selected rows")
    elif source == "Y":
        want = list(dict.fromkeys(partitions or ()))
        if not want or [r.partition for r in receipts] != want:
            raise ContractError(f"Y: receipts for partitions {[r.partition for r in receipts]}, not {want}")
        if table.dataset != dataset:
            raise ContractError("Y: the table dataset differs from the expected dataset")
        if len(table.partitions) != len(table.sample_ids) or any(p not in want for p in table.partitions):
            raise ContractError("Y: selected partitions differ from the receipt partitions")
        mname = layout.contract(dataset, "manifest").name
        for r in receipts:
            yname = layout.outcome(dataset, "Y", r.partition).name
            bname = layout.outcome(dataset, "B", r.partition).name
            if (r.file != layout.outcome(dataset, "Y", r.partition).relative_to(root).as_posix()
                    or r.file_sha256_bound_by != f"{mname}:partition_files/{r.partition}/{yname}/sha256"
                    or r.ordered_row_checked_against != f"{mname}:partition_files/{r.partition}/{bname}/ordered_row_sha256"
                    or r.head_order != tuple(table.heads) or r.allocation_manifest_sha256_json is not None
                    or r.fold_manifest_sha256 is not None or r.fold_hash_encoding is not None):
                raise ContractError(f"Y: the {r.partition} reader receipt is not the Y envelope of this table")
            if r.rows < sum(p == r.partition for p in table.partitions):
                raise ContractError(f"Y: source rows for {r.partition} are fewer than the selected rows")
    else:
        raise ContractError(f"unknown receipt source {source!r}")
    if list(table.sample_ids) != list(selected_ids):
        raise ContractError(f"{source}: the selected rows are not the expected identifiers (identity or order)")


def _join_index(have: Sequence[str], want: Sequence[str], what: str) -> np.ndarray:
    want = list(want)
    if len(set(want)) != len(want):
        raise ContractError(f"duplicate sample ids requested from {what}")
    pos = {s: i for i, s in enumerate(have)}
    absent = [s for s in want if s not in pos]
    if absent:
        raise ContractError(f"{len(absent)} sample id(s) absent from {what}")
    return np.array([pos[s] for s in want], dtype=np.int64)


def join_check(*id_vectors: Sequence[str]) -> None:
    """A, B, Y and allocation identifier vectors must agree element-wise (§8.3, §14)."""

    first = list(id_vectors[0])
    for other in id_vectors[1:]:
        if list(other) != first:
            raise ContractError("identifier vectors do not agree element-wise")


def fold_manifest_sha256(patient_ids: Sequence[str], folds: Sequence[int]) -> str:
    """``sha256_json`` of the ``{patient_id, outer_fold}`` records sorted by patient, one per patient (contract v2)."""

    by_patient: dict[str, int] = {}
    for p, k in zip(patient_ids, folds, strict=True):
        if by_patient.setdefault(str(p), int(k)) != int(k):
            raise ContractError("a train patient spans outer folds")
    return sha256_json([{"patient_id": p, "outer_fold": by_patient[p]} for p in sorted(by_patient)])


# --- reading -------------------------------------------------------------------------------------------------------

REAL_INPUT_HOLD = "real input admission is blocked: final receipt-backed acceptance is unavailable"
HEADS_SCHEMA = "cxr_audit.heads_frozen/1"
HEADS_CLASSIFIER = "configs/base_model/classifier.yaml"


def head_selection_policy() -> dict[str, int]:
    """The S01 head-selection policy as stream 1's S01 records it and ``heads_frozen/1`` repeats it: the prespecified
    ``heads.min_positive_train_studies`` of ``configs/base_model/classifier.yaml`` (no threshold is added here)."""

    from cxr_audit.config import load_yaml, repo_root

    heads = load_yaml(repo_root() / HEADS_CLASSIFIER).get("heads")
    threshold = heads.get("min_positive_train_studies") if isinstance(heads, Mapping) else None
    if type(threshold) is not int or threshold < 1:
        raise ContractError(f"{HEADS_CLASSIFIER}: heads.min_positive_train_studies is not a positive integer")
    return {"min_positive_train_studies": threshold}


def require_real_input_acceptance(what: str) -> None:
    """The one real-input admission call of both stage-input readers, :func:`read_manifest` and
    ``inputs.load_canvases`` (Codex review of e766f86, acceptance-admission follow-up).

    Real inputs need stream 1's final receipt-backed acceptance chain (S01/S02 source, fold, HMAC and cache
    acceptance). Its schema, path and producer are not published, so nothing is invented here: every real input is
    refused before any of its files is read, hashed or reused, whatever its status words, cache state or structural
    fields, as stream 1's ``require_real_input_acceptance`` and stream 2's ``verify_fold_acceptance`` refuse. Stream 1's
    component inspection (``COMPONENTS_INSPECTED_ACCEPTANCE_PENDING``) is not final acceptance and does not lift it.
    Synthetic fixtures never reach this call; a test of the structural checks behind it patches this one function.
    """

    raise ContractError(f"{what}: {REAL_INPUT_HOLD}; no status word, cache or structural field admits a real input")


def _status_gate(name: str, status: Any, folds: Any, allow_synthetic: bool) -> None:
    if status == SYNTHETIC_STATUS:
        if not allow_synthetic:
            raise ContractError(f"{name}: a synthetic fixture is read only with allow_synthetic=True")
        return
    if allow_synthetic:                                 # stream-2 review of 435d1c6, finding 1: no mixed run roots
        raise ContractError(f"{name}: a synthetic run root reads only {SYNTHETIC_STATUS} inputs, not status {status!r}")
    require_real_input_acceptance(name)
    if status in REFUSED_STATUSES or status not in ELIGIBLE_STATUSES:
        raise ContractError(f"{name}: build status {status!r} is not analysis-eligible")
    if folds != VERIFIED_FOLDS:
        raise ContractError(f"{name}: outer folds are {folds!r}; real cross-fitted execution needs {VERIFIED_FOLDS}")


def read_manifest(layout: Layout, dataset: str, *, allow_synthetic: bool = False,
                  registry: Registry | None = None) -> dict[str, Any]:
    """The validated master manifest; refuses non-eligible builds, provisional folds, other encodings and combined
    outcome files. It hashes no outcome payload: each is verified by :func:`_payload` after its partition's gate. A
    real run root is refused first, before the manifest is opened (:func:`require_real_input_acceptance`)."""

    path = layout.contract(dataset, "manifest")
    if not allow_synthetic:
        require_real_input_acceptance(path.name)
    if not path.exists():
        raise ContractError(f"{path.name} is missing: S01 has not published {dataset}")
    man = read_json(path)
    _status_gate(path.name, man.get("status"), man.get("outer_folds_status"), allow_synthetic)
    if man.get("registry_hash_encoding") != REGISTRY_HASH_ENCODING:
        raise ContractError(f"{path.name}: unknown registry hash encoding {man.get('registry_hash_encoding')!r}")
    if man.get("ordered_row_hash_encoding") != ROW_HASH_ENCODING:
        raise ContractError(f"{path.name}: unknown ordered-row hash encoding")
    reg = registry or load_registry()
    if man.get("registry_sha256") != reg.sha256:
        raise ContractError(f"{path.name}: built against another registry (hash mismatch)")
    if not man.get("head_order") or man["head_order"][0] != "Y_pcgr_core":
        raise ContractError(f"{path.name}: head_order must start with Y_pcgr_core")
    if set(man.get("files") or {}) & {layout.outcome(dataset, k, "train").name for k in OUTCOME_KINDS}:
        raise ContractError(f"{path.name}: outcome payloads must be separated by partition, not combined")
    parts = man.get("partition_files")
    if not isinstance(parts, Mapping) or not parts:
        raise ContractError(f"{path.name}: no per-partition outcome payloads are bound (partition_files)")
    for part, entries in parts.items():
        if part not in PARTITIONS or not isinstance(entries, Mapping):
            raise ContractError(f"{path.name}: unknown partition {part!r} in partition_files")
        for name, entry in entries.items():
            if not (isinstance(entry, Mapping) and is_sha256(entry.get("sha256"))
                    and is_sha256(entry.get("ordered_row_sha256"))):
                raise ContractError(f"{path.name}: {part}/{name} needs sha256 and ordered_row_sha256")
    return man


def _payload(layout: Layout, man: Mapping[str, Any], dataset: str, kind: str, partition: str,
             purpose: str = "outcomes") -> tuple[Path, Mapping[str, Any]]:
    """One partition's outcome payload: the gate first, then the manifest binding and the file hash. The gate is
    outcome-aware (INC-2, O14-O17): under outcome (ii) (``NONRULE_PREFREEZE.json`` in the run root) it is
    ``stageio.freeze.require_outcome_partition_access`` (the outcome-(ii) chain to ``FROZEN.json``); otherwise it is
    gating's ``require_partition_access`` exactly as at 482db2d."""

    from cxr_audit.stageio.freeze import require_outcome_partition_access, run_outcome

    if run_outcome(layout.root) == "ii":
        require_outcome_partition_access(partition, layout.root, purpose=purpose)
    else:
        require_partition_access(partition, layout.root, purpose=purpose)
    path = layout.outcome(dataset, kind, partition)
    entry = (man.get("partition_files") or {}).get(partition, {}).get(path.name)
    if entry is None:
        raise ContractError(f"{partition}/{path.name} is not hash-bound by the manifest")
    if not path.is_file() or sha256_file(path) != entry["sha256"]:
        raise ContractError(f"{partition}/{path.name} is missing or changed after the build")
    return path, entry


def _requested(partitions: Sequence[str]) -> list[str]:
    out = list(dict.fromkeys(partitions))
    unknown = [p for p in out if p not in PARTITIONS]
    if unknown or not out:
        raise ContractError(f"request one or more known partitions, not {list(partitions)}")
    return out


def _partition_of(dataset: str, split: Any) -> str:
    if dataset == "rsna":
        return "external_rsna"
    if dataset == "mimic":
        return "external_mimic"
    if split not in PADCHEST_PARTITIONS:
        raise ContractError(f"unknown PadChest-GR split {split!r}")
    return str(split)


def read_b_table(layout: Layout, dataset: str, partitions: Sequence[str], *, allow_synthetic: bool = False,
                 registry: Registry | None = None) -> BTable:
    """B of ``dataset`` for the requested partitions, after the gates and every contract check."""

    import pyarrow.parquet as pq

    reg = registry or load_registry()
    man = read_manifest(layout, dataset, allow_synthetic=allow_synthetic, registry=reg)
    expected = list(METADATA) + [f"{f.name}__{part}" for f in reg.features for part in ("value", "state", "evidence")]
    parts = []
    for partition in _requested(partitions):
        path, entry = _payload(layout, man, dataset, "B", partition)
        table = pq.read_table(path)
        if table.column_names != expected:
            raise ContractError("B columns differ from the contract (23 metadata fields, then registry-ordered triples)")
        ids = table.column("sample_id").to_pylist()
        if ids != sorted(set(ids)) or any(s is None for s in ids):
            raise ContractError("B sample_id must be unique and in ascending order")
        if hash_ids(ids) != entry["ordered_row_sha256"]:
            raise ContractError(f"{partition}/{path.name}: ordered-row digest differs from the manifest")
        if any(_partition_of(dataset, s) != partition for s in table.column("split").to_pylist()):
            raise ContractError(f"{partition}/{path.name}: a row belongs to another partition")
        n, p = len(ids), len(reg.features)
        values = np.full((n, p), np.nan)
        states = np.empty((n, p), dtype=object)
        for j, f in enumerate(reg.features):
            st = np.array(table.column(f"{f.name}__state").to_pylist(), dtype=object)
            vals = table.column(f"{f.name}__value").to_pylist()
            bad_state = set(st.tolist()) - set(STATES)
            if bad_state:
                raise ContractError(f"{f.name}: unknown state(s) {sorted(map(str, bad_state))}")
            obs = st == OBSERVED
            if any((v is None) == o for v, o in zip(vals, obs, strict=True)):
                raise ContractError(f"{f.name}: only OBSERVED cells may hold a value, and every OBSERVED cell must")
            num = np.array([np.nan if v is None else float(v) for v in vals], dtype=np.float64)
            if not np.isfinite(num[obs]).all():
                raise ContractError(f"{f.name}: an OBSERVED value is not finite")
            allowed = f.evidence_sources.get(dataset)
            if isinstance(allowed, list):
                used = set(table.column(f"{f.name}__evidence").to_pylist()) - {None}
                if used - set(allowed):
                    raise ContractError(f"{f.name}: evidence {sorted(used - set(allowed))} outside the {dataset} "
                                        "sources")
            values[:, j], states[:, j] = num, st
        parts.append((ids, np.array(table.column("patient_id").to_pylist(), dtype=object), partition, values, states))
    ids = [s for p in parts for s in p[0]]
    if len(set(ids)) != len(ids):
        raise ContractError("a sample id appears in two partitions")
    order = np.argsort(np.asarray(ids, dtype=object).astype(str), kind="stable")

    def cat(k: int) -> np.ndarray:
        return np.concatenate([p[k] for p in parts])[order]

    return BTable(dataset=dataset, sample_ids=tuple(ids[i] for i in order), patient_ids=cat(1),
                  partitions=np.array([p[2] for p in parts for _ in p[0]], dtype=object)[order],
                  features=reg.features, values=cat(3), states=cat(4), manifest=man)


def read_y_table(layout: Layout, dataset: str, partitions: Sequence[str], *,
                 allow_synthetic: bool = False) -> YTable:
    """The labels Y in the manifest head order, gated like B (labels are outcomes)."""

    import pyarrow.parquet as pq

    man = read_manifest(layout, dataset, allow_synthetic=allow_synthetic)
    heads = tuple(man["head_order"])
    expected = ["sample_id"] + [c for h in heads for c in (h, f"{h}__state")]
    ids_all, part_all, vals_all, states_all = [], [], [], []
    checked = []                    # per partition: path, raw digest, rows, ordered-row digest and B payload name
    for partition in _requested(partitions):
        path, entry = _payload(layout, man, dataset, "Y", partition)
        table = pq.read_table(path)
        if table.column_names != expected:
            raise ContractError("Y columns differ from the manifest head order")
        ids = table.column("sample_id").to_pylist()
        b_entry = man["partition_files"][partition].get(layout.outcome(dataset, "B", partition).name) or {}
        if ids != sorted(set(ids)) or hash_ids(ids) != b_entry.get("ordered_row_sha256"):
            raise ContractError(f"{partition}: Y and B identifier vectors differ")
        vals = np.full((len(ids), len(heads)), np.nan)
        states = np.empty((len(ids), len(heads)), dtype=object)
        for k, h in enumerate(heads):
            st = np.array(table.column(f"{h}__state").to_pylist(), dtype=object)
            v = table.column(h).to_pylist()
            if any((x is None) == (s == OBSERVED) for x, s in zip(v, st, strict=True)):
                raise ContractError(f"{h}: only OBSERVED labels may hold a value, and every OBSERVED label must")
            vals[:, k] = [np.nan if x is None else float(x) for x in v]
            states[:, k] = st
        checked.append((partition, path, entry["sha256"], len(ids), b_entry["ordered_row_sha256"],
                        layout.outcome(dataset, "B", partition).name))
        ids_all += ids
        part_all += [partition] * len(ids)
        vals_all.append(vals)
        states_all.append(states)
    order = np.argsort(np.asarray(ids_all, dtype=object).astype(str), kind="stable")
    mname, man_digest = layout.contract(dataset, "manifest").name, sha256_json(man)
    receipts = tuple(SourceReceipt(
        schema=RECEIPT_SCHEMA, source="Y", dataset=dataset, partition=part,
        file=path.relative_to(layout.root).as_posix(), file_sha256=raw,
        file_sha256_bound_by=f"{mname}:partition_files/{part}/{path.name}/sha256",
        file_digest_encoding=RAW_FILE_DIGEST_ENCODING, rows=n, ordered_row_sha256=row_digest,
        ordered_row_checked_against=f"{mname}:partition_files/{part}/{b_name}/ordered_row_sha256",
        row_hash_encoding=ROW_HASH_ENCODING, manifest_sha256_json=man_digest,
        manifest_digest_encoding=MANIFEST_DIGEST_ENCODING, allocation_manifest_sha256_json=None,
        fold_manifest_sha256=None, fold_hash_encoding=None, head_order=heads, atomicity=RECEIPT_ATOMICITY)
        for part, path, raw, n, row_digest, b_name in checked)
    return YTable(dataset=dataset, sample_ids=tuple(ids_all[i] for i in order),
                  partitions=np.array(part_all, dtype=object)[order], heads=heads,
                  values=np.concatenate(vals_all)[order], states=np.concatenate(states_all)[order],
                  receipts=receipts)


def read_allocations(layout: Layout, *, allow_synthetic: bool = False, dataset: str = "padchest_gr") -> Allocations:
    """Allocations (patients, anchors, outer folds) bound by their own manifest; provisional folds are refused."""

    import pyarrow.parquet as pq

    man = read_manifest(layout, dataset, allow_synthetic=allow_synthetic)
    apath = layout.contract(dataset, "allocations")
    mpath = layout.contract(dataset, "allocations_manifest")
    if not mpath.is_file():
        raise ContractError(f"{mpath.name} is missing (contract v2)")
    am = read_json(mpath)
    if am.get("schema") != ALLOCATIONS_SCHEMA or am.get("fold_hash_encoding") != FOLD_HASH_ENCODING:
        raise ContractError(f"{mpath.name}: unknown schema or fold-hash encoding")
    _status_gate(mpath.name, man.get("status"), am.get("status"), allow_synthetic)
    if am.get("file_sha256") != sha256_file(apath):
        raise ContractError(f"{mpath.name}: train_allocations.parquet changed after the build")
    t = pq.read_table(apath)
    if t.column_names != ["sample_id", "patient_id", "split", "anchor", "outer_fold"]:
        raise ContractError("train_allocations columns differ from the contract")
    ids = t.column("sample_id").to_pylist()
    if ids != sorted(set(ids)) or hash_ids(ids) != am.get("ordered_row_sha256"):
        raise ContractError("allocations rows must be unique, ascending and in the manifest's row order")
    split = np.array(t.column("split").to_pylist(), dtype=object)
    fold = np.array([-1 if f is None else int(f) for f in t.column("outer_fold").to_pylist()])
    anchor = np.array(t.column("anchor").to_pylist(), dtype=bool)
    pid = np.array(t.column("patient_id").to_pylist(), dtype=object)
    train = split == "train"
    if not set(fold[train].tolist()) <= set(range(5)) or (fold[~train] != -1).any():
        raise ContractError("outer_fold must be 0..4 on train rows and null elsewhere")
    for patient in set(pid.tolist()):
        if anchor[pid == patient].sum() != 1:
            raise ContractError("every patient has exactly one anchor study (§11.1)")
    digest = fold_manifest_sha256(pid[train].tolist(), fold[train].tolist())
    if not digest == am.get("fold_manifest_sha256") == man.get("fold_manifest_sha256"):
        raise ContractError("the fold manifest hash differs from the allocations table or between the manifests")
    receipt = SourceReceipt(
        schema=RECEIPT_SCHEMA, source="allocations", dataset=dataset, partition=None,
        file=apath.relative_to(layout.root).as_posix(), file_sha256=am["file_sha256"],
        file_sha256_bound_by=f"{mpath.name}:file_sha256", file_digest_encoding=RAW_FILE_DIGEST_ENCODING,
        rows=len(ids), ordered_row_sha256=am["ordered_row_sha256"],
        ordered_row_checked_against=f"{mpath.name}:ordered_row_sha256", row_hash_encoding=ROW_HASH_ENCODING,
        manifest_sha256_json=sha256_json(man), manifest_digest_encoding=MANIFEST_DIGEST_ENCODING,
        allocation_manifest_sha256_json=sha256_json(am), fold_manifest_sha256=digest,
        fold_hash_encoding=FOLD_HASH_ENCODING, head_order=(), atomicity=RECEIPT_ATOMICITY)
    return Allocations(sample_ids=tuple(ids), patient_ids=pid, split=split, anchor=anchor, outer_fold=fold,
                       receipts=(receipt,))


def read_reference_geometry(layout: Layout, dataset: str, partitions: Sequence[str], *,
                            allow_synthetic: bool = False) -> ReferenceGeometry:
    """Native-frame official rectangles of the requested partitions (gated like B; a restricted local artifact)."""

    import pyarrow.parquet as pq

    man = read_manifest(layout, dataset, allow_synthetic=allow_synthetic)
    rows: list[tuple[str, int, int, str, Any]] = []
    for partition in _requested(partitions):
        path, _ = _payload(layout, man, dataset, "reference_geometry", partition)
        t = pq.read_table(path)
        if tuple(t.column_names) != GEOMETRY_COLUMNS:
            raise ContractError(f"{path.name}: columns differ from the contract")
        ids = t.column("sample_id").to_pylist()
        b_entry = man["partition_files"][partition].get(layout.outcome(dataset, "B", partition).name) or {}
        if ids != sorted(set(ids)) or hash_ids(ids) != b_entry.get("ordered_row_sha256"):
            raise ContractError(f"{partition}/{path.name}: rows must follow B's sample_id order")
        if set(t.column("coordinate_frame").to_pylist()) - {NATIVE_FRAME}:
            raise ContractError(f"{path.name}: every row must be in the {NATIVE_FRAME} frame")
        state = t.column("box_state").to_pylist()
        raw = t.column("official_boxes").to_pylist()
        for k, (sid, w, h, st, b) in enumerate(zip(ids, t.column("image_width").to_pylist(),
                                                   t.column("image_height").to_pylist(), state, raw, strict=True)):
            if st not in BOX_STATES:
                raise ContractError(f"{path.name}: row {k}: box_state {st!r} is not one of {BOX_STATES}")
            if (b is None) == (st == OBSERVED):
                raise ContractError(f"{path.name}: OBSERVED rows hold a (possibly empty) box list, others null")
            try:                                        # on every row and before any use: positive integer native
                _rectangles(b or [], w, h)              # dimensions, never coerced; boxes finite, nondegenerate,
            except (TypeError, ValueError) as exc:      # inside the native frame and never clipped
                raise ContractError(f"{path.name}: row {k}: {exc}") from None
            rows.append((sid, w, h, st, None if b is None else tuple(tuple(float(v) for v in r) for r in b)))
    rows.sort(key=lambda r: r[0])
    return ReferenceGeometry(tuple(r[0] for r in rows), np.array([r[1] for r in rows]),
                             np.array([r[2] for r in rows]), np.array([r[3] for r in rows], dtype=object),
                             tuple(r[4] for r in rows))


# --- synthetic fixtures (tests and the synthetic end-to-end run only) ----------------------------------------------

def write_fixture(layout: Layout, dataset: str, *, sample_ids: Sequence[str], patient_ids: Sequence[str],
                  splits: Sequence[str], features: Mapping[str, tuple[Sequence[Any], Sequence[str], Sequence[Any]]],
                  labels: Mapping[str, tuple[Sequence[Any], Sequence[str]]], anchor: Sequence[bool],
                  outer_fold: Sequence[int | None], boxes: Sequence[Sequence[Sequence[float]] | None] | None = None,
                  size: int = 512, sizes: Sequence[tuple[int, int]] | None = None,
                  registry: Registry | None = None) -> dict[str, Any]:
    """Write B, Y and reference geometry per partition, the allocations and both manifests of a
    ``SYNTHETIC_FIXTURE`` build (contract v2 with partition-separated outcome payloads).

    ``features`` maps a registry feature to (values, states, evidence); a feature it omits is written as
    ``UNSUPPORTED`` with null value and evidence. ``labels`` maps a head to (values, states) in head order. ``boxes``
    gives each row's native rectangles (``[]`` for an observed empty inventory); native images are ``sizes`` (one
    ``(width, height)`` per row) or ``size`` x ``size``.
    """

    import pyarrow as pa
    import pyarrow.parquet as pq

    reg = registry or load_registry()
    order = np.argsort(np.asarray(sample_ids, dtype=object).astype(str), kind="stable")
    ids = [str(sample_ids[i]) for i in order]
    if len(set(ids)) != len(ids):
        raise ContractError("duplicate sample ids in the fixture")

    def pick(seq):
        return [seq[i] for i in order]

    n = len(ids)
    pid, spl = pick(list(patient_ids)), pick(list(splits))
    wh = pick(list(sizes)) if sizes is not None else [(size, size)] * n
    cols: dict[str, Any] = {
        "sample_id": pa.array(ids, pa.string()), "dataset": pa.array([dataset] * n, pa.string()),
        "dataset_version": pa.array(["synthetic"] * n, pa.string()), "patient_id": pa.array(pid, pa.string()),
        "study_id": pa.array(ids, pa.string()), "image_id": pa.array(ids, pa.string()),
        "split": pa.array(spl, pa.string()), "projection": pa.array(["PA"] * n, pa.string()),
        "image_width": pa.array([int(w) for w, _ in wh], pa.int32()),
        "image_height": pa.array([int(h) for _, h in wh], pa.int32()),
        "stored_bit_depth": pa.array([8] * n, pa.int32())}
    for name in ("qc_decode_ok", "qc_finite", "qc_nonconstant", "qc_orientation_verified", "mask_available",
                 "mask_qc_pass"):
        cols[name] = pa.array([True] * n, pa.bool_())
    for name in ("mask_dice_rca_mean", "mask_ctr_proxy", "age_years"):
        cols[name] = pa.array([None] * n, pa.float64())
    cols["sex"] = pa.array([None] * n, pa.string())
    cols["acquisition_year"] = pa.array([None] * n, pa.int32())
    cols["source_class"] = pa.array([None] * n, pa.string())
    cols = {k: cols[k] for k in METADATA}
    arrow = {"bool": pa.bool_(), "float64": pa.float64(), "int32": pa.int32()}
    for f in reg.features:
        if f.name in features:
            vals, states, evid = (pick(list(x)) for x in features[f.name])
        else:
            vals, states, evid = [None] * n, ["UNSUPPORTED"] * n, [None] * n
        cast = {"bool": bool, "float64": float, "int32": int}.get(f.dtype, float)
        cols[f"{f.name}__value"] = pa.array([None if v is None else cast(v) for v in vals],
                                            arrow.get(f.dtype, pa.float64()))
        cols[f"{f.name}__state"] = pa.array(states, pa.string())
        cols[f"{f.name}__evidence"] = pa.array(evid, pa.string())
    (layout.root / "contracts").mkdir(parents=True, exist_ok=True)
    heads = list(labels)
    ycols: dict[str, Any] = {"sample_id": pa.array(ids, pa.string())}
    for h in heads:
        v, s = labels[h]
        ycols[h] = pa.array([None if x is None else int(x) for x in pick(list(v))], pa.int8())
        ycols[f"{h}__state"] = pa.array(pick(list(s)), pa.string())
    gcols = None
    if boxes is not None:
        rows_boxes = pick(list(boxes))
        box_type = pa.list_(pa.list_(pa.float64(), 4))
        gcols = {"sample_id": cols["sample_id"], "patient_id": cols["patient_id"],
                 "image_width": cols["image_width"], "image_height": cols["image_height"],
                 "coordinate_frame": pa.array([NATIVE_FRAME] * n, pa.string()),
                 "box_state": pa.array([OBSERVED if b is not None else "NOT_LOCALIZABLE" for b in rows_boxes],
                                       pa.string()),
                 "official_boxes": pa.array([None if b is None else [list(map(float, r)) for r in b]
                                             for b in rows_boxes], box_type)}
    part_of = [_partition_of(dataset, s) for s in spl]
    partition_files: dict[str, dict[str, Any]] = {}
    for partition in dict.fromkeys(part_of):
        mask = pa.array([p == partition for p in part_of])
        sub_ids = [s for s, p in zip(ids, part_of, strict=True) if p == partition]
        partition_files[partition] = {}
        for kind, table_cols in (("B", cols), ("Y", ycols), ("reference_geometry", gcols)):
            if table_cols is None:
                continue
            path = layout.outcome(dataset, kind, partition)
            path.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(pa.table(table_cols).filter(mask), path)
            partition_files[partition][path.name] = {"sha256": sha256_file(path), "rows": len(sub_ids),
                                                     "ordered_row_sha256": hash_ids(sub_ids)}
    folds = pick(list(outer_fold))
    anchors = [bool(a) for a in pick(list(anchor))]
    pq.write_table(pa.table({"sample_id": pa.array(ids, pa.string()), "patient_id": pa.array(pid, pa.string()),
                             "split": pa.array(spl, pa.string()), "anchor": pa.array(anchors, pa.bool_()),
                             "outer_fold": pa.array(folds, pa.int8())}), layout.contract(dataset, "allocations"))
    train = [i for i, s in enumerate(spl) if s == "train"]
    fold_hash = fold_manifest_sha256([pid[i] for i in train], [folds[i] for i in train])
    write_json(layout.contract(dataset, "allocations_manifest"), {
        "schema": ALLOCATIONS_SCHEMA, "status": SYNTHETIC_FOLDS,
        "file_sha256": sha256_file(layout.contract(dataset, "allocations")), "ordered_row_sha256": hash_ids(ids),
        "fold_manifest_sha256": fold_hash, "fold_hash_encoding": FOLD_HASH_ENCODING, "synthetic": True})
    manifest = {"stage": "S01", "status": SYNTHETIC_STATUS, "synthetic": True, "scope": "synthetic_all_partitions",
                "registry_version": reg.version, "registry_sha256": reg.sha256,
                "registry_hash_encoding": REGISTRY_HASH_ENCODING, "head_order": heads,
                "head_selection_policy": head_selection_policy(),
                "head_selection_policy_sha256": sha256_json(head_selection_policy()),
                "ordered_row_hash_encoding": ROW_HASH_ENCODING,
                "outer_folds_status": SYNTHETIC_FOLDS, "fold_manifest_sha256": fold_hash,
                "partition_files": partition_files}
    write_json(layout.contract(dataset, "manifest"), manifest)
    return manifest
