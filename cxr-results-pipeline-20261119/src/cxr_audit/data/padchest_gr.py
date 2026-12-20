"""Training-side PadChest-GR source adapter (SPEC 7; the sealed split firewall).

Binding receipts are inputs, never inferred by this module. The current repository
binding is deliberately incomplete and a real build therefore refuses. No report,
identifier, source path or exception containing source contents is printed.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import re
import zipfile
from collections import Counter, defaultdict
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, UnidentifiedImageError

from cxr_audit.config import repo_root
from cxr_audit.data.duplicate_control import native_pixel_sha256
from cxr_audit.data.splits import LeakageError
from cxr_audit.provenance.hashing import sha256_file, sha256_json
from cxr_audit.provenance.stage_start import CodeExecution, require_clean_checkout
from cxr_audit.semantics.geometry import geometry
from cxr_audit.semantics.registry import allowed_evidence, load_registry

SOURCE_ROLES = ("annotations", "patient_mapping", "projection")
SPLIT_INDEX_COLUMNS = ("StudyID", "ImageID", "PatientID", "split")
TRAINING_SOURCE_SCHEMA = "cxr_audit.padchest_training_sources/1"


class BindingError(PermissionError):
    """A source or contract could not be verified; messages contain aggregates only."""


@dataclass
class Release:
    binding: dict[str, Any]
    binding_sha256: str
    studies: list[dict[str, Any]]
    master: dict[str, list[dict[str, str]]]
    projections: dict[str, dict[str, str]]
    sealed_counts: dict[str, int]
    source_refs: list[dict[str, Any]]
    root: Path
    binding_path: Path
    binding_content_sha256: str

    def source_guard(self, extra_refs: list[dict[str, Any]] | None = None) -> Callable[[], None]:
        """Capture admitted receipts for bounded rechecks, never repair changed input."""
        refs = deepcopy([*self.source_refs, *(extra_refs or [])])
        root = self.root.resolve()
        binding_path, byte_digest = self.binding_path, self.binding_sha256
        content_digest = self.binding_content_sha256

        def check() -> None:
            try:
                if sha256_file(binding_path) != byte_digest or sha256_json(self.binding) != content_digest:
                    raise ValueError("Binding changed")
                for ref in refs:
                    verify_source(root, ref)
            except (KeyError, TypeError, ValueError, OSError):
                raise BindingError("S01 source changed during construction; inputs and candidate evidence preserved") from None

        return check


def restricted_path(root: Path, relative: str) -> Path:
    """Reject escape, symlink escape, priors and credentials before any read."""
    if not isinstance(relative, str) or not relative or "\\" in relative:
        raise BindingError("Source paths must be nonempty relative POSIX paths")
    rel = Path(relative)
    if rel.is_absolute() or ".." in rel.parts or ":" in relative:
        raise BindingError("Source path escapes the restricted root")
    if any("prior_studies" in part.lower() or part.lower() in {".env", "secrets"} for part in rel.parts):
        raise BindingError("Forbidden source category")
    path = (root / rel).resolve()
    if not path.is_relative_to(root.resolve()):
        raise BindingError("Source path escapes the restricted root")
    return path


def verify_source(root: Path, ref: dict[str, Any]) -> Path:
    path = restricted_path(root, ref["path"])
    digest = ref.get("sha256", "")
    if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
        raise BindingError("Missing source SHA-256 receipt")
    if type(ref.get("bytes")) is not int or ref["bytes"] < 0:
        raise BindingError("Missing source byte-count receipt")
    if not path.is_file() or path.stat().st_size != ref["bytes"] or sha256_file(path) != digest:
        raise BindingError("Source byte count or SHA-256 mismatch")
    return path


def _csv(path: Path, member: str | None = None, *, columns: tuple[str, ...] | None = None) -> list[dict[str, str]]:
    """Require an exact rectangular source table; never silently discard fields."""
    def scan(handle):
        reader = csv.reader(handle, strict=True)
        header = next(reader, None)
        if (not header or len(set(header)) != len(header)
                or any(not name or name != name.strip() for name in header)):
            raise BindingError("Source CSV header is empty, duplicated or ambiguous")
        if columns is not None and tuple(header) != columns:
            raise BindingError("Source CSV header differs from the label-free split-index schema")
        rows = []
        for values in reader:
            if len(values) != len(header):
                raise BindingError("Source CSV row width differs from its header")
            rows.append(dict(zip(header, values, strict=True)))
        if not rows:
            raise BindingError("Source CSV has no data rows")
        return rows

    try:
        if member is None:
            with path.open(encoding="utf-8-sig", newline="") as handle:
                return scan(handle)
        with zipfile.ZipFile(path) as archive:
            if archive.namelist().count(member) != 1:
                raise BindingError("Master ZIP member is absent or duplicated")
            with archive.open(member) as raw, io.TextIOWrapper(raw, encoding="utf-8-sig", newline="") as handle:
                return scan(handle)
    except BindingError:
        raise
    except (csv.Error, UnicodeError, OSError, zipfile.BadZipFile, RuntimeError):
        raise BindingError("Source CSV container, encoding or quoting is invalid") from None


def _one(rows: list[dict[str, str]], key: str) -> str:
    values = {row.get(key) for row in rows}
    if len(values) != 1 or None in values or "" in values:
        raise BindingError("Missing or ambiguous metadata join")
    return values.pop()


def _exact_token_set(value: Any) -> set[str]:
    if (not isinstance(value, list) or not value
            or any(not isinstance(token, str) or not token.strip() for token in value)
            or len(set(value)) != len(value)):
        raise BindingError("Source vocabulary needs nonempty, unique exact tokens")
    return set(value)


def source_core_tokens(binding: dict[str, Any], features: list[dict[str, Any]]) -> set[str]:
    """Require the independently verified source binding to match the frozen endpoint."""
    tokens = _exact_token_set(binding["runtime"].get("core_label_tokens"))
    registered = [feature for feature in features if feature["name"] == "opacity_core"]
    if len(registered) != 1 or tokens != set(registered[0]["pcgr_tokens"]):
        raise BindingError("Source core-label vocabulary differs from the frozen registry")
    return tokens


def _canonical_token(token: str) -> str:
    return " ".join(token.split()).casefold()


def positive_token_disposition(binding: dict[str, Any], features: list[dict[str, Any]]) -> dict[str, set[str]]:
    """A frozen exact list can acknowledge out-of-scope tokens, never reinterpret them."""
    result: dict[str, set[str]] = {"labels": set(), "locations": set()}
    disposition = binding["runtime"].get("positive_token_disposition")
    if disposition is None:
        return result
    if (not isinstance(disposition, dict) or set(disposition) != {"status", "labels", "locations"}
            or disposition["status"] != "frozen"):
        raise BindingError("Positive-token disposition is not an exact frozen binding")
    for field, key in (("labels", "pcgr_tokens"), ("locations", "pcgr_location_tokens")):
        values = disposition[field]
        tokens = set() if values == [] else _exact_token_set(values)
        registered = {_canonical_token(token) for feature in features for token in feature.get(key, [])}
        canonical = [_canonical_token(token) for token in tokens]
        if registered.intersection(canonical) or len(set(canonical)) != len(tokens):
            raise BindingError("Positive-token disposition overlaps or aliases the frozen registry")
        result[field] = tokens
    return result


def validate_split_index(index_rows: list[dict[str, str]]) -> tuple[dict[str, dict[str, str]], dict[str, int], set[str]]:
    """Apply the legacy label-free index checks without reading any source."""
    by_study = {}
    patient_splits: dict[str, str] = {}
    image_studies: dict[str, str] = {}
    for row in index_rows:
        if not all(row.get(key) for key in SPLIT_INDEX_COLUMNS):
            raise BindingError("Missing source identifier")
        if row["split"] not in {"train", "validation", "test"}:
            raise BindingError("Unknown official split")
        if patient_splits.setdefault(row["PatientID"], row["split"]) != row["split"]:
            raise LeakageError("A patient crosses official partitions")
        if row["StudyID"] in by_study or row["ImageID"] in image_studies:
            raise BindingError("Split index has duplicate study or image identifiers")
        by_study[row["StudyID"]] = row
        image_studies[row["ImageID"]] = row["StudyID"]
    sealed = dict(Counter(row["split"] for row in index_rows if row["split"] != "train"))
    train = {sid for sid, row in by_study.items() if row["split"] == "train"}
    if not train:
        raise BindingError("Split index has no training studies")
    return by_study, sealed, train


def load_release(binding: str | Path, *, root: str | Path) -> Release:
    """Admit hash-bound training-only payloads through a label-free split index.

    The input binding must identify an already separated training source set.
    This reader never derives one by parsing a mixed outcome release.
    """
    config_path = Path(binding)
    config_bytes = config_path.read_bytes()
    config = json.loads(config_bytes.decode("utf-8"))
    if config.get("status") != "frozen" or config.get("cohort") != "padchest_gr":
        raise BindingError("PadChest source bindings are not frozen")
    runtime = config.get("runtime")
    if not isinstance(runtime, dict) or set(SOURCE_ROLES) - runtime.get("sources", {}).keys():
        raise BindingError("Missing machine-readable source receipts")
    contract = runtime.get("training_source_contract")
    if (not isinstance(contract, dict) or set(contract) != {"schema", "scope", "split_index"}
            or contract["schema"] != TRAINING_SOURCE_SCHEMA or contract["scope"] != "train_only"
            or not isinstance(contract["split_index"], dict)):
        raise BindingError("Training-only source separation binding is required before source access")
    features = load_registry()["features"]
    source_core_tokens(config, features)
    positive_token_disposition(config, features)
    root = Path(root)
    sources = runtime["sources"]
    index_path = verify_source(root, contract["split_index"])
    # An extra outcome column is rejected at the header, before row parsing.
    index_rows = _csv(index_path, columns=SPLIT_INDEX_COLUMNS)
    by_study, sealed, train = validate_split_index(index_rows)
    paths = {role: verify_source(root, sources[role]) for role in SOURCE_ROLES}
    if any(path == index_path for path in paths.values()) or len(set(paths.values())) != len(paths):
        raise BindingError("Training source roles and split index must use distinct files")
    master: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in _csv(paths["patient_mapping"], runtime.get("master_member")):
        sid = row.get("StudyID")
        if sid not in train or any(row.get(key) != by_study[sid][key] for key in SPLIT_INDEX_COLUMNS):
            raise BindingError("Training master row differs from the admitted split index")
        master[sid].append(row)
    if set(master) != train:
        raise BindingError("Training master and split-index inventories differ")
    raw = json.loads(paths["annotations"].read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise BindingError("Expected a list of training source study objects")
    studies = []
    seen = set()
    for index, study in enumerate(raw):
        if not isinstance(study, dict) or not isinstance(study.get("StudyID"), str):
            raise BindingError("Missing source study identifier")
        sid = study["StudyID"]
        if sid not in train:
            raise BindingError("Training annotation contains a non-training study")
        if sid in seen:
            raise BindingError("Duplicate source study object")
        if study.get("ImageID") != by_study[sid]["ImageID"]:
            raise BindingError("Training annotation image differs from the admitted split index")
        seen.add(sid)
        studies.append({**study, "_source_pointer": f"/{index}"})
    if seen != train:
        raise BindingError("Training annotation and split-index inventories differ")
    projections = {}
    wanted = {by_study[sid]["ImageID"] for sid in train}
    for row in _csv(paths["projection"]):
        key = row.get("ImageID")
        if key not in wanted:
            raise BindingError("Training projection source contains a non-training image")
        if key in projections:
            raise BindingError("Duplicate projection join")
        projections[key] = row
    if set(projections) != wanted:
        raise BindingError("Missing projection join")
    refs = [{**sources[role], "role": role, "source_kind": role} for role in SOURCE_ROLES]
    refs.append({**contract["split_index"], "role": "split_index", "source_kind": "label_free_split_index"})
    release = Release(config, hashlib.sha256(config_bytes).hexdigest(), studies, dict(master), projections, sealed, refs, root,
                      config_path.absolute(), sha256_json(config))
    release.source_guard()()
    return release


def _tokens(value: Any) -> list[str]:
    if not isinstance(value, list) or any(not isinstance(v, str) or not v for v in value):
        raise BindingError("Expected an exact token list")
    return value


def _number(value: str | None) -> float | None:
    if value in (None, ""):
        return None
    try:
        number = float(value)
    except ValueError as exc:
        raise BindingError("Invalid numeric metadata") from exc
    if not math.isfinite(number):
        raise BindingError("Nonfinite metadata")
    return number


def normalize_study(study: dict[str, Any], rows: list[dict[str, str]], projection: dict[str, str],
                    image: dict[str, Any], binding: dict[str, Any],
                    source_refs: list[dict[str, Any]]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """One-study convenience entry; cohort builds prepare the same transform once."""
    return prepare_normalizer(binding)(study, rows, projection, image, source_refs)


def prepare_normalizer(binding: dict[str, Any], *, registry: dict[str, Any] | None = None
                       ) -> Callable[..., tuple[dict[str, Any], list[dict[str, Any]]]]:
    """Validate a private binding snapshot once; no global cache or source reads.

    Returned rows own their supported-feature and exact-negative token lists, so
    modifying one row cannot change the following study's normalization policy.
    """
    binding = deepcopy(binding)
    runtime = binding["runtime"]
    if runtime.get("box_frame") != "normalized_xyxy_pixel_edges":
        raise BindingError("Unverified box-coordinate convention")
    landmarks = runtime.get("landmark_receipts", [])
    if len(landmarks) != 2 or len({r.get("sha256") for r in landmarks}) != 2:
        raise BindingError("Two distinct landmark receipts are required")
    if not all(r.get("orientation_verified") is True and r.get("box_frame_verified") is True for r in landmarks):
        raise BindingError("Landmark orientation or box frame remains unverified")
    features = (load_registry() if registry is None else registry)["features"]
    source_core_tokens(binding, features)
    disposition = positive_token_disposition(binding, features)
    supported = runtime.get("supported_features")
    if not isinstance(supported, list) or len(set(supported)) != len(supported) or not set(supported) <= {f["name"] for f in features}:
        raise BindingError("Unfrozen supported-feature binding")
    if any(not allowed_evidence(f, "padchest_gr") for f in features if f["name"] in supported):
        raise BindingError("Supported-feature binding contradicts cohort evidence sources")
    whitelist = binding["negative_sentence_whitelist"]
    if whitelist["status"] != "frozen":
        raise BindingError("Negative-sentence whitelist is not frozen")
    negatives = {}
    known = {t for f in features for t in f.get("pcgr_tokens", [])}
    known_locations = {t for f in features for t in f.get("pcgr_location_tokens", [])}
    normalized_tokens = {"labels": {_canonical_token(t) for t in known},
                         "locations": {_canonical_token(t) for t in known_locations}}
    for entry in whitelist["entries"]:
        sentence = entry["sentence_en"]
        labels = _tokens(entry["labels"])
        if not sentence or sentence in negatives or len(labels) != 1 or not set(labels) <= known:
            raise BindingError("Ambiguous exact negative-sentence binding")
        targets = [f for f in features if set(labels).intersection(f.get("pcgr_tokens", []))]
        if not targets or not all("E2L_REPORT_LLM" in allowed_evidence(f, "padchest_gr") for f in targets):
            raise BindingError("Negative whitelist uses a disallowed cohort evidence tier")
        negatives[sentence] = labels

    def normalize(study: dict[str, Any], rows: list[dict[str, str]], projection: dict[str, str],
                  image: dict[str, Any], source_refs: list[dict[str, Any]]
                  ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        if _one(rows, "split") != "train":
            raise BindingError("This adapter currently permits training references only")
        sid, image_id = study["StudyID"], study["ImageID"]
        if _one(rows, "StudyID") != sid or _one(rows, "ImageID") != image_id:
            raise BindingError("Annotation-to-image join mismatch")
        if projection.get("ImageID") != image_id:
            raise BindingError("Projection-to-image join mismatch")
        width, height = image["image_width"], image["image_height"]
        if image.get("orientation_verified") is not True:
            raise BindingError("Image orientation remains unverified")
        token_inventory = []
        findings, quarantine = [], []
        if not isinstance(study.get("findings"), list):
            raise BindingError("Missing complete finding inventory")
        for index, finding in enumerate(study["findings"]):
            pointer = study["_source_pointer"] + f"/findings/{index}"
            if type(finding.get("abnormal")) is not bool:
                raise BindingError("Unknown assertion polarity")
            if not isinstance(finding.get("sentence_en"), str) or not finding["sentence_en"]:
                raise BindingError("Missing finding sentence")
            if not finding["abnormal"]:
                labels = negatives.get(finding["sentence_en"])
                if labels is None:
                    quarantine.append({"sample_id": "padchest_gr/" + image_id, "source_locator": pointer,
                                       "sentence_en": finding["sentence_en"], "reason": "UNMAPPED_NEGATIVE_SENTENCE"})
                    continue
                findings.append({"finding_id": pointer, "assertion": "absent", "labels": list(labels),
                                 "location_tokens": [], "descriptor_tokens": [], "evidence_tier": "E2L_REPORT_LLM",
                                 "localization_status": "not_applicable", "boxes": [], "extra_boxes": [],
                                 "box_set": "official", "source_locator": pointer})
                continue
            for field, vocabulary in (("labels", known), ("locations", known_locations)):
                for token in _tokens(finding[field]):
                    if token not in vocabulary:
                        if _canonical_token(token) in normalized_tokens[field]:
                            raise BindingError("Positive token casing or whitespace differs from frozen registry")
                        token_inventory.append({"field": field, "token": token,
                                                "disposition": "ACKNOWLEDGED_OUT_OF_SCOPE" if token in disposition[field]
                                                else "PENDING_SOURCE_DISPOSITION"})
            boxes_by_kind = {}
            for kind in ("boxes", "extra_boxes"):
                raw_boxes = finding[kind]
                if not isinstance(raw_boxes, list):
                    raise BindingError("Missing official/alternative box inventory")
                geometry(raw_boxes, 1, 1)  # Validate the normalized frame; never clip.
                boxes_by_kind[kind] = [[x0 * width, y0 * height, x1 * width, y1 * height] for x0, y0, x1, y1 in raw_boxes]
            findings.append({"finding_id": pointer, "assertion": "present", "labels": _tokens(finding["labels"]),
                             "location_tokens": _tokens(finding["locations"]), "descriptor_tokens": [],
                             "evidence_tier": "E2_REPORT_REVIEWED",
                             "localization_status": "complete" if boxes_by_kind["boxes"] else "unlocalized",
                             **boxes_by_kind, "box_set": "official", "source_locator": pointer})
        groups = {row["label_group"] for row in rows}
        if "Normal" in groups and groups != {"Normal"}:
            raise BindingError("Normal category is mixed with an abnormal source category")
        method = projection.get("MethodProjection")
        if method is None or projection.get("Projection") is None:
            raise BindingError("Missing projection provenance")
        proj = "UNKNOWN"
        if method == "Manual review of DICOM fields":
            proj = {"PA": "PA", "AP": "AP", "AP_horizontal": "AP_HORIZONTAL"}.get(projection["Projection"])
            if proj is None:
                raise BindingError("Unknown manually verified projection")
        first = rows[0]
        for key in ("PatientAge", "PatientSex_DICOM", "Year"):
            if len({r.get(key) for r in rows}) != 1:
                raise BindingError("Conflicting source demographics")
        year = _number(first.get("Year"))
        if year is not None and not year.is_integer():
            raise BindingError("Nonintegral acquisition year")
        sex = first.get("PatientSex_DICOM") or None
        if sex not in (None, "M", "F"):
            raise BindingError("Unknown sex encoding")
        record = {"unregistered_positive_tokens": token_inventory, "meta": {"sample_id": "padchest_gr/" + image_id, "dataset": "padchest_gr",
                  "dataset_version": runtime["dataset_version"], "patient_id": "padchest_gr/" + _one(rows, "PatientID"),
                  "study_id": sid, "image_id": image_id, "split": "train", "projection": proj,
                  "image_width": width, "image_height": height, "stored_bit_depth": None,
                  "qc_decode_ok": True, "qc_finite": image["qc_finite"], "qc_nonconstant": image["qc_nonconstant"],
                  "qc_orientation_verified": image["orientation_verified"], "age_years": _number(first.get("PatientAge")),
                  "sex": sex, "acquisition_year": int(year) if year is not None else None,
                  "source_class": "Normal" if groups == {"Normal"} else None},
                  "inventory_complete": True, "negative_inventory_tier": "E2N_NORMAL_STUDY" if groups == {"Normal"} else None,
                  "supported_features": list(supported), "source_refs": source_refs,
                  "annotation_locator": study["_source_pointer"], "findings": findings, "mask_record": None,
                  "source_label_groups": sorted(groups),
                  "projection_source": {"value": projection["Projection"], "method": method}}
        return record, quarantine

    return normalize


def independent_core_label(study: dict[str, Any], groups: set[str], whitelist: list[dict[str, Any]],
                           *, technical_ok: bool, core_tokens: set[str],
                           negative_map: dict[str, set[str]] | None = None) -> int | None:
    """Recompute Y from raw assertions, independently of normalized/extracted B."""
    positives = {token for f in study["findings"] if f["abnormal"] for token in f["labels"]}
    if negative_map is None:
        negative_map = {e["sentence_en"]: set(e["labels"]) for e in whitelist}
    absent = set().union(*(negative_map.get(f["sentence_en"], set()) for f in study["findings"] if not f["abnormal"]))
    if groups == {"Normal"}:
        absent |= core_tokens
    if not technical_ok or core_tokens & positives & absent:
        return None
    return int(bool(core_tokens & positives))


def inspect_image(root: Path, ref: dict[str, Any], receipt: dict[str, Any]) -> dict[str, Any]:
    path = verify_source(root, ref)
    try:
        with Image.open(path) as decoded:
            array = np.asarray(decoded)
            if decoded.format != "PNG" or decoded.mode not in {"L", "I;16", "I;16B", "I"} or array.ndim != 2:
                raise BindingError("Native single-channel PNG required")
            height, width = array.shape
            png_depth = 8 if decoded.mode == "L" else 16
    except BindingError:
        raise
    except (UnidentifiedImageError, OSError):
        return {"excluded": "DECODE_FAILURE"}
    if (width, height) != (receipt["width"], receipt["height"]):
        raise BindingError("Native image differs from annotation-frame receipt")
    return {"image_width": width, "image_height": height, "decoded_png_bit_depth": png_depth,
            "qc_finite": bool(np.isfinite(array).all()), "qc_nonconstant": bool(np.ptp(array) > 0),
            "orientation_verified": receipt.get("orientation_verified") is True,
            "decoded_pixel_sha256": native_pixel_sha256(array)}


def cohort_build(**options: Any) -> dict[str, Any]:
    """Stage entry: schema-only works now; real construction remains fail-closed."""
    if options.get("membership_witness"):
        from cxr_audit.data.membership_capture import (
            MembershipCaptureError,
            produce_membership_witness,
        )

        if options["membership_witness"] != "synthetic_fixture":
            return produce_membership_witness(mode=options["membership_witness"])
        from cxr_audit.stages import get_stage

        stage_options = {opt.name.replace("-", "_"): opt for opt in get_stage("S01").options}
        generated_options = {"membership_witness", "witness_case", "out"}
        conflicting = any(options.get(key) is not None
                          and options[key] != (False if opt.type == "flag" else opt.default)
                          for key, opt in stage_options.items() if key not in generated_options)
        if (not options.get("out") or not options.get("witness_case")
                or conflicting or options.get("run_root") is not None
                or set(options) - set(stage_options) - {"run_id", "run_root", "_invocation"}):
            raise MembershipCaptureError("N4_GENERATED_ONLY_OPTIONS_REQUIRED")
        run_id = options.get("run_id")
        if not isinstance(run_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", run_id):
            raise MembershipCaptureError("N4_SAFE_RUN_IDENTIFIER_REQUIRED")
        state = require_clean_checkout()
        execution = CodeExecution(stage="S01", run_id=run_id, code_commit=state["commit"])
        return produce_membership_witness(mode="synthetic_fixture", case=options["witness_case"],
                                          out=options["out"], code_execution=execution)
    if options.get("witness_case"):
        from cxr_audit.data.membership_capture import MembershipCaptureError

        raise MembershipCaptureError("N4_GENERATED_ONLY_OPTIONS_REQUIRED")
    if options.get("inspect_zip_header"):
        from cxr_audit.data.zip_header import HeaderError, produce_header_inspection

        if options["inspect_zip_header"] != "synthetic_fixture":
            return produce_header_inspection(mode=options["inspect_zip_header"])
        from cxr_audit.stages import get_stage

        stage_options = {opt.name.replace("-", "_"): opt for opt in get_stage("S01").options}
        allowed = {"inspect_zip_header", "header_case", "out"}
        if (not options.get("out") or not options.get("header_case")
                or options.get("run_root") is not None
                or set(options) - set(stage_options) - {"run_id", "run_root", "_invocation"}
                or any(options.get(key) is not None
                       and options[key] != (False if opt.type == "flag" else opt.default)
                       for key, opt in stage_options.items() if key not in allowed)):
            raise HeaderError("HEADER_GENERATED_ONLY_OPTIONS_REQUIRED")
        run_id = options.get("run_id")
        if not isinstance(run_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", run_id):
            raise HeaderError("HEADER_SAFE_RUN_IDENTIFIER_REQUIRED")
        state = require_clean_checkout()
        return produce_header_inspection(mode="synthetic_fixture", case=options["header_case"],
                    out=options["out"], code_execution=CodeExecution(stage="S01", run_id=run_id,
                                                                   code_commit=state["commit"]))
    if options.get("header_case"):
        from cxr_audit.data.zip_header import HeaderError

        raise HeaderError("HEADER_GENERATED_ONLY_OPTIONS_REQUIRED")
    structure_options = {"inspect_release_structure", "source_receipt", "source_receipt_sha256",
                         "structure_binding", "structure_binding_sha256", "data_root", "out"}
    if options.get("inspect_release_structure"):
        from cxr_audit.data.release_structure import (
            ReleaseStructureError,
            inspect_release_structure,
        )
        from cxr_audit.stages import get_stage

        stage_options = {opt.name.replace("-", "_"): opt for opt in get_stage("S01").options}
        if (any(not options.get(key) for key in ("source_receipt", "source_receipt_sha256", "data_root", "out"))
                or options.get("run_root") is not None
                or set(options) - set(stage_options) - {"run_id", "run_root", "_invocation"}
                or any(options.get(key) is not None
                       and options[key] != (False if opt.type == "flag" else opt.default)
                       for key, opt in stage_options.items() if key not in structure_options)):
            raise ReleaseStructureError("STRUCTURE_OPTIONS_REFUSED")
        run_id = options.get("run_id")
        if not isinstance(run_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", run_id):
            raise ReleaseStructureError("STRUCTURE_SAFE_RUN_IDENTIFIER_REQUIRED")
        state = require_clean_checkout()
        return inspect_release_structure(mode=options["inspect_release_structure"],
            source_receipt=options["source_receipt"], source_receipt_sha256=options["source_receipt_sha256"],
            structure_binding=options.get("structure_binding"), structure_binding_sha256=options.get("structure_binding_sha256"),
            data_root=options["data_root"], out=options["out"],
            code_execution=CodeExecution(stage="S01", run_id=run_id, code_commit=state["commit"]))
    if (any(options.get(key) is not None for key in ("structure_binding", "structure_binding_sha256"))
            or (options.get("inspect_identity_projection") is None
                and any(options.get(key) is not None for key in ("source_receipt", "source_receipt_sha256")))):
        from cxr_audit.data.release_structure import ReleaseStructureError

        raise ReleaseStructureError("STRUCTURE_MODE_REQUIRED")
    if options.get("inspect_source_identity"):
        from cxr_audit.data.source_identity import (
            IdentityError,
            produce_identity_inspection,
        )

        if options["inspect_source_identity"] != "synthetic_fixture":
            return produce_identity_inspection(mode=options["inspect_source_identity"])
        from cxr_audit.stages import get_stage

        stage_options = {opt.name.replace("-", "_"): opt for opt in get_stage("S01").options}
        allowed = {"inspect_source_identity", "identity_case", "out"}
        if (not options.get("out") or not options.get("identity_case")
                or options.get("run_root") is not None
                or set(options) - set(stage_options) - {"run_id", "run_root", "_invocation"}
                or any(options.get(key) is not None
                       and options[key] != (False if opt.type == "flag" else opt.default)
                       for key, opt in stage_options.items() if key not in allowed)):
            raise IdentityError("IDENTITY_GENERATED_ONLY_OPTIONS_REQUIRED")
        run_id = options.get("run_id")
        if not isinstance(run_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", run_id):
            raise IdentityError("IDENTITY_SAFE_RUN_IDENTIFIER_REQUIRED")
        state = require_clean_checkout()
        return produce_identity_inspection(mode="synthetic_fixture", case=options["identity_case"],
            out=options["out"], code_execution=CodeExecution(stage="S01", run_id=run_id, code_commit=state["commit"]))
    if options.get("identity_case"):
        from cxr_audit.data.source_identity import IdentityError

        raise IdentityError("IDENTITY_GENERATED_ONLY_OPTIONS_REQUIRED")
    if options.get("inspect_identity_projection") is not None:
        from cxr_audit.data.identity_projection import (
            ACTUAL_RECEIPT_PIN,
            FIXTURE_CASES,
            MODES,
            ProjectionError,
            inspect_identity_projection,
        )
        from cxr_audit.stages import get_stage

        mode = options["inspect_identity_projection"]
        if type(mode) is not str or mode not in MODES:
            raise ProjectionError("MODE_REFUSED")
        stage_options = {opt.name.replace("-", "_"): opt for opt in get_stage("S01").options}
        allowed = {"inspect_identity_projection", "projection_case", "private_out", "out"}
        if mode == "local_metadata":
            allowed |= {"source_receipt", "source_receipt_sha256", "data_root"}
        if (not options.get("out") or not options.get("private_out")
                or options.get("run_root") is not None
                or set(options) - set(stage_options) - {"run_id", "run_root", "_invocation"}
                or any(options.get(key) is not None
                       and options[key] != (False if opt.type == "flag" else opt.default)
                       for key, opt in stage_options.items() if key not in allowed)):
            raise ProjectionError("OPTIONS_REFUSED")
        if mode == "synthetic_fixture":
            if options.get("projection_case") not in FIXTURE_CASES:
                raise ProjectionError("OPTIONS_REFUSED")
        elif (options.get("projection_case") is not None or options.get("source_receipt") is None
              or options.get("data_root") is None or options.get("source_receipt_sha256") != ACTUAL_RECEIPT_PIN):
            raise ProjectionError("PROFILE_REFUSED")
        run_id = options.get("run_id")
        if type(run_id) is not str or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", run_id):
            raise ProjectionError("CODE_REFUSED")
        state = require_clean_checkout()
        return inspect_identity_projection(mode=mode, case=options.get("projection_case"),
            private_out=options["private_out"], out=options["out"],
            source_receipt=options.get("source_receipt"), source_receipt_sha256=options.get("source_receipt_sha256"),
            data_root=options.get("data_root"),
            code_execution=CodeExecution(stage="S01", run_id=run_id, code_commit=state["commit"]))
    if options.get("inspect_release_contract") is not None:
        from cxr_audit.data.release_candidate import (
            CASES,
            GeneratedReleaseError,
            inspect_release_candidate,
        )
        from cxr_audit.stages import get_stage

        mode, case = options["inspect_release_contract"], options.get("release_contract_case")
        if type(mode) is not str or mode != "synthetic_fixture":
            raise GeneratedReleaseError("B_MODE_REFUSED")
        if type(case) is not str or case not in CASES:
            raise GeneratedReleaseError("B_CASE_REFUSED")
        if options.get("projection_case") is not None:
            from cxr_audit.data.identity_projection import ProjectionError

            raise ProjectionError("MODE_REFUSED")
        stage_options = {opt.name.replace("-", "_"): opt for opt in get_stage("S01").options}
        allowed = {"inspect_release_contract", "release_contract_case", "private_out", "out"}
        if (not options.get("out") or not options.get("private_out")
                or options.get("run_root") is not None
                or set(options) - set(stage_options) - {"run_id", "run_root", "_invocation"}
                or any(options.get(key) is not None
                       and options[key] != (False if opt.type == "flag" else opt.default)
                       for key, opt in stage_options.items() if key not in allowed)):
            raise GeneratedReleaseError("B_OPTIONS_REFUSED")
        run_id = options.get("run_id")
        if type(run_id) is not str or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", run_id):
            raise GeneratedReleaseError("B_CODE_REFUSED")
        state = require_clean_checkout()
        return inspect_release_candidate(mode=mode, case=case, private_out=options["private_out"], out=options["out"],
            code_execution=CodeExecution(stage="S01", run_id=run_id, code_commit=state["commit"]))
    if options.get("release_contract_case") is not None:
        from cxr_audit.data.release_candidate import GeneratedReleaseError

        raise GeneratedReleaseError("B_MODE_REFUSED")
    if any(options.get(key) is not None for key in ("projection_case", "private_out")):
        from cxr_audit.data.identity_projection import ProjectionError

        raise ProjectionError("MODE_REFUSED")
    from cxr_audit.data.padchest_tables import build_training_tables
    from cxr_audit.semantics.build_b import write_schemas

    run_id = options.get("run_id")
    if not isinstance(run_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", run_id):
        raise BindingError("A safe run identifier is required")
    out = Path(options.get("out") or repo_root() / "artifacts" / run_id / "semantics" / "padchest_gr")
    if options.get("comparison_receipt") and not options.get("verify_folds"):
        raise BindingError("Comparison-receipt verification requires --verify-folds")
    if options.get("schema_only") and options.get("verify_folds"):
        raise BindingError("Schema-only and fold-comparison modes are mutually exclusive")
    if options.get("render_qc") and (options.get("schema_only") or options.get("verify_folds")):
        raise BindingError("QC rendering requires training cohort construction")
    if options.get("recover_publication") and (options.get("schema_only") or options.get("verify_folds")):
        raise BindingError("Publication recovery is incompatible with schema-only or fold-comparison modes")
    if options.get("unit_cache") and any(options.get(mode) for mode in ("schema_only", "verify_folds", "recover_publication")):
        raise BindingError("Study caching is incompatible with schema-only, fold comparison or publication recovery")
    if type(options.get("unit_size", 32)) is not int or options.get("unit_size", 32) < 1:
        raise BindingError("Study cache unit size must be a positive integer")
    if any(options.get(k) for k in ("category_relationship", "taxonomy_source")) and not options.get("inspect_heads"):
        raise BindingError("Category relationship/taxonomy options require --inspect-heads")
    if options.get("inspect_heads"):
        if not all(options.get(k) for k in ("candidate_manifest", "out")):
            raise BindingError("Head inspection requires candidate manifest and new inventory output")
        if any(options.get(k) for k in ("schema_only", "verify_folds", "render_qc", "recover_publication",
                                       "unit_cache", "comparison_receipt", "saved_folds_receipt", "data_root", "binding")):
            raise BindingError("Head inspection is incompatible with cohort construction or fold comparison")
    if options.get("inspect_qc_components") and (not options.get("out") or any(options.get(k) for k in
            ("schema_only", "verify_folds", "inspect_heads", "render_qc", "recover_publication", "unit_cache",
             "comparison_receipt", "saved_folds_receipt", "data_root", "binding", "candidate_manifest",
             "category_relationship", "taxonomy_source"))):
        raise BindingError("QC component inspection requires its own new output and no cohort, head or fold mode")
    if options.get("inspect_source_join") and (not options.get("out") or any(options.get(k) for k in
            ("schema_only", "verify_folds", "inspect_heads", "inspect_qc_components", "render_qc", "recover_publication",
             "unit_cache", "comparison_receipt", "saved_folds_receipt", "data_root", "binding", "candidate_manifest",
             "category_relationship", "taxonomy_source"))):
        raise BindingError("Source join inspection requires its own synthetic capture and new output")
    code_state = require_clean_checkout()
    code_execution = CodeExecution(stage="S01", run_id=run_id, code_commit=code_state["commit"])
    if options.get("schema_only"):
        write_schemas(out)
        return {"stage": "S01", "status": "BLOCKED_DATA_ACCESS", "produced": "schemas_only"}
    attempt = None
    try:
        if options.get("inspect_source_join"):
            from cxr_audit.data.source_join import inspect_source_join

            return inspect_source_join(capture=Path(options["inspect_source_join"]), out=out,
                                       code_execution=code_execution)
        if options.get("inspect_qc_components"):
            from cxr_audit.data.qc_inspection import inspect_qc_components

            return inspect_qc_components(capture=Path(options["inspect_qc_components"]), out=out,
                                         code_execution=code_execution)
        if options.get("inspect_heads"):
            from cxr_audit.data.head_candidates_io import inspect_training_heads

            return inspect_training_heads(candidate_manifest=Path(options["candidate_manifest"]), out=out,
                                          code_execution=code_execution,
                                          category_relationship=options.get("category_relationship"),
                                          taxonomy_source=options.get("taxonomy_source"))
        if options.get("verify_folds"):
            from cxr_audit.data.fold_verification import (
                compare_saved_folds,
                reverify_saved_fold_receipt,
            )

            if options.get("schema_only") or not all(options.get(key) for key in ("candidate_manifest", "saved_folds_receipt", "data_root", "out")):
                raise BindingError("Fold comparison needs candidate manifest, saved-fold receipt, reference data root and output")
            arguments = {"candidate_manifest": Path(options["candidate_manifest"]),
                         "reference_receipt": Path(options["saved_folds_receipt"]),
                         "reference_root": Path(options["data_root"]), "out": out, "code_execution": code_execution}
            if options.get("comparison_receipt"):
                return reverify_saved_fold_receipt(comparison_receipt=Path(options["comparison_receipt"]), **arguments)
            return compare_saved_folds(**arguments)
        if not options.get("recover_publication"):
            from cxr_audit.provenance.cohort_attempt import CohortAttempt

            attempt = CohortAttempt(out=out, execution=code_execution,
                                    source_root=options.get("data_root") or repo_root() / "data/restricted",
                                    invocation=options.get("_invocation"))
        release = load_release(options.get("binding") or repo_root() / "configs/source_bindings/padchest_gr.json",
                               root=options.get("data_root") or repo_root() / "data/restricted")
        result = build_training_tables(release, out, code_execution=code_execution, render_qc=bool(options.get("render_qc")),
                                     recover_publication=bool(options.get("recover_publication")),
                                     unit_cache=options.get("unit_cache"), unit_size=options.get("unit_size", 32), attempt=attempt)
        if attempt is not None:
            attempt.finish(report=result)
        return result
    except BindingError as exc:
        if attempt is not None and not attempt.finalizing:
            attempt.fail(exc)
        raise
    except Exception as exc:  # noqa: BLE001 - record and refuse every ordinary failure without private parser text
        if attempt is not None and not attempt.finalizing:
            attempt.fail(exc)
        # Third-party parsers can put paths or row values in their exceptions.
        # Keep the CLI aggregate-only; original inputs and pending files persist.
        raise BindingError(f"S01 source validation/build failed ({type(exc).__name__}); "
                           "local sources and any partial artifacts are preserved") from None
