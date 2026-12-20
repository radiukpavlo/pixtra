"""Shared validation allocation kernel: eligibility, core endpoint, strata, sub-roles and digests (SPEC 12.2, 12.4,
8.2; G3 design R5 section 2; PI FINAL 20261118-1409).

The kernel computes the registered validation_select / validation_gate partition of the official validation
patients from the minimal O1a fields (PI FINAL 20261118-1227 item 1): per study the core Boolean (from the
``abnormal`` and ``labels`` of its findings), the Normal-only flag (master ``label_group``) and the image QC, with
the record and master identifiers for the joins. It returns ONLY the select patient list and three digests
(``allocation_digest``, ``select_digest``, ``image_receipts_sha256``). Every intermediate object is function-local.

It does no I/O except through the injected ``readers`` (design 2.1) and ``load_split_policy`` (the frozen salt), and
no logging. Every refusal is an :class:`AllocationRefusal` with one fixed code of the closed list (design 2.6) and
no message, argument or value:

    10 precondition/policy; 11 split counts; 12 overlap; 13 identity (R-ID1, R-ID2, Normal mix, cardinality);
    14 scanner; 15 minimal or mirrored decoder refusal; 16 image path/containment; 17 endpoint cross-check;
    18 salt/rule/token pin; 19 empty select; 20 image format or frame (R-FMT, R-FR).

The policy identifiers (design 2.5) are literal strings; the shipped default is the PI's answer set of FINAL
20261118-1409 (Q-G3-7 A, Q-G3-8 (a)-(d) A). Q-G3-7 B (``reproduce/1``) is refused: its ``sentence_en`` comparison
needs PI authority, so only a refusing stub exists.

The cross-check calls src ``independent_core_label`` and the token checks call src ``source_core_tokens`` and
``_canonical_token`` (padchest_gr.py), so both producers use one implementation.
"""
from __future__ import annotations

import hashlib
import io
import struct
import zlib
from collections import defaultdict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
from PIL import Image, UnidentifiedImageError

from cxr_audit.data import validation_record_scan as scan
from cxr_audit.data.padchest_gr import (
    _canonical_token,
    independent_core_label,
    source_core_tokens,
)
from cxr_audit.data.split_policy import load_split_policy
from cxr_audit.data.splits import assign_validation_subroles, patient_stratum
from cxr_audit.semantics.assertions import (
    CORE,
    core_endpoint,
    resolve_assertion,
    resolve_union,
)

NAMESPACE = "padchest_gr/"
HEADER_TAG = "cxr_validation_allocation/3"
FROZEN_SALT = "validation-v3|"
TAGGED_WHITELIST_STATUS = "to_be_written_at_M2"
EMPTY_WHITELIST = "empty_unfrozen/1"
KERNEL_FILES = ("src/cxr_audit/data/validation_allocation.py", "src/cxr_audit/data/validation_record_scan.py",
                "tests/data/validation_allocation_vectors.json")
CORE_PCGR_TOKENS = {"alveolar_pattern": ["alveolar pattern"], "consolidation": ["consolidation"],
                    "infiltrates": ["infiltrates"]}
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
UNREADABLE_HEADER = "UNREADABLE_HEADER"
NATIVE_MODES = frozenset({"L", "I;16", "I;16B", "I"})
CODES = (10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20)
MASTER_PASS1 = ("StudyID", "split")
MASTER_PASS2 = ("StudyID", "ImageID", "PatientID", "split", "label_group")
TRAIN, VALIDATION = "train", "validation"

# ----------------------------------------------------------------------------------------------- refusals
class AllocationRefusal(Exception):
    """A whole-allocation refusal with one fixed exit code; it carries nothing else."""

    def __init__(self, code: int) -> None:
        if code not in CODES:
            code = 10
        super().__init__(code)
        self.code = code


@contextmanager
def _step(code: int) -> Iterator[None]:
    """Map any non-refusal exception of one step to that step's fixed code; no message or cause survives."""
    try:
        yield
    except AllocationRefusal:
        raise
    except Exception:  # noqa: BLE001 - privacy boundary: every error becomes one fixed code, no text
        raise AllocationRefusal(code) from None


# ----------------------------------------------------------------------------------------------- policy (2.5)
POLICY_VALUES: dict[str, tuple[str, ...]] = {
    "confirmatory": ("reuse/1", "reproduce/1", "recompute/1"),      # Q-G3-7 A, B, C
    "qc_failed": ("remove/1", "src_mask/1"),                        # Q-G3-8 (a) A, B
    "zero_eligible": ("indeterminate/1", "negative/1"),             # Q-G3-8 (b) A, C
    "id_frame": ("refuse/1", "exclude/1"),                          # Q-G3-8 (c) A, B
    "frame_source": ("ihdr_digest/1", "skipped/1"),                 # Q-G3-8 (d) A, B
}
POLICY_KEYS = ("confirmatory", "whitelist", "qc_failed", "zero_eligible", "id_frame", "frame_source")


@dataclass(frozen=True)
class Policy:
    """The chosen answers as the literal identifiers of design 2.5. Default: PI FINAL 20261118-1409."""

    confirmatory: str = "reuse/1"
    whitelist: str = EMPTY_WHITELIST
    qc_failed: str = "remove/1"
    zero_eligible: str = "indeterminate/1"
    id_frame: str = "refuse/1"
    frame_source: str = "ihdr_digest/1"

    def to_dict(self) -> dict[str, str]:
        return {k: getattr(self, k) for k in POLICY_KEYS}


DEFAULT_POLICY = Policy()


def allowed_combinations() -> list[tuple[str, str, str, str, str]]:
    """The 32 allowed (confirmatory, qc_failed, zero_eligible, id_frame, frame_source) of 48 (design 9.1):
    ``frame_source=skipped/1`` is allowed only with ``confirmatory=recompute/1``."""
    out = []
    for c in POLICY_VALUES["confirmatory"]:
        for q in POLICY_VALUES["qc_failed"]:
            for z in POLICY_VALUES["zero_eligible"]:
                for i in POLICY_VALUES["id_frame"]:
                    for f in POLICY_VALUES["frame_source"]:
                        if f == "skipped/1" and c != "recompute/1":
                            continue
                        out.append((c, q, z, i, f))
    return out


def _is_hex64(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(ch in "0123456789abcdef" for ch in value)


def check_policy(policy: Policy) -> None:
    """Refuse (code 10) an unknown identifier, a disallowed combination or an inconsistent whitelist identifier."""
    if not isinstance(policy, Policy):
        raise AllocationRefusal(10)
    for key, values in POLICY_VALUES.items():
        if getattr(policy, key) not in values:
            raise AllocationRefusal(10)
    combo = (policy.confirmatory, policy.qc_failed, policy.zero_eligible, policy.id_frame, policy.frame_source)
    if combo not in allowed_combinations():
        raise AllocationRefusal(10)
    w = policy.whitelist
    frozen = isinstance(w, str) and w.startswith("frozen:") and _is_hex64(w[len("frozen:"):])
    if policy.confirmatory in ("reuse/1", "recompute/1") and w != EMPTY_WHITELIST:
        raise AllocationRefusal(10)
    if policy.confirmatory == "reproduce/1" and not frozen:
        raise AllocationRefusal(10)


def policy_from_config(config: Mapping[str, Any]) -> Policy:
    """The command file's literal policy block: exactly the six keys of design 2.5, every value a known identifier
    forming one allowed combination; anything else is refused (code 10)."""
    if not isinstance(config, Mapping) or set(config) != set(POLICY_KEYS):
        raise AllocationRefusal(10)
    if any(not isinstance(config[k], str) for k in POLICY_KEYS):
        raise AllocationRefusal(10)
    policy = Policy(**{k: config[k] for k in POLICY_KEYS})
    check_policy(policy)
    return policy


def whitelist_entries_sha256(entries: Sequence[Mapping[str, Any]]) -> str:
    """sha256 of the canonical JSON of the whitelist entries (sorted keys, no whitespace, UTF-8)."""
    import json  # local: entries are configuration, never record content

    blob = json.dumps(list(entries), sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def binding_whitelist_identifier(binding: Mapping[str, Any]) -> str:
    """``empty_unfrozen/1`` for the tagged binding (status to_be_written_at_M2, no entries), ``frozen:<sha256>`` for
    a frozen whitelist; any other state is refused (code 10)."""
    try:
        wl = binding["negative_sentence_whitelist"]
        status, entries = wl["status"], wl["entries"]
    except (KeyError, TypeError):
        raise AllocationRefusal(10) from None
    if status == TAGGED_WHITELIST_STATUS and entries == []:
        return EMPTY_WHITELIST
    if status == "frozen" and isinstance(entries, list):
        return "frozen:" + whitelist_entries_sha256(entries)
    raise AllocationRefusal(10)


def check_binding_policy(policy: Policy, binding: Mapping[str, Any]) -> None:
    """The binding's whitelist state must equal the policy's identifier. ``reproduce/1`` additionally needs the
    binding's whitelist status "frozen", and then still refuses: the Q-G3-7 B ``sentence_en`` comparison is a stub
    that needs PI authority (code 10 in every case)."""
    ident = binding_whitelist_identifier(binding)
    if policy.confirmatory == "reproduce/1":
        if binding["negative_sentence_whitelist"]["status"] != "frozen" or ident != policy.whitelist:
            raise AllocationRefusal(10)
        try:
            scan.decode_minimal(b"{}", lambda labels: frozenset(), whitelist=binding["negative_sentence_whitelist"])
        except scan.WhitelistComparisonNotAuthorized:
            raise AllocationRefusal(10) from None
        raise AllocationRefusal(10)
    if ident != policy.whitelist:
        raise AllocationRefusal(10)


# ----------------------------------------------------------------------------------------------- token pin (2.3)
def core_token_map(registry: Mapping[str, Any], binding: Mapping[str, Any] | None = None) -> dict[str, str]:
    """Exact registry token -> CORE component. Requires each component's ``pcgr_tokens`` to be exactly the pinned
    list, their union to equal ``opacity_core.pcgr_tokens``, and, once the binding has a ``runtime`` section,
    ``source_core_tokens(binding, features)`` to equal that union. Any failure: code 18."""
    try:
        features = registry["features"]
        by_name: dict[str, list] = defaultdict(list)
        for f in features:
            by_name[f["name"]].append(f)
        if tuple(CORE) != tuple(CORE_PCGR_TOKENS):
            raise ValueError
        token_map: dict[str, str] = {}
        for component in CORE:
            if len(by_name[component]) != 1 or by_name[component][0].get("pcgr_tokens") != CORE_PCGR_TOKENS[component]:
                raise ValueError
            for token in CORE_PCGR_TOKENS[component]:
                token_map[token] = component
        oc = by_name["opacity_core"]
        if (len(oc) != 1 or not isinstance(oc[0].get("pcgr_tokens"), list)
                or len(oc[0]["pcgr_tokens"]) != len(set(oc[0]["pcgr_tokens"]))
                or set(oc[0]["pcgr_tokens"]) != set(token_map)):
            raise ValueError
        if binding is not None and "runtime" in binding and source_core_tokens(dict(binding), list(features)) != set(token_map):
            raise ValueError
    except Exception:  # noqa: BLE001 - privacy boundary: every error becomes one fixed code, no text
        raise AllocationRefusal(18) from None
    return token_map


def make_label_reducer(registry: Mapping[str, Any], token_map: Mapping[str, str]):
    """labels -> frozenset of CORE components present (exact membership, as build_b). A label equal to any
    registry token after ``_canonical_token`` but not exactly is refused (code 15; padchest_gr.py:384-389)."""
    known = {t for f in registry["features"] for t in (f.get("pcgr_tokens") or [])}
    canonical = {_canonical_token(t) for t in known}

    def reduce(labels: tuple[str, ...]) -> frozenset:
        out = set()
        for token in labels:
            if token in token_map:
                out.add(token_map[token])
            elif token not in known and _canonical_token(token) in canonical:
                raise AllocationRefusal(15)
        return frozenset(out)

    return reduce


def e2l_components(whitelist_labels: Iterable[str], token_map: Mapping[str, str]) -> frozenset:
    """The CORE components named by the single labels of the frozen whitelist entries that matched a study's
    negative sentences (padchest_gr.py:343-352). A non-core whitelist label contributes nothing (V24)."""
    return frozenset(token_map[t] for t in whitelist_labels if t in token_map)


# ----------------------------------------------------------------------------------------------- endpoint (2.3)
def study_endpoint(present: Iterable[str], e2l_absent: Iterable[str] = (), normal_only: bool = False) -> int | None:
    """The registered core endpoint of one eligible study, with the src assertion, union and endpoint rules:
    present (E2_REPORT_REVIEWED) per component from abnormal findings, absent (E2L_REPORT_LLM) from whitelisted
    negative sentences, absent (E2N_NORMAL_STUDY) for a Normal-only study; inventory complete. 1, 0 or None."""
    present, e2l_absent = frozenset(present), frozenset(e2l_absent)
    if not present <= set(CORE) or not e2l_absent <= set(CORE):
        raise AllocationRefusal(17)
    cells = []
    for component in CORE:
        items = []
        if component in present:
            items.append({"finding_id": "present", "assertion": "present", "evidence_tier": "E2_REPORT_REVIEWED"})
        if component in e2l_absent:
            items.append({"finding_id": "e2l", "assertion": "absent", "evidence_tier": "E2L_REPORT_LLM"})
        if normal_only:
            items.append({"finding_id": "normal-category", "assertion": "absent", "evidence_tier": "E2N_NORMAL_STUDY"})
        cells.append(resolve_assertion(items))
    core_state = resolve_union(cells)[1]
    return core_endpoint(core_state, bool(present), True)[0]


def patient_stratum_eligible(values: Sequence[int | None], zero_eligible: str) -> str:
    """Stratum over the patient's ELIGIBLE studies only; zero eligible studies per Q-G3-8 (b)."""
    if not values:
        if zero_eligible == "indeterminate/1":
            return "indeterminate"
        if zero_eligible == "negative/1":
            return "negative"
        raise AllocationRefusal(10)
    try:
        return patient_stratum(list(values))
    except ValueError:
        raise AllocationRefusal(17) from None


def allocate_reduced(patient_values: Mapping[str, Sequence[int | None]], zero_eligible: str
                     ) -> tuple[dict[str, str], dict[str, str]]:
    """(strata, sub-roles) for every patient from the values of its eligible studies; the frozen salt through
    ``assign_validation_subroles`` (a non-namespaced ID or a salt problem: code 18)."""
    strata = {p: patient_stratum_eligible(v, zero_eligible) for p, v in patient_values.items()}
    with _step(18):
        if load_split_policy().validation_salt != FROZEN_SALT:
            raise ValueError
        assignment = assign_validation_subroles(strata)
    return strata, assignment


# ----------------------------------------------------------------------------------------------- QC (2.2)
@dataclass(frozen=True)
class ImageQC:
    decode_ok: bool
    frame_ok: bool = True
    finite: bool = True
    ptp_pos: bool = True
    span_pos: bool = True


def classify_pixels(array: np.ndarray) -> tuple[bool, bool, bool]:
    """(finite, ptp > 0, p99.5 > p0.5) on the decoded pixels, the span computed as ``imaging.to_canvas``."""
    arr = np.asarray(array, dtype=np.float64)
    finite = bool(np.isfinite(arr).all())
    ptp_pos = bool(np.ptp(arr) > 0) if finite else False
    lo, hi = np.percentile(arr, (0.5, 99.5)) if finite else (np.nan, np.nan)
    return finite, ptp_pos, bool(hi > lo)


def parse_ihdr(file_bytes: bytes) -> tuple[int, int] | None:
    """(width, height) when the PNG header is readable (signature, a 13-byte IHDR chunk first, its CRC-32, both
    dimensions > 0); otherwise None."""
    b = file_bytes
    if len(b) < 33 or b[:8] != PNG_SIGNATURE or b[8:12] != b"\x00\x00\x00\x0d" or b[12:16] != b"IHDR":
        return None
    if zlib.crc32(b[12:29]) & 0xFFFFFFFF != struct.unpack(">I", b[29:33])[0]:
        return None
    width, height = struct.unpack(">II", b[16:24])
    if width <= 0 or height <= 0:
        return None
    return width, height


def image_receipt_line(image_id: str, file_bytes: bytes) -> str:
    """The canonical receipt line of one validation image, a pure function of its bytes (design 2.2, R4 N3)."""
    if not isinstance(image_id, str) or not image_id or "\t" in image_id or "\n" in image_id:
        raise AllocationRefusal(13)
    head = f"{NAMESPACE}{image_id}\tsha256={hashlib.sha256(file_bytes).hexdigest()}\tbytes={len(file_bytes)}\t"
    ihdr = parse_ihdr(file_bytes)
    if ihdr is None:
        return head + UNREADABLE_HEADER + "\n"
    return head + f"IHDR\t{ihdr[0]}\t{ihdr[1]}\n"


def image_receipts_digest(lines: Iterable[str]) -> str:
    """sha256 of the receipt lines sorted by their UTF-8 bytes and concatenated."""
    encoded = sorted(line.encode("utf-8") for line in lines)
    return hashlib.sha256(b"".join(encoded)).hexdigest()


def classify_image(file_bytes: bytes, frame: tuple[int, int] | str | None) -> ImageQC:
    """Joint classification (design 2.2), in src ``inspect_image`` order: open and decode (PIL
    ``UnidentifiedImageError``/``OSError`` -> X1) -> header-unreadable refusal -> R-FMT -> R-FR -> X2 -> X3.

    ``frame`` is the IHDR (width, height), ``UNREADABLE_HEADER`` (under ``ihdr_digest/1``), or None
    (``skipped/1``: no R-FR). A decodable file with an unreadable header, a non-native format and any other decoder
    exception are refusals (code 20). A frame mismatch is reported (``frame_ok`` False) for the policy to decide.
    """
    try:
        with Image.open(io.BytesIO(file_bytes)) as decoded:
            array = np.asarray(decoded)
            fmt, mode = decoded.format, decoded.mode
    except (UnidentifiedImageError, OSError):
        return ImageQC(decode_ok=False)
    except Exception:  # noqa: BLE001 - privacy boundary: every error becomes one fixed code, no text
        raise AllocationRefusal(20) from None
    if frame == UNREADABLE_HEADER:
        raise AllocationRefusal(20)
    if fmt != "PNG" or mode not in NATIVE_MODES or array.ndim != 2:
        raise AllocationRefusal(20)
    frame_ok = True
    if frame is not None:
        if not (isinstance(frame, tuple) and len(frame) == 2):
            raise AllocationRefusal(20)
        height, width = array.shape
        frame_ok = (width, height) == frame
    finite, ptp_pos, span_pos = classify_pixels(array)
    return ImageQC(True, frame_ok, finite, ptp_pos, span_pos)


def qc_disposition(qc: ImageQC, policy: Policy) -> str:
    """"eligible", "excluded" or "masked" (kept with a masked label; ``src_mask/1`` only)."""
    if not qc.decode_ok:
        return "excluded"                                   # X1 under both (a) answers
    if not qc.frame_ok:
        if policy.id_frame == "refuse/1":
            raise AllocationRefusal(20)                     # R-FR
        return "excluded"
    if policy.qc_failed == "remove/1":
        return "eligible" if qc.finite and qc.span_pos else "excluded"
    if policy.qc_failed == "src_mask/1":
        return "eligible" if qc.finite and qc.ptp_pos else "masked"
    raise AllocationRefusal(10)


# ----------------------------------------------------------------------------------------------- digests (2.1, 2.5)
def kernel_sha256(blobs: Mapping[str, str]) -> str:
    """sha256 of the LF-terminated, sorted lines ``<repo path>\\t<blob sha256>``."""
    if set(blobs) != set(KERNEL_FILES) or not all(_is_hex64(v) for v in blobs.values()):
        raise AllocationRefusal(10)
    lines = sorted(f"{path}\t{blobs[path]}\n" for path in blobs)
    return hashlib.sha256("".join(lines).encode("utf-8")).hexdigest()


def digest_header(*, splits_yaml_sha256: str, binding_sha256: str, registry_sha256: str, kernel_sha256: str,
                  policy: Policy, image_receipts_sha256: str) -> str:
    """The header line of design 2.5 (UTF-8, LF), refusing (code 10) bad hashes and the none/skipped mismatch."""
    check_policy(policy)
    if not all(_is_hex64(v) for v in (splits_yaml_sha256, binding_sha256, registry_sha256, kernel_sha256)):
        raise AllocationRefusal(10)
    skipped = policy.frame_source == "skipped/1"
    if (image_receipts_sha256 == "none") != skipped or not (skipped or _is_hex64(image_receipts_sha256)):
        raise AllocationRefusal(10)
    fields = [HEADER_TAG, f"salt={FROZEN_SALT}", f"splits_yaml_sha256={splits_yaml_sha256}",
              f"binding_sha256={binding_sha256}", f"registry_sha256={registry_sha256}",
              f"kernel_sha256={kernel_sha256}", f"confirmatory={policy.confirmatory}", f"whitelist={policy.whitelist}",
              f"qc_failed={policy.qc_failed}", f"zero_eligible={policy.zero_eligible}", f"id_frame={policy.id_frame}",
              f"frame_source={policy.frame_source}", f"image_receipts_sha256={image_receipts_sha256}"]
    return "\t".join(fields) + "\n"


def canonical_digest(header: str, assignment: Mapping[str, str]) -> tuple[str, str]:
    """(allocation_digest, select_digest): sha256 of the header plus every patient line, and of the header plus the
    select lines only. One line per patient, sorted by the UTF-8 bytes of the ID. The bytes are never returned."""
    if any(role not in ("validation_select", "validation_gate") for role in assignment.values()):
        raise AllocationRefusal(18)
    rows = sorted((p.encode("utf-8"), role) for p, role in assignment.items())
    full, select = hashlib.sha256(header.encode("utf-8")), hashlib.sha256(header.encode("utf-8"))
    for pid, role in rows:
        line = pid + b"\t" + role.encode("utf-8") + b"\n"
        full.update(line)
        if role == "validation_select":
            select.update(line)
    return full.hexdigest(), select.hexdigest()


# ----------------------------------------------------------------------------------------------- the allocation
class Readers(Protocol):
    def master_rows(self, columns: Sequence[str], splits: Sequence[str] | None) -> Iterable[Sequence[str]]: ...
    def record_bytes(self, keep_study_ids: frozenset) -> Iterator[bytes]: ...
    def image_path(self, image_id: str) -> Any: ...
    def image_bytes(self, path: Any) -> bytes: ...


@dataclass(frozen=True)
class AllocationContext:
    """Configuration of one allocation (no data): the parsed binding, the parsed registry, their file sha256 values,
    the expected ``kernel_sha256``, the public validation study count and the train patient reference set."""

    binding: Mapping[str, Any]
    binding_sha256: str
    registry: Mapping[str, Any]
    registry_sha256: str
    kernel_sha256: str
    n_validation_public: int = 455
    train_patients_reference: frozenset = frozenset()


@dataclass(frozen=True)
class AllocationResult:
    select_patient_ids: tuple[str, ...]
    allocation_digest: str
    select_digest: str
    image_receipts_sha256: str


def _rows(readers: Readers, columns: Sequence[str], splits: Sequence[str] | None) -> list[tuple[str, ...]]:
    out = []
    for row in readers.master_rows(columns, splits):
        row = tuple(row)
        if len(row) != len(columns) or any(not isinstance(v, str) for v in row):
            raise ValueError
        out.append(row)
    return out


def _allocate_core(readers: Readers, policy: Policy, ctx: AllocationContext) -> dict[str, Any]:
    """The whole allocation in the design 2.6 order. Returns the internal result (strata included) for the
    synthetic contract tests; :func:`allocate` returns only the select IDs and digests."""
    # 0. policy, binding, hashes, salt and token pin
    check_policy(policy)
    with _step(10):
        check_binding_policy(policy, ctx.binding)
        if not all(_is_hex64(v) for v in (ctx.binding_sha256, ctx.registry_sha256, ctx.kernel_sha256)):
            raise ValueError
        if type(ctx.n_validation_public) is not int or ctx.n_validation_public <= 0:
            raise ValueError
    with _step(18):
        split_policy = load_split_policy()
        if split_policy.validation_salt != FROZEN_SALT:
            raise ValueError
    token_map = core_token_map(ctx.registry, ctx.binding)
    reducer = make_label_reducer(ctx.registry, token_map)
    tokens_of = {component: token for token, component in token_map.items()}

    # 1. master pass 1: StudyID, split over all rows; the public validation count
    with _step(11):
        split_of: dict[str, set[str]] = defaultdict(set)
        for sid, split in _rows(readers, MASTER_PASS1, None):
            split_of[sid].add(split)
        if any(len(s) != 1 or "" in s for s in split_of.values()) or "" in split_of:
            raise ValueError
        split_of1 = {sid: next(iter(s)) for sid, s in split_of.items()}
        validation = frozenset(sid for sid, s in split_of1.items() if s == VALIDATION)
        train = frozenset(sid for sid, s in split_of1.items() if s == TRAIN)
        if len(validation) != ctx.n_validation_public:
            raise ValueError
        del split_of

    # 2. master pass 2: train and validation rows only
    with _step(11):
        rows2 = _rows(readers, MASTER_PASS2, (TRAIN, VALIDATION))
        if {r[0] for r in rows2} != validation | train or any(split_of1.get(r[0]) != r[3] for r in rows2):
            raise ValueError
    del split_of1
    images: dict[str, set[str]] = defaultdict(set)
    patients: dict[str, set[str]] = defaultdict(set)
    groups: dict[str, set[str]] = defaultdict(set)
    train_patients: set[str] = set()
    for sid, image_id, patient, split, label_group in rows2:
        if split == TRAIN:
            train_patients.add(NAMESPACE + patient)
            continue
        images[sid].add(image_id)
        patients[sid].add(patient)
        groups[sid].add(label_group)
    del rows2
    # 3. identity and overlap
    if any(len(images[s]) != 1 or len(patients[s]) != 1 for s in validation):
        raise AllocationRefusal(13)
    image_of = {s: next(iter(images[s])) for s in validation}
    patient_of = {s: NAMESPACE + next(iter(patients[s])) for s in validation}
    del images, patients
    if any(not image_of[s] or patient_of[s] == NAMESPACE for s in validation):
        raise AllocationRefusal(13)
    if len(set(image_of.values())) != len(image_of):
        raise AllocationRefusal(13)                          # one image per study, one study per image
    if set(patient_of.values()) & (train_patients | set(ctx.train_patients_reference)):
        raise AllocationRefusal(12)
    del train_patients
    # 4. Normal-only reduction (padchest_gr.py:406-407)
    normal_only: dict[str, bool] = {}
    for s in validation:
        g = groups[s]
        if "Normal" in g and g != {"Normal"}:
            raise AllocationRefusal(13)
        normal_only[s] = g == {"Normal"}
    del groups

    # 5. the JSON scan (src splitter in the reader) and the minimal decoder
    records: dict[str, tuple[scan.MinimalFinding, ...]] = {}
    excluded: set[str] = set()
    try:
        stream = iter(readers.record_bytes(validation))
    except Exception:  # noqa: BLE001 - privacy boundary: every error becomes one fixed code, no text
        raise AllocationRefusal(14) from None
    while True:
        try:
            raw = next(stream)
        except StopIteration:
            break
        except scan.RecordScanError as exc:
            raise AllocationRefusal(13 if exc.kind == "duplicate_studyid" else 14) from None
        except AllocationRefusal:
            raise
        except Exception:  # noqa: BLE001 - privacy boundary: every error becomes one fixed code, no text
            raise AllocationRefusal(14) from None
        if not isinstance(raw, (bytes, bytearray)):
            raise AllocationRefusal(14)
        with _step(15):
            record = scan.decode_minimal(bytes(raw), reducer)
        del raw
        if record.study_id not in validation:
            raise AllocationRefusal(14)
        if record.study_id in records:
            raise AllocationRefusal(13)                      # R-ID1 duplicate
        if record.image_id != image_of[record.study_id]:     # R-ID2
            if policy.id_frame == "refuse/1":
                raise AllocationRefusal(13)
            excluded.add(record.study_id)
        records[record.study_id] = record.findings
        del record
    if set(records) != validation:
        raise AllocationRefusal(13)                          # R-ID1 missing

    # 6. containment of every path first, then bytes, receipts and classification
    ordered = sorted(validation)
    paths = {}
    for s in ordered:
        with _step(16):
            paths[s] = readers.image_path(image_of[s])
    lines: list[str] = []
    disposition: dict[str, str] = {}
    for s in ordered:
        with _step(16):
            data = readers.image_bytes(paths[s])
            if not isinstance(data, (bytes, bytearray)):
                raise TypeError
            data = bytes(data)
        if policy.frame_source == "ihdr_digest/1":
            lines.append(image_receipt_line(image_of[s], data))
            ihdr = parse_ihdr(data)
            frame: tuple[int, int] | str | None = ihdr if ihdr is not None else UNREADABLE_HEADER
        else:
            frame = None
        with _step(20):
            qc = classify_image(data, frame)
        del data
        disposition[s] = qc_disposition(qc, policy)
    del paths
    receipts = image_receipts_digest(lines) if policy.frame_source == "ihdr_digest/1" else "none"
    del lines

    # 7. endpoint, cross-check, strata, assignment and digests
    values: dict[str, list[int | None]] = {p: [] for p in patient_of.values()}
    for s in ordered:
        if s in excluded or disposition[s] == "excluded":
            continue
        findings = records[s]
        present = frozenset().union(*(f.present for f in findings if f.abnormal))
        technical_ok = disposition[s] == "eligible"
        value = study_endpoint(present, (), normal_only[s]) if technical_ok else None
        study = {"findings": [{"abnormal": True, "labels": sorted(tokens_of[c] for c in f.present)} if f.abnormal
                              else {"abnormal": False, "sentence_en": ""} for f in findings]}
        with _step(17):
            recomputed = independent_core_label(study, {"Normal"} if normal_only[s] else set(), [],
                                                technical_ok=technical_ok, core_tokens=set(token_map),
                                                negative_map={})
        if recomputed != value:
            raise AllocationRefusal(17)
        values[patient_of[s]].append(value)
    del records
    strata, assignment = allocate_reduced(values, policy.zero_eligible)
    if set(assignment) != set(values):
        raise AllocationRefusal(18)
    select = tuple(sorted(p for p, role in assignment.items() if role == "validation_select"))
    if not select:
        raise AllocationRefusal(19)
    header = digest_header(splits_yaml_sha256=split_policy.sha256, binding_sha256=ctx.binding_sha256,
                           registry_sha256=ctx.registry_sha256, kernel_sha256=ctx.kernel_sha256, policy=policy,
                           image_receipts_sha256=receipts)
    allocation_digest, select_digest = canonical_digest(header, assignment)
    return {"select": select, "allocation_digest": allocation_digest, "select_digest": select_digest,
            "image_receipts_sha256": receipts, "strata": strata, "assignment": assignment, "header": header}


def allocate(readers: Readers, policy: Policy, ctx: AllocationContext) -> AllocationResult:
    """The shared allocation (design 2.1 interface): the select patient IDs (namespaced, sorted) and the digests.
    Any problem raises :class:`AllocationRefusal` with its fixed code."""
    try:
        out = _allocate_core(readers, policy, ctx)
    except AllocationRefusal:
        raise
    except Exception:  # noqa: BLE001 - privacy boundary: every error becomes one fixed code, no text
        raise AllocationRefusal(10) from None
    result = AllocationResult(out["select"], out["allocation_digest"], out["select_digest"],
                              out["image_receipts_sha256"])
    del out
    return result
