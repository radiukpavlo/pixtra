"""I/O-free generated release models; no source, producer or admission authority.

An origin string, class or consistency fingerprint cannot attest provenance.
The operational generated facade and every original operation remain outside A.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field

from cxr_audit.data.splits import _stratified, patient_stratum
from cxr_audit.data.taxonomy_table import parse_category_table

ORIGIN = "synthetic_fixture"
MAX_MASTER = 4096
MAX_ANNOTATIONS = 4096
MAX_FINDINGS = 16384
MAX_TOKENS = 65536
MAX_RELATION_EDGES = 65536
MAX_HEADS = 32
MAX_INVENTORY = 256
MAX_TOKENS_PER_FINDING = 256
MAX_STRATA_LABELS = 32
MAX_DOCUMENT_BYTES = 65536
MAX_REFERENCE_BYTES = 65536
MAX_IDENTIFIER_BYTES = 1024
MAX_TOKEN_BYTES = 1024
MAX_SENTENCE_BYTES = 8192
MAX_INPUT_TEXT_BYTES = 16 * 1024 * 1024
TABLE_PIN = "f78c1191c77a6cf4fb104459a9d772f2ddeb0a204fe458fd30aff43185119e58"
MEMBERSHIP_PIN = "41f8b0fea80698222660788fa4832fdbcf3bd697161d5072bc9baadfaa8973d5"
SPLIT_POLICY_PIN = "7afb973ead281f74ee6f2508eb6b72aa872ac427731ad291c4bce7796f3575df"
VALIDATION_SALT = "validation-v3|"
CONTRACT_KEYS = frozenset({"schema", "scope", "identifier_domain", "split_mapping", "study_image_cardinality",
    "join_cardinality", "assertion_encoding", "evidence_encoding", "release_label_inventory",
    "release_inventory_complete", "heads", "negative_whitelist", "normal_eligibility", "primary_policy", "sensitivity_policy"})
IDENTITY_FIELDS = ("study", "image", "patient", "split")


class KernelError(PermissionError):
    """Fixed reason codes only; no input/native text or serialization sink."""


def _require(ok, code):
    if not ok:
        raise KernelError(code)


def _origin(value):
    _require(type(value) is str and value == ORIGIN, "KERNEL_ORIGIN_REFUSED")


def _fields(value, required, optional=()):
    _require(type(value) is dict and len(value) <= len(required) + len(optional), "KERNEL_FIELDS_REFUSED")
    _require(all(type(key) is str for key in value), "KERNEL_FIELDS_REFUSED")
    _require(set(required) <= set(value) <= set(required) | set(optional), "KERNEL_FIELDS_REFUSED")


def _list(value, limit):
    _require(type(value) is list, "KERNEL_INPUT_TYPE_REFUSED")
    _require(len(value) <= limit, "KERNEL_LIMIT_REFUSED")
    return value


def _text(value, limit, *, nullable=False):
    if nullable and value is None:
        return None
    _require(type(value) is str, "KERNEL_INPUT_TYPE_REFUSED")
    _require(len(value) <= limit, "KERNEL_LIMIT_REFUSED")
    try:
        size = len(value.encode("utf-8", errors="strict"))
    except UnicodeError:
        raise KernelError("KERNEL_TEXT_REFUSED") from None
    _require(size <= limit, "KERNEL_LIMIT_REFUSED")
    return value


def _valid_id(value):
    return type(value) is str and bool(value) and not value.isspace()


def _pairs(items):
    result = {}
    for key, value in items:
        _require(key not in result, "KERNEL_FIELDS_REFUSED")
        result[key] = value
    return result


def _nonfinite(_):
    raise KernelError("KERNEL_INPUT_TYPE_REFUSED")


def _json(raw):
    try:
        return json.loads(raw, object_pairs_hook=_pairs, parse_constant=_nonfinite)
    except RecursionError:
        raise KernelError("KERNEL_LIMIT_REFUSED") from None
    except (UnicodeError, ValueError, TypeError):
        raise KernelError("KERNEL_FIELDS_REFUSED") from None


def _document_json(raw):
    try:
        text = raw.decode("utf-8", errors="strict")
    except UnicodeError:
        raise KernelError("KERNEL_FIELDS_REFUSED") from None
    depth, quoted, escaped = 0, False, False
    for character in text:
        if quoted:
            if escaped:
                escaped = False
            elif character == "\\":
                escaped = True
            elif character == '"':
                quoted = False
        elif character == '"':
            quoted = True
        elif character in "[{":
            depth += 1
            _require(depth <= 8, "KERNEL_LIMIT_REFUSED")
        elif character in "]}":
            depth -= 1
            _require(depth >= 0, "KERNEL_FIELDS_REFUSED")
    return _json(text)


def _document_budget(value):
    nodes, used = 0, 0

    def visit(item, depth):
        nonlocal nodes, used
        nodes += 1
        _require(nodes <= 4096 and depth <= 8, "KERNEL_LIMIT_REFUSED")
        if type(item) is dict:
            _require(len(item) <= 32, "KERNEL_LIMIT_REFUSED")
            used += 2 + len(item)
            for key, val in item.items():
                _text(key, 128)
                visit(key, depth + 1)
                used += 1
                visit(val, depth + 1)
        elif type(item) is list:
            _require(len(item) <= MAX_INVENTORY, "KERNEL_LIMIT_REFUSED")
            used += 2 + len(item)
            for val in item:
                visit(val, depth + 1)
        elif type(item) is str:
            _text(item, MAX_SENTENCE_BYTES)
            used += len(json.dumps(item, ensure_ascii=False).encode("utf-8"))
        elif item is None or type(item) is bool:
            used += 5
        else:
            raise KernelError("KERNEL_INPUT_TYPE_REFUSED")
        _require(used <= MAX_DOCUMENT_BYTES, "KERNEL_LIMIT_REFUSED")

    visit(value, 0)


def _reference(raw, size, pin):
    _require(type(raw) is bytes, "KERNEL_REFERENCE_REFUSED")
    _require(len(raw) <= MAX_REFERENCE_BYTES, "KERNEL_LIMIT_REFUSED")
    _require(len(raw) == size and hashlib.sha256(raw).hexdigest() == pin, "KERNEL_REFERENCE_REFUSED")


class _PrivateModel:
    def __repr__(self):
        return "<Generated descriptive model; non-authorizing>"


@dataclass(frozen=True, repr=False)
class HeadSpec(_PrivateModel):
    id: str
    kind: str
    source_category: str | None
    tokens: tuple[str, ...]


@dataclass(frozen=True, repr=False)
class ContractSpec(_PrivateModel):
    document: bytes
    table_a1: bytes
    memberships: bytes
    split_policy: bytes
    binding: str
    heads: tuple[HeadSpec, ...]
    identifier_domain: str | None
    split_mapping: tuple[tuple[str, str], ...] | None
    study_image_cardinality: str | None
    join_cardinality: str | None
    assertion_encoding: str | None
    evidence_encoding: str | None
    release_inventory: tuple[str, ...] | None
    inventory_complete: bool | None
    whitelist: tuple[tuple[str, tuple[str, ...]], ...]
    normative: tuple[tuple[str, tuple[str, ...]], ...]
    unresolved: tuple[str, ...]


def validate_contract(document, *, expected_origin, table_a1, memberships, split_policy):
    """Validate bounded model/reference consistency, never authenticate its origin."""
    _origin(expected_origin)
    _fields(document, CONTRACT_KEYS)
    _document_budget(document)
    _reference(table_a1, 44853, TABLE_PIN)
    _reference(memberships, 5195, MEMBERSHIP_PIN)
    _reference(split_policy, 1080, SPLIT_POLICY_PIN)
    expected = _json(memberships)
    positive = {item["source_category"]: tuple(item["finding_labels"]) for item in expected["positive_categories"]}
    parsed = parse_category_table(table_a1)
    _require(parsed == {"Negative": ["N/A"], **{name: list(labels) for name, labels in positive.items()}}, "KERNEL_REFERENCE_REFUSED")
    _require(document["schema"] == "cxr_audit.generated_release_contract/1" and document["scope"] == "generated_only", "KERNEL_CONTRACT_REFUSED")
    _require(document["normal_eligibility"] == "UNBOUND" and document["primary_policy"] == "tiered_negatives_v3"
             and document["sensitivity_policy"] == "whitelist_only", "KERNEL_POLICY_REFUSED")
    unresolved = set()
    choices = {"identifier_domain": ("exact_nonempty_utf8_text",), "study_image_cardinality": ("one_to_one", "one_to_many"),
               "join_cardinality": ("many_master_to_one_annotation", "many_master_to_many_annotation"),
               "assertion_encoding": ("boolean_present_absent",), "evidence_encoding": ("reviewed_or_released_e2l",)}
    for key, supported in choices.items():
        value = document[key]
        _require(value is None or type(value) is str and value in supported, "KERNEL_CONTRACT_REFUSED")
        if value is None:
            unresolved.add(key.upper() + "_UNBOUND")
    mapping = document["split_mapping"]
    if mapping is None:
        unresolved.add("OFFICIAL_SPLIT_UNBOUND")
    else:
        _list(mapping, 3)
        _require(len(mapping) == 3, "KERNEL_CONTRACT_REFUSED")
        pairs = []
        for item in mapping:
            _fields(item, {"source", "target"})
            source, target = _text(item["source"], MAX_IDENTIFIER_BYTES), _text(item["target"], 16)
            _require(_valid_id(source) and target in {"train", "validation", "test"}, "KERNEL_CONTRACT_REFUSED")
            pairs.append((source, target))
        _require(len({x[0] for x in pairs}) == 3 and {x[1] for x in pairs} == {"train", "validation", "test"}, "KERNEL_CONTRACT_REFUSED")
        mapping = tuple(pairs)
    inventory = document["release_label_inventory"]
    if inventory is None:
        unresolved.add("RELEASE_LABEL_INVENTORY_UNBOUND")
    else:
        inventory = tuple(_text(x, MAX_TOKEN_BYTES) for x in _list(inventory, MAX_INVENTORY))
        if len(inventory) != len(set(inventory)):
            unresolved.add("DUPLICATE_RELEASE_LABEL")
    complete = document["release_inventory_complete"]
    _require(complete is None or type(complete) is bool, "KERNEL_INPUT_TYPE_REFUSED")
    if complete is not True:
        unresolved.add("RELEASE_LABEL_INVENTORY_INCOMPLETE")
    universe = {label for values in positive.values() for label in values}
    if inventory is not None and not set(inventory) <= universe:
        unresolved.add("UNMAPPED_RELEASE_LABEL")
    heads = []
    for item in _list(document["heads"], MAX_HEADS):
        _fields(item, {"id", "kind", "source_category", "tokens"})
        identifier = _text(item["id"], 64)
        _require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", identifier) is not None, "KERNEL_CONTRACT_REFUSED")
        kind = _text(item["kind"], 16)
        _require(kind in {"core", "category"}, "KERNEL_CONTRACT_REFUSED")
        category = _text(item["source_category"], MAX_TOKEN_BYTES, nullable=True)
        tokens = tuple(_text(x, MAX_TOKEN_BYTES) for x in _list(item["tokens"], MAX_INVENTORY))
        if not tokens or len(tokens) != len(set(tokens)) or not set(tokens) <= universe:
            unresolved.add("HEAD_NORMATIVE_MAPPING_UNRESOLVED")
        if kind == "core":
            if category is not None:
                unresolved.add("HEAD_NORMATIVE_MAPPING_CONFLICT")
        elif category not in positive:
            unresolved.add("HEAD_NORMATIVE_MAPPING_UNRESOLVED")
        elif tokens != positive[category]:
            unresolved.add("HEAD_NORMATIVE_MAPPING_CONFLICT")
        if inventory is None or not set(tokens) <= set(inventory):
            unresolved.add("RELEASE_LABEL_COVERAGE_UNRESOLVED")
        heads.append(HeadSpec(identifier, kind, category, tokens))
    _require(heads and len({h.id for h in heads}) == len(heads) and sum(h.kind == "core" for h in heads) == 1, "KERNEL_CONTRACT_REFUSED")
    whitelist = []
    for item in _list(document["negative_whitelist"], MAX_INVENTORY):
        _fields(item, {"sentence", "labels"})
        sentence = _text(item["sentence"], MAX_SENTENCE_BYTES)
        labels = tuple(_text(x, MAX_TOKEN_BYTES) for x in _list(item["labels"], MAX_INVENTORY))
        if not sentence or len(labels) != 1 or not set(labels) <= universe:
            unresolved.add("WHITELIST_MAPPING_UNRESOLVED")
        whitelist.append((sentence, labels))
    if len({sentence for sentence, _ in whitelist}) != len(whitelist):
        unresolved.add("WHITELIST_MAPPING_UNRESOLVED")
    raw = (json.dumps(document, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n").encode("utf-8")
    _require(len(raw) <= MAX_DOCUMENT_BYTES, "KERNEL_LIMIT_REFUSED")
    binding = hashlib.sha256(raw + TABLE_PIN.encode() + MEMBERSHIP_PIN.encode() + SPLIT_POLICY_PIN.encode()).hexdigest()
    return ContractSpec(raw, table_a1, memberships, split_policy, binding, tuple(heads), document["identifier_domain"], mapping,
                        document["study_image_cardinality"], document["join_cardinality"], document["assertion_encoding"],
                        document["evidence_encoding"], inventory, complete, tuple(whitelist), tuple(positive.items()), tuple(sorted(unresolved)))


def _spec(contract):
    _require(type(contract) is ContractSpec, "KERNEL_CONTRACT_REFUSED")
    _require(type(contract.document) is bytes and len(contract.document) <= MAX_DOCUMENT_BYTES, "KERNEL_CONTRACT_REFUSED")
    # Rebuild from bounded document/references; ignore caller-written convenience
    # fields. This is consistency checking, not a secret or provenance capability.
    return validate_contract(_document_json(contract.document), expected_origin=ORIGIN, table_a1=contract.table_a1,
                             memberships=contract.memberships, split_policy=contract.split_policy)


@dataclass(frozen=True, repr=False)
class DomainRow(_PrivateModel):
    ordinal: int
    fields: tuple[str | None, ...]
    present: tuple[bool, ...]
    canonical_split: str | None
    disposition: str


@dataclass(frozen=True, repr=False)
class IdentityRelation(_PrivateModel):
    fields: tuple[str | None, ...]
    present: tuple[bool, ...]
    ordinals: tuple[int, ...]


@dataclass(frozen=True, repr=False)
class IndexRow(_PrivateModel):
    study: str
    image: str
    patient: str
    split: str
    ordinals: tuple[int, ...]


@dataclass(frozen=True, repr=False)
class DomainCandidate(_PrivateModel):
    rows: tuple[DomainRow, ...]
    relations: tuple[IdentityRelation, ...]
    index: tuple[IndexRow, ...]
    validation_strata: tuple[tuple[str, str], ...]
    validation_subroles: tuple[tuple[str, str], ...]
    diagnostics: tuple[tuple[str, int], ...]
    withheld_reasons: tuple[str, ...]
    legacy_compatibility: str
    complete: bool
    contract_binding: str

    @property
    def record_count(self):
        return len(self.rows)

    @property
    def relation_ordinal_references(self):
        return sum(len(row.ordinals) for row in self.relations)


def _strata(labels, patients):
    if labels is None:
        return ({}, {}) if not patients else (None, None)
    _require(type(labels) is dict and len(labels) <= MAX_MASTER, "KERNEL_STRATA_REFUSED")
    for patient, values in labels.items():
        _text(patient, MAX_IDENTIFIER_BYTES)
        _list(values, MAX_STRATA_LABELS)
        _require(values and all(value is None or type(value) is int and value in (0, 1) for value in values), "KERNEL_STRATA_REFUSED")
    if set(labels) != patients:
        return None, None
    strata = {"padchest_gr/" + patient: patient_stratum(values) for patient, values in labels.items()}
    assignments = {}
    for group in _stratified(strata, VALIDATION_SALT).values():
        for rank, patient in enumerate(group):
            assignments[patient] = "validation_select" if rank % 2 == 0 else "validation_gate"
    return strata, assignments


def project_domains(records, *, expected_origin, contract, validation_labels=None):
    """Conserve bounded generated master occurrences; withhold every partial index."""
    _origin(expected_origin)
    _list(records, MAX_MASTER)
    _require(bool(records), "KERNEL_ORDINALS_REFUSED")
    spec = _spec(contract)
    raw, text_bytes = [], 0
    for ordinal, record in enumerate(records):
        _fields(record, {"ordinal"}, IDENTITY_FIELDS)
        _require(type(record["ordinal"]) is int and record["ordinal"] == ordinal, "KERNEL_ORDINALS_REFUSED")
        values = tuple(_text(record.get(key), MAX_IDENTIFIER_BYTES, nullable=True) for key in IDENTITY_FIELDS)
        text_bytes += sum(len(value.encode("utf-8")) for value in values if value is not None)
        _require(text_bytes <= MAX_INPUT_TEXT_BYTES, "KERNEL_LIMIT_REFUSED")
        raw.append((values, tuple(key in record for key in IDENTITY_FIELDS)))
    mapping = dict(spec.split_mapping or ())
    bound = spec.identifier_domain is not None and spec.split_mapping is not None and spec.study_image_cardinality is not None
    valid = {ordinal: (*values[:3], mapping[values[3]]) for ordinal, (values, _) in enumerate(raw)
             if bound and all(_valid_id(value) for value in values[:3]) and values[3] in mapping}
    study_patients, study_images, image_owners, patient_splits = (defaultdict(set) for _ in range(4))
    for study, image, patient, split in valid.values():
        study_patients[study].add(patient)
        study_images[study].add(image)
        image_owners[image].add((study, patient))
        patient_splits[patient].add(split)
    bad, diagnostics = set(), Counter()
    for ordinal, (study, image, patient, _) in valid.items():
        failures = [code for code, failed in [
            ("STUDY_PATIENT_CONFLICT", len(study_patients[study]) > 1),
            ("IMAGE_OWNER_CONFLICT", len(image_owners[image]) > 1),
            ("PATIENT_PARTITION_CONFLICT", len(patient_splits[patient]) > 1),
            ("STUDY_IMAGE_CARDINALITY_CONFLICT", spec.study_image_cardinality == "one_to_one" and len(study_images[study]) > 1),
        ] if failed]
        if failures:
            bad.add(ordinal)
            diagnostics.update(failures)
    rows, groups, reasons = [], {}, set(spec.unresolved)
    for ordinal, (values, present) in enumerate(raw):
        split = mapping.get(values[3])
        if not bound:
            disposition = "UNBOUND_CONTRACT"
        elif not all(_valid_id(value) for value in values[:3]):
            disposition = "MISSING_IDENTIFIER"
        elif values[3] not in mapping:
            disposition = "UNKNOWN_SPLIT"
        elif ordinal in bad:
            disposition = "RELATION_CONFLICT"
        else:
            disposition = "CONTRACT_SHAPE_CONFORMING"
        rows.append(DomainRow(ordinal, values, present, split, disposition))
        groups.setdefault((values, present), []).append(ordinal)
        if disposition != "CONTRACT_SHAPE_CONFORMING":
            reasons.add(disposition)
    relations = tuple(IdentityRelation(values, present, tuple(ordinals)) for (values, present), ordinals in groups.items())
    _require(sum(len(row.ordinals) for row in relations) == len(rows)
             and sorted(ordinal for row in relations for ordinal in row.ordinals) == list(range(len(rows))), "KERNEL_CONSERVATION_REFUSED")
    all_valid = len(valid) == len(raw) and not bad
    legacy = "UNBOUND" if not bound else "MODEL_INDEX_REFUSED"
    if all_valid:
        if any(len(images) > 1 for images in study_images.values()):
            legacy = "LEGACY_INDEX_CARDINALITY_UNSUPPORTED"
        elif not any(split == "train" for _, _, _, split in valid.values()):
            legacy = "LEGACY_INDEX_NO_TRAIN"
        else:
            legacy = "MODEL_INDEX_COMPATIBLE"
    if legacy != "MODEL_INDEX_COMPATIBLE":
        reasons.add(legacy)
    patients = {patient for _, _, patient, split in valid.values() if split == "validation"}
    strata, assigned = _strata(validation_labels, patients)
    if strata is None:
        reasons.add("STRATA_UNBOUND")
    complete = not reasons
    index_groups = defaultdict(list)
    if complete:
        for ordinal, values in valid.items():
            index_groups[values].append(ordinal)
    index = tuple(IndexRow(*values, tuple(ordinals)) for values, ordinals in sorted(index_groups.items()))
    return DomainCandidate(tuple(rows), relations, index, tuple(sorted((strata or {}).items())), tuple(sorted((assigned or {}).items())),
                           tuple(sorted(diagnostics.items())), tuple(sorted(reasons)), legacy, complete, spec.binding)


@dataclass(frozen=True, repr=False)
class AnnotationRow(_PrivateModel):
    ordinal: int
    study: str | None
    image: str | None
    findings_complete: bool | None
    normal_syntax: bool | None
    disposition: str


@dataclass(frozen=True, repr=False)
class FindingRow(_PrivateModel):
    annotation_ordinal: int
    finding_ordinal: int
    assertion: bool | None
    evidence: str | None
    sentence: str | None
    disposition: str


@dataclass(frozen=True, repr=False)
class TokenRow(_PrivateModel):
    annotation_ordinal: int
    finding_ordinal: int
    token_ordinal: int
    label: str | None
    category: str | None
    disposition: str


@dataclass(frozen=True, repr=False)
class FindingCandidate(_PrivateModel):
    annotations: tuple[AnnotationRow, ...]
    findings: tuple[FindingRow, ...]
    tokens: tuple[TokenRow, ...]
    primary_released_e2l_occurrences: tuple[tuple[int, int, int], ...]
    whitelist_negative_occurrences: tuple[tuple[int, int, int], ...]
    diagnostics: tuple[tuple[str, int], ...]
    withheld_reasons: tuple[str, ...]
    complete: bool
    contract_binding: str

    @property
    def annotation_count(self):
        return len(self.annotations)

    @property
    def finding_count(self):
        return len(self.findings)

    @property
    def token_count(self):
        return len(self.tokens)


def _annotation_inputs(annotations):
    _list(annotations, MAX_ANNOTATIONS)
    finding_count, token_count, text_bytes = 0, 0, 0
    for ordinal, annotation in enumerate(annotations):
        _fields(annotation, {"ordinal", "findings"}, {"study", "image", "findings_complete", "normal_syntax"})
        _require(type(annotation["ordinal"]) is int and annotation["ordinal"] == ordinal, "KERNEL_ORDINALS_REFUSED")
        for key in ("study", "image"):
            value = _text(annotation.get(key), MAX_IDENTIFIER_BYTES, nullable=True)
            text_bytes += len(value.encode("utf-8")) if value is not None else 0
        for key in ("findings_complete", "normal_syntax"):
            _require(annotation.get(key) is None or type(annotation[key]) is bool, "KERNEL_INPUT_TYPE_REFUSED")
        finding_count += len(_list(annotation["findings"], MAX_FINDINGS))
        _require(finding_count <= MAX_FINDINGS, "KERNEL_LIMIT_REFUSED")
        for finding in annotation["findings"]:
            _fields(finding, {"tokens"}, {"assertion", "evidence", "sentence"})
            _require(finding.get("assertion") is None or type(finding["assertion"]) is bool, "KERNEL_INPUT_TYPE_REFUSED")
            for key, limit in (("evidence", MAX_TOKEN_BYTES), ("sentence", MAX_SENTENCE_BYTES)):
                value = _text(finding.get(key), limit, nullable=True)
                text_bytes += len(value.encode("utf-8")) if value is not None else 0
            token_count += len(_list(finding["tokens"], MAX_TOKENS_PER_FINDING))
            _require(token_count <= MAX_TOKENS, "KERNEL_LIMIT_REFUSED")
            for token in finding["tokens"]:
                _fields(token, set(), {"label", "category"})
                for key in ("label", "category"):
                    value = _text(token.get(key), MAX_TOKEN_BYTES, nullable=True)
                    text_bytes += len(value.encode("utf-8")) if value is not None else 0
            _require(text_bytes <= MAX_INPUT_TEXT_BYTES, "KERNEL_LIMIT_REFUSED")
        _require(text_bytes <= MAX_INPUT_TEXT_BYTES, "KERNEL_LIMIT_REFUSED")
    return finding_count, token_count


def decode_generated_findings(annotations, *, expected_origin, contract):
    """Model explicit fixture findings; no physical source parser or Normal inference."""
    _origin(expected_origin)
    expected_findings, expected_tokens = _annotation_inputs(annotations)
    spec = _spec(contract)
    normative, inventory = dict(spec.normative), set(spec.release_inventory or ())
    universe = {label for labels in normative.values() for label in labels}
    reasons, diagnostics = set(spec.unresolved), Counter()
    output_annotations, output_findings, tokens, primary, whitelist = [], [], [], [], []
    if not annotations:
        reasons.add("EMPTY_ANNOTATION_INVENTORY")
    for annotation in annotations:
        aid, annotation_ok = annotation["ordinal"], True
        if not _valid_id(annotation.get("study")) or not _valid_id(annotation.get("image")):
            reasons.add("ANNOTATION_IDENTIFIER_UNBOUND")
            annotation_ok = False
        if annotation.get("findings_complete") is not True or not annotation["findings"]:
            reasons.add("ANNOTATION_FINDING_INVENTORY_UNBOUND")
            annotation_ok = False
        for fid, finding in enumerate(annotation["findings"]):
            assertion, evidence = finding.get("assertion"), finding.get("evidence")
            assertion_bound = spec.assertion_encoding is not None and spec.evidence_encoding is not None and type(assertion) is bool and evidence in {"reviewed", "released_e2l"}
            finding_ok = bool(finding["tokens"]) and assertion_bound
            if not finding["tokens"]:
                reasons.add("EMPTY_TOKEN_INVENTORY")
            if not assertion_bound:
                reasons.add("UNBOUND_ASSERTION_OR_EVIDENCE")
            for tid, token in enumerate(finding["tokens"]):
                label, category = token.get("label"), token.get("category")
                if spec.release_inventory is None or spec.inventory_complete is not True:
                    disposition = "UNBOUND_CONTRACT"
                elif not assertion_bound:
                    disposition = "UNBOUND_ASSERTION_OR_EVIDENCE"
                elif label not in universe or label not in inventory:
                    disposition = "UNCOVERED_TOKEN"
                elif category not in normative:
                    disposition = "UNBOUND_CATEGORY"
                elif label not in normative[category]:
                    disposition = "CATEGORY_CONFLICT"
                else:
                    disposition = "CONTRACT_SHAPE_CONFORMING"
                tokens.append(TokenRow(aid, fid, tid, label, category, disposition))
                if disposition != "CONTRACT_SHAPE_CONFORMING":
                    finding_ok = False
                    reasons.add(disposition)
                    diagnostics[disposition] += 1
                else:
                    if evidence == "released_e2l":
                        primary.append((aid, fid, tid))
                    matches = [labels for sentence, labels in spec.whitelist if sentence == finding.get("sentence")]
                    if assertion is False and len(matches) == 1 and matches[0] == (label,):
                        whitelist.append((aid, fid, tid))
            disposition = "CONTRACT_SHAPE_CONFORMING" if finding_ok else "FINDING_UNRESOLVED"
            output_findings.append(FindingRow(aid, fid, assertion, evidence, finding.get("sentence"), disposition))
            annotation_ok = annotation_ok and finding_ok
        output_annotations.append(AnnotationRow(aid, annotation.get("study"), annotation.get("image"), annotation.get("findings_complete"),
                                                annotation.get("normal_syntax"), "CONTRACT_SHAPE_CONFORMING" if annotation_ok else "ANNOTATION_UNRESOLVED"))
    _require(len(output_annotations) == len(annotations) and len(output_findings) == expected_findings and len(tokens) == expected_tokens,
             "KERNEL_CONSERVATION_REFUSED")
    return FindingCandidate(tuple(output_annotations), tuple(output_findings), tuple(tokens), tuple(primary), tuple(whitelist),
                            tuple(sorted(diagnostics.items())), tuple(sorted(reasons)), not reasons, spec.binding)


@dataclass(frozen=True, repr=False)
class ReleaseCandidate(_PrivateModel):
    domains: DomainCandidate
    findings: FindingCandidate
    join_edges: tuple[tuple[int, int], ...]
    master_join: tuple[tuple[int, str], ...]
    annotation_join: tuple[tuple[int, str], ...]
    selected_heads: tuple[str, ...]
    head_coverage: tuple[tuple[str, str], ...]
    withheld_reasons: tuple[str, ...]
    complete: bool
    status: str
    accepted: bool = field(default=False, init=False)
    scientific_admission: bool = field(default=False, init=False)
    source_authenticated: bool = field(default=False, init=False)
    real_input_acceptance: str = field(default="HELD", init=False)
    authorizing_object_count: None = field(default=None, init=False)
    normal_route: str = field(default="UNBOUND_NO_SYNTAX_INFERENCE", init=False)
    primary_policy: str = field(default="tiered_negatives_v3", init=False)
    sensitivity_policy: str = field(default="whitelist_only", init=False)


def reconcile_candidate(records, annotations, *, expected_origin, contract, validation_labels=None):
    """Recompute descriptive components and every generated key-match edge in-call."""
    _origin(expected_origin)
    _list(records, MAX_MASTER)
    _list(annotations, MAX_ANNOTATIONS)
    spec = _spec(contract)
    domains = project_domains(records, expected_origin=ORIGIN, contract=spec, validation_labels=validation_labels)
    findings = decode_generated_findings(annotations, expected_origin=ORIGIN, contract=spec)
    reasons = set(domains.withheld_reasons) | set(findings.withheld_reasons)
    master_groups, annotation_groups = defaultdict(list), defaultdict(list)
    bound = spec.identifier_domain is not None and spec.join_cardinality is not None
    if bound:
        for row in domains.rows:
            if all(_valid_id(value) for value in row.fields[:2]):
                master_groups[row.fields[:2]].append(row.ordinal)
        for row in findings.annotations:
            if _valid_id(row.study) and _valid_id(row.image):
                annotation_groups[(row.study, row.image)].append(row.ordinal)
    edge_count = sum(len(values) * len(annotation_groups.get(key, ())) for key, values in master_groups.items())
    _require(edge_count <= MAX_RELATION_EDGES, "KERNEL_LIMIT_REFUSED")
    edges = tuple((master, annotation) for key, values in master_groups.items() for master in values for annotation in annotation_groups.get(key, ()))
    master_states, annotation_states = {}, {}
    many = spec.join_cardinality == "many_master_to_many_annotation"
    for row in domains.rows:
        matches = annotation_groups.get(row.fields[:2], ()) if bound else ()
        known = bound and all(_valid_id(value) for value in row.fields[:2])
        state = "UNBOUND_JOIN" if not known else "NO_LINK" if not matches else "MATCHED" if many or len(matches) == 1 else "AMBIGUOUS"
        master_states[row.ordinal] = state
        if state != "MATCHED":
            reasons.add("MASTER_" + state)
    for row in findings.annotations:
        matches = master_groups.get((row.study, row.image), ()) if bound else ()
        duplicate = len(annotation_groups.get((row.study, row.image), ())) > 1
        known = bound and _valid_id(row.study) and _valid_id(row.image)
        state = "UNBOUND_JOIN" if not known else "NO_LINK" if not matches else "AMBIGUOUS" if duplicate and not many else "MATCHED"
        annotation_states[row.ordinal] = state
        if state != "MATCHED":
            reasons.add("ANNOTATION_" + state)
    _require(len(edges) == edge_count and len(master_states) == len(domains.rows) and len(annotation_states) == len(findings.annotations),
             "KERNEL_CONSERVATION_REFUSED")
    complete = not reasons
    heads = tuple(head.id for head in spec.heads)
    coverage = tuple((head, "SIMULATED_MAPPING_COMPLETE" if complete else "UNRESOLVED") for head in heads)
    return ReleaseCandidate(domains, findings, edges, tuple(sorted(master_states.items())), tuple(sorted(annotation_states.items())), heads,
                            coverage, tuple(sorted(reasons)), complete,
                            "GENERATED_DESCRIPTIVE_CANDIDATE" if complete else "GENERATED_CANDIDATE_WITHHELD")
