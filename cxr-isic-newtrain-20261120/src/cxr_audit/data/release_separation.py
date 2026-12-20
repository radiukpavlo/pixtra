"""Pure generated occurrence planning; no physical decoder, writer or admission.

The whole result is private, including nontraining identities and findings.
Its immutable TRAIN projection contains occurrence keys, never source payloads.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field, replace

from cxr_audit.data import padchest_gr
from cxr_audit.data import release_contract as kernel

ORIGIN = "synthetic_fixture"
MAX_RECORDS = 64
MAX_ANNOTATIONS = 64
MAX_LABEL_PATIENTS = 64
MAX_LABEL_VALUES = 32
MAX_FINDINGS = 256
MAX_TOKENS = 1024
IDENTITIES = ("study", "image", "patient", "split")
ERROR_MAP = {
    "KERNEL_ORIGIN_REFUSED": "C0_MODE_REFUSED",
    "KERNEL_FIELDS_REFUSED": "C0_INPUT_TYPE_REFUSED",
    "KERNEL_INPUT_TYPE_REFUSED": "C0_INPUT_TYPE_REFUSED",
    "KERNEL_LIMIT_REFUSED": "C0_LIMIT_REFUSED",
    "KERNEL_TEXT_REFUSED": "C0_INPUT_TYPE_REFUSED",
    "KERNEL_REFERENCE_REFUSED": "C0_CONTRACT_REFUSED",
    "KERNEL_CONTRACT_REFUSED": "C0_CONTRACT_REFUSED",
    "KERNEL_POLICY_REFUSED": "C0_CONTRACT_REFUSED",
    "KERNEL_ORDINALS_REFUSED": "C0_INPUT_TYPE_REFUSED",
    "KERNEL_STRATA_REFUSED": "C0_DOMAIN_NOT_READY",
    "KERNEL_CONSERVATION_REFUSED": "C0_CONSERVATION_REFUSED",
}


class SeparationPlanError(PermissionError):
    """Fixed codes only; no stored private input or candidate attributes."""


def _require(condition, code):
    if not condition:
        raise SeparationPlanError(code)


def _fields(value, required, optional=()):
    _require(type(value) is dict and len(value) <= len(required) + len(optional), "C0_INPUT_TYPE_REFUSED")
    # Do not hash, compare or look up caller keys before this exact-type pass.
    _require(all(type(key) is str for key in value), "C0_INPUT_TYPE_REFUSED")
    _require(set(required) <= set(value) <= set(required) | set(optional), "C0_INPUT_TYPE_REFUSED")


def _bounded_list(value, limit, *, nonempty=False):
    _require(type(value) is list, "C0_INPUT_TYPE_REFUSED")
    _require(len(value) <= limit and (not nonempty or len(value) > 0), "C0_LIMIT_REFUSED")


def _nullable(value, native):
    _require(value is None or type(value) is native, "C0_INPUT_TYPE_REFUSED")
    return value


def _records_snapshot(records):
    owned = []
    for ordinal, record in enumerate(records):
        _fields(record, {"ordinal"}, IDENTITIES)
        _require(type(record["ordinal"]) is int and record["ordinal"] == ordinal, "C0_INPUT_TYPE_REFUSED")
        row = {"ordinal": ordinal}
        for key in IDENTITIES:
            if key in record:
                row[key] = _nullable(record[key], str)
        owned.append(row)
    return owned


def _labels_snapshot(labels):
    if labels is None:
        return None
    _require(all(type(key) is str for key in labels), "C0_INPUT_TYPE_REFUSED")
    owned = {}
    for patient, values in labels.items():
        _bounded_list(values, MAX_LABEL_VALUES)
        _require(bool(values), "C0_INPUT_TYPE_REFUSED")
        _require(all(value is None or type(value) is int and value in (0, 1) for value in values),
                 "C0_INPUT_TYPE_REFUSED")
        owned[patient] = list(values)
    return owned


def _contract_snapshot(contract):
    owned = replace(contract)
    for name in ("document", "table_a1", "memberships", "split_policy"):
        value = getattr(owned, name)
        _require(type(value) is bytes, "C0_CONTRACT_REFUSED")
        code = "C0_CONTRACT_REFUSED" if name == "document" else "C0_LIMIT_REFUSED"
        _require(len(value) <= 65536, code)
    return owned


def _annotations_snapshot(annotations):
    _bounded_list(annotations, MAX_ANNOTATIONS)
    owned, findings_used, tokens_used = [], 0, 0
    for ordinal, annotation in enumerate(annotations):
        _fields(annotation, {"ordinal", "findings"}, {"study", "image", "findings_complete", "normal_syntax"})
        _require(type(annotation["ordinal"]) is int and annotation["ordinal"] == ordinal, "C0_INPUT_TYPE_REFUSED")
        row = {"ordinal": ordinal}
        for key in ("study", "image", "findings_complete", "normal_syntax"):
            if key in annotation:
                row[key] = _nullable(annotation[key], str if key in {"study", "image"} else bool)
        source_findings = annotation["findings"]
        _require(type(source_findings) is list, "C0_INPUT_TYPE_REFUSED")
        row["findings"] = []
        for finding in source_findings:
            findings_used += 1
            _require(findings_used <= MAX_FINDINGS, "C0_LIMIT_REFUSED")
            _fields(finding, {"tokens"}, {"assertion", "evidence", "sentence"})
            item = {}
            for key in ("assertion", "evidence", "sentence"):
                if key in finding:
                    item[key] = _nullable(finding[key], bool if key == "assertion" else str)
            source_tokens = finding["tokens"]
            _require(type(source_tokens) is list, "C0_INPUT_TYPE_REFUSED")
            item["tokens"] = []
            for token in source_tokens:
                tokens_used += 1
                _require(tokens_used <= MAX_TOKENS, "C0_LIMIT_REFUSED")
                _fields(token, (), {"label", "category"})
                item["tokens"].append({key: _nullable(token[key], str)
                                       for key in ("label", "category") if key in token})
            row["findings"].append(item)
        owned.append(row)
    return owned


def _kernel_call(function, *args, **kwargs):
    try:
        return function(*args, **kwargs)
    except kernel.KernelError as error:
        reason = error.args[0] if len(error.args) == 1 and type(error.args[0]) is str else None
        raise SeparationPlanError(ERROR_MAP.get(reason, "C0_KERNEL_REFUSED")) from None


def _legacy_preflight(domain):
    rows = [{"StudyID": row.study, "ImageID": row.image, "PatientID": row.patient, "split": row.split}
            for row in domain.index]
    expected_rows = {row["StudyID"]: dict(row) for row in rows}
    expected_train = {row["StudyID"] for row in rows if row["split"] == "train"}
    expected_sealed = dict(Counter(row["split"] for row in rows if row["split"] != "train"))
    try:
        result = padchest_gr.validate_split_index(rows)
    except (padchest_gr.BindingError, padchest_gr.LeakageError):
        raise SeparationPlanError("C0_LINEAGE_REFUSED") from None
    code = "C0_LINEAGE_REFUSED"
    _require(type(result) is tuple and len(result) == 3, code)
    by_study, sealed, train = result
    _require(type(by_study) is dict and type(sealed) is dict and type(train) is set, code)
    _require(all(type(key) is str for key in by_study), code)
    _require(all(type(key) is str for key in sealed), code)
    _require(all(type(key) is str for key in train), code)
    for row in by_study.values():
        _require(type(row) is dict and len(row) == 4, code)
        _require(all(type(key) is str for key in row), code)
        _require(set(row) == {"StudyID", "ImageID", "PatientID", "split"}, code)
        _require(all(type(value) is str for value in row.values()), code)
    _require(all(type(value) is int and value > 0 for value in sealed.values()), code)
    _require(by_study == expected_rows and train == expected_train and sealed == expected_sealed, code)


class _PrivatePlan:
    def __repr__(self):
        return "<Private generated occurrence plan; non-authorizing>"


@dataclass(frozen=True, repr=False)
class AnnotationInventory(_PrivatePlan):
    ordinal: int
    study: str | None
    image: str | None
    findings_complete: bool | None
    disposition: str


@dataclass(frozen=True, repr=False)
class TrainingOccurrenceProjection(_PrivatePlan):
    master_ordinals: tuple[int, ...]
    annotation_ordinals: tuple[int, ...]
    finding_keys: tuple[tuple[int, int], ...]
    token_keys: tuple[tuple[int, int, int], ...]
    join_edges: tuple[tuple[int, int], ...]
    primary_released_e2l_occurrences: tuple[tuple[int, int, int], ...]
    whitelist_negative_occurrences: tuple[tuple[int, int, int], ...]


@dataclass(frozen=True, repr=False)
class GeneratedSeparationPlan(_PrivatePlan):
    domains: kernel.DomainCandidate
    annotations: tuple[AnnotationInventory, ...]
    findings: tuple[kernel.FindingRow, ...]
    tokens: tuple[kernel.TokenRow, ...]
    finding_diagnostics: tuple[tuple[str, int], ...]
    finding_reasons: tuple[str, ...]
    primary_released_e2l_occurrences: tuple[tuple[int, int, int], ...]
    whitelist_negative_occurrences: tuple[tuple[int, int, int], ...]
    master_join: tuple[tuple[int, str], ...]
    annotation_join: tuple[tuple[int, str], ...]
    join_edges: tuple[tuple[int, int], ...]
    selected_heads: tuple[str, ...]
    head_coverage: tuple[tuple[str, str], ...]
    master_assignments: tuple[tuple[int, str], ...]
    annotation_assignments: tuple[tuple[int, str], ...]
    finding_assignments: tuple[tuple[tuple[int, int], str], ...]
    token_assignments: tuple[tuple[tuple[int, int, int], str], ...]
    edge_assignments: tuple[tuple[tuple[int, int], str], ...]
    status: str
    withheld_reasons: tuple[str, ...]
    contract_binding: str
    training_projection: TrainingOccurrenceProjection | None
    accepted: bool = field(default=False, init=False)
    scientific_admission: bool = field(default=False, init=False)
    source_authenticated: bool = field(default=False, init=False)
    read_authorized: bool = field(default=False, init=False)
    upload_authorized: bool = field(default=False, init=False)
    authorizing_object_count: None = field(default=None, init=False)
    training_sources_ready: bool = field(default=False, init=False)
    real_input_acceptance: str = field(default="HELD", init=False)
    normal_route: str = field(default="UNBOUND_NO_SYNTAX_INFERENCE", init=False)
    primary_policy: str = field(default="tiered_negatives_v3", init=False)
    sensitivity_policy: str = field(default="whitelist_only", init=False)


def _assign_complete_roles(domain, annotation_ordinals, edges):
    masters = tuple((row.ordinal, "TRAIN" if row.canonical_split == "train" else "HELD_NONTRAINING")
                    for row in domain.rows)
    master_roles = dict(masters)
    annotation_roles = []
    for ordinal in annotation_ordinals:
        parents = tuple(master for master, annotation in edges if annotation == ordinal)
        _require(bool(parents) and all(parent in master_roles for parent in parents), "C0_LINEAGE_REFUSED")
        roles = {master_roles[parent] for parent in parents}
        _require(len(roles) == 1, "C0_LINEAGE_REFUSED")
        annotation_roles.append((ordinal, next(iter(roles))))
    annotation_roles = tuple(annotation_roles)
    known = dict(annotation_roles)
    _require(all(master in master_roles and annotation in known
                 and master_roles[master] == known[annotation] for master, annotation in edges), "C0_LINEAGE_REFUSED")
    return masters, annotation_roles


def _assignments(candidate):
    if candidate.complete:
        masters, annotations = _assign_complete_roles(candidate.domains,
            tuple(row.ordinal for row in candidate.findings.annotations), candidate.join_edges)
    else:
        masters = tuple((row.ordinal, "WITHHELD") for row in candidate.domains.rows)
        annotations = tuple((row.ordinal, "WITHHELD") for row in candidate.findings.annotations)
    roles = dict(annotations)
    findings = tuple(((row.annotation_ordinal, row.finding_ordinal), roles[row.annotation_ordinal])
                     for row in candidate.findings.findings)
    tokens = tuple(((row.annotation_ordinal, row.finding_ordinal, row.token_ordinal), roles[row.annotation_ordinal])
                   for row in candidate.findings.tokens)
    edges = tuple((edge, roles[edge[1]]) for edge in candidate.join_edges)
    return masters, annotations, findings, tokens, edges


def _projection(assignments, primary, whitelist):
    masters, annotations, findings, tokens, edges = assignments
    eligible = {ordinal for ordinal, role in annotations if role == "TRAIN"}
    return TrainingOccurrenceProjection(
        tuple(key for key, role in masters if role == "TRAIN"),
        tuple(key for key, role in annotations if role == "TRAIN"),
        tuple(key for key, role in findings if role == "TRAIN"),
        tuple(key for key, role in tokens if role == "TRAIN"),
        tuple(key for key, role in edges if role == "TRAIN"),
        tuple(key for key in primary if key[0] in eligible),
        tuple(key for key in whitelist if key[0] in eligible))


def _keys(annotations):
    findings, tokens = [], []
    for aid, annotation in enumerate(annotations):
        for fid, finding in enumerate(annotation["findings"]):
            findings.append((aid, fid))
            tokens.extend((aid, fid, tid) for tid in range(len(finding["tokens"])))
    return tuple(findings), tuple(tokens)


def _check_conservation(plan, records, annotations, candidate):
    code = "C0_CONSERVATION_REFUSED"
    masters = tuple(range(len(records)))
    annotation_keys = tuple(range(len(annotations)))
    finding_keys, token_keys = _keys(annotations)
    _require(plan.domains == candidate.domains, code)
    _require(tuple(row.ordinal for row in plan.domains.rows) == masters, code)
    _require(Counter(ordinal for row in plan.domains.relations for ordinal in row.ordinals) == Counter(masters), code)
    _require(Counter(ordinal for row in plan.domains.index for ordinal in row.ordinals) == Counter(masters), code)
    for row, source in zip(plan.domains.rows, records, strict=True):
        _require(row.fields == tuple(source.get(key) for key in IDENTITIES)
                 and row.present == tuple(key in source for key in IDENTITIES), code)
    relations, index_groups = {}, {}
    for ordinal, source in enumerate(records):
        values = tuple(source.get(key) for key in IDENTITIES)
        present = tuple(key in source for key in IDENTITIES)
        relations.setdefault((values, present), []).append(ordinal)
        key = (*values[:3], plan.domains.rows[ordinal].canonical_split)
        index_groups.setdefault(key, []).append(ordinal)
    _require(tuple((row.fields, row.present, row.ordinals) for row in plan.domains.relations)
             == tuple((values, present, tuple(ordinals)) for (values, present), ordinals in relations.items()), code)
    _require(tuple((row.study, row.image, row.patient, row.split, row.ordinals) for row in plan.domains.index)
             == tuple((*values, tuple(ordinals)) for values, ordinals in sorted(index_groups.items())), code)
    for index in plan.domains.index:
        _require(all(plan.domains.rows[ordinal].fields[:3] == (index.study, index.image, index.patient)
                     and plan.domains.rows[ordinal].canonical_split == index.split for ordinal in index.ordinals), code)
    _require(tuple(row.ordinal for row in plan.annotations) == annotation_keys, code)
    expected_annotations = tuple(AnnotationInventory(row.ordinal, row.study, row.image,
        row.findings_complete, row.disposition) for row in candidate.findings.annotations)
    _require(plan.annotations == expected_annotations, code)
    for row, source in zip(plan.annotations, annotations, strict=True):
        _require((row.study, row.image, row.findings_complete)
                 == (source.get("study"), source.get("image"), source.get("findings_complete")), code)
    _require(tuple((row.annotation_ordinal, row.finding_ordinal) for row in plan.findings) == finding_keys, code)
    _require(tuple((row.annotation_ordinal, row.finding_ordinal, row.token_ordinal) for row in plan.tokens) == token_keys, code)
    _require(plan.findings == candidate.findings.findings and plan.tokens == candidate.findings.tokens, code)
    for row in plan.findings:
        source = annotations[row.annotation_ordinal]["findings"][row.finding_ordinal]
        _require((row.assertion, row.evidence, row.sentence)
                 == (source.get("assertion"), source.get("evidence"), source.get("sentence")), code)
    for row in plan.tokens:
        source = annotations[row.annotation_ordinal]["findings"][row.finding_ordinal]["tokens"][row.token_ordinal]
        _require((row.label, row.category) == (source.get("label"), source.get("category")), code)
    # Independent Cartesian key matches; compare multisets while retaining A order.
    expected_edges = tuple((mid, aid) for mid, master in enumerate(records) for aid, annotation in enumerate(annotations)
        if type(annotation.get("study")) is str and bool(annotation["study"]) and not annotation["study"].isspace()
        and type(annotation.get("image")) is str and bool(annotation["image"]) and not annotation["image"].isspace()
        and (master.get("study"), master.get("image")) == (annotation["study"], annotation["image"]))
    _require(Counter(plan.join_edges) == Counter(expected_edges) and plan.join_edges == candidate.join_edges, code)
    _require(len(plan.join_edges) <= MAX_RECORDS * MAX_ANNOTATIONS, code)
    _require(plan.master_join == candidate.master_join and plan.annotation_join == candidate.annotation_join, code)
    _require(tuple(key for key, _ in plan.master_join) == masters
             and tuple(key for key, _ in plan.annotation_join) == annotation_keys, code)
    _require(plan.selected_heads == candidate.selected_heads and plan.head_coverage == candidate.head_coverage, code)
    _require(plan.finding_diagnostics == candidate.findings.diagnostics
             and plan.finding_reasons == candidate.findings.withheld_reasons, code)
    _require(plan.primary_released_e2l_occurrences == candidate.findings.primary_released_e2l_occurrences
             and plan.whitelist_negative_occurrences == candidate.findings.whitelist_negative_occurrences, code)
    for population in (plan.primary_released_e2l_occurrences, plan.whitelist_negative_occurrences):
        _require(len(population) == len(set(population)) and set(population) <= set(token_keys), code)
    assignments = _assignments(candidate)
    actual = (plan.master_assignments, plan.annotation_assignments, plan.finding_assignments,
              plan.token_assignments, plan.edge_assignments)
    _require(actual == assignments, code)
    for population, expected in zip(actual, (masters, annotation_keys, finding_keys, token_keys, plan.join_edges), strict=True):
        _require(tuple(key for key, _ in population) == expected, code)
    expected_projection = _projection(assignments, candidate.findings.primary_released_e2l_occurrences,
                                      candidate.findings.whitelist_negative_occurrences) if candidate.complete else None
    _require(plan.training_projection == expected_projection, code)
    _require(plan.status == ("PLANNED_NOT_ADMITTED" if candidate.complete else "WITHHELD_NOT_ADMITTED")
             and plan.withheld_reasons == candidate.withheld_reasons
             and plan.contract_binding == candidate.domains.contract_binding, code)


def plan_generated_separation(records, annotations, *, expected_origin, contract, validation_labels=None):
    """Recompute private occurrence assignments from bounded owned fixture inputs.

    Strict S1-S9 precedence; no I/O, saved-candidate input or operational grant.
    Python binding TypeError and unexpected internal exceptions propagate.
    """
    _require(type(expected_origin) is str and expected_origin == ORIGIN, "C0_MODE_REFUSED")
    _bounded_list(records, MAX_RECORDS, nonempty=True)
    _bounded_list(annotations, MAX_ANNOTATIONS)
    if validation_labels is not None:
        _require(type(validation_labels) is dict, "C0_INPUT_TYPE_REFUSED")
        _require(len(validation_labels) <= MAX_LABEL_PATIENTS, "C0_LIMIT_REFUSED")
    _require(type(contract) is kernel.ContractSpec, "C0_CONTRACT_REFUSED")
    owned_records = _records_snapshot(records)
    owned_labels = _labels_snapshot(validation_labels)
    owned_contract = _contract_snapshot(contract)
    domain = _kernel_call(kernel.project_domains, owned_records, expected_origin=ORIGIN,
                          contract=owned_contract, validation_labels=owned_labels)
    _require(domain.legacy_compatibility != "LEGACY_INDEX_CARDINALITY_UNSUPPORTED",
             "C0_LEGACY_INDEX_UNREPRESENTABLE")
    _require(domain.complete, "C0_DOMAIN_NOT_READY")
    _require(bool(domain.index), "C0_LINEAGE_REFUSED")
    _legacy_preflight(domain)
    owned_annotations = _annotations_snapshot(annotations)
    candidate = _kernel_call(kernel.reconcile_candidate, owned_records, owned_annotations,
                             expected_origin=ORIGIN, contract=owned_contract, validation_labels=owned_labels)
    _require(candidate.domains == domain, "C0_LINEAGE_REFUSED")
    assignments = _assignments(candidate)
    findings = candidate.findings
    projection = _projection(assignments, findings.primary_released_e2l_occurrences,
                             findings.whitelist_negative_occurrences) if candidate.complete else None
    result = GeneratedSeparationPlan(
        domains=domain,
        annotations=tuple(AnnotationInventory(row.ordinal, row.study, row.image, row.findings_complete,
            row.disposition) for row in findings.annotations),
        findings=findings.findings, tokens=findings.tokens,
        finding_diagnostics=findings.diagnostics, finding_reasons=findings.withheld_reasons,
        primary_released_e2l_occurrences=findings.primary_released_e2l_occurrences,
        whitelist_negative_occurrences=findings.whitelist_negative_occurrences,
        master_join=candidate.master_join, annotation_join=candidate.annotation_join,
        join_edges=candidate.join_edges, selected_heads=candidate.selected_heads, head_coverage=candidate.head_coverage,
        master_assignments=assignments[0], annotation_assignments=assignments[1],
        finding_assignments=assignments[2], token_assignments=assignments[3], edge_assignments=assignments[4],
        status="PLANNED_NOT_ADMITTED" if candidate.complete else "WITHHELD_NOT_ADMITTED",
        withheld_reasons=candidate.withheld_reasons, contract_binding=domain.contract_binding,
        training_projection=projection)
    _check_conservation(result, owned_records, owned_annotations, candidate)
    return result
