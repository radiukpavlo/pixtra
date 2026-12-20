"""Pure checks of existing S01 training-head support; no frozen-head publication."""
from __future__ import annotations

import re
from collections import Counter
from typing import Any

from cxr_audit.provenance.hashing import hash_ids, sha256_json

CORE = "Y_pcgr_core"
QC_FIELDS = ("qc_decode_ok", "qc_finite", "qc_nonconstant")


class HeadSupportError(PermissionError):
    """The source ledger, typed labels and original head-selection claims differ."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise HeadSupportError(message)


def verify_training_head_support(manifest: dict[str, Any], records: list[dict[str, Any]], labels,
                                 *, expected_policy: dict[str, Any]) -> dict[str, int]:
    """Verify original pre-S02 study counts, selection/order and exported Y.

    Categories are exact source taxonomy, including case. This does not infer
    category-to-registry exclusions, rederive the scientific core endpoint from
    B, authenticate original sources, grant admission or write a frozen head file.
    """
    import pyarrow as pa

    _require(isinstance(expected_policy, dict) and set(expected_policy) == {"min_positive_train_studies"}
             and type(expected_policy["min_positive_train_studies"]) is int
             and expected_policy["min_positive_train_studies"] > 0,
             "Training head policy must retain the positive integer source threshold")
    policy = manifest.get("head_selection_policy")
    _require(sha256_json(policy) == sha256_json(expected_policy)
             and manifest.get("head_selection_policy_sha256") == sha256_json(expected_policy),
             "Training head policy or its hash differs from the captured configuration")
    _require(isinstance(records, list) and records and type(manifest.get("included")) is int
             and len(records) == manifest["included"], "Training head source population differs")
    ids, studies, groups, technical = [], set(), [], []
    for record in records:
        _require(isinstance(record, dict) and isinstance(record.get("meta"), dict), "Training head source row is malformed")
        meta = record["meta"]
        sid, study = meta.get("sample_id"), meta.get("study_id")
        categories = record.get("source_label_groups")
        _require(meta.get("dataset") == "padchest_gr" and meta.get("split") == "train"
                 and isinstance(sid, str) and sid.startswith("padchest_gr/") and sid != "padchest_gr/"
                 and isinstance(study, str) and bool(study) and study not in studies
                 and all(type(meta.get(field)) is bool for field in QC_FIELDS),
                 "Training head source has invalid scope, QC or repeated studies")
        _require(isinstance(categories, list) and categories
                 and all(isinstance(value, str) and bool(value) for value in categories)
                 and categories == sorted(set(categories))
                 and ("Normal" not in categories or categories == ["Normal"]),
                 "Training head categories are repeated, noncanonical or mix Normal with another category")
        ids.append(sid)
        studies.add(study)
        groups.append(set(categories))
        technical.append(all(meta[field] for field in QC_FIELDS))
    _require(ids == sorted(set(ids)) and hash_ids(ids) == manifest.get("ordered_row_sha256")
             and manifest.get("ordered_row_hash_encoding") == "utf8_newline_join_no_trailing_newline",
             "Training head rows are not unique, ordered or hash-bound")
    # Count source membership once per original study, including technical-QC
    # blocked rows; later S02 exclusions never reselect heads or reduce support.
    counts = Counter(category for categories in groups for category in categories if category != "Normal")
    selected = sorted((category for category, count in counts.items()
                       if count >= expected_policy["min_positive_train_studies"]), key=lambda category: (-counts[category], category))
    slugs = ["Y_aux_" + re.sub(r"[^a-z0-9]+", "_", category.lower()).strip("_") for category in selected]
    _require(len(set(slugs)) == len(slugs) and all(slug != "Y_aux_" for slug in slugs),
             "Selected source categories have colliding or empty head slugs")
    heads = [CORE, *slugs]
    definitions = [{"id": CORE, "kind": "core", "reference_feature": "opacity_core", "source_category": None}]
    definitions += [{"id": slug, "kind": "auxiliary", "source_category": category,
                     "positive_train_studies": counts[category]} for category, slug in zip(selected, slugs, strict=True)]
    _require(manifest.get("heads_status") == "CANDIDATE_NOT_FROZEN" and manifest.get("head_order") == heads
             and sha256_json(manifest.get("head_definitions")) == sha256_json(definitions)
             and sha256_json(manifest.get("auxiliary_head_counts")) == sha256_json(dict(zip(slugs, (counts[g] for g in selected), strict=True))),
             "Training head selection, ordered definitions or support differ from the source studies")
    fields = [("sample_id", pa.string())]
    for head in heads:
        fields.extend(((head, pa.int8()), (head + "__state", pa.string())))
    _require(isinstance(labels, pa.Table) and labels.schema.equals(pa.schema(fields), check_metadata=True)
             and len(labels) == len(ids), "Training Y schema, head order, types or row count differ")
    rows = labels.to_pylist()
    _require([row["sample_id"] for row in rows] == ids, "Training Y rows differ from the exact source order")
    core_counts, core_positive = Counter(), 0
    for index, row in enumerate(rows):
        value, state = row[CORE], row[CORE + "__state"]
        if not technical[index]:
            _require(value is None and state == "QC_BLOCKED", "Training core Y contradicts technical QC")
        elif state == "OBSERVED":
            _require(type(value) is int and value in (0, 1), "Observed training core Y must be a binary integer")
        else:
            _require(value is None and state in {"CONFLICT", "UNCERTAIN"}, "Training core Y has an invalid unobserved state/value")
        core_counts[str(value)] += 1
        core_positive += int(state == "OBSERVED" and value == 1)
        for category, slug in zip(selected, slugs, strict=True):
            expected = int(category in groups[index]) if technical[index] else None
            expected_state = "OBSERVED" if technical[index] else "QC_BLOCKED"
            _require(row[slug] == expected and row[slug + "__state"] == expected_state,
                     "Auxiliary training Y or its state differs from exact study membership/QC")
    _require(sha256_json(manifest.get("core_label_counts")) == sha256_json(dict(core_counts)),
             "Training core label counts differ from observed positives and all bound Y values")
    return {"source_studies": len(studies), "selected_auxiliary_heads": len(selected),
            "core_observed_positive_studies": core_positive}
