"""Verify the frozen allocation rules before using the ported split algorithms."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256

import yaml

from cxr_audit.config import repo_root


@dataclass(frozen=True)
class SplitPolicy:
    validation_salt: str
    anchor_salt: str
    sha256: str


def load_split_policy() -> SplitPolicy:
    """Read once, bind those bytes, and reject unsupported changes without fallback.

    The algorithms implement the frozen rules below, not a free-form rule DSL.
    A changed scientific rule requires an amendment and corresponding implementation.
    The historical outer-fold rule is separately checked against saved v3 assignments.
    """
    try:
        raw = (repo_root() / "configs/splits.yaml").read_bytes()
        config = yaml.safe_load(raw.decode("utf-8"))
        cohort, anchors = config["padchest_gr"], config["anchors"]
        validation = cohort["validation_subroles"]
        expected_validation = {
            "hash_salt": "validation-v3|",
            "strata": ["positive", "negative", "indeterminate"],
            "rule": "sort by SHA256(salt + namespaced_patient_id) within stratum; even rank -> validation_select, odd -> validation_gate; singleton stratum -> select",
            "freeze_before_model_search": True,
        }
        expected_anchors = {
            "hash_salt": "anchor-v3|",
            "rule": "one study per patient: smallest SHA256(salt + patient_id + '|' + sample_id)",
            "partitions": ["train", "validation_gate"],
        }
        if (cohort["source_split"] != "official"
                or any(validation[k] != v or type(validation[k]) is not type(v) for k, v in expected_validation.items())
                or any(anchors[k] != v or type(anchors[k]) is not type(v) for k, v in expected_anchors.items())):
            raise ValueError
    except (OSError, UnicodeError, yaml.YAMLError, KeyError, TypeError, ValueError):
        raise ValueError("Split configuration is missing, invalid or differs from the implemented frozen rules") from None
    return SplitPolicy(validation["hash_salt"], anchors["hash_salt"], sha256(raw).hexdigest())
