"""Local-only S01 duplicate inventory; never a decision to remove a study."""
from __future__ import annotations

import hashlib
import re
import struct
from collections import defaultdict
from typing import Any

import numpy as np

PIXEL_HASH_ALGORITHM = "native_grayscale_u32le/1"


def native_pixel_sha256(pixels: np.ndarray) -> str:
    """Hash dimensions and native integer values, independent of PNG encoding.

    The domain separator, two little-endian uint64 dimensions and C-order
    little-endian uint32 samples define the bytes. No intensity normalization,
    resize, orientation correction or bit-depth scaling is performed.
    """
    a = np.asarray(pixels)
    if a.ndim != 2 or not a.size or a.dtype.kind not in "ui":
        raise ValueError("Duplicate hashing requires a nonempty native integer grayscale image")
    if a.min() < 0 or a.max() > 65535:
        raise ValueError("Duplicate hashing requires native PNG sample values in [0, 65535]")
    digest = hashlib.sha256(b"cxr-audit/native-grayscale-u32le/1\0")
    digest.update(struct.pack("<QQ", *a.shape))
    digest.update(np.asarray(a, dtype="<u4", order="C").tobytes(order="C"))
    return digest.hexdigest()


def training_duplicate_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Return counts only; callers persist row hashes in a restricted companion.

    A clean train inventory cannot certify across-partition/cohort controls.
    Duplicate groups are retained for disposition, never silently deduplicated.
    """
    seen = set()
    groups: dict[str, dict[str, list[dict[str, Any]]]] = {
        kind: defaultdict(list) for kind in ("exact_file_sha256", "decoded_pixel_sha256")
    }
    for row in records:
        if row.get("dataset") != "padchest_gr" or row.get("split") != "train":
            raise ValueError("Duplicate inventory is restricted to PadChest-GR train")
        for field in ("sample_id", "patient_id"):
            value = row.get(field)
            if not isinstance(value, str) or not value.startswith("padchest_gr/") or value == "padchest_gr/":
                raise ValueError("Duplicate inventory requires namespaced identifiers")
        if row["sample_id"] in seen:
            raise ValueError("Duplicate inventory repeats an image identifier")
        seen.add(row["sample_id"])
        decoded = row.get("decoded_pixel_sha256")
        if (row.get("decode_status") not in {"DECODED", "DECODE_FAILURE"}
                or (row["decode_status"] == "DECODED") != (decoded is not None)
                or row.get("pixel_hash_algorithm") != PIXEL_HASH_ALGORITHM):
            raise ValueError("Duplicate inventory has inconsistent decode/hash state")
        for kind in groups:
            value = row.get(kind)
            if value is None and kind == "decoded_pixel_sha256":
                continue
            if not isinstance(value, str) or re.fullmatch("[0-9a-f]{64}", value) is None:
                raise ValueError("Duplicate inventory lacks a verified SHA-256")
            groups[kind][value].append(row)
    counts = {}
    for kind, index in groups.items():
        duplicates = [members for members in index.values() if len(members) > 1]
        counts[kind.removesuffix("_sha256")] = {
            "groups": len(duplicates), "rows_in_duplicate_groups": sum(map(len, duplicates)),
            "cross_patient_groups": sum(len({r["patient_id"] for r in members}) > 1 for members in duplicates),
        }
    return {
        "schema": "cxr_audit.training_duplicate_inventory/1", "scope": "padchest_gr_train_only",
        "rows": len(records), "decoded_rows": sum(r["decode_status"] == "DECODED" for r in records),
        "pixel_hash_algorithm": PIXEL_HASH_ALGORITHM, "counts": counts,
        "status": "REQUIRES_DISPOSITION" if any(c["groups"] for c in counts.values()) else "NO_TRAIN_DUPLICATES",
        "across_partitions_and_cohorts": "NOT_CHECKED_SEALED", "analysis_eligible": False,
        "rows_removed": 0,
    }
