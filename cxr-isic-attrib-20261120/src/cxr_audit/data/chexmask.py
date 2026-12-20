"""CheXmask training subset and validated native-frame RLE decoding (SPEC 7.5).

The format is an explicit verified binding. This module never imports pilot code
or executes a downloaded decoder. The 1-based, row-major contract is recorded in
the frozen pilot and upstream DataPostprocessing/utils.py at the pinned commit.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from cxr_audit.data.padchest_gr import BindingError, verify_source
from cxr_audit.semantics.geometry import MaskPolicy, load_mask_policy, orientation_check

DECODER_COMMIT = "8ae0c338caced10869f8be1860e320146c40d096"
DECODER_FORMAT = "one_based_row_major_rle"


def decode_rle(encoded: str, height: int, width: int) -> np.ndarray:
    """Reject malformed, overlapping or out-of-frame runs instead of clipping."""
    if type(height) is not int or type(width) is not int or height <= 0 or width <= 0:
        raise BindingError("Invalid native mask dimensions")
    if not isinstance(encoded, str):
        raise BindingError("Mask RLE must be text")
    tokens = encoded.split()
    if len(tokens) % 2 or any(not token.isascii() or not token.isdecimal() for token in tokens):
        raise BindingError("Malformed mask RLE")
    runs = [int(token) for token in tokens]
    previous_end = 0
    bounds = []
    for start, length in zip(runs[::2], runs[1::2], strict=True):
        lo, hi = start - 1, start - 1 + length
        if length <= 0 or lo < previous_end or hi > height * width:
            raise BindingError("Mask runs overlap, are unsorted, or escape the native frame")
        bounds.append((lo, hi))
        previous_end = hi
    result = np.zeros(height * width, dtype=bool)
    for lo, hi in bounds:
        result[lo:hi] = True
    return result.reshape(height, width)


def load_masks(*, root: Path, source: dict[str, Any], image_ids: set[str],
               decoder_binding: dict[str, Any], training_only: bool = False) -> dict[str, dict[str, str]]:
    """Hash the source, stream its CSV, retain only requested training identifiers."""
    if decoder_binding != {"commit": DECODER_COMMIT, "format": DECODER_FORMAT, "verified": True}:
        raise BindingError("CheXmask decoder convention is not verified")
    path = verify_source(root, source)
    fields = {"ImageID", "Dice RCA (Mean)", "Left Lung", "Right Lung", "Heart", "Height", "Width"}
    selected = {}
    previous_limit = csv.field_size_limit()
    try:
        csv.field_size_limit(max(previous_limit, 4 * 1024 * 1024))
        with path.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.reader(handle, strict=True)
            header = next(reader, None)
            if (not header or len(set(header)) != len(header)
                    or any(not name or name != name.strip() for name in header)
                    or not fields <= set(header)):
                raise BindingError("CheXmask source columns are missing, duplicated or ambiguous")
            positions = {name: header.index(name) for name in fields}
            for values in reader:
                if len(values) != len(header):
                    raise BindingError("CheXmask CSV row width differs from its header")
                key = values[positions["ImageID"]]
                if training_only and key not in image_ids:
                    raise BindingError("Training mask source contains a non-training image")
                if key in image_ids:
                    if key in selected:
                        raise BindingError("Duplicate CheXmask image join")
                    selected[key] = {name: values[index] for name, index in positions.items()}
    except BindingError:
        raise
    except (csv.Error, UnicodeError, OSError):
        raise BindingError("CheXmask CSV parsing, encoding or read failed") from None
    finally:
        csv.field_size_limit(previous_limit)
    return selected


def decode_masks(row: dict[str, str] | None, *, width: int, height: int,
                 orientation_verified: bool, policy: MaskPolicy | None = None) -> dict[str, Any] | None:
    """Keep failed quality/dimension/orientation gates explicit without resampling."""
    if row is None:
        return None
    try:
        dice = float(row["Dice RCA (Mean)"])
        h, w = int(row["Height"]), int(row["Width"])
    except (ValueError, TypeError) as exc:
        raise BindingError("Invalid CheXmask quality or dimensions") from exc
    if not math.isfinite(dice) or not 0 <= dice <= 1 or h <= 0 or w <= 0:
        raise BindingError("Invalid CheXmask quality or dimensions")
    record = {"join_key": row["ImageID"], "dice_rca_mean": dice, "height": h, "width": w,
              "decode_sha256": None, "side_check": "not_run", "qc_reason": None}
    if (h, w) != (height, width):
        return {**record, "qc_reason": "MASK_DIMENSION_MISMATCH"}
    policy = policy or load_mask_policy()
    if dice < policy.quality_threshold:
        return {**record, "qc_reason": "MASK_QC_FAIL"}
    masks = {name: decode_rle(row[column], h, w) for name, column in
             (("left", "Left Lung"), ("right", "Right Lung"), ("heart", "Heart"))}
    digest = hashlib.sha256(json.dumps([h, w], separators=(",", ":")).encode())
    for name in ("left", "right", "heart"):
        digest.update(masks[name].tobytes(order="C"))
    side = orientation_check(left_lung=masks["left"], right_lung=masks["right"], heart=masks["heart"])
    record.update(masks, decode_sha256=digest.hexdigest(),
                  side_check=side if orientation_verified else "failed",
                  qc_reason=None if orientation_verified and side == "passed" else "ORIENTATION_UNVERIFIED")
    return record
