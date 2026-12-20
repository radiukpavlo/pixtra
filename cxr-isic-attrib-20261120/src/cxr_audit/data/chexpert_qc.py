"""Confirm S02 failures locally and seal the PI-approved S05 eligibility ledger. Never print row keys."""
from __future__ import annotations

import csv
import os
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import UnidentifiedImageError

from cxr_audit.data.canvas import CanvasQCError, decode_gray8, to_canvas
from cxr_audit.provenance.hashing import sha256_file
from cxr_audit.provenance.status import fsync_dir

POLICY = "confirmed_existing_input_qc_failures_excluded"
REASONS = {"multiframe", "non_grayscale_8bit", "non_single_channel", "nonfinite_intensity",
           "zero_percentile_span", "decode_failure"}


def confirm_failures(rows, failed, root: Path, out: Path, size: int):
    """Re-read every failed member. CRC/IO/unexplained errors propagate instead of becoming exclusions."""
    records = []
    for i in np.flatnonzero(failed):
        row = rows[i]
        with zipfile.ZipFile(root / row.zip_name) as archive:
            data = archive.read(row.member)  # outside decode catch: CRC/integrity errors must stop
        try:
            decoded = decode_gray8(data)
        except CanvasQCError as exc:
            reason = exc.reason
        except (UnidentifiedImageError, OSError):
            reason = "decode_failure"  # bytes are already in memory; Pillow failed to decode
        else:
            try:
                to_canvas(decoded, size)
            except CanvasQCError as exc:
                reason = exc.reason
            else:
                raise RuntimeError("a cached failure did not reproduce; debug before sealing S05 eligibility")
        if reason not in REASONS:
            raise RuntimeError("unknown input-QC reason")
        records.append({"row_id": int(i), "split": row.split, "key": row.key, "reason": reason})
    path, tmp = out / "exclusions.csv", out / ".exclusions.csv.tmp"
    with tmp.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["row_id", "split", "key", "reason"], lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
        fh.flush()
        os.fsync(fh.fileno())
    tmp.replace(path)
    fsync_dir(out)
    raw = Counter(r.split for r in rows)
    excluded = Counter(r["split"] for r in records)
    return {"policy": POLICY, "ledger": "exclusions.csv", "sha256": sha256_file(path),
            "confirmed": True, "excluded": {s: excluded[s] for s in ("train", "valid")},
            "eligible": {s: raw[s] - excluded[s] for s in ("train", "valid")},
            "reasons": dict(Counter(r["reason"] for r in records))}
