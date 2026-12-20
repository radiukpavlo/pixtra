"""Typed local mask receipts and aggregate quality diagnostics (SPEC 7.1/7.5)."""
from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np
import pyarrow as pa

from cxr_audit.data.chexmask import DECODER_COMMIT, DECODER_FORMAT
from cxr_audit.data.padchest_gr import BindingError


def mask_record_schema() -> pa.Schema:
    return pa.schema([
        ("sample_id", pa.string()), ("join_key", pa.string()), ("dataset", pa.string()), ("split", pa.string()),
        ("mask_available", pa.bool_()), ("dice_rca_mean", pa.float64()), ("mask_qc_pass", pa.bool_()),
        ("height", pa.int32()), ("width", pa.int32()), ("side_check", pa.string()),
        ("decode_sha256", pa.string()), ("source_sha256", pa.string()),
        ("decoder_commit", pa.string()), ("decoder_format", pa.string()),
        ("image_orientation_verified", pa.bool_()), ("geometry_qc_pass", pa.bool_()),
        ("technical_qc_pass", pa.bool_()), ("qc_reasons", pa.list_(pa.field("element", pa.string()))),
        ("opacity_core_state", pa.string()), ("opacity_core_value", pa.bool_()),
        ("observed_e3m_cells", pa.int32()),
    ])


def mask_receipt(record: dict[str, Any], row: dict[str, Any], lineage: dict[str, Any],
                 source: dict[str, Any] | None) -> dict[str, Any]:
    meta = record["meta"]
    if meta["dataset"] != "padchest_gr" or meta["split"] != "train":
        raise BindingError("Mask diagnostics are restricted to PadChest-GR train")
    mask = record.get("mask_record")
    qc = lineage["mask_available"]["mask_qc"]
    observed = sum(value == "E3M_MASK_GEOMETRY" and row[key.removesuffix("__evidence") + "__state"] == "OBSERVED"
                   for key, value in row.items() if key.endswith("__evidence"))
    if observed and not (row["mask_qc_pass"] and meta["qc_orientation_verified"] and qc["passed"]):
        raise BindingError("Observed E3M cells lack passing quality/orientation evidence")
    return {
        "sample_id": meta["sample_id"], "join_key": meta["image_id"], "dataset": meta["dataset"], "split": "train",
        "mask_available": mask is not None, "dice_rca_mean": row["mask_dice_rca_mean"],
        "mask_qc_pass": row["mask_qc_pass"], "height": mask["height"] if mask else None,
        "width": mask["width"] if mask else None, "side_check": mask["side_check"] if mask else "not_run",
        "decode_sha256": mask.get("decode_sha256") if mask else None,
        "source_sha256": source["sha256"] if source else None,
        "decoder_commit": DECODER_COMMIT if source else None, "decoder_format": DECODER_FORMAT if source else None,
        "image_orientation_verified": meta["qc_orientation_verified"], "geometry_qc_pass": bool(qc["passed"]),
        "technical_qc_pass": all(meta[k] for k in ("qc_decode_ok", "qc_finite", "qc_nonconstant")),
        "qc_reasons": list(qc["reasons"]), "opacity_core_state": row["opacity_core__state"],
        "opacity_core_value": row["opacity_core__value"], "observed_e3m_cells": observed,
    }


def _distribution(rows: list[dict[str, Any]]) -> dict[str, Any]:
    values = [r["dice_rca_mean"] for r in rows if r["dice_rca_mean"] is not None]
    if any(isinstance(v, bool) or not np.isfinite(v) or not 0 <= v <= 1 for v in values):
        raise BindingError("Mask diagnostic quality values must be finite fractions")
    quantiles = np.quantile(values, [0, .25, .5, .75, 1], method="linear").tolist() if values else [None] * 5
    return {"rows": len(rows), "with_quality": len(values), "missing_quality": len(rows) - len(values),
            "mean": float(np.mean(values)) if values else None,
            **dict(zip(("min", "q25", "median", "q75", "max"), quantiles, strict=True))}


def summarize_masks(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Describe all quality values, including failures; do not filter to passing masks."""
    ids = [r["sample_id"] for r in records]
    if ids != sorted(set(ids)) or any(r["dataset"] != "padchest_gr" or r["split"] != "train" for r in records):
        raise BindingError("Mask diagnostic rows must be unique, sorted and training-only")
    reasons = Counter(reason for r in records for reason in set(r["qc_reasons"]))
    states = sorted({r["opacity_core_state"] for r in records})
    return {
        "schema": "cxr_audit.mask_diagnostics/1", "scope": "padchest_gr_train_only",
        "status": "TRAIN_DIAGNOSTICS_ONLY", "analysis_eligible": False,
        "quantile_method": "linear", "by_cohort": {"padchest_gr": _distribution(records)},
        "by_opacity_core_state": {state: _distribution([r for r in records if r["opacity_core_state"] == state])
                                  for state in states},
        "by_observed_core_value": {str(value).lower(): _distribution([
            r for r in records if r["opacity_core_state"] == "OBSERVED" and r["opacity_core_value"] is value
        ]) for value in (False, True)},
        "mask_available": sum(r["mask_available"] for r in records),
        "dice_gate_pass": sum(r["mask_qc_pass"] for r in records),
        "geometry_gate_pass": sum(r["geometry_qc_pass"] for r in records),
        "technical_gate_pass": sum(r["technical_qc_pass"] for r in records),
        "observed_e3m_cells": sum(r["observed_e3m_cells"] for r in records),
        "qc_reason_counts": dict(sorted(reasons.items())),
        "excluded_decode_failures": "see_cohort_exclusions", "sealed_partitions": "NOT_READ",
    }
