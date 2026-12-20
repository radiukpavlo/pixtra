"""Workstation-only S01 train QC selection, panels and pending manual review.

The hash-ranked sample is reproducible and independent of findings. This is
computational triage, never adjudication or permission to open sealed sources.
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image, UnidentifiedImageError

from cxr_audit.config import load_yaml, repo_root
from cxr_audit.data.chexmask import DECODER_COMMIT, DECODER_FORMAT, decode_rle
from cxr_audit.data.padchest_gr import BindingError, verify_source
from cxr_audit.provenance.hashing import sha256_file, sha256_json
from cxr_audit.provenance.status import write_json_atomic

SEVERITIES = {
    "critical": ["decode_failure", "nonfinite_pixels", "identifier_mismatch", "annotation_frame_mismatch"],
    "high": ["mask_missing", "mask_qc_fail", "lung_area_fraction_lt_0.05", "lung_area_fraction_gt_0.70", "lung_asymmetry_gt_0.60"],
    "moderate": ["monochrome1_inverted", "letterbox_padding_gt_0.25", "view_AP", "view_AP_HORIZONTAL"],
    "informational": ["pixel_spacing_absent", "age_or_sex_unavailable"],
}
LEVELS = {"critical": 4, "high": 3, "moderate": 2, "informational": 1}
RANK_NAMESPACE = "cxr_audit.qc_panels/1"
TRIAGE_SCHEMA = pa.schema([
    ("sample_id", pa.string()), ("dataset", pa.string()), ("split", pa.string()),
    ("severity", pa.string()), ("severity_level", pa.int8()), ("reasons", pa.list_(pa.field("element", pa.string()))),
    ("unassessed", pa.list_(pa.field("element", pa.string()))), ("technical_qc_pass", pa.bool_()),
    ("random_selected", pa.bool_()), ("mandatory_selected", pa.bool_()), ("selected", pa.bool_()),
    ("selection_rank_sha256", pa.string()),
])
MANUAL_SCHEMA = pa.schema([
    *TRIAGE_SCHEMA, ("adjudication", pa.string()), ("panel_status", pa.string()),
    ("panel_path", pa.string()), ("panel_sha256", pa.string()), ("panel_receipt_sha256", pa.string()),
])


def load_qc_policy() -> dict[str, Any]:
    config = load_yaml(repo_root() / "configs/cohorts.yaml")
    try:
        panels, severity = config["qc_panels"], config["qc_severity"]
        count = panels["random_per_split_per_cohort"]
        if (type(count) is not int or count < 1 or panels["include_all_high_and_critical"] is not True
                or panels["adjudication_default"] != "pending_review" or severity != SEVERITIES):
            raise ValueError
    except (KeyError, TypeError, ValueError):
        raise BindingError("Unsupported or incomplete QC severity/panel configuration") from None
    return {"qc_panels": dict(panels), "qc_severity": {key: list(value) for key, value in severity.items()}}


def triage(meta: dict[str, Any], mask_qc: dict[str, Any] | None, *, excluded: str | None = None) -> dict[str, Any]:
    """Use only bound observations; missing metadata is not an observed failure."""
    if (meta.get("dataset") != "padchest_gr" or meta.get("split") != "train"
            or not isinstance(meta.get("sample_id"), str) or not meta["sample_id"]):
        raise BindingError("QC evidence currently permits only PadChest-GR training rows")
    reasons = []
    unassessed = ["monochrome1_inverted", "letterbox_padding_gt_0.25", "pixel_spacing_absent"]
    if excluded is not None:
        if excluded != "DECODE_FAILURE":
            raise BindingError("Unrecognized QC exclusion reason")
        reasons.append("decode_failure")
        unassessed.extend(["mask_geometry", "view", "age_or_sex_unavailable", "nonfinite_pixels"])
    else:
        if any(type(meta.get(key)) is not bool for key in ("qc_decode_ok", "qc_finite", "qc_nonconstant")):
            raise BindingError("QC image observations must be explicit booleans")
        if not meta["qc_decode_ok"]:
            raise BindingError("Decode failure must be recorded as an exclusion")
        if not meta["qc_finite"]:
            reasons.append("nonfinite_pixels")
        if mask_qc is None or type(mask_qc.get("passed")) is not bool:
            raise BindingError("Missing computational mask QC evidence")
        mask_reasons = mask_qc.get("reasons")
        if not isinstance(mask_reasons, list) or any(not isinstance(reason, str) for reason in mask_reasons):
            raise BindingError("Invalid computational mask QC reasons")
        if "MASK_MISSING" in mask_reasons:
            reasons.append("mask_missing")
        elif not mask_qc["passed"]:
            reasons.append("mask_qc_fail")
        for key, lower, upper in (("lung_area_fraction", 0.05, 0.70), ("lr_asymmetry", 0, 0.60)):
            value = mask_qc.get(key)
            if value is None:
                unassessed.append(key)
                continue
            if isinstance(value, bool) or not isinstance(value, (float, int)) or not np.isfinite(value) or not 0 <= value <= 1:
                raise BindingError("QC mask measurement must be a finite fraction")
            if key == "lung_area_fraction":
                if value < lower:
                    reasons.append("lung_area_fraction_lt_0.05")
                if value > upper:
                    reasons.append("lung_area_fraction_gt_0.70")
            elif value > upper:
                reasons.append("lung_asymmetry_gt_0.60")
        view = meta.get("projection")
        if view in {"AP", "AP_HORIZONTAL"}:
            reasons.append("view_" + view)
        elif view != "PA":
            unassessed.append("view")
        if meta.get("age_years") is None or meta.get("sex") is None:
            reasons.append("age_or_sex_unavailable")
    levels = [LEVELS[level] for level, codes in SEVERITIES.items() if set(codes).intersection(reasons)]
    level = max(levels, default=0)
    return {"sample_id": meta["sample_id"], "dataset": "padchest_gr", "split": "train",
            "severity": next((name for name, number in LEVELS.items() if number == level), "no_observed_flag"),
            "severity_level": level, "reasons": sorted(set(reasons)), "unassessed": sorted(set(unassessed)),
            "technical_qc_pass": False if excluded else all(meta[key] for key in ("qc_decode_ok", "qc_finite", "qc_nonconstant"))}


def select_panels(evidence: list[dict[str, Any]], policy: dict[str, Any]) -> list[dict[str, Any]]:
    """Hash-rank the complete training population, then union all high/critical."""
    ids = [row["sample_id"] for row in evidence]
    if len(ids) != len(set(ids)) or any(row["dataset"] != "padchest_gr" or row["split"] != "train" for row in evidence):
        raise BindingError("QC selection requires unique training identities")
    rows = [{**row, "selection_rank_sha256": sha256_json([RANK_NAMESPACE, row["dataset"], row["split"], row["sample_id"]])}
            for row in evidence]
    ranked = sorted(rows, key=lambda row: (row["selection_rank_sha256"], row["sample_id"]))
    selected = {row["sample_id"] for row in ranked[:policy["qc_panels"]["random_per_split_per_cohort"]]}
    return [{**row, "random_selected": row["sample_id"] in selected,
             "mandatory_selected": row["severity_level"] >= 3,
             "selected": row["sample_id"] in selected or row["severity_level"] >= 3}
            for row in sorted(rows, key=lambda row: row["sample_id"])]


def _visual_masks(raw: dict[str, str] | None, shape: tuple[int, int]) -> tuple[dict[str, np.ndarray], str]:
    """Decode low-Dice masks solely for display; never feed these into B or Y."""
    if raw is None:
        return {}, "missing"
    if (int(raw["Height"]), int(raw["Width"])) != shape:
        return {}, "dimension_mismatch_no_overlay"
    try:
        masks = {name: decode_rle(raw[column], *shape) for name, column in
                 (("left", "Left Lung"), ("right", "Right Lung"), ("heart", "Heart"))}
    except BindingError:
        return {}, "invalid_rle_no_overlay"
    return masks, "display_only_not_quality_approval"


def render_panel(job: dict[str, Any], selected: dict[str, Any], root: Path, target: Path) -> dict[str, Any]:
    """Render verified native pixels without resampling masks or inventing geometry."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle

    if (job["meta"].get("dataset") != "padchest_gr" or job["meta"].get("split") != "train"
            or selected.get("dataset") != "padchest_gr" or selected.get("split") != "train"
            or job["meta"].get("sample_id") != selected.get("sample_id")):
        raise BindingError("QC panel identity or training scope differs")
    path = verify_source(root, job["image_source"])
    image = None
    try:
        with Image.open(path) as im:
            if im.format != "PNG" or im.mode not in {"L", "I;16", "I;16B", "I"} or getattr(im, "n_frames", 1) != 1:
                raise BindingError("QC panel requires the bound native grayscale PNG")
            image = np.asarray(im).copy()
            vmax = 255 if im.mode == "L" else 65535
    except BindingError:
        raise
    except (UnidentifiedImageError, OSError):
        if job["excluded"] != "DECODE_FAILURE":
            raise BindingError("QC panel image no longer decodes") from None
    if job["excluded"] and image is not None:
        raise BindingError("QC excluded image changed decode status")
    meta = job["meta"]
    if image is not None and (image.shape != (meta["image_height"], meta["image_width"]) or not np.isfinite(image).all()):
        raise BindingError("QC panel image differs from its admitted native frame")
    masks, mask_status = _visual_masks(job["mask_row"], image.shape) if image is not None else ({}, "not_available")
    boxes = job["boxes"]
    fig = Figure(figsize=(20, 12), dpi=100, facecolor="white")
    FigureCanvasAgg(fig)
    ax = fig.add_axes((.04, .25, .43, .60))
    handles = []
    if image is None:
        ax.text(.5, .5, "DECODE_FAILURE\nNo pixels displayed", ha="center", va="center", transform=ax.transAxes)
        ax.set_axis_off()
    else:
        height, width = image.shape
        ax.imshow(image, cmap="gray", vmin=0, vmax=vmax, interpolation="nearest", extent=(0, width, height, 0))
        for name, color, style in (("left", "#0072B2", "solid"), ("right", "#E69F00", "dashed"), ("heart", "#CC79A7", "dotted")):
            if name in masks and masks[name].any():
                padded = np.pad(masks[name], 1).astype(float)
                ax.contour(np.arange(width + 2) - .5, np.arange(height + 2) - .5, padded,
                           levels=[.5], colors=[color], linestyles=[style], linewidths=1)
                handles.append(Line2D([], [], color=color, linestyle=style, label=name + " mask (display only)"))
        for box in boxes:
            x0, y0, x1, y1 = box
            if not all(np.isfinite(box)) or not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
                raise BindingError("QC reference box escapes its admitted native frame")
            ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor="#009E73", linewidth=1.2))
        if boxes:
            handles.append(Line2D([], [], color="#009E73", label="official reference box"))
        ax.set(xlim=(0, width), ylim=(height, 0), xlabel="Native x (pixel edges)", ylabel="Native y (pixel edges)")
        if handles:
            fig.legend(handles=handles, fontsize=8, loc="lower left", bbox_to_anchor=(.04, .12), ncols=2)
    features = sorted(key.removesuffix("__state") for key in job["registry_values"] if key.endswith("__state"))
    for index, feature in enumerate(features):
        row = job["registry_values"]
        value = row[feature + "__value"]
        shown = "null" if value is None else f"{value:.5g}" if isinstance(value, float) else str(value)
        fig.text(.50 + .25 * (index // 38), .86 - .0185 * (index % 38),
                 f"{feature}: {shown} | {row[feature + '__state']}", fontsize=8.2, family="monospace", va="top")
    if not features:
        fig.text(.50, .84, "Registry values unavailable: excluded before semantic extraction", fontsize=10)
    fig.text(.04, .96, "Local computational QC - pending_review (not radiologist adjudication)", fontsize=16)
    fig.text(.04, .925, f"PadChest-GR train | severity {selected['severity']} | sample {sha256_json(selected['sample_id'])[:16]}", fontsize=10)
    fig.text(.50, .88, "Registry values and missingness states (full precision in JSON)", fontsize=9)
    fig.text(.04, .18, f"View: {meta.get('projection', 'unavailable')} | "
             f"mask Dice: {job['registry_values'].get('mask_dice_rca_mean')}", fontsize=9)
    fig.text(.04, .895, "Flags: " + (", ".join(selected["reasons"]) or "none observed"), fontsize=9)
    fig.text(.04, .085, "Display: native PNG; linear grayscale [0, bit-depth maximum]; no inversion, clipping or local enhancement.", fontsize=9)
    fig.text(.04, .06, "Masks: " + mask_status + "; values/states and provenance also saved in the JSON receipt.", fontsize=9)
    fig.text(.04, .035, "Unassessed: " + ", ".join(selected["unassessed"]), fontsize=8)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() or target.with_suffix(".json").exists():
        raise BindingError("QC panel output already exists; manual evidence is preserved")
    fig.savefig(target, format="png", dpi=100)
    fig.clear()
    verify_source(root, job["image_source"])
    receipt = {"schema": "cxr_audit.qc_panel/1", "class": "restricted", "scope": "padchest_gr/train",
               "triage": selected, "image_source": job["image_source"], "mask_source": job["mask_source"],
               "source_refs": job["source_refs"], "registry_values": job["registry_values"],
               "native_official_boxes": boxes, "mask_display_status": mask_status,
               "decoder_commit": DECODER_COMMIT, "decoder_format": DECODER_FORMAT,
               "display": {"normalization": "linear native bit depth", "vmin": 0, "vmax": vmax if image is not None else None,
                           "inversion_applied": False, "mask_resampling": False, "native_pixel_edges": True},
               "panel_sha256": sha256_file(target), "adjudication": "pending_review"}
    write_json_atomic(target.with_suffix(".json"), receipt)
    return {"panel_status": "RENDERED", "panel_sha256": receipt["panel_sha256"],
            "panel_receipt_sha256": sha256_file(target.with_suffix(".json"))}


def write_qc_bundle(jobs: list[dict[str, Any]], *, root: Path, out: Path, policy: dict[str, Any], render: bool) -> dict[str, Any]:
    """Write all-row triage plus selected pending review; return aggregates only."""
    selected = select_panels([job["triage"] for job in jobs], policy)
    by_id = {job["meta"]["sample_id"]: job for job in jobs}
    if out.exists():
        raise BindingError("QC output already exists; manual evidence is preserved")
    out.mkdir()
    manual = []
    mask_sources = {sha256_json(job["mask_source"]): job["mask_source"] for job in jobs if job["mask_source"]}
    if render:
        for source in mask_sources.values():
            verify_source(root, source)
    for row in selected:
        if not row["selected"]:
            continue
        relative = "panels/" + sha256_json(row["sample_id"]) + ".png"
        entry = {**row, "adjudication": "pending_review", "panel_status": "PENDING_RENDER", "panel_path": relative,
                 "panel_sha256": None, "panel_receipt_sha256": None}
        if render:
            entry.update(render_panel(by_id[row["sample_id"]], row, root, out / relative))
        manual.append(entry)
    if render:
        for source in mask_sources.values():
            verify_source(root, source)
    for name, rows, schema in (("triage.parquet", selected, TRIAGE_SCHEMA), ("manual_review.parquet", manual, MANUAL_SCHEMA)):
        table = pa.Table.from_pylist(rows, schema=schema)
        pq.write_table(table, out / name)
        if not table.equals(pq.read_table(out / name), check_metadata=True):
            raise BindingError("QC ledger Parquet round trip failed")
    report = {"schema": "cxr_audit.qc_summary/1", "scope": "padchest_gr/train", "status": "COMPUTATIONAL_TRIAGE_ONLY",
              "population": len(selected), "selected": len(manual), "random_selected": sum(row["random_selected"] for row in selected),
              "mandatory_selected": sum(row["mandatory_selected"] for row in selected),
              "rendered": sum(row["panel_status"] == "RENDERED" for row in manual), "adjudicated": 0,
              "severity_counts": dict(Counter(row["severity"] for row in selected)),
              "reason_counts": dict(Counter(reason for row in selected for reason in row["reasons"])),
              "unassessed_counts": dict(Counter(reason for row in selected for reason in row["unassessed"])),
              "policy_sha256": sha256_json(policy), "selection": {"algorithm": "lowest_sha256_json_namespace_cohort_split_sample_id",
              "namespace": RANK_NAMESPACE, "tie_break": "sample_id", "sample_count": policy["qc_panels"]["random_per_split_per_cohort"]},
              "analysis_eligible": False, "sealed_partitions": "NOT_READ",
              "limitations": ["train_only", "manual_review_pending", "unbound_checks_unassessed",
                              "binding_mismatch_aborts_before_candidate_publication", "mask_asymmetry_reading_pending_A7"]}
    write_json_atomic(out / "summary.json", report)
    return report
