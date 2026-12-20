"""PadChest-GR training-split cohort, endpoint labels, patient-grouped folds, roles and anchors.

Firewall (PI decision 2026-09-28): the master table's `split` column is read first and every study whose
official split is not `train` is dropped before its findings, boxes, labels or pixels are touched.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .common import assert_train_only, rank_key


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


@dataclass
class Release:
    cohort: pd.DataFrame            # one row per train study (= image)
    findings: dict[str, list]       # sample_id -> list of finding dicts (positive findings and negative sentences)
    label_groups: dict[str, set]    # sample_id -> set of master-table label_group values
    sealed_counts: dict[str, int]   # number of studies per sealed split (counted from the split column only)


def load_release(cfg: dict) -> Release:
    p = cfg["paths"]
    mt = pd.read_csv(p["master_table"], dtype=str, keep_default_na=False)
    split_by_study = mt.groupby("StudyID")["split"].agg(lambda s: sorted(set(s)))
    if (split_by_study.map(len) != 1).any():
        raise RuntimeError("a study carries more than one split value")
    split_by_study = split_by_study.map(lambda s: s[0])
    sealed_counts = {k: int(v) for k, v in split_by_study[split_by_study != "train"].value_counts().items()}
    train_studies = set(split_by_study[split_by_study == "train"].index)
    mt = mt[mt["StudyID"].isin(train_studies)].copy()          # firewall: sealed rows dropped here
    assert_train_only(mt["split"])

    with open(p["release_json"], encoding="utf-8") as fh:
        release = json.load(fh)
    studies = [r for r in release if r["StudyID"] in train_studies]   # sealed studies never parsed further
    del release
    if len(studies) != len(train_studies):
        raise RuntimeError("train studies missing from the grounded-report JSON")

    proj = pd.read_csv(p["projection"], dtype=str, keep_default_na=False).set_index("ImageID")
    pre = cfg["cohort"]["sample_id_prefix"]
    first = mt.drop_duplicates("StudyID").set_index("StudyID")
    groups_by_study = mt.groupby("StudyID")["label_group"].agg(set).to_dict()
    rows, findings, groups = [], {}, {}
    for r in studies:
        sid = pre + r["ImageID"]
        m = first.loc[r["StudyID"]]
        pr = proj.loc[r["ImageID"]] if r["ImageID"] in proj.index else None
        projection = "UNKNOWN"
        if pr is not None and pr["MethodProjection"] == "Manual review of DICOM fields":
            projection = {"PA": "PA", "AP": "AP", "AP_horizontal": "AP_HORIZONTAL"}.get(pr["Projection"], "UNKNOWN")
        age = pd.to_numeric(m["PatientAge"], errors="coerce")
        rows.append({
            "sample_id": sid, "study_id": r["StudyID"], "image_id": r["ImageID"],
            "patient_id": "padchest_gr/" + m["PatientID"], "split": "train", "projection": projection,
            "projection_classifier": (pr["Projection"] if pr is not None else None),
            "age_years": float(age) if pd.notna(age) else np.nan,
            "sex": m["PatientSex_DICOM"] or None,
            "acquisition_year": int(m["Year"]) if str(m["Year"]).isdigit() else None,
        })
        findings[sid] = r["findings"]
        groups[sid] = set(groups_by_study[r["StudyID"]])
    cohort = pd.DataFrame(rows).sort_values("sample_id").reset_index(drop=True)
    assert_train_only(cohort["split"])
    return Release(cohort, findings, groups, sealed_counts)


def positive_findings(findings: list) -> list:
    return [f for f in findings if f.get("abnormal")]


def add_labels(rel: Release, cfg: dict) -> tuple[pd.DataFrame, list[str]]:
    """Y_pcgr_core (complete positive-inventory endpoint), its components and auxiliary head labels."""
    core = cfg["cohort"]["core_tokens"]
    normal = cfg["cohort"]["normal_label_group"]
    c = rel.cohort.copy()
    c["is_normal_study"] = [rel.label_groups[s] == {normal} for s in c["sample_id"]]
    for tok in core:
        c[f"Y_comp_{slug(tok)}"] = [int(any(tok in f["labels"] for f in positive_findings(rel.findings[s])))
                                    for s in c["sample_id"]]
    c["Y_pcgr_core"] = c[[f"Y_comp_{slug(t)}" for t in core]].max(axis=1).astype(int)
    c["Y_pcgr_core_narrow"] = c[[f"Y_comp_{slug(t)}" for t in core[:2]]].max(axis=1).astype(int)
    counts: dict[str, int] = {}
    for s in c["sample_id"]:
        for g in rel.label_groups[s]:
            if g != normal:
                counts[g] = counts.get(g, 0) + 1
    heads = sorted([g for g, n in counts.items() if n >= cfg["cohort"]["aux_min_positive_train_studies"]],
                   key=lambda g: (-counts[g], g))
    for g in heads:
        c[f"Y_aux_{slug(g)}"] = [int(g in rel.label_groups[s]) for s in c["sample_id"]]
    c.attrs["aux_head_counts"] = {g: counts[g] for g in heads}
    return c, [f"Y_aux_{slug(g)}" for g in heads]


def assign_folds(c: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Patient-grouped outer folds stratified by patient-level Y_pcgr_core; per-fold fit/select/gate roles.

    Deterministic: within each stratum patients are ordered by SHA-256 of salt + patient id and dealt
    round-robin (the allocation rule of SPECIFICATION.md 12.2 generalised to five folds).
    """
    fcfg = cfg["folds"]
    k = fcfg["n_outer"]
    pat = c.groupby("patient_id")["Y_pcgr_core"].max().rename("stratum").reset_index()
    pat["okey"] = [rank_key(fcfg["outer_salt"], p) for p in pat["patient_id"]]
    pat = pat.sort_values(["stratum", "okey", "patient_id"]).reset_index(drop=True)
    pat["outer_fold"] = pat.groupby("stratum").cumcount() % k
    for f in range(k):
        dev = pat[pat["outer_fold"] != f].copy()
        dev["rkey"] = [rank_key(fcfg["role_salt"], str(f), p) for p in dev["patient_id"]]
        dev = dev.sort_values(["stratum", "rkey", "patient_id"])
        rank = dev.groupby("stratum").cumcount() % fcfg["role_modulus"]
        role = np.where(rank.isin(fcfg["select_ranks"]), "select",
                        np.where(rank.isin(fcfg["gate_ranks"]), "gate", "fit"))
        rmap = dict(zip(dev["patient_id"], role))
        pat[f"role_f{f}"] = [rmap.get(p, "heldout") for p in pat["patient_id"]]
    out = c.merge(pat.drop(columns=["okey"]), on="patient_id", how="left")
    # one anchor study per patient (SPECIFICATION.md 11.1)
    out["anchor_key"] = [rank_key(fcfg["anchor_salt"], p, s) for p, s in zip(out["patient_id"], out["sample_id"])]
    out["is_anchor"] = out["anchor_key"] == out.groupby("patient_id")["anchor_key"].transform("min")
    return out.drop(columns=["anchor_key"]).sort_values("sample_id").reset_index(drop=True)


def fold_role(c: pd.DataFrame, fold: int) -> np.ndarray:
    return c[f"role_f{fold}"].to_numpy()


def fold_counts(c: pd.DataFrame, k: int) -> list[dict]:
    rows = []
    for f in range(k):
        for role in ("fit", "select", "gate", "heldout"):
            sub = c[c[f"role_f{f}"] == role]
            rows.append({"fold": f, "role": role, "studies": len(sub), "patients": sub["patient_id"].nunique(),
                         "core_positive_studies": int(sub["Y_pcgr_core"].sum())})
    return rows
