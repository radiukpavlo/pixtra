#!/usr/bin/env python3
"""Step 1 (CPU): train-split cohort, labels, folds and roles, CheXmask join, reference table B.

    docker compose run --rm -e CUDA_VISIBLE_DEVICES= cxr python pilot/steps/s01_build_cohort.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from cxr_pilot import chexmask, cohort as C, imaging, semantics as S  # noqa: E402
from cxr_pilot.common import (assert_train_only, ensure_dirs, get_logger, hash_ids, load_config,  # noqa: E402
                              sha256_file, write_json, write_manifest)


def main() -> None:
    cfg = load_config(sys.argv[1] if len(sys.argv) > 1 else None)
    p = ensure_dirs(cfg)
    art = p["artifacts"] / "cohort"
    art.mkdir(parents=True, exist_ok=True)
    log = get_logger("s01", art / "s01.log")

    rel = C.load_release(cfg)
    log.info("train studies: %d; sealed split counts (never processed): %s", len(rel.cohort), rel.sealed_counts)
    coh, heads = C.add_labels(rel, cfg)
    aux_counts = dict(coh.attrs["aux_head_counts"])
    log.info("core-positive train studies: %d; aux heads (%d): %s", int(coh["Y_pcgr_core"].sum()), len(heads),
             aux_counts)

    hdr = [imaging.png_header(p["images"] / img) for img in coh["image_id"]]
    coh = pd.concat([coh, pd.DataFrame(hdr)], axis=1)
    if (coh["png_mode"] != "I;16").any():
        log.warning("non-16-bit PNG modes: %s", coh["png_mode"].value_counts().to_dict())
    coh = C.assign_folds(coh, cfg)
    assert_train_only(coh["split"])
    counts = C.fold_counts(coh, cfg["folds"]["n_outer"])
    for row in counts:
        log.info("fold %(fold)d %(role)-7s studies=%(studies)4d patients=%(patients)4d core+=%(core_positive_studies)3d", row)

    mask_parquet = p["cache"] / "chexmask_padchest_train.parquet"
    cm = chexmask.extract_subset(p["chexmask_csv"], set(coh["image_id"]), mask_parquet, log)
    log.info("CheXmask records for train images: %d of %d", len(cm), len(coh))

    reg = S.load_registry(p["registry"])
    B, mmeta = S.build_B(rel, coh, cfg, reg, str(mask_parquet), workers=8, log=log)
    coh = coh.merge(mmeta, on="sample_id", how="left")
    if not (B["sample_id"].tolist() == coh["sample_id"].tolist()):
        raise RuntimeError("row alignment of B and the cohort table failed")

    coh.to_parquet(art / "Y_cohort_padchest_gr_train.parquet", index=False)
    B.to_parquet(art / "B_padchest_gr_train.parquet", index=False)
    summary = {
        "n_train_studies": len(coh), "n_train_patients": int(coh["patient_id"].nunique()),
        "sealed_split_study_counts": rel.sealed_counts,
        "core_positive": int(coh["Y_pcgr_core"].sum()),
        "core_components": {c: int(coh[c].sum()) for c in coh.columns if c.startswith("Y_comp_")},
        "normal_studies": int(coh["is_normal_study"].sum()),
        "aux_heads": aux_counts,
        "projection": coh["projection"].value_counts().to_dict(),
        "sex": coh["sex"].value_counts(dropna=False).astype(int).to_dict(),
        "age_median": float(coh["age_years"].median()), "age_iqr": [float(coh["age_years"].quantile(.25)),
                                                                     float(coh["age_years"].quantile(.75))],
        "mask": {"available": int(coh["mask_available"].sum()), "qc_pass": int(coh["mask_qc_pass"].sum()),
                 "orientation_verified": int(coh["qc_orientation_verified"].sum()),
                 "block_reasons": coh["mask_block_reason"].value_counts(dropna=False).astype(int).to_dict()},
        "fold_counts": counts,
        "features": S.state_summary(B, reg),
        "ordered_id_sha256": hash_ids(coh["sample_id"]),
        "heads": heads,
    }
    write_json(p["results"] / "cohort_summary.json", summary)
    write_json(art / "heads.json", {"heads": ["Y_pcgr_core"] + heads, "counts": aux_counts})
    write_manifest(art / "MANIFEST.s01.json", cfg, "s01_build_cohort",
                   inputs={k: sha256_file(p[k]) for k in ("release_json", "master_table", "projection", "registry")},
                   outputs={f.name: sha256_file(f) for f in art.glob("*.parquet")},
                   extra={"ordered_id_sha256": summary["ordered_id_sha256"]})
    log.info("done")


if __name__ == "__main__":
    main()
