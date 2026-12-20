"""Synthetic, torch-free checks of the C0 entry s00_prelim_verify: image binding and containment (re-check 2 R1), named
label totals (R2), the pre-decode gate and the worker cap. The full rebuild is in test_prelim_rebuild.py."""
import importlib.util
import os
import sys
from pathlib import Path

import pandas as pd
import pytest


def _s00():
    spec = importlib.util.spec_from_file_location("s00_prelim_verify_t",
                                                  Path(__file__).resolve().parents[1] / "steps" / "s00_prelim_verify.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


S00 = _s00()


def ordered_hash(coh):
    from cxr_pilot.common import hash_ids
    return hash_ids(coh["sample_id"])


def _coh(ids=("a1.png", "b2.png", "c3.png")):
    return pd.DataFrame({"sample_id": [S00.SAMPLE_ID_PREFIX + i for i in ids], "image_id": list(ids)})


def test_image_binding_accepts_the_pilot_mapping_and_refuses_changes():
    coh = _coh()
    assert S00.image_binding_ok(coh["sample_id"].tolist(), coh["image_id"].tolist())
    for bad in ("../c3.png", "/data/x/c3.png", "sub/c3.png", "c3.PNG.txt", "b2.png", ".c3.png", ""):
        ids = coh["image_id"].tolist()
        ids[2] = bad
        assert not S00.image_binding_ok(coh["sample_id"].tolist(), ids), bad
    assert not S00.image_binding_ok([], [])
    assert not S00.image_binding_ok(coh["sample_id"].tolist(), coh["image_id"].tolist()[:2])


def test_pre_decode_gate_fails_on_any_refused_row(tmp_path):
    (tmp_path / "a1.png").write_bytes(b"x")
    (tmp_path / "b2.png").write_bytes(b"x")
    coh = _coh(("a1.png", "b2.png"))
    coh["split"], coh["patient_id"], coh["Y_pcgr_core"] = "train", ["p1", "p2"], [1, 0]
    coh["Y_comp_a"], coh["is_normal_study"], coh["Y_aux_x"] = [1, 0], [False, True], [1, 1]
    tracked = {"n_train_studies": 2, "n_train_patients": 2, "heads": ["Y_aux_x"], "core_positive": 1,
               "core_components": {"Y_comp_a": 1}, "normal_studies": 1, "aux_heads": {"X": 2},
               "ordered_id_sha256": ordered_hash(coh)}
    cfg = {"pilot01_inputs": {"n_rows": 2, "ordered_id_sha256": tracked["ordered_id_sha256"]}}
    heads = ["Y_pcgr_core", "Y_aux_x"]
    assert S00.all_ok(S00.pre_decode_gate(coh, heads, cfg, tracked, tmp_path))
    bad = coh.copy()
    bad.loc[1, "image_id"] = "../b2.png"
    g = S00.pre_decode_gate(bad, heads, cfg, tracked, tmp_path)
    assert not g["image_ids_bound_to_sample_ids"] and not g["image_paths_contained"]
    (tmp_path / "b2.png").unlink()
    g = S00.pre_decode_gate(coh, heads, cfg, tracked, tmp_path)
    assert g["image_ids_bound_to_sample_ids"] and not g["image_paths_contained"]
    assert not S00.all_ok(S00.pre_decode_gate(coh.assign(split=["train", "test"]), heads, cfg, tracked, tmp_path))


def test_worker_cap_is_enforced_by_the_cli(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["s00", "--config", "unused.yaml", "--workers", "5"])
    with pytest.raises(SystemExit) as e:
        S00.main()
    assert e.value.code == 2


def test_contained_png_refuses_a_symlink_escape(tmp_path):
    root, outside = tmp_path / "images", tmp_path / "sealed"
    root.mkdir()
    outside.mkdir()
    (outside / "v.png").write_bytes(b"x")
    try:
        os.symlink(outside / "v.png", root / "a1.png")
    except (OSError, NotImplementedError):
        pytest.skip("symlinks not available on this host")
    with pytest.raises(PermissionError):
        S00.contained_png(root, "a1.png")
    (root / "b2.png").write_bytes(b"y")
    assert S00.contained_png(root, "b2.png") == root / "b2.png"


def test_aux_totals_are_matched_by_head_name():
    coh = pd.DataFrame({"Y_pcgr_core": [1, 0, 1], "Y_comp_a": [1, 0, 0], "is_normal_study": [False, True, False],
                        "Y_aux_pleural_effusion": [1, 1, 0], "Y_aux_cardiomegaly": [0, 0, 1]})
    heads = ["Y_pcgr_core", "Y_aux_pleural_effusion", "Y_aux_cardiomegaly"]
    tracked = {"core_positive": 2, "core_components": {"Y_comp_a": 1}, "normal_studies": 1,
               "aux_heads": {"pleural effusion": 2, "Cardiomegaly": 1}}
    assert all(S00.label_totals_match(coh, heads, tracked).values())
    swapped = coh.rename(columns={"Y_aux_pleural_effusion": "Y_aux_cardiomegaly", "Y_aux_cardiomegaly": "Y_aux_pleural_effusion"})
    assert not S00.label_totals_match(swapped, heads, tracked)["aux_heads"]       # same sorted counts, wrong names
    assert not S00.label_totals_match(coh, heads, {**tracked, "aux_heads": {"pleural effusion": 2}})["aux_heads"]
    collide = {**tracked, "aux_heads": {"pleural effusion": 2, "Pleural-Effusion": 2, "Cardiomegaly": 1}}
    assert not S00.label_totals_match(coh, heads, collide)["aux_heads"]
