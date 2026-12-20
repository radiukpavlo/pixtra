"""Synthetic checks of the preliminary 2x2 run code (PI FINAL 20261118-1041); never cohort results."""
import hashlib
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cxr_pilot import prelim as P

WIDTHS = {"cnxt_grid": 512, "cnxt_gap": 768, "rn50_grid": 512, "rn50_gap": 2048}


def _form(backbone):
    from cxr_audit.config import load_v4
    return load_v4("models")["backbones"][backbone].get("execution_form")


def _bare_cell(cell_id, n_heads=3):
    from cxr_audit.models.factory import build_cell
    torch.manual_seed(0)
    return P.PrelimCell(build_cell(cell_id, n_heads, None, execution_form=_form(P.backbone_of(cell_id)))).eval()


def test_atomic_save_replaces_and_survives_a_failed_write(tmp_path, monkeypatch):
    f = tmp_path / "last.pt"
    P.atomic_torch_save({"v": torch.tensor([1.0])}, f)
    P.atomic_torch_save({"v": torch.tensor([2.0])}, f)
    assert torch.load(f, weights_only=True)["v"].item() == 2.0

    def torn(obj, fh):
        fh.write(b"partial")
        raise OSError("power cut")

    monkeypatch.setattr(P.torch, "save", torn)
    with pytest.raises(OSError):
        P.atomic_torch_save({"v": torch.tensor([3.0])}, f)
    monkeypatch.undo()
    assert torch.load(f, weights_only=True)["v"].item() == 2.0


@pytest.mark.parametrize("cell_id", sorted(WIDTHS))
def test_cell_widths_and_exact_grid_decomposition(cell_id):
    m = _bare_cell(cell_id)
    x = torch.rand(2, 3, 512, 512)
    with torch.no_grad():
        logits, a = m(x)
        assert a.shape == (2, WIDTHS[cell_id]) and logits.shape == (2, 3)
        fmap = m.feature_map(x)
        assert fmap.shape[-2:] == (16, 16)
        assert torch.allclose(m.logits_from_map(fmap), logits, atol=1e-5)
        if m.is_grid:
            ct = m.contributions_from_map(fmap)
            assert ct.shape == (2, 3, 4, 4)
            assert torch.allclose(ct.sum(dim=(-2, -1)) + m.cell.head.linear.bias, logits, atol=1e-4)
        else:
            with pytest.raises(TypeError):
                m.contributions_from_map(fmap)


def test_build_prelim_cell_loads_a_hash_verified_trunk(tmp_path):
    src = _bare_cell("rn50_grid")
    payload = {"schema": "cxr_audit.pretrained_trunk/1", "identity": {"fit_id": "synthetic"}, "backbone": "resnet50",
               "trunk": {k: v.clone() for k, v in src.cell.trunk.state_dict().items()}, "pre_head_norm": None,
               "execution_form": _form("resnet50")}
    f = tmp_path / "trunk.pt"
    torch.save(payload, f)
    digest = hashlib.sha256(f.read_bytes()).hexdigest()
    cfg = {"trunks": {"resnet50": {"path": str(f), "sha256": digest}}}
    m = P.build_prelim_cell(cfg, "rn50_grid", 3)
    for k, v in src.cell.trunk.state_dict().items():
        assert torch.equal(m.cell.trunk.state_dict()[k], v)
    from cxr_audit.models.backbones import WeightsHashMismatch
    cfg["trunks"]["resnet50"]["sha256"] = "0" * 64
    with pytest.raises(WeightsHashMismatch):
        P.build_prelim_cell(cfg, "rn50_grid", 3)


def test_randomisation_changes_head_then_last_stage_only():
    m = _bare_cell("cnxt_grid")
    before = {k: v.clone() for k, v in m.state_dict().items()}
    torch.manual_seed(1017)
    P.reinit_(m.cell.head)
    head_changed = [k for k in before if k.startswith("cell.head.") and not torch.equal(before[k], m.state_dict()[k])]
    trunk_changed = [k for k in before if k.startswith("cell.trunk.") and not torch.equal(before[k], m.state_dict()[k])]
    assert head_changed and not trunk_changed
    P.reinit_(P.last_stage(m))
    stage = [k for k in before if k.startswith("cell.trunk.features.7.")]
    assert any(not torch.equal(before[k], m.state_dict()[k]) for k in stage)
    early = [k for k in before if k.startswith("cell.trunk.features.0.")]
    assert all(torch.equal(before[k], m.state_dict()[k]) for k in early)


def test_stage_store_trusts_only_a_verified_receipt(tmp_path):
    import json

    import numpy as np
    ident = {"cell": "cnxt_grid", "fit": "0"}
    s = P.StageStore(tmp_path, ident)
    req = [tmp_path / "A.npy", tmp_path / "rows.npy"]
    P.atomic_save_npy(tmp_path / "A.npy", np.zeros((3, 2), dtype=np.float32))
    P.atomic_save_npy(tmp_path / "rows.npy", np.arange(3))
    assert not s.done("extract", req)                 # outputs without a receipt: a partial stage
    s.commit("extract", req)
    assert s.done("extract", req)
    assert not s.done("extract", [*req, tmp_path / "logits.npy"])   # the receipt lacks a required member
    (tmp_path / "A.npy").write_bytes(b"torn")         # a member changed after the receipt
    assert not s.done("extract", req)
    P.atomic_save_npy(tmp_path / "A.npy", np.zeros((3, 2), dtype=np.float32))
    assert s.done("extract", req)
    with pytest.raises(RuntimeError):
        P.StageStore(tmp_path, {"cell": "cnxt_grid", "fit": "1"}).done("extract", req)
    rec = json.loads(s.receipt("extract").read_text(encoding="utf-8"))
    for bad in ({**rec, "members": {}}, {**rec, "stage": "train"}, {k: v for k, v in rec.items() if k != "schema"},
                {**rec, "members": {"A.npy": rec["members"]["A.npy"]}}):
        P.atomic_write_json(s.receipt("extract"), bad)
        assert not s.done("extract", req)
    P.atomic_write_json(s.receipt("extract"), rec)
    assert s.done("extract", req)
    with pytest.raises(ValueError):
        s.done("extract", [])
    (tmp_path / "A.npy").unlink()
    assert not s.done("extract", req)


def test_atomic_npy_survives_a_failed_write(tmp_path, monkeypatch):
    import numpy as np
    f = tmp_path / "x.npy"
    P.atomic_save_npy(f, np.arange(3))

    def torn(fh, arr):
        fh.write(b"partial")
        raise OSError("power cut")

    monkeypatch.setattr(np, "save", torn)
    with pytest.raises(OSError):
        P.atomic_save_npy(f, np.arange(5))
    monkeypatch.undo()
    assert np.load(f).tolist() == [0, 1, 2]


def _s00():
    import importlib.util
    spec = importlib.util.spec_from_file_location("s00", Path(__file__).resolve().parents[1] / "steps" / "s00_prelim_verify.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_s00_heads_pin_rejects_reorder_drop_and_duplicate():
    s00 = _s00()
    aux = ["Y_aux_a", "Y_aux_b", "Y_aux_c"]
    assert s00.heads_match(["Y_pcgr_core", *aux], aux)
    assert not s00.heads_match(["Y_pcgr_core", "Y_aux_b", "Y_aux_a", "Y_aux_c"], aux)
    assert not s00.heads_match(["Y_pcgr_core", "Y_aux_a", "Y_aux_b"], aux)
    assert not s00.heads_match(["Y_pcgr_core", "Y_aux_a", "Y_aux_a", "Y_aux_c"], aux)
    assert not s00.heads_match([*aux, "Y_pcgr_core"], aux)


def test_s00_fold_structure_and_role_counts():
    import pandas as pd
    s00 = _s00()
    rows = []
    for k in range(5):
        for j in range(2):
            pid = f"p{k}{j}"
            roles = {f"role_f{f}": ("heldout" if f == k else "fit") for f in range(5)}
            rows.append({"patient_id": pid, **roles})
    coh = pd.DataFrame(rows)
    st = s00.fold_structure(coh)
    assert all(st.values())
    tracked = [{"fold": 0, "role": "heldout", "studies": 2, "patients": 2}, {"fold": 0, "role": "fit", "studies": 8, "patients": 8}]
    assert s00.role_counts_match(coh, tracked)
    assert not s00.role_counts_match(coh, [{"fold": 0, "role": "heldout", "studies": 3, "patients": 2}])
    coh.loc[0, "role_f1"] = "heldout"                  # patient p00 now held out in two folds
    assert not s00.fold_structure(coh)["heldout_disjoint"]


def test_s00_canvas_payload_detects_invalid_pixels():
    import numpy as np
    s00 = _s00()
    good = np.random.default_rng(0).random((5, 8, 8)).astype(np.float32)
    a = s00.canvas_payload(good, chunk=2)
    assert a["finite"] and a["in_unit_range"]
    bad = good.copy()
    bad[3, 1, 1] = np.nan
    b = s00.canvas_payload(bad, chunk=2)
    assert not b["finite"] and b["sha256"] != a["sha256"]
    big = good.copy()
    big[0, 0, 0] = 1.5
    assert not s00.canvas_payload(big)["in_unit_range"]


def test_s00_label_totals_against_tracked_counts():
    import pandas as pd
    s00 = _s00()
    coh = pd.DataFrame({"Y_pcgr_core": [1, 0, 1], "Y_comp_a": [1, 0, 0], "Y_comp_b": [0, 0, 1],
                        "is_normal_study": [False, True, False], "Y_aux_x": [1, 1, 0], "Y_aux_y": [0, 0, 1]})
    heads = ["Y_pcgr_core", "Y_aux_x", "Y_aux_y"]
    tracked = {"core_positive": 2, "core_components": {"Y_comp_a": 1, "Y_comp_b": 1}, "normal_studies": 1,
               "aux_heads": {"X": 2, "Y": 1}}
    assert all(s00.label_totals_match(coh, heads, tracked).values())
    coh.loc[1, "Y_aux_y"] = 1                          # one auxiliary label changed
    assert not s00.label_totals_match(coh, heads, tracked)["aux_heads"]
