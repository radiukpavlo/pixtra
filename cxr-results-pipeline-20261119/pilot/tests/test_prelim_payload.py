"""Synthetic round trip and load parity of the serialized transition payloads (G3 design R5 4.3, 4.4)."""
import sys
from pathlib import Path

import numpy as np
import pytest

PILOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PILOT))
from cxr_pilot import prelim_payload as PP
from cxr_pilot import transition as TR


def synthetic_fit(seed=7, n=60, k=12, l=4):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(n, k))
    A[:, 3] = 1.5                                     # a constant column: dropped by keep
    B = np.column_stack([A[:, 0] * 2 + rng.normal(size=n) * 0.1, (A[:, 1] > 0).astype(float),
                         A[:, 2] + 3, np.zeros(n)])
    M = np.ones((n, l), dtype=bool)
    M[:, 3] = False                                   # never observed: unfitted target
    M[::7, 0] = False
    groups = np.repeat(np.arange(n // 2), 2)
    is_bool = np.array([False, True, False, False])
    fit = TR.fit_ridge_nested(A, B, M, groups, is_bool, [0, 1e-6, 1e-4, 1e-2, 1e-1, 1, 10], 4, 5, 0.99, 128,
                              "prelim01-full-inner|")
    return fit, A


def test_round_trip_and_load_parity(tmp_path):
    fit, A = synthetic_fit()
    ids = [f"padchest_gr/i{j}.png" for j in range(len(A))]
    pl = PP.payload_from_fit(fit, targets=["t0", "t1", "t2", "t3"], a_dim=A.shape[1], cell="cnxt_grid",
                             fit_row_ids=ids, a_sha256="a" * 64)
    sha = PP.save_payload(tmp_path / "T_full.npz", pl)
    back = PP.load_payload(tmp_path / "T_full.npz", sha)
    assert set(back) == set(PP.FIELDS) and back["cell"] == "cnxt_grid" and back["a_dim"] == 12
    assert 3 not in back["keep"].tolist() and not back["fitted"][3]
    pred = PP.predict(back, A)
    assert np.isnan(pred[:, 3]).all()
    res = PP.load_parity(tmp_path / "T_full.npz", sha, fit, A, ids, ids)
    assert res["verdict"] == "PASS" and res["max_abs_diff"] <= 1e-12 and res["nan_pattern_equal"]
    saved = PP.SavedPrediction(fit.predict(A))
    assert PP.load_parity(tmp_path / "T_full.npz", sha, saved, A, ids, ids, tol=PP.P_RIDGE_PARITY_TOL)["verdict"] == "PASS"


def test_parity_failures(tmp_path):
    fit, A = synthetic_fit()
    ids = [f"s{j}" for j in range(len(A))]
    pl = PP.payload_from_fit(fit, targets=["a", "b", "c", "d"], a_dim=12, cell="rn50_gap", fit_row_ids=ids,
                             a_sha256="b" * 64)
    sha = PP.save_payload(tmp_path / "t_f0.npz", pl)
    assert PP.load_parity(tmp_path / "t_f0.npz", sha, fit, A, ids[::-1], ids)["verdict"] == "FAIL"     # row order
    shifted = PP.SavedPrediction(fit.predict(A) + 1e-6)
    assert PP.load_parity(tmp_path / "t_f0.npz", sha, shifted, A, ids, ids)["verdict"] == "FAIL"
    nanned = fit.predict(A)
    nanned[0, 0] = np.nan
    assert PP.load_parity(tmp_path / "t_f0.npz", sha, PP.SavedPrediction(nanned), A, ids, ids)["verdict"] == "FAIL"
    with pytest.raises(PP.PayloadError):
        PP.load_payload(tmp_path / "t_f0.npz", "0" * 64)
    with pytest.raises(PP.PayloadError):
        PP.predict(pl, A[:, :11])


def test_no_pickle_and_exact_fields(tmp_path):
    fit, _A = synthetic_fit()
    pl = PP.payload_from_fit(fit, targets=["a", "b", "c", "d"], a_dim=12, cell="x", fit_row_ids=["r"], a_sha256="c")
    np.savez(tmp_path / "extra.npz", **{f: np.asarray(v) for f, v in pl.items()}, extra=np.zeros(1))
    with pytest.raises(PP.PayloadError):
        PP.load_payload(tmp_path / "extra.npz")
    obj = {f: np.asarray(v) for f, v in pl.items()}
    obj["targets"] = np.asarray([{"x": 1}] * 4, dtype=object)
    np.savez(tmp_path / "pickled.npz", **obj)
    with pytest.raises(ValueError):
        PP.load_payload(tmp_path / "pickled.npz")


def test_m2_infinities_and_intended_nan_mask():
    """Codex review 130000Z M2: inf vs finite, opposite infinities, a nonfinite fitted target and an unintended NaN
    mask all FAIL; the intentional all-NaN unfitted column still PASSes."""
    assert PP.parity(np.array([np.inf]), np.array([1.0]), 1e-12)["verdict"] == "FAIL"
    assert PP.parity(np.array([1.0]), np.array([np.inf]), 1e-12)["verdict"] == "FAIL"
    assert PP.parity(np.array([np.inf]), np.array([-np.inf]), 1e-12)["verdict"] == "FAIL"
    assert PP.parity(np.array([np.inf]), np.array([np.inf]), 1e-12)["verdict"] == "FAIL"
    fitted = np.array([True, False])
    ok = np.array([[1.0, np.nan], [2.0, np.nan]])
    assert PP.parity(ok, ok.copy(), 1e-12, fitted=fitted)["verdict"] == "PASS"
    hole = ok.copy()
    hole[0, 0] = np.nan
    assert PP.parity(hole, hole.copy(), 1e-12, fitted=fitted)["verdict"] == "FAIL"      # fitted target not finite
    filled = np.array([[1.0, 0.0], [2.0, 0.0]])
    assert PP.parity(filled, filled.copy(), 1e-12, fitted=fitted)["verdict"] == "FAIL"  # unfitted column not NaN
    fit, _A = synthetic_fit()
    pl = PP.payload_from_fit(fit, targets=["a", "b", "c", "d"], a_dim=12, cell="x", fit_row_ids=["r"], a_sha256="c")
    for field, j in (("tgt_s", 0), ("tgt_mu", 0), ("c", 0)):
        bad = {**pl, field: pl[field].copy()}
        bad[field][j] = np.inf
        with pytest.raises(PP.PayloadError):
            PP.check_payload(bad)
    bad = {**pl, "tgt_s": pl["tgt_s"].copy()}
    bad["tgt_s"][0] = 0.0
    with pytest.raises(PP.PayloadError):
        PP.check_payload(bad)
