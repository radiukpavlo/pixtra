"""Synthetic checks of the C3r rule freeze (G3 design R5 section 4). Torch-free parts run here; the CPU parity
extraction and the full-fit admission need torch and skip without it. No real data."""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

PILOT = Path(__file__).resolve().parents[1]
REPO = PILOT.parent
sys.path[:0] = [str(PILOT / "tests"), str(PILOT / "steps"), str(PILOT), str(REPO / "src")]
import s16_prelim_rule_freeze as S16
import synthetic_c3r as SY

HAS_TORCH = importlib.util.find_spec("torch") is not None


def test_heldout_stack_and_d_cf():
    held = [np.array([1, 0, 0, 0], bool), np.array([0, 1, 1, 0], bool), np.array([0, 0, 0, 1], bool)]
    per = [np.full((4, 2), k, dtype=float) for k in range(3)]
    assert S16.heldout_stack(per, held)[:, 0].tolist() == [0, 1, 1, 2]
    d = S16.d_cf([np.array([0.7, 0.1, 0.9, 0.5])] * 3, [0.6, 0.95, 0.5], held)
    assert d.tolist() == [1, 0, 0, 1]
    with pytest.raises(S16.C3rStop):
        S16.heldout_stack(per, [np.ones(4, bool), np.zeros(4, bool), np.zeros(4, bool)] + [np.ones(4, bool)])


def test_choose_q_never_union_with_all_bands():
    ranked = ["box_union_fraction", "box_band_top_fraction", "box_band_middle_fraction", "box_band_bottom_fraction",
              "a", "b", "c", "d", "e", "f"]
    got = S16.choose_q(ranked, 8)
    assert len(got) == 8 and "box_band_bottom_fraction" not in got and "box_union_fraction" in got


def test_predicate_features_exclusions():
    from cxr_audit.stageio.contract import load_registry

    reg = load_registry()
    names = [f.name for f in reg.features]
    preds = S16.predicate_features(reg, [n for n in names if n != "cardiomegaly"], ["opacity_core", "consolidation"])
    reasons = {e["feature"]: e["reason"] for e in preds.excluded}
    assert reasons.get("cardiomegaly") == "NOT_IN_PILOT_B"
    assert "box_centroid_x" not in {f.name for f in preds.specs} and "box_centroid_y" not in {f.name for f in preds.specs}
    assert reasons.get("box_centroid_x") == reasons.get("box_centroid_y") == "CENTROID_NOT_A_PREDICATE"
    assert reasons.get("consolidation") == "D38_TAUTOLOGY"
    assert all(f.block in ("A", "B", "C") and f.rule_role.startswith("candidate") for f in preds.specs)


def test_parity_rows_and_verdict():
    ids = [f"s{i}" for i in range(50)]
    rows = S16.parity_rows("cnxt_grid", ids, {k: ids for k in range(5)}, set(ids))
    assert len(rows) == 32 and rows == S16.parity_rows("cnxt_grid", ids[::-1], {k: ids for k in range(5)}, set(ids))
    assert rows != S16.parity_rows("rn50_gap", ids, {k: ids for k in range(5)}, set(ids))
    with pytest.raises(S16.C3rStop):
        S16.parity_rows("cnxt_grid", ids[:20], {0: ids}, set(ids))
    a = np.ones((32, 4))
    lg = np.column_stack([np.linspace(-2, 2, 32), np.zeros(32)])
    assert S16.parity_verdict(a + 5e-4, a, lg, lg, 1.0, 0.5)["verdict"] == "PASS"
    assert S16.parity_verdict(a + 2e-3, a, lg, lg, 1.0, 0.5)["verdict"] == "FAIL"
    flipped = lg.copy()
    flipped[16, 0] = -flipped[16, 0] - 1
    assert S16.parity_verdict(a, a, flipped, lg, 1.0, 0.5)["verdict"] == "FAIL"


@pytest.fixture(scope="module")
def synth():
    return SY.make(n_patients=90, k=24)


def test_transitions_tk_parity_payloads(synth, tmp_path):
    d = synth
    ts0 = S16.fit_transitions(d["A_full"], d["A_folds"], d["V"], d["M"], d["is_bool"], d["patients"], d["outer_fold"],
                              d["roles"], SY.TCFG, None)
    P = {k: ts0.T_k[k].predict(d["A_folds"][k]) for k in range(5)}
    ts = S16.fit_transitions(d["A_full"], d["A_folds"], d["V"], d["M"], d["is_bool"], d["patients"], d["outer_fold"],
                             d["roles"], SY.TCFG, P)
    assert all(v["verdict"] == "PASS" for v in ts.tk_parity.values())
    bad = {**P, 2: P[2] + 1e-6}
    with pytest.raises(S16.C3rStop) as exc:
        S16.fit_transitions(d["A_full"], d["A_folds"], d["V"], d["M"], d["is_bool"], d["patients"], d["outer_fold"],
                            d["roles"], SY.TCFG, bad)
    assert exc.value.code == "TK_P_RIDGE_PARITY"
    a_sha = {"full": "f" * 64, **{f"fold{k}": str(k) * 64 for k in range(5)}}
    files, parity = S16.write_payloads(ts, tmp_path, targets=d["targets"], cell="cnxt_grid", A_full=d["A_full"],
                                       A_folds=d["A_folds"], a_sha=a_sha, ids=d["ids"], outer_fold=d["outer_fold"],
                                       roles=d["roles"], P_ridge=P)
    assert sorted(files) == sorted(["T_full", *[f"t_f{f}" for f in range(5)], *[f"T_k{k}" for k in range(5)]])
    assert all(v["verdict"] == "PASS" for v in parity.values())


def test_learn_freeze_and_frozen_file(synth, tmp_path):
    d = synth
    ts = S16.fit_transitions(d["A_full"], d["A_folds"], d["V"], d["M"], d["is_bool"], d["patients"], d["outer_fold"],
                             d["roles"], SY.TCFG, None)
    held = [d["roles"][k] == "heldout" for k in range(5)]
    bh = S16.heldout_stack([ts.T_k[k].predict(d["A_folds"][k]) for k in range(5)], held)
    dd = S16.d_cf([d["probs"][k][:, 0] for k in range(5)], [0.6] * 5, held)
    rules = yaml.safe_load((REPO / "configs/v4/rules.yaml").read_text(encoding="utf-8"))
    preds = S16.predicate_features(d["registry"], d["targets"], rules["tautology_exclusions"]["Y_pcgr_core"])
    learned = S16.learn(specs=preds.specs, targets=d["targets"], V=d["V"], M=d["M"], bhat_cf=bh, d=dd,
                        patients=d["patients"], sample_ids=d["ids"], outer_fold=d["outer_fold"],
                        mapped_final=ts.T.predict(d["A_full"]),
                        mapped_folds=[ts.t_f[f].predict(d["A_full"]) for f in range(5)], rules_cfg=rules,
                        registry_order=[f.name for f in d["registry"].features])
    assert 1 <= len(learned["predicate_features"]) <= 8
    assert learned["rulebook"]["rules"][-1].get("is_default", True)
    body = S16.frozen_body(cell="cnxt_grid", learned=learned, code={"commit": "a" * 40}, config={"q": 8}, inputs={},
                           admission={}, transitions={}, load_parity_sha256="b" * 64, full_train_bundle={"T_core": 1.0},
                           fold_bundles={}, cpu_parity={"status": "NOT_RUN"}, exclusions=preds.excluded,
                           tier_criteria=rules["certification"])
    assert body["validation_inputs_read"] == [] and body["schema"] == "prelim01.frozen_rules/1"
    sha = S16.write_frozen(tmp_path, "cnxt_grid", body)
    raw = (tmp_path / "PRELIM_FROZEN_RULES_cnxt_grid.json").read_bytes()
    assert raw.endswith(b"\n") and b"\r" not in raw and json.loads(raw)["cell"] == "cnxt_grid"
    assert (tmp_path / "PRELIM_FROZEN_RULES_cnxt_grid.json.sha256").read_text(encoding="ascii").split()[0] == sha
    assert "gate" not in json.dumps(sorted(_keys(body))).lower()


def _keys(obj):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield k
            yield from _keys(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _keys(v)


@pytest.mark.skipif(not HAS_TORCH, reason="CPU parity extraction needs torch")
def test_cpu_extract_needs_a_real_cell():                       # pragma: no cover - torch environments only
    assert callable(S16.cpu_extract)
