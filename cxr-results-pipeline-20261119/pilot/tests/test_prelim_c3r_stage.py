"""End-to-end synthetic C3r through ``prelim_g3_stage.run_c3r`` (G3 design R5 4.1-4.6): command file, admission,
s16 freeze, CPU parity with a mocked torch extraction, and the frozen output admitted by the C4 validator
(``validate_frozen``). The s03 admission objects are stubbed; no real data, no torch, no GPU."""
import hashlib
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import yaml

PILOT = Path(__file__).resolve().parents[1]
REPO = PILOT.parent
sys.path[:0] = [str(PILOT / "tests"), str(PILOT / "steps"), str(PILOT), str(REPO / "src")]
import synthetic_c3r as SY
from cxr_pilot import prelim_admit as PA
from cxr_pilot import prelim_g3_stage as G

CELL = "cnxt_grid"
COMMIT = "a" * 40
MAIN = "b" * 40
SEAL_COMMIT = "c" * 40
CAL = {"temperatures": {"Y_pcgr_core": 1.1, "Y_aux_a": 1.0, "Y_aux_b": 0.9}, "t_model": 0.55, "fit_on": "select"}


def _sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _pinned(p: Path, text: str) -> dict:
    p.write_bytes(text.encode("ascii"))
    return {"path": str(p), "sha256": _sha(p)}


@pytest.fixture(scope="module")
def world_data():
    d = SY.make_pilot(n_rows=120, k=16)
    from cxr_pilot import semantics as PS
    from cxr_pilot import transition as TR

    s05 = G.load_step("s05_transition")
    _targets, V, M, is_bool = s05.numeric_projection(d["B"], PS.load_registry(d["registry_path"]))
    tc = SY.TCFG
    P = {}
    for f in range(5):
        fit = d["roles"][f] == "fit"
        A = d["A_folds"][f]
        rf = TR.fit_ridge_nested(A[fit], V[fit], M[fit], d["patients"][fit], is_bool, tc["lambda_grid"], tc["n_inner"],
                                 tc["min_observed_fit_rows"], tc["pca_variance"], tc["pca_cap"], f"pilot01-inner|{f}|",
                                 A_all=A)
        P[f] = rf.predict(A)
    return d, P


def build_world(tmp: Path, monkeypatch, world_data, *, fail_model=None, review="APPROVE", head=COMMIT,
                admitted=True, seal_error=False, canvas=4, seal_reason="ADMITTED", seal_digest=None):
    d, P = world_data
    n = len(d["ids"])
    c = tmp / "artifacts" / CELL
    (c / "cohort").mkdir(parents=True)
    d["coh"].to_parquet(c / "cohort" / "Y_cohort_padchest_gr_train.parquet", index=False)
    d["B"].to_parquet(c / "cohort" / "B_padchest_gr_train.parquet", index=False)
    models = {"full": (d["A_full"], d["logits"]["full"], d["probs"]["full"]),
              **{f"fold{f}": (d["A_folds"][f], d["logits"][f], d["probs"][f]) for f in range(5)}}
    for name, (A, lg, pr) in models.items():
        md = c / name
        md.mkdir()
        for fn, arr in (("rows.npy", np.arange(n)), ("A.npy", A), ("logits.npy", lg), ("probs.npy", pr)):
            np.save(md / fn, arr)
        (md / "calibration.json").write_text(json.dumps(CAL), encoding="ascii")
        if name != "full":
            (md / "transition").mkdir()
            np.save(md / "transition" / "P_ridge.npy", P[int(name[4:])])
        ck = tmp / "ckpt" / CELL / name
        ck.mkdir(parents=True)
        (ck / "best.pt").write_bytes(f"synthetic weights {name}".encode())
    cache = tmp / "cache"
    cache.mkdir()
    mm = np.lib.format.open_memmap(cache / "canvas_512.npy", mode="w+", dtype=np.float32, shape=(n, canvas, canvas))
    mm.flush()
    if getattr(mm, "_mmap", None) is not None:                 # Windows: release the file
        mm._mmap.close()
    del mm
    d["coh"][["sample_id"]].assign(qc_decode_ok=True).to_parquet(cache / "canvas_512_index.parquet", index=False)
    for sub in ("vsel", "out"):
        (tmp / sub).mkdir()
    s03 = tmp / "prelim01.yaml"
    trunks = yaml.safe_load((PILOT / "configs/prelim01.yaml").read_text(encoding="utf-8"))["trunks"]
    (c / "C3_CELL_SEAL.json").write_text('{"schema": "synthetic"}', encoding="ascii")
    s03.write_text(yaml.safe_dump({"paths": {"registry": str(d["registry_path"])}, "transition": SY.TCFG,
                                   "trunks": trunks}),
                   encoding="utf-8")
    hashed = [{"role": r, **_pinned(tmp / f"{r}.txt", f"synthetic {r}\n")} for r in G.C3R_ROLES]
    cmd = {"schema": G.C3R_SCHEMA, "cell": CELL, "code_commit": COMMIT,
           "amendment": {"main_commit": MAIN, "row": _pinned(tmp / "row.md", "| row |\n"),
                         "review": _pinned(tmp / "review.md", f"# Review of {MAIN}\nVerdict: {review}.\n")},
           "hashed_inputs": hashed, "s03_config": {"path": str(s03), "sha256": _sha(s03)},
           "rules_yaml_sha256": _sha(REPO / "configs/v4/rules.yaml"),
           "paths": {"artifacts": str(tmp / "artifacts"), "ckpt": str(tmp / "ckpt"), "cache": str(cache),
                     "vsel": str(tmp / "vsel"), "out": str(tmp / "out")},
           "cpu_parity": True, "seal_commit": SEAL_COMMIT, "c3_launch_record_sha256": "9" * 64,
           "c3_seal_sha256": seal_digest or _sha(c / "C3_CELL_SEAL.json")}
    cmd_path = tmp / "c3r_command.json"
    cmd_path.write_text(json.dumps(cmd), encoding="utf-8")

    def check_seal_at(ctx, cell, seal_commit, repo, **kw):
        assert seal_commit == SEAL_COMMIT
        if seal_error:
            raise PA.AdmissionError("NO_SEAL", "synthetic")
        coh_dir = c / "cohort"
        return {"cell": cell, "admitted": True, "reason": seal_reason,
                "folds": {k: {"admitted": True, "reason": "ADMITTED", "receipt_sha256": str(k) * 64} for k in range(5)},
                "cohort_copies_sha256": {"cohort_Y": _sha(coh_dir / "Y_cohort_padchest_gr_train.parquet"),
                                         "cohort_B": _sha(coh_dir / "B_padchest_gr_train.parquet"),
                                         "heads_json": "7" * 64}}

    monkeypatch.setattr(PA, "build_context", lambda path: types.SimpleNamespace())
    monkeypatch.setattr(G, "check_seal_at", check_seal_at)
    monkeypatch.setattr(G, "admit_full", lambda ctx, cell: (admitted, {"n_epochs": 7}))
    # CPU parity: the torch extraction is replaced by the GPU rows themselves (one model optionally perturbed)
    s16 = G.load_step("s16_prelim_rule_freeze")

    def cpu_extract(cfg, cell, n_heads, ckpt, npy, rows, n_rows):
        A, lg, _p = models[Path(ckpt).parent.name]
        a = np.asarray(A, dtype=np.float64)[rows] + (1.0 if Path(ckpt).parent.name == fail_model else 0.0)
        return np.asarray(lg, dtype=np.float64)[rows], a

    monkeypatch.setattr(s16, "cpu_extract", cpu_extract)
    real_load = G.load_step
    monkeypatch.setattr(G, "load_step", lambda name: s16 if name == "s16_prelim_rule_freeze" else real_load(name))
    fake_torch = types.SimpleNamespace(__version__="0.0+synthetic", get_num_threads=lambda: 4,
                                       are_deterministic_algorithms_enabled=lambda: True)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setenv("CXR_IMAGE_ID", G.IMAGE_ID)

    def probe(repo):
        return head, ""

    return cmd_path, tmp / "out", probe


@pytest.mark.parametrize("fail_model", [None, "fold3"])
def test_run_c3r_end_to_end_admitted_by_c4_validator(tmp_path, monkeypatch, world_data, fail_model):
    cmd_path, out, probe = build_world(tmp_path, monkeypatch, world_data, fail_model=fail_model, canvas=512)
    receipt = G.run_c3r(cmd_path, code_probe=probe)
    want = {"full": "PASS", **{f"fold{f}": "PASS" for f in range(5)}}
    if fail_model:
        want[fail_model] = "FAIL"                              # a FAIL does not stop the freeze (R5 4.6)
    assert receipt["cpu_parity"] == want
    frozen = out / f"PRELIM_FROZEN_RULES_{CELL}.json"
    sha, body = G.validate_frozen({"path": str(frozen), "sha256": receipt["frozen_rules_sha256"]}, CELL)
    assert sha == receipt["frozen_rules_sha256"] and body["validation_inputs_read"] == []
    assert body["full_train_bundle"]["n_epochs"] == 7 and body["admission"]["amendment"]["main_commit"] == MAIN
    assert {e["feature"]: e["reason"] for e in body["exclusions_audit"]}.get("box_centroid_x") == \
        "CENTROID_NOT_A_PREDICATE"
    names = {p.name for p in out.iterdir()}
    assert {"T_full.npz", "load_parity.json", "cpu_parity.json", "cpu_parity_fixture.npz", "calibration_full.json",
            "anchors.npy", "folds.npy", "C3R_RECEIPT.json", frozen.name, frozen.name + ".sha256"} <= names
    with np.load(out / "cpu_parity_fixture.npz", allow_pickle=False) as z:
        assert z["sample_ids"].shape == (32,) and {"a_cpu_full", "a_gpu_3", "logits_cpu_4", "logits_gpu_4"} <= set(z.files)
    listing = G.g3_listing(out)                         # the C3R_INVENTORY line s16 prints for the launcher
    assert {e["name"] for e in listing} == G.g3_inventory(CELL)
    assert next(e for e in listing if e["name"] == frozen.name)["sha256"] == receipt["frozen_rules_sha256"]


@pytest.mark.parametrize(("kw", "code"), [
    ({"review": "CHANGES_REQUIRED"}, "AMENDMENT_NOT_APPROVED"),
    ({"head": "f" * 40}, "CODE_IDENTITY"),
    ({"admitted": False}, "FULL_FIT_NOT_ADMITTED"),
    ({"seal_error": True}, "ADMISSION_NO_SEAL"),
    ({"seal_reason": "SEAL_STALE"}, "C3_SEAL_NOT_ADMITTED"),
    ({"seal_digest": "8" * 64}, "SEAL_DIGEST"),
    ({"vsel_file": True}, "VALIDATION_FILES_EXIST"),
])
def test_run_c3r_refuses_before_writing(tmp_path, monkeypatch, world_data, kw, code):
    vsel_file = kw.pop("vsel_file", False)
    cmd_path, out, probe = build_world(tmp_path, monkeypatch, world_data, **kw)
    if vsel_file:
        (tmp_path / "vsel" / "master_select.csv").write_text("x\n", encoding="ascii")
    with pytest.raises(G.StageStop) as exc:
        G.run_c3r(cmd_path, code_probe=probe)
    assert exc.value.code == code and not any(out.iterdir())
