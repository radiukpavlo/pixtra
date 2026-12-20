"""Synthetic checks of cxr_pilot.prelim_admit (Codex review G2 H2; re-check N2, N3): the real s03 required()/
make_identity()/input_identity()/microbatch() and the real StageStore, loaded with stand-ins for torch and the v4 model
factory (no torch, no real data, no GPU)."""
import json
import shutil
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import sklearn.metrics  # noqa: F401  (imported by s03; loaded here before the torch stand-in exists)
import yaml

PILOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PILOT))
from cxr_pilot import prelim_admit as PA

CELL_SPEC = {"cnxt_grid": ("grid", "convnext_tiny"), "cnxt_gap": ("gap", "convnext_tiny"),
             "rn50_grid": ("grid", "resnet50"), "rn50_gap": ("gap", "resnet50")}
STAGE_FILES = {"s05": ("transition_info.json", "P_ridge.npy", "P_mean.npy", "oof_fit.npy"),
               "s06": ("semtra_fold.json", "routes.json", "thresholds.json")}
Y_NAME, B_NAME = PA.COHORT_FILES["cohort_Y"], PA.COHORT_FILES["cohort_B"]


def cohort_tables():
    """Invented cohort: 4 samples of 3 patients."""
    y = pd.DataFrame({"sample_id": ["padchest_gr/a", "padchest_gr/b", "padchest_gr/c", "padchest_gr/d"],
                      "patient_id": ["P1", "P1", "P2", "P3"], "Y_pcgr_core": [1, 0, 1, 0]})
    b = pd.DataFrame({"sample_id": y["sample_id"], "B_effusion": [1.0, 0.0, 0.5, 0.0]})
    return y, b


@pytest.fixture
def s03(monkeypatch):
    """The real s03 module, imported with stand-ins for its torch-dependent imports."""
    torch = types.ModuleType("torch")
    torch.nn = types.SimpleNamespace(Module=type("Module", (), {}))
    torch.Tensor = type("Tensor", (), {})
    factory = types.ModuleType("cxr_audit.models.factory")
    factory.CELLS = {c: types.SimpleNamespace(bottleneck=b, backbone=bb) for c, (b, bb) in CELL_SPEC.items()}
    model = types.ModuleType("cxr_pilot.model")
    model.normalise = model.set_determinism = lambda *a, **k: None
    stubs = {"torch": torch, "cxr_audit": types.ModuleType("cxr_audit"),
             "cxr_audit.models": types.ModuleType("cxr_audit.models"), "cxr_audit.models.factory": factory,
             "s03_gpu_fold": types.ModuleType("s03_gpu_fold"), "cxr_pilot.model": model}
    for k, v in stubs.items():
        monkeypatch.setitem(sys.modules, k, v)
    sys.modules.pop("cxr_pilot.prelim", None)
    mod = PA.load_s03()
    yield mod
    sys.modules.pop("cxr_pilot.prelim", None)
    import cxr_pilot
    for attr in ("prelim", "model"):
        if attr in vars(cxr_pilot):
            delattr(cxr_pilot, attr)


@pytest.fixture
def env(tmp_path, s03):
    """Synthetic run: s03 config, C0 receipt, reused inputs, and helpers that write folds, cells and CPU stages."""
    root = tmp_path
    p = {"cohort": root / "prelim01" / "cohort", "cache": root / "prelim01" / "cache", "artifacts": root / "prelim01",
         "ckpt": root / "ckpt", "results": root / "prelim01" / "results"}
    p["cohort"].mkdir(parents=True)
    p["cache"].mkdir()
    p["ckpt"].mkdir()
    y, b = cohort_tables()
    y.to_parquet(p["cohort"] / Y_NAME, index=False)
    b.to_parquet(p["cohort"] / B_NAME, index=False)
    (p["cohort"] / "heads.json").write_text(json.dumps({"heads": ["core"]}), encoding="utf-8")
    (p["cache"] / "canvas_512_index.parquet").write_bytes(b"synthetic index")
    (p["cache"] / PA.CHEXMASK_SUBSET).write_bytes(b"synthetic chexmask subset")
    np.save(p["cache"] / "canvas_512.npy", np.zeros((3, 4, 4), dtype=np.float32))
    extract = root / "prelim01" / "release_train"
    extract.mkdir()
    (extract / PA.EXTRACT_MANIFEST).write_text('{"schema": "synthetic"}', encoding="utf-8")
    registry = root / "registry.yaml"
    registry.write_text("features: []\n", encoding="utf-8")
    cfg = yaml.safe_load((PILOT / "configs" / "prelim01.yaml").read_text(encoding="utf-8"))
    cfg["paths"].update({k: str(v) for k, v in p.items()})
    cfg["paths"].update({"release_train": str(extract), "registry": str(registry)})
    cfg_path = root / "prelim01.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    pr = sys.modules["cxr_pilot.prelim"]
    ids = {"cohort_Y": pr.file_sha256(p["cohort"] / Y_NAME),
           "cohort_B": pr.file_sha256(p["cohort"] / B_NAME),
           "heads_json": pr.file_sha256(p["cohort"] / "heads.json"),
           "canvas_index": pr.file_sha256(p["cache"] / "canvas_512_index.parquet"),
           "canvas_payload": pr.canvas_payload_sha256(np.load(p["cache"] / "canvas_512.npy", mmap_mode="r"))}
    (p["ckpt"] / "C0_RECEIPT.json").write_text(json.dumps({"passed": True, "recorded": {"inputs": ids}}),
                                               encoding="utf-8")
    ctx = PA.build_context(cfg_path, s03=s03)

    def make_fold(cell, fold, identity=None, drop_member=None, salt=""):
        out, ck = PA.fold_dirs(ctx, cell, fold)
        out.mkdir(parents=True, exist_ok=True)
        ck.mkdir(parents=True, exist_ok=True)
        req = s03.required("complete", out, ck, cell, False)
        for m in req:
            m.write_bytes(f"{cell} {fold} {m.name} {salt}".encode())
        mb, accum, sha = ctx.microbatch(cell)
        ident = identity or s03.make_identity(ctx.cfg, cell, str(fold), mb, accum, sha, ctx.inputs, None)
        members = [m for m in req if m.name != drop_member]
        s03.StageStore(out, ident).commit("complete", members)
        return out, ck

    def make_cell(cell):
        """What the wrapper does before the preflight: the cohort copy and the per-cell config."""
        cd = p["artifacts"] / cell
        (cd / PA.COHORT).mkdir(parents=True, exist_ok=True)
        for name in PA.COHORT_FILES.values():
            shutil.copyfile(p["cohort"] / name, cd / PA.COHORT / name)
        ccfg = json.loads(json.dumps(cfg))
        ccfg["run_id"] = f"prelim01_{cell}"
        ccfg["paths"].update({"artifacts": str(cd), "results": str(cd / PA.RAW_RESULTS),
                              "release_json": str(extract / "grounded_reports_train.json")})
        (cd / PA.CELL_CONFIG).write_text(yaml.safe_dump(ccfg, sort_keys=False), encoding="utf-8")
        return cd

    def write_stage(cell, stage, salt=""):
        """What s05 (transition/) or s06 (semtra/) writes per fold."""
        for f in PA.FOLDS:
            d = p["artifacts"] / cell / f"fold{f}" / PA.CPU_STAGES[stage]
            d.mkdir(parents=True, exist_ok=True)
            for name in STAGE_FILES[stage]:
                (d / name).write_bytes(f"{cell} {f} {stage} {name} {salt}".encode())

    def write_raw(cell):
        cd = p["artifacts"] / cell
        (cd / PA.RAW_RESULTS).mkdir(parents=True, exist_ok=True)
        for name in PA.RAW_RESULT_FILES:
            (cd / PA.RAW_RESULTS / name).write_text(json.dumps({"cell": cell}), encoding="utf-8")

    def run_cpu(cell, salt=""):
        """The wrapper's step (d): s05, bind s05, s06, bind s06, raw results."""
        write_stage(cell, "s05", salt)
        PA.bind_stage(ctx, cell, "s05")
        write_stage(cell, "s06", salt)
        PA.bind_stage(ctx, cell, "s06")
        write_raw(cell)

    def full_cell(cell, seal=True):
        for f in PA.FOLDS:
            make_fold(cell, f)
        make_cell(cell)
        assert PA.preflight(ctx, cell) == PA.CPU_FRESH
        run_cpu(cell)
        if seal:
            PA.seal_cell(ctx, cell)
        return p["artifacts"] / cell

    return types.SimpleNamespace(ctx=ctx, p=p, s03=s03, cfg_path=cfg_path, registry=registry, make_fold=make_fold,
                                 make_cell=make_cell, write_stage=write_stage, write_raw=write_raw, run_cpu=run_cpu,
                                 full_cell=full_cell)


def _code(fn, *args):
    with pytest.raises(PA.AdmissionError) as e:
        fn(*args)
    return e.value.code


def _move_aside(cd: Path, quarantine: Path, rels):
    """The operator's explicit recovery: move C3 outputs out of the cell directory (never deleted, never rewritten)."""
    for rel in rels:
        for q in sorted(cd.glob(rel)):
            dst = quarantine / q.relative_to(cd)
            dst.parent.mkdir(parents=True, exist_ok=True)
            q.rename(dst)


C3_STATE = ("fold*/transition", "fold*/semtra", "fold*/C3_CPU_*.json", PA.RAW_RESULTS, PA.SEAL)


def test_complete_cell_admitted_beside_partial_and_unreceipted_cell(env):
    for f in PA.FOLDS:
        env.make_fold("rn50_grid", f)
    env.make_cell("rn50_grid")
    # the other cell: fold 0 complete, fold 1 without receipt, fold 2 partial inventory, fold 3 corrupt member,
    # fold 4 written under another identity
    env.make_fold("rn50_gap", 0)
    out1, _ = env.make_fold("rn50_gap", 1)
    (out1 / "stage_complete.json").unlink()
    env.make_fold("rn50_gap", 2, drop_member="rand_rows.npy")
    out3, _ = env.make_fold("rn50_gap", 3)
    (out3 / "gradcam_heldout.npy").write_bytes(b"changed after the receipt")
    mb, accum, sha = env.ctx.microbatch("rn50_gap")
    wrong = env.s03.make_identity({**env.ctx.cfg, "run_id": "another_run"}, "rn50_gap", "4", mb, accum, sha,
                                  env.ctx.inputs, None)
    env.make_fold("rn50_gap", 4, identity=wrong)

    good = PA.admit_cell(env.ctx, "rn50_grid")
    assert good["admitted"] and all(r["reason"] == PA.ADMITTED for r in good["folds"].values())
    bad = PA.admit_cell(env.ctx, "rn50_gap")
    assert not bad["admitted"]
    assert [bad["folds"][f]["reason"] for f in PA.FOLDS] == [
        PA.ADMITTED, PA.NO_RECEIPT, PA.RECEIPT_INVALID, PA.RECEIPT_INVALID, PA.IDENTITY_MISMATCH]
    # explicit scope: the requested complete cell passes, a scope that includes the partial cell fails
    assert PA.require_cells(env.ctx, ["rn50_grid"], need_seal=False)["rn50_grid"]["admitted"]
    with pytest.raises(PA.AdmissionError) as e:
        PA.require_cells(env.ctx, ["rn50_grid", "rn50_gap"], need_seal=False)
    assert e.value.code == "CELLS_NOT_ADMITTED" and not e.value.inventory["rn50_gap"]["admitted"]
    # a missing cell folder and bad fold numbers are refused, never discovered
    assert PA.admit_fold(env.ctx, "cnxt_gap", 0) == (False, PA.MICROBATCH_RECORD)   # no C1 microbatch choice
    assert PA.admit_fold(env.ctx, "rn50_grid", 5) == (False, PA.BAD_FOLD)
    assert PA.admit_fold(env.ctx, "rn50_grid", "0") == (False, PA.BAD_FOLD)
    assert PA.admit_fold(env.ctx, "full", 0) == (False, PA.UNKNOWN_CELL)


def test_missing_checkpoint_member_is_not_exempt(env):
    _, ck = env.make_fold("rn50_grid", 0)
    (ck / "best.pt").unlink()                      # /ckpt not mounted or best.pt lost: not admitted
    assert PA.admit_fold(env.ctx, "rn50_grid", 0) == (False, PA.RECEIPT_INVALID)


def test_seal_binds_cpu_outputs_and_detects_stale_inputs(env):
    for f in PA.FOLDS:
        env.make_fold("rn50_grid", f)
    env.make_cell("rn50_grid")
    assert PA.check_cell(env.ctx, "rn50_grid")["reason"] == PA.NO_SEAL
    assert _code(PA.seal_cell, env.ctx, "rn50_grid") == PA.CPU_RECEIPT_MISSING      # CPU outputs missing
    env.run_cpu("rn50_grid")
    seal = PA.seal_cell(env.ctx, "rn50_grid")
    assert PA.check_cell(env.ctx, "rn50_grid")["admitted"]
    assert set(seal["cpu_receipts_sha256"]) == {f"fold{f}/C3_CPU_{s}.json" for f in PA.FOLDS for s in ("s05", "s06")}
    assert seal["cpu_identity"]["cell_config_sha256"] and seal["cpu_identity_sha256"]
    raw = env.p["artifacts"] / "rn50_grid" / PA.RAW_RESULTS / "transition_metrics.json"
    raw.write_text("{}", encoding="utf-8")         # a result rewritten after the seal
    assert PA.check_cell(env.ctx, "rn50_grid")["reason"] == PA.SEAL_STALE
    assert _code(PA.seal_cell, env.ctx, "rn50_grid") == PA.SEAL_PRESENT              # never re-sealed in place
    raw.write_text(json.dumps({"cell": "rn50_grid"}), encoding="utf-8")
    assert PA.check_cell(env.ctx, "rn50_grid")["admitted"]
    env.make_fold("rn50_grid", 2, salt="rerun")    # a fold re-run on the GPU after the seal (new receipt)
    assert PA.check_cell(env.ctx, "rn50_grid")["reason"] == PA.SEAL_STALE


def test_gpu_rerun_then_per_cell_c3_rerun_refuses_old_caches(env, tmp_path):
    """Re-check N2: GPU receipt changes -> per-cell C3 rerun -> the old caches are not accepted."""
    cd = env.full_cell("rn50_grid")
    assert PA.preflight(env.ctx, "rn50_grid") == PA.CELL_SEALED_CURRENT      # current seal: steps skipped, kept
    seal_bytes = (cd / PA.SEAL).read_bytes()
    r05 = PA.cpu_receipt_path(cd / "fold2", "s05")
    old_r05 = r05.read_bytes()

    env.make_fold("rn50_grid", 2, salt="gpu rerun")                          # new fold-2 complete receipt
    res = PA.check_cell(env.ctx, "rn50_grid")
    assert (res["reason"], res["detail"]) == (PA.SEAL_STALE, PA.CPU_UPSTREAM_STALE)
    # the per-cell rerun stops before any step; the stale seal is neither overwritten nor extended
    assert _code(PA.preflight, env.ctx, "rn50_grid") == PA.STALE_SEAL_PRESENT
    assert _code(PA.seal_cell, env.ctx, "rn50_grid") == PA.SEAL_PRESENT
    assert _code(PA.bind_stage, env.ctx, "rn50_grid", "s05") == PA.SEAL_PRESENT
    assert (cd / PA.SEAL).read_bytes() == seal_bytes

    # only the seal moved aside: the old fold-2 transition/semtra caches (which s05/s06 would skip to) are refused
    _move_aside(cd, tmp_path / "quarantine1", [PA.SEAL])
    assert _code(PA.preflight, env.ctx, "rn50_grid") == PA.CPU_UPSTREAM_STALE
    assert _code(PA.bind_stage, env.ctx, "rn50_grid", "s05") == PA.CPU_UPSTREAM_STALE
    assert _code(PA.seal_cell, env.ctx, "rn50_grid") == PA.CPU_UPSTREAM_STALE
    assert r05.read_bytes() == old_r05 and not (cd / PA.SEAL).exists()

    # caches written before CPU receipts existed (e.g. by df51984) are refused as well
    for f in PA.FOLDS:
        for s in PA.CPU_STAGES:
            PA.cpu_receipt_path(cd / f"fold{f}", s).unlink()
    assert _code(PA.preflight, env.ctx, "rn50_grid") == PA.CPU_RECEIPT_MISSING

    # recovery: an explicit fresh C3 state; the CPU outputs are rebuilt and bound to the new receipt
    _move_aside(cd, tmp_path / "quarantine2", C3_STATE)
    assert PA.preflight(env.ctx, "rn50_grid") == PA.CPU_FRESH
    env.run_cpu("rn50_grid", salt="rebuilt")
    seal = PA.seal_cell(env.ctx, "rn50_grid")
    assert PA.check_cell(env.ctx, "rn50_grid")["admitted"]
    new_up = PA.sha256_file(cd / "fold2" / "stage_complete.json")
    assert seal["fold_receipts_sha256"]["2"] == new_up
    assert json.loads(r05.read_text(encoding="utf-8"))["upstream_complete_receipt_sha256"] == new_up


def test_cpu_identity_partial_stage_and_bound_reuse(env):
    cd = env.full_cell("rn50_grid", seal=False)
    assert PA.preflight(env.ctx, "rn50_grid") == PA.CPU_BOUND_REUSE         # e.g. a crash in s07: reuse is bound
    assert PA.bind_stage(env.ctx, "rn50_grid", "s06")                        # an existing receipt verifies, unchanged
    # an extra or changed file in a bound stage directory
    extra = cd / "fold1" / "transition" / "P_extra.npy"
    extra.write_bytes(b"x")
    assert _code(PA.preflight, env.ctx, "rn50_grid") == PA.CPU_OUTPUT_CHANGED
    extra.unlink()
    # s06 outputs of one fold written without a receipt (a crash inside s06)
    PA.cpu_receipt_path(cd / "fold3", "s06").unlink()
    assert _code(PA.preflight, env.ctx, "rn50_grid") == PA.CPU_RECEIPT_MISSING
    # a CPU receipt whose outputs are gone
    shutil.rmtree(cd / "fold3" / "semtra")
    (cd / "fold3" / "C3_CPU_s06.json").write_text("{}", encoding="utf-8")
    assert _code(PA.preflight, env.ctx, "rn50_grid") == PA.CPU_RECEIPT_INVALID
    (cd / "fold3" / "C3_CPU_s06.json").unlink()
    assert PA.preflight(env.ctx, "rn50_grid") == PA.CPU_BOUND_REUSE         # fold 3 s06 simply not yet run
    # a changed CPU input (registry) makes every bound cache stale
    env.registry.write_text("features: [changed]\n", encoding="utf-8")
    assert _code(PA.preflight, env.ctx, "rn50_grid") == PA.CPU_IDENTITY_STALE
    env.registry.write_text("features: []\n", encoding="utf-8")
    # a cell config that points the steps elsewhere
    ccfg = yaml.safe_load((cd / PA.CELL_CONFIG).read_text(encoding="utf-8"))
    ccfg["paths"]["artifacts"] = str(cd.parent / "elsewhere")
    (cd / PA.CELL_CONFIG).write_text(yaml.safe_dump(ccfg), encoding="utf-8")
    assert _code(PA.preflight, env.ctx, "rn50_grid") == PA.CPU_CONFIG_MISMATCH


def test_cohort_copies_with_same_ids_but_other_labels_or_patients_are_refused(env):
    """Re-check N3: per-cell and aggregate-only admission authenticate the consumed <cell>/cohort copies."""
    cd = env.full_cell("rn50_grid")
    seal = json.loads((cd / PA.SEAL).read_text(encoding="utf-8"))
    assert seal["cohort_copies_sha256"] == {k: env.ctx.inputs[k] for k in PA.COHORT_FILES}
    y, b = cohort_tables()
    copies = cd / PA.COHORT
    for name, table in ((Y_NAME, y.assign(Y_pcgr_core=[0, 0, 1, 0])),            # another label
                        (Y_NAME, y.assign(patient_id=["P1", "P2", "P2", "P3"])),  # another patient table
                        (B_NAME, b.assign(B_effusion=[1.0, 1.0, 0.5, 0.0]))):     # another B value
        original = (copies / name).read_bytes()
        table.to_parquet(copies / name, index=False)
        # the sample_id alignment that s12/s13 check still holds ...
        assert pd.read_parquet(copies / name)["sample_id"].tolist() == y["sample_id"].tolist()
        # ... but admission refuses the copy, with and without the seal requirement
        for need_seal in (True, False):
            assert PA.check_cell(env.ctx, "rn50_grid", need_seal=need_seal)["reason"] == PA.COHORT_COPY_MISMATCH
        with pytest.raises(PA.AdmissionError) as e:
            PA.require_cells(env.ctx, ["rn50_grid"])                             # the s12/s13 aggregate admission
        assert json.loads(e.value.detail) == {"rn50_grid": PA.COHORT_COPY_MISMATCH}
        (copies / name).write_bytes(original)
        assert PA.check_cell(env.ctx, "rn50_grid")["admitted"]
    (copies / "heads.json").unlink()
    assert PA.check_cell(env.ctx, "rn50_grid")["reason"] == PA.COHORT_COPY_MISSING


def test_cli_preflight_prints_state_or_fixed_code(env, capsys):
    env.full_cell("rn50_grid")
    argv = ["--s03-config", str(env.cfg_path), "--cell", "rn50_grid"]
    capsys.readouterr()
    assert PA.main(["preflight", *argv]) == 0
    assert capsys.readouterr().out.strip() == PA.CELL_SEALED_CURRENT
    env.make_fold("rn50_grid", 0, salt="gpu rerun")
    assert PA.main(["preflight", *argv]) == 2
    out = capsys.readouterr()
    assert out.out == "" and out.err.startswith(f"ERROR {PA.STALE_SEAL_PRESENT} AdmissionError")
    assert PA.main(["check", *argv]) == 2
    with pytest.raises(SystemExit):
        PA.main(["bind", *argv])                                                 # --stage is required with bind


def test_context_needs_the_passed_c0_receipt(env):
    (env.p["ckpt"] / "C0_RECEIPT.json").unlink()
    with pytest.raises(PA.AdmissionError) as e:
        PA.build_context(env.cfg_path, s03=env.s03)
    assert e.value.code == "C0_INPUTS_NOT_VERIFIED"
