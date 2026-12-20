"""Synthetic C5 + C6 (G3 design R5 sections 5, 6, 10.1; deviation 22; Codex C5 review 20261118-180000Z H1, H2, M1,
M2): admission, the per-model combination check before any select byte is opened (actual file opens and payload
scans are recorded), the 32-row fixture re-extraction, in-memory inference, the certification JSON, the E26 ensemble
run after the primary with aggregate provenance, staged publication and every fail-closed item. The torch extraction
is replaced by a recording fake; no real data, no torch, no GPU."""
import builtins
import hashlib
import io
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PILOT = Path(__file__).resolve().parents[1]
REPO = PILOT.parent
sys.path[:0] = [str(PILOT / "tests"), str(PILOT / "steps"), str(PILOT), str(REPO / "src")]
import synthetic_frozen as SF
import test_prelim_release_select as T
from cxr_pilot import prelim_g3_stage as G
from cxr_pilot import prelim_infer as PI
from cxr_pilot import prelim_schema as SCHEMA
from cxr_pilot import release_select as RS

CELL = T.CELL
COMMIT = "a" * 40
GOLD: dict[str, Path] = {}
N_BOOT = 40
CERT_KEYS = {"schema", "label", "tier_word", "partition", "cell", "head", "consequent", "frozen_rules_sha256",
             "allocation_receipt_sha256", "code_commit", "N", "n_select_studies", "n_select_patients", "n_select_images",
             "n_qc_excluded", "n_rules", "rules", "default_rule", "tier_counts_nondefault",
             "certified_rules_by_class_all", "n_certified_minority_all", "n_rules_zero_matched", "routes",
             "conflict_encounter_rate", "conflict_encounter_count", "conflict_encounter_rate_ci95",
             "unstable_estimate_by_route", "baselines", "not_computed", "not_estimable"}
RULE_KEYS = {"position", "rule_id", "sentence", "formal", "consequent", "ladder_level", "strict_on_discovery",
             "class_coverage_insertion", "discovery", "cross_validated", "valsel", "tier", "certified_minority"}


def _sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


@pytest.fixture(scope="module", autouse=True)
def golden(tmp_path_factory):
    g = tmp_path_factory.mktemp("c5golden") / "g3"
    SF.build_g3(g, CELL, T.admission())
    GOLD["g3"] = g
    yield g
    GOLD.clear()


class FakeRuntime:
    """Fixture rows return the frozen CPU A and logits of that model (optionally perturbed); select canvases return
    seeded random A and logits. Every call is recorded (model, kind)."""

    def __init__(self, g3: Path, meta=None, perturb=None, flip=None, events=None, select_seed=0, fail_select=False):
        with np.load(g3 / "cpu_parity_fixture.npz", allow_pickle=False) as z:
            self.fx = {k: z[k] for k in z.files}
        self.meta_rec = meta or {"torch_version": "0.0+synthetic", "threads": 4, "deterministic": True}
        self.perturb, self.flip, self.calls = perturb, flip, []
        self.events = events if events is not None else []
        self.select_seed, self.fail_select = select_seed, fail_select

    def meta(self):
        return dict(self.meta_rec)

    def extract(self, cfg, cell, n_heads, ckpt, npy, rows, n_rows):
        model = Path(ckpt).parent.name
        key = "full" if model == "full" else model[4:]
        kind = "fixture" if Path(npy).name == "fixture_canvases.npy" else "select"
        self.calls.append((model, kind))
        self.events.append(("extract", model, kind))
        if kind == "select" and self.fail_select:
            raise RuntimeError("synthetic failure during select inference")
        if kind == "fixture":
            a = self.fx[f"a_cpu_{key}"].astype(np.float64) + (1e-3 if self.perturb == model else 0.0)
            lg = self.fx[f"logits_cpu_{key}"].astype(np.float64).copy()
            if self.flip == model:
                lg[:, 0] = np.where(self.fx[f"logits_gpu_{key}"][:, 0] > 0, -50.0, 50.0)
            return lg, a
        rng = np.random.default_rng(sum(map(ord, model)) + self.select_seed)
        return rng.normal(size=(n_rows, n_heads)), rng.normal(size=(n_rows, 16))


def build_vsel(vsel: Path, frozen: dict, commit: str = COMMIT) -> dict:
    """A synthetic C4 output: 12 patients, 20 eligible select studies and one QC-excluded study."""
    from cxr_pilot.prelim_rebuild import canvas_payload

    vsel.mkdir(parents=True)
    sids = [f"padchest_gr/V{i:02d}.png" for i in range(21)]
    pids = [f"padchest_gr/Q{i % 12:02d}" for i in range(21)]
    eligible = [i != 7 for i in range(21)]
    rows, k = [], 0
    for ok in eligible:
        rows.append(k if ok else -1)
        k += int(ok)
    pd.DataFrame({"sample_id": sids, "patient_id": pids, "study_id": [f"S{i}" for i in range(21)],
                  "eligible": eligible, "canvas_row": rows}).to_parquet(vsel / "canvas_512_index.parquet", index=False)
    canv = np.random.default_rng(1).random((20, 8, 8)).astype(np.float32)
    np.save(vsel / "canvas_512.npy", canv)
    (vsel / "master_select.csv").write_text("StudyID,ImageID,PatientID,split\n", encoding="ascii")
    (vsel / "select_patients.json").write_text("{}", encoding="ascii")
    files = {n: _sha(vsel / n) for n in ("master_select.csv", "select_patients.json", "canvas_512.npy",
                                          "canvas_512_index.parquet")}
    payload = canvas_payload(np.load(vsel / "canvas_512.npy"))["sha256"]
    (vsel / "MANIFEST.json").write_text(json.dumps({"schema": "prelim01.vsel_manifest/1", "files": files,
                                                    "canvas_payload_sha256": payload}), encoding="ascii")
    receipt = {"schema": RS.RECEIPT_SCHEMA, "commit": commit, "frozen_rules_sha256": {CELL: frozen["sha256"]},
               "manifest_sha256": _sha(vsel / "MANIFEST.json"), "canvas_payload_sha256": payload,
               "n_select_studies": 21, "n_select_patients": 12, "n_select_images": 21, "n_qc_excluded_select": 1}
    (vsel / RS.RECEIPT).write_text(json.dumps(receipt), encoding="ascii")
    return {"path": str(vsel / RS.RECEIPT), "sha256": _sha(vsel / RS.RECEIPT)}


def build(tmp: Path, monkeypatch, *, mutate=None, ckpt_bytes=None, commit=COMMIT, ensemble=False):
    g3 = tmp / CELL / "g3"
    frozen = SF.copy_g3(GOLD["g3"], g3, CELL)
    if mutate is not None:
        mutate(g3)
        frozen = {"path": str(g3 / f"PRELIM_FROZEN_RULES_{CELL}.json"),
                  "sha256": _sha(g3 / f"PRELIM_FROZEN_RULES_{CELL}.json")}
    vsel = tmp / "vsel"
    receipt = build_vsel(vsel, frozen, commit)
    (vsel / "inference").mkdir()
    results = tmp / "results"
    results.mkdir()
    for model in ("full", *(f"fold{k}" for k in range(5))):
        d = tmp / "ckpt" / CELL / model
        d.mkdir(parents=True)
        (d / "best.pt").write_bytes((ckpt_bytes or {}).get(model, f"ckpt {model}".encode()))
    s03 = REPO / "pilot/configs/prelim01.yaml"
    cmd = {"schema": PI.C5_SCHEMA, "code_commit": commit, "ensemble": ensemble, "cells": [CELL],
           "frozen_rules": {CELL: frozen}, "allocation_receipt": receipt,
           "s03_config": {"path": str(s03), "sha256": _sha(s03)}, "primary_inference_receipt": None,
           "paths": {"vsel": str(vsel), "inference": str(vsel / "inference"), "results": str(results),
                     "ckpt": str(tmp / "ckpt")}}
    monkeypatch.setenv("CXR_IMAGE_ID", G.IMAGE_ID)
    return cmd, g3


def write(tmp: Path, cmd: dict, name="c5_command.json") -> Path:
    p = tmp / name
    p.write_text(json.dumps(cmd), encoding="utf-8")
    return p


def probe_for(commit):
    return lambda repo: (commit, "")


@pytest.fixture
def events(monkeypatch):
    """Every actual file open (open/io.open, np.load and np.memmap go through it; pathlib too), every parquet read and
    every canvas payload scan, in order, shared with the FakeRuntime's extraction calls."""
    from cxr_pilot import prelim_rebuild as RB

    ev: list = []
    real_open, real_rp, real_cp = io.open, pd.read_parquet, RB.canvas_payload

    def rec_open(file, *a, **k):
        if isinstance(file, (str, os.PathLike)):
            ev.append(("open", Path(os.fspath(file))))
        return real_open(file, *a, **k)

    def rec_rp(path, *a, **k):
        ev.append(("open", Path(os.fspath(path))))
        return real_rp(path, *a, **k)

    def rec_cp(arr, *a, **k):
        ev.append(("scan",))
        return real_cp(arr, *a, **k)

    monkeypatch.setattr(builtins, "open", rec_open)
    monkeypatch.setattr(io, "open", rec_open)
    monkeypatch.setattr(pd, "read_parquet", rec_rp)
    monkeypatch.setattr(RB, "canvas_payload", rec_cp)
    return ev


def select_reads(ev, tmp):
    """Indices of events that read select data: a payload scan or an open under vsel other than the allocation
    receipt and the inference output folder."""
    vsel = (tmp / "vsel").resolve()
    out = []
    for i, e in enumerate(ev):
        if e[0] == "scan":
            out.append(i)
        elif e[0] == "open":
            q = e[1].resolve()
            if vsel in q.parents and q.name != RS.RECEIPT and (vsel / "inference") not in (q, *q.parents):
                out.append(i)
    return out


def no_staging_left(tmp):
    return not any(x.name.startswith(PI.STAGING_PREFIX) for d in (tmp / "results", tmp / "vsel" / "inference")
                   for x in d.iterdir())


def test_c5_primary_end_to_end(tmp_path, monkeypatch, events):
    cmd, g3 = build(tmp_path, monkeypatch)
    del events[:]                                                          # the synthetic setup writes are not reads
    rt = FakeRuntime(g3, events=events)
    rec = PI.run_c5(write(tmp_path, cmd), code_probe=probe_for(COMMIT), runtime=rt, n_boot=N_BOOT)
    assert rec["cells"][CELL]["status"] == "DONE" and rec["cells"][CELL]["combination"]["full"]["status"] == "PASS"
    assert rt.calls == [("full", "fixture"), ("full", "select")]          # the fixture check precedes the select read
    reads = select_reads(events, tmp_path)
    fixture_at = events.index(("extract", "full", "fixture"))
    assert reads and min(reads) > fixture_at and ("scan",) in events      # H1: select bytes only after the checks
    cert = json.loads((tmp_path / "results" / f"rules_valsel_{CELL}.json").read_text(encoding="ascii"))
    assert set(cert) == CERT_KEYS and set(cert["default_rule"]) == RULE_KEYS
    assert cert["N"] == 12 and cert["n_qc_excluded"] == 1 and cert["consequent"] == "d_model_full_train"
    assert cert["default_rule"]["rule_id"] is None and cert["default_rule"]["class_coverage_insertion"] is False
    assert set(cert["unstable_estimate_by_route"]) == {"certified", "provisional", "uncertified", "default", "overall"}
    assert set(cert["baselines"]) == {"cart", "one_r", "majority"} and "ensemble_sensitivity" not in cert
    SCHEMA.validate_result(cert)
    assert not any("gate" in k.lower() for k in json.dumps(cert).split('"')[1::2])
    # H2: no per-image array anywhere; the inference folder holds only the receipt; M1: no staging left
    assert sorted(x.name for x in (tmp_path / "vsel" / "inference").iterdir()) == [PI.INFERENCE_RECEIPT]
    assert sorted(x.name for x in (tmp_path / "results").iterdir()) == [f"rules_valsel_{CELL}.json"]
    assert rec["files"] == {"inference": [], "results": [f"rules_valsel_{CELL}.json"]} and no_staging_left(tmp_path)
    assert "inference_sha256" not in rec["cells"][CELL]


def _primary_then_ensemble_cmd(tmp_path, monkeypatch):
    cmd, g3 = build(tmp_path, monkeypatch)
    PI.run_c5(write(tmp_path, cmd), code_probe=probe_for(COMMIT), runtime=FakeRuntime(g3), n_boot=N_BOOT)
    pr = tmp_path / "vsel" / "inference" / PI.INFERENCE_RECEIPT
    return {**cmd, "ensemble": True, "primary_inference_receipt": {"path": str(pr), "sha256": _sha(pr)}}, g3


def test_c5_ensemble_after_primary(tmp_path, monkeypatch, events):
    cmd, g3 = _primary_then_ensemble_cmd(tmp_path, monkeypatch)
    primary_cert = _sha(tmp_path / "results" / f"rules_valsel_{CELL}.json")
    del events[:]
    rt = FakeRuntime(g3, events=events)
    rec = PI.run_c5(write(tmp_path, cmd, "c5e.json"), code_probe=probe_for(COMMIT), runtime=rt, n_boot=N_BOOT)
    assert rec["mode"] == "ensemble" and rec["cells"][CELL]["status"] == "DONE"
    six = [(m, "fixture") for m in ("full", *(f"fold{k}" for k in range(5)))]
    assert [c for c in rt.calls if c[1] == "fixture"] == six
    assert rt.calls[:6] == six and rt.calls[6] == ("full", "select")      # all checks, then the full re-derivation
    reads = select_reads(events, tmp_path)
    assert reads and min(reads) > max(i for i, e in enumerate(events) if e[:1] == ("extract",) and e[2] == "fixture")
    ens = json.loads((tmp_path / "results" / f"rules_valsel_{CELL}.ensemble.json").read_text(encoding="ascii"))
    assert ens["primary_certification_sha256"] == primary_cert and ens["ensemble_sensitivity"]["N"] == 12
    assert len(ens["per_fold_diagnostic"]["folds"]) == 5
    assert _sha(tmp_path / "results" / f"rules_valsel_{CELL}.json") == primary_cert       # the primary is unchanged
    assert sorted(x.name for x in (tmp_path / "vsel" / "inference").iterdir()) == sorted(
        [PI.INFERENCE_RECEIPT, PI.ENSEMBLE_RECEIPT]) and no_staging_left(tmp_path)


def test_c5_ensemble_refuses_when_the_full_model_does_not_reproduce_the_primary(tmp_path, monkeypatch):
    cmd, g3 = _primary_then_ensemble_cmd(tmp_path, monkeypatch)
    with pytest.raises(G.StageStop) as exc:
        PI.run_c5(write(tmp_path, cmd, "c5e.json"), code_probe=probe_for(COMMIT),
                  runtime=FakeRuntime(g3, select_seed=1), n_boot=N_BOOT)
    assert exc.value.code == "PRIMARY_PROVENANCE"
    assert not (tmp_path / "vsel" / "inference" / PI.ENSEMBLE_RECEIPT).exists()
    assert not (tmp_path / "results" / f"rules_valsel_{CELL}.ensemble.json").exists()


def _primary_tamper(tmp, cmd, how):
    cert = tmp / "results" / f"rules_valsel_{CELL}.json"
    pr = Path(cmd["primary_inference_receipt"]["path"])
    if how == "cert_missing":
        cert.unlink()
    elif how == "cert_changed":
        cert.write_bytes(cert.read_bytes().replace(b'"N": 12', b'"N": 13'))
    else:
        rec = json.loads(pr.read_text(encoding="ascii"))
        if how == "not_done":
            rec["cells"][CELL]["status"] = "NOT_RUN"
        elif how == "mode":
            rec["mode"] = "ensemble"
        elif how == "schema":
            rec["schema"] = "prelim01.c5_receipt/0"
        elif how == "frozen":
            rec["frozen_rules_sha256"][CELL] = "0" * 64
        elif how == "per_image_file":
            rec["files"]["inference"] = [f"{CELL}.npz"]
        pr.write_text(json.dumps(rec), encoding="ascii")
        cmd["primary_inference_receipt"]["sha256"] = _sha(pr)


@pytest.mark.parametrize("how", ["cert_missing", "cert_changed", "not_done", "mode", "schema", "frozen",
                                 "per_image_file"])
def test_c5_ensemble_verifies_the_primary_first(tmp_path, monkeypatch, events, how):
    cmd, g3 = _primary_then_ensemble_cmd(tmp_path, monkeypatch)
    _primary_tamper(tmp_path, cmd, how)
    del events[:]
    rt = FakeRuntime(g3, events=events)
    with pytest.raises(G.StageStop) as exc:
        PI.run_c5(write(tmp_path, cmd, "c5e.json"), code_probe=probe_for(COMMIT), runtime=rt, n_boot=N_BOOT)
    assert exc.value.code == "PRIMARY_RECEIPT" and not rt.calls and not select_reads(events, tmp_path)


def _add_listed_cell(tmp, cmd, other="rn50_gap", status="DONE"):
    """Make the pinned primary a two-cell primary: a second listed cell with its own certification file."""
    cert = tmp / "results" / f"rules_valsel_{other}.json"
    cert.write_text(f'{{"cell": "{other}"}}', encoding="ascii")
    pr = Path(cmd["primary_inference_receipt"]["path"])
    rec = json.loads(pr.read_text(encoding="ascii"))
    rec["cells"][other] = {"status": status, "combination": {}, "certification_sha256": _sha(cert)}
    rec["frozen_rules_sha256"][other] = "1" * 64
    rec["files"]["results"].append(cert.name)
    pr.write_text(json.dumps(rec), encoding="ascii")
    cmd["primary_inference_receipt"]["sha256"] = _sha(pr)
    return cert


@pytest.mark.parametrize("how", ["intact", "other_deleted", "other_changed", "other_not_done"])
def test_c5_ensemble_verifies_every_cell_of_a_multi_cell_primary(tmp_path, monkeypatch, how):
    cmd, g3 = _primary_then_ensemble_cmd(tmp_path, monkeypatch)
    cert = _add_listed_cell(tmp_path, cmd, status="NOT_RUN" if how == "other_not_done" else "DONE")
    if how == "other_deleted":
        cert.unlink()
    elif how == "other_changed":
        cert.write_text('{"cell": "changed"}', encoding="ascii")
    rt = FakeRuntime(g3)
    if how == "intact":                       # a one-cell ensemble of a fully intact two-cell primary runs
        rec = PI.run_c5(write(tmp_path, cmd, "c5e.json"), code_probe=probe_for(COMMIT), runtime=rt, n_boot=N_BOOT)
        assert rec["cells"][CELL]["status"] == "DONE" and set(rec["cells"]) == {CELL}
        return
    with pytest.raises(G.StageStop) as exc:
        PI.run_c5(write(tmp_path, cmd, "c5e.json"), code_probe=probe_for(COMMIT), runtime=rt, n_boot=N_BOOT)
    assert exc.value.code == "PRIMARY_RECEIPT" and not rt.calls


def test_publisher_under_a_long_path_prefix(tmp_path):
    """The staging I/O works below a deep prefix (about 190 extra characters, beyond the Windows 260 limit)."""
    deep = tmp_path.joinpath(*(["p" * 60] * 3))
    os.makedirs(PI._io(deep))
    assert len(str(deep / ".i-12345678" / "rules_valsel_cnxt_grid.ensemble.json")) > 260
    pub = PI.Publisher({"results": deep}, "ensemble")
    digest = pub.publish("results", "rules_valsel_cnxt_grid.ensemble.json", b"{}\n")
    pub.publish("results", PI.ENSEMBLE_RECEIPT, b"{}\n")
    pub.close()
    with open(PI._io(deep / "rules_valsel_cnxt_grid.ensemble.json"), "rb") as fh:
        assert hashlib.sha256(fh.read()).hexdigest() == digest
    assert sorted(os.listdir(PI._io(deep))) == sorted([PI.ENSEMBLE_RECEIPT, "rules_valsel_cnxt_grid.ensemble.json"])
    assert len(PI.STAGING_PREFIX) + 8 <= 12


def test_publisher_never_replaces_and_keeps_failed_staging(tmp_path):
    d = tmp_path / "out"
    d.mkdir()
    (d / "x.json").write_bytes(b"admitted")
    pub = PI.Publisher({"results": d}, "primary")
    assert pub.publish("results", "y.json", b"new") == hashlib.sha256(b"new").hexdigest()
    with pytest.raises(G.StageStop) as exc:
        pub.publish("results", "x.json", b"other")
    assert exc.value.code == "OUTPUT_EXISTS" and (d / "x.json").read_bytes() == b"admitted"
    staging = [x for x in d.iterdir() if x.name.startswith(PI.STAGING_PREFIX)]
    assert len(staging) == 1 and (staging[0] / "x.json").read_bytes() == b"other"      # kept for review
    assert (d / "y.json").read_bytes() == b"new" and not (staging[0] / "y.json").exists()


def test_c5_failure_mid_run_leaves_staging_and_no_receipt_then_refuses(tmp_path, monkeypatch):
    cmd, g3 = build(tmp_path, monkeypatch)
    with pytest.raises(RuntimeError):
        PI.run_c5(write(tmp_path, cmd), code_probe=probe_for(COMMIT), runtime=FakeRuntime(g3, fail_select=True),
                  n_boot=N_BOOT)
    assert not (tmp_path / "vsel" / "inference" / PI.INFERENCE_RECEIPT).exists() and not no_staging_left(tmp_path)
    with pytest.raises(G.StageStop) as exc:                                   # the kept staging blocks a silent rerun
        PI.run_c5(write(tmp_path, cmd, "again.json"), code_probe=probe_for(COMMIT), runtime=FakeRuntime(g3),
                  n_boot=N_BOOT)
    assert exc.value.code == "OUT_NOT_EMPTY"


def _cpu_fail_full(g3):
    """A genuine CPU decision FAIL of the full model (recorded in C3r, admitted at C4)."""
    T.on_body(T._fixture(lambda fx: fx.__setitem__("logits_cpu_full", np.column_stack(
        [np.where(fx["logits_gpu_full"][:, 0] > 0, -50.0, 50.0), fx["logits_gpu_full"][:, 1:]])),
        receipt=lambda rec: (rec["results"]["full"].update(decisions_equal=False, verdict="FAIL"),
                             rec["verdicts"].__setitem__("full", "FAIL"))))(g3)


MODEL_REFUSALS = [
    ("checkpoint_differs", {"ckpt_bytes": {"full": b"other weights"}}, {}, "COMBINATION_CHECKPOINT"),
    ("torch_version", {}, {"meta": {"torch_version": "9.9", "threads": 4, "deterministic": True}},
     "COMBINATION_RUNTIME"),
    ("threads", {}, {"meta": {"torch_version": "0.0+synthetic", "threads": 8, "deterministic": True}},
     "COMBINATION_RUNTIME"),
    ("not_deterministic", {}, {"meta": {"torch_version": "0.0+synthetic", "threads": 4, "deterministic": False}},
     "COMBINATION_RUNTIME"),
    ("code_commit", {"commit": "b" * 40}, {}, "COMBINATION_CODE"),
    ("parity_fail_verdict", {"mutate": _cpu_fail_full}, {}, "CPU_PARITY_FAIL"),
    ("fixture_not_reproduced", {}, {"perturb": "full"}, "FIXTURE_CPU_REPRODUCTION"),
    ("fixture_decisions", {}, {"flip": "full"}, "FIXTURE_DECISIONS"),
]


@pytest.mark.parametrize(("name", "bkw", "rkw", "code"), MODEL_REFUSALS, ids=[m[0] for m in MODEL_REFUSALS])
def test_c5_refuses_the_model_before_any_select_canvas(tmp_path, monkeypatch, events, name, bkw, rkw, code):
    commit = bkw.get("commit", COMMIT)
    cmd, g3 = build(tmp_path, monkeypatch, **bkw)
    del events[:]
    rt = FakeRuntime(g3, events=events, **rkw)
    rec = PI.run_c5(write(tmp_path, cmd), code_probe=probe_for(commit), runtime=rt, n_boot=N_BOOT)
    assert rec["cells"][CELL] == {"combination": {"full": {"status": "REFUSED", "code": code}}, "status": "NOT_RUN"}
    assert all(kind == "fixture" for _m, kind in rt.calls)                 # no select canvas read for the model
    assert select_reads(events, tmp_path) == []                            # H1: no select file opened, no scan
    assert not any((tmp_path / "results").iterdir())                       # only the refusal receipt is published
    assert sorted(x.name for x in (tmp_path / "vsel" / "inference").iterdir()) == [PI.INFERENCE_RECEIPT]


def test_c5_image_id_env(tmp_path, monkeypatch):
    cmd, g3 = build(tmp_path, monkeypatch)
    monkeypatch.setenv("CXR_IMAGE_ID", "sha256:" + "0" * 64)
    rec = PI.run_c5(write(tmp_path, cmd), code_probe=probe_for(COMMIT), runtime=FakeRuntime(g3), n_boot=N_BOOT)
    assert rec["cells"][CELL]["combination"]["full"] == {"status": "REFUSED", "code": "COMBINATION_IMAGE"}


def _stage(tmp, cmd, g3, tamper):
    if tamper == "receipt_pin":
        cmd["allocation_receipt"]["sha256"] = "0" * 64
    elif tamper == "receipt_other_frozen":
        p = Path(cmd["allocation_receipt"]["path"])
        r = json.loads(p.read_text(encoding="ascii"))
        r["frozen_rules_sha256"][CELL] = "0" * 64
        p.write_text(json.dumps(r), encoding="ascii")
        cmd["allocation_receipt"]["sha256"] = _sha(p)
    elif tamper == "vsel_file":
        (tmp / "vsel" / "select_patients.json").write_text('{"x": 1}', encoding="ascii")
    elif tamper == "results_not_empty":
        (tmp / "results" / "stray.json").write_text("{}", encoding="ascii")
    elif tamper == "placeholder":
        cmd["code_commit"] = "<40-hex G3 code commit>"
    elif tamper == "ensemble_without_primary":
        cmd["ensemble"] = True
    elif tamper == "frozen_tampered":
        (g3 / "folds.npy").unlink()
    elif tamper == "head":
        return probe_for("f" * 40)
    return probe_for(COMMIT)


@pytest.mark.parametrize(("tamper", "code"), [
    ("receipt_pin", "ALLOCATION_RECEIPT"), ("receipt_other_frozen", "ALLOCATION_RECEIPT"),
    ("vsel_file", "VSEL_MANIFEST"), ("results_not_empty", "OUT_NOT_EMPTY"), ("placeholder", "COMMAND_SCHEMA"),
    ("ensemble_without_primary", "COMMAND_SCHEMA"), ("frozen_tampered", "G3_INVENTORY"), ("head", "CODE_IDENTITY")])
def test_c5_stage_stops(tmp_path, monkeypatch, tamper, code):
    cmd, g3 = build(tmp_path, monkeypatch)
    probe = _stage(tmp_path, cmd, g3, tamper)
    rt = FakeRuntime(g3)
    with pytest.raises(G.StageStop) as exc:
        PI.run_c5(write(tmp_path, cmd), code_probe=probe, runtime=rt, n_boot=N_BOOT)
    assert exc.value.code == code
    if tamper == "vsel_file":                 # the select manifest is verified only after the model checks (H1)
        assert rt.calls == [("full", "fixture")]
    else:
        assert not rt.calls


@pytest.mark.parametrize(("rkw", "rc"), [({}, 0), ({"perturb": "full"}, 3)])
def test_s17_entry_prints_one_result_line(tmp_path, monkeypatch, capsys, rkw, rc):
    import s17_prelim_valsel_certify as S17

    cmd, g3 = build(tmp_path, monkeypatch)
    real = PI.run_c5
    monkeypatch.setattr(PI, "run_c5", lambda p: real(p, code_probe=probe_for(COMMIT), runtime=FakeRuntime(g3, **rkw),
                                                     n_boot=N_BOOT))
    assert S17.main([str(write(tmp_path, cmd))]) == rc
    line = capsys.readouterr().out.strip().splitlines()[-1]
    rec = json.loads(line[len(S17.RESULT_PREFIX):])
    assert line.startswith(S17.RESULT_PREFIX) and rec["receipt_sha256"] == _sha(
        tmp_path / "vsel" / "inference" / PI.INFERENCE_RECEIPT)
    assert rec["cells"][CELL]["status"] == ("DONE" if rc == 0 else "NOT_RUN")
