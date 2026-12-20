"""Synthetic end-to-end checks of C4 (G3 design R5 section 3; Codex review 130000Z H1, M1): admission evidence
validated before any reader, the allocation child, the select extract from child row locators, the select canvases
with the kernel/pilot agreement, staged outputs with the receipt last, select-side counts only. No real data."""
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

PILOT = Path(__file__).resolve().parents[1]
REPO = PILOT.parent
sys.path.insert(0, str(PILOT))
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(PILOT / "steps"))
sys.path.insert(0, str(PILOT / "tests"))
import synthetic_frozen as SF
from cxr_pilot import prelim_schema as SCHEMA
from cxr_pilot import prelim_valalloc as PV
from cxr_pilot import release_select as RS

_spec = importlib.util.spec_from_file_location("_valalloc_tests", PILOT / "tests" / "test_prelim_valalloc.py")
_vt = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_vt)
COMMIT = "a" * 40
MAIN = "b" * 40


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


CELL = "cnxt_grid"
GOLDEN: dict[str, Path] = {}


def _text_sha(text: str) -> str:
    return hashlib.sha256(text.encode("ascii")).hexdigest()


def role_text(role: str) -> str:
    return f"synthetic {role}\n"


ROW_TEXT = "| row |\n"
REVIEW_TEXT = f"# Review of {MAIN}\nVerdict: APPROVE.\n"


def admission() -> dict:
    """The admission evidence the C4 command of ``build`` carries; the synthetic C3r froze its rules under it."""
    return {"osf_registration": _text_sha(role_text("osf_registration")),
            "freeze1_record": _text_sha(role_text("freeze1_record")),
            "amendment": {"main_commit": MAIN, "row_sha256": _text_sha(ROW_TEXT),
                          "review_sha256": _text_sha(REVIEW_TEXT)}}


@pytest.fixture(scope="module", autouse=True)
def golden(tmp_path_factory):
    """One complete synthetic C3r output (real payloads, parity, calibration copies, CPU parity files) per module;
    each test copies it."""
    g = tmp_path_factory.mktemp("golden") / "g3"
    SF.build_g3(g, CELL, admission())
    GOLDEN["g3"] = g
    yield g
    GOLDEN.clear()


def frozen_copy(g3: Path, mutate=None) -> dict:
    entry = SF.copy_g3(GOLDEN["g3"], g3, CELL)
    if mutate is not None:
        mutate(g3)
        f = g3 / f"PRELIM_FROZEN_RULES_{CELL}.json"
        entry = {"path": str(f), "sha256": _sha(f)}
    return entry


def build(tmp: Path, monkeypatch, mutate=None):
    data = tmp / "data"
    data.mkdir()
    _vt.write_release(data, extra_master=[["S5", "S5.png", "x", "validation", "P1", "consolidation", "t"]])
    recs = json.loads((data / "release.json").read_text(encoding="utf-8"))
    recs.append({"StudyID": "S5", "ImageID": "S5.png", "findings": []})
    (data / "release.json").write_text(json.dumps(recs), encoding="utf-8")
    spike = np.zeros((100, 100), dtype=np.uint16)
    spike[0, 0] = 1000
    Image.fromarray(spike).save(data / "images" / "S5.png", "PNG")       # p99.5 == p0.5: X3, excluded
    hashed = []
    for role in RS.REQUIRED_ROLES:
        f = tmp / f"{role}.txt"
        f.write_bytes(role_text(role).encode("ascii"))
        hashed.append({"role": role, "path": str(f), "sha256": _sha(f)})
    pi = tmp / "pi_final.md"
    pi.write_text("synthetic FINAL\n", encoding="ascii")
    monkeypatch.setattr(RS, "PI_FINAL_1409_SHA256", _sha(pi))
    row = tmp / "amendment_row.md"
    row.write_bytes(ROW_TEXT.encode("ascii"))
    review = tmp / "amendment_review.md"
    review.write_bytes(REVIEW_TEXT.encode("ascii"))
    cohort = tmp / "Y_cohort.parquet"
    pd.DataFrame({"patient_id": ["padchest_gr/PT1"]}).to_parquet(cohort)
    frozen = frozen_copy(tmp / CELL / "g3", mutate)
    out = tmp / "vsel"
    out.mkdir()
    blobs, ksha = PV.kernel_identity(REPO)
    from cxr_audit.data.split_policy import load_split_policy

    cmd = {"schema": RS.COMMAND_SCHEMA, "code_commit": COMMIT, "policy": dict(RS.RUN_POLICY),
           "pi_answer_final": {"path": str(pi), "sha256": _sha(pi)},
           "amendment": {"main_commit": MAIN, "row": {"path": str(row), "sha256": _sha(row)},
                         "review": {"path": str(review), "sha256": _sha(review)}},
           "hashed_inputs": hashed, "frozen_rules": {"cnxt_grid": frozen}, "producers": {CELL: dict(PRODUCER)},
           "kernel": {"blobs": blobs, "kernel_sha256": ksha}, "binding_sha256": _sha(REPO / PV.BINDING_REL),
           "registry_sha256": _sha(REPO / PV.REGISTRY_REL), "splits_yaml_sha256": load_split_policy().sha256,
           "n_validation_public": 455,
           "paths": {"master_table": str(data / "master_table.csv"), "release_json": str(data / "release.json"),
                     "images": str(data / "images"), "train_cohort": str(cohort), "out": str(out)}}
    return cmd, out


def write_cmd(tmp: Path, cmd: dict) -> Path:
    p = tmp / "c4_command.json"
    p.write_text(json.dumps(cmd), encoding="utf-8")
    return p


PRODUCER = {"commit": COMMIT, "s16_sha256": "1" * 64, "stage_sha256": "2" * 64,     # synthetic_frozen's code record
            "launch_record_sha256": "8" * 64}                                     # + the C3r launch record's sha256


def clean_producer(repo, commit):
    """The pinned producer commit is HEAD (the same-commit case) and its blobs hash to the pinned values."""
    from cxr_pilot.prelim_g3_stage import PRODUCER_FILES

    return commit == COMMIT, {path: PRODUCER[key] for key, path in PRODUCER_FILES.items()}


def clean_probe(repo):
    return COMMIT, ""


@pytest.fixture
def public_count(monkeypatch):
    """The synthetic release has 5 validation studies; the command file must state the public 455, so the child
    configuration's count is rewritten to the synthetic size only for these tests."""
    real = PV.run_allocation
    monkeypatch.setattr(PV, "run_allocation", lambda cfg, **kw: real({**cfg, "n_validation_public": 5}, **kw))


def test_c4_end_to_end_and_parent_never_parses_other_identifiers(tmp_path, public_count, monkeypatch):
    cmd, out = build(tmp_path, monkeypatch)
    frames = []
    real_read_csv = pd.read_csv

    def spy(*a, **k):
        df = real_read_csv(*a, **k)
        frames.append(df)
        return df

    monkeypatch.setattr(pd, "read_csv", spy)                         # parent process only; the child is separate
    receipt = RS.run_c4(write_cmd(tmp_path, cmd), now="2026-11-22T12:00:00Z", code_probe=clean_probe, producer_probe=clean_producer)
    monkeypatch.setattr(pd, "read_csv", real_read_csv)
    sel = json.loads((out / "select_patients.json").read_text(encoding="utf-8"))["select_patient_ids"]
    all_val = {"P1", "P2", "P3"}
    non_select = all_val - {p[len("padchest_gr/"):] for p in sel}
    assert non_select                                                # the synthetic case has a gate half
    master = real_read_csv(Path(cmd["paths"]["master_table"]), dtype=str)
    non_select_studies = set(master.loc[master["PatientID"].isin(non_select), "StudyID"])
    seen = {str(v) for df in frames for col in df.columns for v in df[col].tolist()}
    assert not (seen & (non_select | non_select_studies | {"PT1", "T1", "X1", "SENTINEL_TEST_PATIENT"}))
    assert all(set(df.columns) in ({"split"}, {"StudyID", "ImageID", "PatientID", "split"}) for df in frames)
    assert sorted(p.name for p in out.iterdir()) == sorted((*RS.OUT_FILES, RS.RECEIPT))
    assert sorted(SCHEMA.validate_tree(out)) == ["MANIFEST.json", "allocation_receipt.json", "select_patients.json"]
    assert "padchest_gr/P1" in sel
    msel = real_read_csv(out / "master_select.csv", dtype=str)
    assert set("padchest_gr/" + msel["PatientID"]) == set(sel)
    index = pd.read_parquet(out / "canvas_512_index.parquet")
    canv = np.load(out / "canvas_512.npy")
    assert canv.shape == (int(index["eligible"].sum()), 512, 512) and np.isfinite(canv).all()
    assert index.loc[index["study_id"] == "S5", "eligible"].tolist() == [False]
    assert receipt["n_qc_excluded_select"] == 1 and receipt["amendment"]["main_commit"] == MAIN
    assert receipt["n_select_patients"] == len(sel) and receipt["n_select_studies"] == len(index)
    assert receipt["n_validation_studies_public"] == 455 and receipt["policy"] == RS.RUN_POLICY
    assert all(not any(w in k.lower() for w in ("gate", "stratum", "strata")) for k in receipt)


def _lp(g3: Path) -> dict:
    return json.loads((g3 / "load_parity.json").read_text(encoding="ascii"))


def on_parity(fn):
    """Change load_parity.json and re-bind its hash in the frozen file (so only the content is wrong)."""
    def mutate(g3):
        body, lp = SF.load_body(g3, CELL), _lp(g3)
        fn(lp)
        SF.rewrite(g3, CELL, body, lp)
    return mutate


def on_body(fn):
    """Change the frozen body (and, through ``fn``, files in g3) and rewrite the frozen file with its sidecar."""
    def mutate(g3):
        body = SF.load_body(g3, CELL)
        fn(body, g3)
        SF.rewrite(g3, CELL, body)
    return mutate


def _set(path, value):
    def fn(obj):
        for k in path[:-1]:
            obj = obj[k]
        obj[path[-1]] = value
    return fn


def _changed_payload(body, g3):
    from cxr_pilot import prelim_payload as PP

    pl = PP.load_payload(g3 / "T_full.npz")
    pl["c"] = pl["c"] + 1e-3
    body["transitions"]["T_full"]["sha256"] = PP.save_payload(g3 / "T_full.npz", pl)    # parity receipt left as is


def _fake_npz(body, g3):
    (g3 / "T_full.npz").write_bytes(b"synthetic text, not an npz archive\n")
    new = _sha(g3 / "T_full.npz")
    body["transitions"]["T_full"]["sha256"] = new
    lp = _lp(g3)
    lp["payloads"]["T_full"]["payload_sha256"] = new
    SF.rewrite(g3, CELL, body, lp)


def _calibration_values(body, g3):
    f = g3 / "calibration_fold2.json"
    cal = json.loads(f.read_text(encoding="ascii"))
    cal["t_model"] = 0.5
    f.write_text(json.dumps(cal), encoding="ascii")
    body["fold_bundles"]["2"]["calibration_sha256"] = _sha(f)        # hash re-bound; the values differ


def _skeleton_nested(body, g3):
    """Codex fix-check 2 probe 1, verbatim."""
    body["config"]["policy"] = {"placeholder": True}
    body["config"]["r27_constants"] = {"placeholder": True}
    body["config"]["transition"] = {"placeholder": True}
    body["inputs"]["c3_seal"] = {"placeholder": True}
    body["cross_validated"] = {"placeholder": True}
    body["eligibility"] = {k: [{"target": "placeholder"}] for k in body["eligibility"]}


def _wrong_code(body, g3):
    """Codex fix-check 2 probe 2, verbatim."""
    body["code"] = {"commit": "e" * 40, "s16_sha256": "0" * 64, "stage_sha256": "0" * 64}


def _decoder_changed(body, g3):
    name = body["predicate_features"][0]
    spec = {**body["decoders"][name]["spec"], "floor": -1.0}
    body["decoders"][name] = {"spec": spec, "sha256": SF.sha((json.dumps(spec, sort_keys=True, indent=2) + "\n").encode())}


def _cpu_receipt(fn):
    """Change cpu_parity.json and re-bind its hash in the frozen record (so only the content is wrong)."""
    def mutate(body, g3):
        f = g3 / "cpu_parity.json"
        rec = json.loads(f.read_text(encoding="ascii"))
        fn(rec)
        f.write_text(json.dumps(rec, sort_keys=True), encoding="ascii")
        body["cpu_parity"]["receipt_sha256"] = _sha(f)
        body["cpu_parity"]["verdicts"] = rec["verdicts"]
    return mutate


def _flip_cpu_verdict(rec):
    rec["results"]["fold1"]["verdict"] = "FAIL"
    rec["verdicts"]["fold1"] = "FAIL"


def _empty(key):
    return on_body(lambda body, g3: body.__setitem__(key, {}))


# Codex fix-check 3 (152000Z): its three own_probe.py cases, verbatim, then the targeted refusals of (a)-(e)
def _support_empty_counts(body, g3):
    for row in body["eligibility"]["data_support_checks"]:
        row["counts"] = {}
        row["details"] = {}


def _cv_nested_skeleton(body, g3):
    for key in body["cross_validated"]["by_ladder_level"]:
        body["cross_validated"]["by_ladder_level"][key] = {"placeholder": True}
    for fold in body["cross_validated"]["folds"]:
        fold["rules"] = [{"placeholder": True}] * (fold["n_rules"] + 1)


def _cv_precision_contradiction(body, g3):
    for row in body["cross_validated"]["rules"]:
        if row["status"] == "OK":
            row.update(matched=10, correct=0, precision=1.0, wilson_lb=1.0, wilson_ub=0.0)


def _support(i, **kw):
    def fn(body, g3):
        row = body["eligibility"]["data_support_checks"][i]
        row["counts"].update(kw.pop("counts", {}))
        row.update(kw)
    return on_body(fn)


def _gate(i, fn):
    return on_body(lambda body, g3: fn(body["eligibility"]["reconstruction_check"][i]))


def _cv(fn):
    return on_body(lambda body, g3: fn(body["cross_validated"]))


def _shift_held_out(cv):
    cv["folds"][0]["n_held_out"] += 1
    cv["folds"][1]["n_held_out"] -= 1        # the total is kept; anchors.npy/folds.npy disagree


def _fixture(fn, receipt=None):
    """Change cpu_parity_fixture.npz (and optionally cpu_parity.json) and re-bind both hashes in the frozen record."""
    def mutate(body, g3):
        f = g3 / "cpu_parity_fixture.npz"
        with np.load(f, allow_pickle=False) as z:
            fx = {k: z[k] for k in z.files}
        fn(fx)
        np.savez_compressed(f, **fx)
        body["cpu_parity"]["fixture_sha256"] = _sha(f)
        if receipt is not None:
            _cpu_receipt(receipt)(body, g3)
    return mutate


def _decisions_differ(fx):
    """fold1's CPU core logits move far across t_model on every row (a genuine decision difference)."""
    lg = fx["logits_cpu_1"].copy()
    lg[:, 0] = np.where(fx["logits_gpu_1"][:, 0] > 0, -50.0, 50.0)
    fx["logits_cpu_1"] = lg


def _fold1_fail(rec):
    rec["results"]["fold1"].update(decisions_equal=False, verdict="FAIL")
    rec["verdicts"]["fold1"] = "FAIL"


EMPTY = [("code", "FROZEN_CODE"), ("config", "FROZEN_CONFIG"), ("inputs", "FROZEN_INPUTS"),
         ("admission", "FROZEN_ADMISSION"), ("decoders", "FROZEN_DECODERS"), ("eligibility", "FROZEN_ELIGIBILITY"),
         ("cross_validated", "FROZEN_CROSS_VALIDATED"), ("baselines", "FROZEN_BASELINES"),
         ("tier_criteria", "FROZEN_TIER_CRITERIA"), ("cpu_parity", "FROZEN_CPU_PARITY"),
         ("full_train_bundle", "FROZEN_BUNDLES"), ("cut_points", "FROZEN_CUT_POINTS")]
REFUSALS = [
    ("parity_fail", on_parity(_set(["payloads", "T_full", "verdict"], "FAIL")), None, "LOAD_PARITY"),
    ("parity_empty", on_parity(lambda lp: lp.clear()), None, "LOAD_PARITY"),
    ("parity_verdict_only", on_parity(_set(["payloads", "T_full"], {"verdict": "PASS"})), None, "LOAD_PARITY_BINDING"),
    ("parity_payload_sha", on_parity(_set(["payloads", "t_f3", "payload_sha256"], "0" * 64)), None,
     "LOAD_PARITY_BINDING"),
    ("payload_changed_old_parity", on_body(_changed_payload), None, "LOAD_PARITY_BINDING"),
    ("payload_not_npz", on_body(_fake_npz), None, "FROZEN_PAYLOAD"),
    ("parity_dims", on_parity(lambda lp: lp["payloads"]["T_full"].update(a_dim=999, a_width=999)), None,
     "LOAD_PARITY_BINDING"),
    ("parity_rows", on_parity(_set(["payloads", "T_full", "rows_sha256"], "0" * 64)), None, "LOAD_PARITY_BINDING"),
    ("parity_nonfinite", on_parity(_set(["payloads", "T_full", "max_abs_diff"], None)), None, "LOAD_PARITY_BINDING"),
    ("parity_over_tol", on_parity(_set(["payloads", "T_full", "max_abs_diff"], 1e-9)), None, "LOAD_PARITY_BINDING"),
    ("tk_verdict_only", on_parity(_set(["tk_p_ridge", "2"], {"verdict": "PASS"})), None, "TK_PARITY_BINDING"),
    ("tk_payload_sha", on_parity(_set(["tk_p_ridge", "2", "payload_sha256"], "0" * 64)), None, "TK_PARITY_BINDING"),
    ("tk_shape", on_parity(_set(["tk_p_ridge", "2", "shape"], [1, 1])), None, "TK_PARITY_BINDING"),
    ("tk_rows", on_parity(_set(["tk_p_ridge", "2", "rows_sha256"], "0" * 64)), None, "TK_PARITY_BINDING"),
    ("tk_over_tol", on_parity(_set(["tk_p_ridge", "2", "max_abs_diff"], 1e-9)), None, "TK_PARITY_BINDING"),
    ("calibration_hash_missing", on_body(lambda body, g3: body["fold_bundles"]["2"].pop("calibration_sha256")), None,
     "FROZEN_BUNDLES"),
    ("calibration_file_changed", lambda g3: (g3 / "calibration_full.json").write_text("{}", encoding="ascii"), None,
     "FROZEN_CALIBRATION"),
    ("calibration_values_differ", on_body(_calibration_values), None, "FROZEN_CALIBRATION"),
    ("input_file_changed", lambda g3: np.save(g3 / "d_cf.npy", np.zeros(3, dtype=int)), None, "FROZEN_INPUT_FILES"),
    ("cpu_receipt_changed", lambda g3: (g3 / "cpu_parity.json").write_text("{}", encoding="ascii"), None,
     "FROZEN_CPU_PARITY"),
    ("unknown_key", on_body(lambda body, g3: body.__setitem__("extra", 1)), None, "FROZEN_CONTRACT"),
    ("frozen_incomplete", on_body(lambda body, g3: body.pop("rulebook")), None, "FROZEN_CONTRACT"),
    ("seed_wrong", on_body(lambda body, g3: body["config"].__setitem__("seed", 1)), None, "FROZEN_CONFIG"),
    ("admission_differs", on_body(lambda body, g3: body["admission"].__setitem__("osf_registration", "e" * 64)), None,
     "FROZEN_ADMISSION_DIFFERS"),
    *[(f"empty_{key}", _empty(key), None, code) for key, code in EMPTY],
    ("policy_recompute_skipped", None, "policy_skip", "POLICY_NOT_FINAL_1409"),
    ("policy_other_allowed", None, "policy_zero", "POLICY_NOT_FINAL_1409"),
    ("pi_final_other", None, "pi_final", "PI_ANSWER_FINAL"),
    ("review_not_approve", None, "review_changes", "AMENDMENT_NOT_APPROVED"),
    ("review_other_commit", None, "review_commit", "AMENDMENT_NOT_APPROVED"),
    ("code_head", None, "head", "CODE_IDENTITY"),
    ("code_dirty", None, "dirty", "CODE_IDENTITY"),
    ("train_cohort_none", None, "cohort_none", "TRAIN_COHORT_REQUIRED"),
    ("missing_role", None, "role", "HASHED_INPUT_MISSING"),
    ("out_not_empty", None, "out", "OUT_NOT_EMPTY"),
    # R5 addendum A1.2: the exact g3 inventory
    ("g3_extra_file", lambda g3: (g3 / "notes.txt").write_text("x", encoding="ascii"), None, "G3_INVENTORY"),
    ("g3_subfolder", lambda g3: (g3 / "sub").mkdir(), None, "G3_INVENTORY"),
    ("g3_missing_file", lambda g3: (g3 / "folds.npy").unlink(), None, "G3_INVENTORY"),
    ("g3_receipt_other_frozen", lambda g3: SF.write_receipt(g3, CELL, "0" * 64), None, "G3_INVENTORY"),
    # Codex fix-check 2 (143000Z): its two successful probes, then each skeleton part and the producer binding
    ("probe_skeleton_nested", on_body(_skeleton_nested), None, "FROZEN_POLICY"),
    ("probe_wrong_code_identity", on_body(_wrong_code), None, "FROZEN_CPU_PARITY"),   # CPU receipt names the commit
    ("wrong_source_hashes", on_body(lambda b, g3: b["code"].update(s16_sha256="0" * 64, stage_sha256="0" * 64)),
     None, "PRODUCER_IDENTITY"),
    ("skeleton_r27", on_body(lambda b, g3: b["config"].__setitem__("r27_constants", {"placeholder": True})), None,
     "FROZEN_POLICY"),
    ("skeleton_transition", on_body(lambda b, g3: b["config"].__setitem__("transition", {"placeholder": True})), None,
     "FROZEN_TRANSITION_CONFIG"),
    ("skeleton_seal", on_body(lambda b, g3: b["inputs"].__setitem__("c3_seal", {"placeholder": True})), None,
     "FROZEN_C3_SEAL"),
    ("skeleton_cross_validated", on_body(lambda b, g3: b.__setitem__("cross_validated", {"placeholder": True})),
     None, "FROZEN_CROSS_VALIDATED"),
    ("skeleton_eligibility", on_body(lambda b, g3: b.__setitem__(
        "eligibility", {k: [{"target": "placeholder"}] for k in b["eligibility"]})), None, "FROZEN_ELIGIBILITY"),
    ("seal_not_admitted", on_body(lambda b, g3: b["inputs"]["c3_seal"]["folds"]["2"].__setitem__("admitted", False)),
     None, "FROZEN_C3_SEAL"),
    ("ranking_reordered", on_body(lambda b, g3: b.__setitem__("ranking", b["ranking"][::-1])), None,
     "FROZEN_RANKING"),
    ("decoder_changed", on_body(_decoder_changed), None, "FROZEN_DECODERS"),
    ("nested_schema_other", on_body(lambda b, g3: b.__setitem__("nested_schema", "x/0")), None,
     "FROZEN_NESTED_SCHEMA"),
    ("cpu_image_other", on_body(_cpu_receipt(lambda r: r.__setitem__("image_id", "sha256:" + "0" * 64))), None,
     "FROZEN_CPU_PARITY"),
    ("cpu_verdict_inconsistent", on_body(_cpu_receipt(_flip_cpu_verdict)), None, "FROZEN_CPU_PARITY"),
    ("producer_not_ancestor", None, "producer_not_ancestor", "PRODUCER_IDENTITY"),
    ("producer_blob_differs", None, "producer_blob", "PRODUCER_IDENTITY"),
    ("producer_pin_differs", None, "producer_pin", "PRODUCER_IDENTITY"),
    ("producer_pin_missing", None, "producer_missing", "COMMAND_SCHEMA"),
    # Codex fix-check 3 (152000Z): its three successful probes, verbatim, then targeted refusals of (a)-(e)
    ("probe_support_empty_counts", on_body(_support_empty_counts), None, "FROZEN_ELIGIBILITY"),
    ("probe_cv_nested_skeleton", on_body(_cv_nested_skeleton), None, "FROZEN_CROSS_VALIDATED"),
    ("probe_cv_precision_contradiction", on_body(_cv_precision_contradiction), None, "FROZEN_CROSS_VALIDATED"),
    ("support_passed_flipped", _support(0, passed=False, reasons=["BINARY_SUPPORT"]), None, "FROZEN_ELIGIBILITY"),
    ("support_reason_dropped", _support(0, counts={"positive_patients": 3}), None, "FROZEN_ELIGIBILITY"),
    ("support_count_range", _support(0, counts={"observed_patients": 10 ** 6}), None, "FROZEN_ELIGIBILITY"),
    ("support_count_type", _support(0, counts={"anchor_rows": 60.0}), None, "FROZEN_ELIGIBILITY"),
    ("support_count_extra", _support(0, counts={"distinct_values": 4}), None, "FROZEN_ELIGIBILITY"),
    ("support_detail_added", _support(0, details={"BINARY_SUPPORT": "x"}), None, "FROZEN_ELIGIBILITY"),
    ("gate_lower_bound_reason_dropped", _gate(0, lambda r: r["improvement"].update(lower=-0.01)), None,
     "FROZEN_ELIGIBILITY"),
    ("gate_estimate_not_mae_ratio", _gate(0, lambda r: r["improvement"].update(estimate=r["improvement"]["estimate"]
                                                                              + 0.01)), None, "FROZEN_ELIGIBILITY"),
    ("gate_n_anchor_differs", _gate(0, lambda r: r.update(n_anchor_patients=r["n_anchor_patients"] + 1)), None,
     "FROZEN_ELIGIBILITY"),
    ("gate_brier_not_improved", _gate(0, lambda r: r.update(brier_cf=r["brier_baseline"] + 0.01)), None,
     "FROZEN_ELIGIBILITY"),
    ("gate_interval_reversed", _gate(0, lambda r: r["improvement"].update(lower=0.9, upper=0.8)), None,
     "FROZEN_ELIGIBILITY"),
    ("gate_ne_form", _gate(0, lambda r: r["improvement"].update(status="NE", reason="other")), None,
     "FROZEN_ELIGIBILITY"),
    ("cv_level_coverage", _cv(lambda cv: cv["by_ladder_level"]["default"].update(coverage=0.5)), None,
     "FROZEN_CROSS_VALIDATED"),
    ("cv_level_cases", _cv(lambda cv: cv["by_ladder_level"]["L1"].update(cases=1, coverage=1 / 60, fidelity=1.0)),
     None, "FROZEN_CROSS_VALIDATED"),
    ("cv_fidelity_not_pooled", _cv(lambda cv: cv.update(fidelity=0.9)), None, "FROZEN_CROSS_VALIDATED"),
    ("cv_fold_held_out_shifted", _cv(_shift_held_out), None, "FROZEN_CROSS_VALIDATED"),
    ("cv_fold_rule_default_first", _cv(lambda cv: cv["folds"][2]["rules"][0].update(is_default=False)), None,
     "FROZEN_CROSS_VALIDATED"),
    ("cv_wilson_off", _cv(lambda cv: cv["rules"][0].update(wilson_lb=cv["rules"][0]["wilson_lb"] - 0.01)), None,
     "FROZEN_CROSS_VALIDATED"),
    ("cv_rule_folds_repeated", _cv(lambda cv: cv["rules"][0].update(folds=[0, 0, 1, 2, 3])), None,
     "FROZEN_CROSS_VALIDATED"),
    ("cv_matched_over_held_out", _cv(lambda cv: cv["rules"][0].update(matched=61, correct=0, precision=0.0,
                                                                      wilson_lb=0.0, wilson_ub=0.0592)), None,
     "FROZEN_CROSS_VALIDATED"),
    ("cv_stability_mean", _cv(lambda cv: cv["stability"]["pairwise_folds"].update(exact_values=[0.5] * 10)), None,
     "FROZEN_CROSS_VALIDATED"),
    ("cv_stability_seeds", _cv(lambda cv: cv["stability"].update(seeds={})), None, "FROZEN_CROSS_VALIDATED"),
    ("cpu_decisions_flag_lie", on_body(_fixture(_decisions_differ)), None, "FROZEN_CPU_PARITY"),
    ("cpu_logits_nonfinite", on_body(_fixture(lambda fx: fx["logits_cpu_full"].__setitem__((0, 1), np.nan))), None,
     "FROZEN_CPU_PARITY"),
    ("cpu_logits_shape", on_body(_fixture(lambda fx: fx.__setitem__("logits_gpu_2", fx["logits_gpu_2"][:, :1]))),
     None, "FROZEN_CPU_PARITY"),
    ("cpu_logits_gpu_missing", on_body(_fixture(lambda fx: fx.pop("logits_gpu_full"))), None, "FROZEN_CPU_PARITY"),
    # Codex fix-check 4 (160000Z): its two cross-validation probes, verbatim, on the synthetic C3r output
    ("probe_cv_recurrence_omitted", _cv(lambda cv: next(r for r in cv["rules"] if r["recurrence"] > 0).update(
        recurrence=0, folds=[], status="NE", reason="recurs_in_no_fold_rulebook", matched=None, correct=None,
        precision=None, wilson_lb=None, wilson_ub=None)), None, "FROZEN_CROSS_VALIDATED"),
    ("probe_cv_jaccard_fabricated", _cv(lambda cv: [cv["stability"][k].update(
        exact=0.123456789, relaxed=0.123456789, exact_values=[0.123456789] * cv["stability"][k]["pairs"],
        relaxed_values=[0.123456789] * cv["stability"][k]["pairs"], undefined_pairs=0)
        for k in ("pairwise_folds", "folds_vs_final")]), None, "FROZEN_CROSS_VALIDATED"),
    ("producer_launch_record_missing", None, "launch_missing", "PRODUCER_IDENTITY"),
    ("producer_launch_record_format", None, "launch_format", "PRODUCER_IDENTITY"),
]


@pytest.mark.parametrize(("name", "mutate", "tamper", "code"), REFUSALS, ids=[r[0] for r in REFUSALS])
def test_c4_refuses_before_any_reader(tmp_path, monkeypatch, name, mutate, tamper, code):
    cmd, out = build(tmp_path, monkeypatch, mutate)
    probe, producer = clean_probe, clean_producer
    if tamper == "policy_skip":
        cmd["policy"] = {**cmd["policy"], "confirmatory": "recompute/1", "frame_source": "skipped/1"}
    elif tamper == "policy_zero":
        cmd["policy"] = {**cmd["policy"], "zero_eligible": "negative/1"}
    elif tamper == "pi_final":
        monkeypatch.setattr(RS, "PI_FINAL_1409_SHA256", "0" * 64)
    elif tamper in ("review_changes", "review_commit"):
        review = Path(cmd["amendment"]["review"]["path"])
        review.write_text(f"# Review of {MAIN}\nVerdict: CHANGES_REQUIRED.\n" if tamper == "review_changes"
                          else "# Review of another commit\nVerdict: APPROVE.\n", encoding="ascii")
        cmd["amendment"]["review"]["sha256"] = _sha(review)
    elif tamper == "head":
        def probe(repo):
            return "f" * 40, ""
    elif tamper == "dirty":
        def probe(repo):
            return COMMIT, "!! pilot/__pycache__/\n"
    elif tamper == "cohort_none":
        cmd["paths"]["train_cohort"] = None
    elif tamper == "role":
        cmd["hashed_inputs"] = cmd["hashed_inputs"][1:]
    elif tamper == "out":
        (out / "stray.txt").write_text("x", encoding="ascii")
    elif tamper == "producer_not_ancestor":
        def producer(repo, commit):
            return False, clean_producer(repo, commit)[1]
    elif tamper == "producer_blob":
        def producer(repo, commit):
            return True, {k: "9" * 64 for k in clean_producer(repo, commit)[1]}
    elif tamper == "producer_pin":
        cmd["producers"][CELL] = {**PRODUCER, "commit": "c" * 40}
    elif tamper == "producer_missing":
        cmd["producers"] = {}
    elif tamper == "launch_missing":
        cmd["producers"][CELL].pop("launch_record_sha256")
    elif tamper == "launch_format":
        cmd["producers"][CELL]["launch_record_sha256"] = "launch record"

    def forbidden(*a, **k):
        raise AssertionError("a reader ran before admission")

    monkeypatch.setattr(PV, "run_allocation", forbidden)
    monkeypatch.setattr(RS, "select_master", forbidden)
    monkeypatch.setattr(RS, "select_canvases", forbidden)
    before = sorted(p.name for p in out.iterdir())
    with pytest.raises(RS.C4Stop) as exc:
        RS.run_c4(write_cmd(tmp_path, cmd), code_probe=probe, producer_probe=producer)
    assert exc.value.code == code
    assert sorted(p.name for p in out.iterdir()) == before


def test_c4_admits_a_genuine_cpu_decision_fail(tmp_path, monkeypatch):
    """R5 4.6: a model whose CPU core decisions really differ from its GPU decisions is recorded FAIL and still
    admitted at C4 (C5 refuses that model); the recomputed decision equality must agree with the receipt."""
    cmd, out = build(tmp_path, monkeypatch, on_body(_fixture(_decisions_differ, receipt=_fold1_fail)))

    class Reached(Exception):
        pass

    def sentinel(*a, **k):
        raise Reached

    monkeypatch.setattr(PV, "run_allocation", sentinel)
    with pytest.raises(Reached):
        RS.run_c4(write_cmd(tmp_path, cmd), code_probe=clean_probe, producer_probe=clean_producer)
    assert not any(out.iterdir())


def test_c4_child_code_stops_before_any_output(tmp_path, public_count, monkeypatch):
    cmd, out = build(tmp_path, monkeypatch)
    (Path(cmd["paths"]["images"]) / "S3.png").unlink()
    with pytest.raises(RS.C4Stop) as exc:
        RS.run_c4(write_cmd(tmp_path, cmd), code_probe=clean_probe, producer_probe=clean_producer)
    assert exc.value.code == "ALLOCATION_EXIT_16" and not any(out.iterdir())


def test_c4_kernel_pilot_disagreement_stops_and_cleans(tmp_path, public_count, monkeypatch):
    from cxr_pilot import imaging

    cmd, out = build(tmp_path, monkeypatch)

    def refuse(*a, **k):
        raise ValueError("non-finite or constant image")

    monkeypatch.setattr(imaging, "to_canvas", refuse)
    with pytest.raises(RS.C4Stop) as exc:
        RS.run_c4(write_cmd(tmp_path, cmd), code_probe=clean_probe, producer_probe=clean_producer)
    assert exc.value.code == "KERNEL_PILOT_DISAGREE" and not any(out.iterdir())


def test_select_master_reads_only_the_given_rows(tmp_path, monkeypatch):
    cmd, _ = build(tmp_path, monkeypatch)
    master = Path(cmd["paths"]["master_table"])
    rows = RS.select_master(master, ["padchest_gr/P1"], [2, 6])
    assert sorted(rows["StudyID"]) == ["S1", "S5"] and list(rows.columns) == ["StudyID", "ImageID", "PatientID", "split"]
    for bad in ([], [6, 2], [2, 99], [0, 2]):
        with pytest.raises(RS.C4Stop):
            RS.select_master(master, ["padchest_gr/P1"], bad)


def test_c4_main_prints_counts_and_the_receipt_digest(tmp_path, monkeypatch, capsys):
    """The stdout lines the G3 launcher's c4 finish reads: select-side counts, then the receipt sha256."""
    (tmp_path / RS.RECEIPT).write_text('{"synthetic": 1}\n', encoding="ascii")
    cmd = tmp_path / "c4.json"
    cmd.write_text(json.dumps({"paths": {"out": str(tmp_path)}}), encoding="utf-8")
    counts = {"n_select_patients": 2, "n_select_studies": 3, "n_select_images": 3, "n_qc_excluded_select": 0}
    monkeypatch.setattr(RS, "run_c4", lambda path: dict(counts, extra="not printed"))
    assert RS.main([str(cmd)]) == 0
    lines = capsys.readouterr().out.strip().splitlines()
    assert json.loads(lines[0]) == counts and lines[1] == RS.RECEIPT_LINE + _sha(tmp_path / RS.RECEIPT)
    monkeypatch.setattr(RS, "run_c4", lambda path: (_ for _ in ()).throw(RS.C4Stop("X")))
    assert RS.main([str(cmd)]) == 2 and capsys.readouterr().out.strip() == "C4_STOP X"
