"""Synthetic controls for increment 3 commit 2 and its review fixes: inference, the validation pass and its freeze
receipt, the single test opening with the guarded test cache, and every refusal path (no validation cache, no code
commit, a STARTED record without COMPLETED, no freeze receipt, a tampered freeze receipt or frozen file, a second
opening, a test file touched before STARTED; review H1: a subset or duplicate --cells and an altered checkpoint of an
omitted cell; M1: a missing, invalid or late figure-selection record; M2: an absent, stale or partial train-analysis
receipt; M3: a changed analysis decisions payload), each before STARTED and without a protected read; the test
randomisation control (A11). One synthetic study (train, validation and sealed test archives), whose 24 study fits
are run by the real fit step on the CPU with a tiny stand-in network. No ISIC data; never study results.
Exploratory, not pre-registered."""
from __future__ import annotations

import builtins
import copy
import datetime
import io
import json
import sys
import zipfile
from pathlib import Path

ISIC = Path(__file__).resolve().parents[1]
for _p in (str(ISIC.parent / "src"), str(ISIC), str(ISIC / "steps"), str(ISIC / "scripts"), str(ISIC / "tests")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import analyze_train as AT
import fit as FIT
import inc3_study as ST
import numpy as np
import pytest
import test_opening as TO
import torch
import validation_pass as VP
from isic2017 import adapter as AD
from isic2017 import analysis as AN
from isic2017 import cache as C
from isic2017 import common as CM
from isic2017 import figures as FG
from isic2017 import fit_admission as FA
from isic2017 import infer as INF
from isic2017 import sealing as SE
from isic2017 import train as T

N_TRAIN, N_VAL, N_TEST = 40, 12, 14
CPU = torch.device("cpu")


@pytest.fixture(scope="module")
def tiny():
    mp = pytest.MonkeyPatch()
    mp.setattr(T, "build_isic_cell", ST.tiny_builder)
    yield
    mp.undo()


@pytest.fixture(scope="module")
def study(tmp_path_factory, tiny):
    s = ST.make_study(tmp_path_factory.mktemp("inc3s"), N_TRAIN, N_VAL, N_TEST)
    ST.analyse(s)                                                           # stage 6 precedes the validation pass
    return s


def _vp_args(study, *extra):
    return ["--config", str(study["cfg_path"]), "--run-config", str(study["run_path"]), "--allow-cpu",
            "--fit-device", "cpu", *extra]


def _vp_full(study, *extra):
    return _vp_args(study, "--code-commit", "abc123", "--figure-record", str(study["figure_record"]), *extra)


def _validation_paths(tmp: Path) -> list[str]:
    """The protected validation files: the cache members, the label-bearing cache RECEIPT (review N-H1), the
    extracted split and the raw validation files."""
    names = [f["name"] for f in ST.yaml.safe_load(ST.CFG_PATH.read_text())["data"]["files"]["validation"].values()]
    return [(tmp / "extracted" / "validation").as_posix(), (tmp / "cache" / "validation_").as_posix(),
            (tmp / "cache" / C.receipt_name("validation")).as_posix(), *((tmp / "raw" / n).as_posix() for n in names)]


def _refused_before_started(study, call, exc, match) -> None:
    """``call`` raises ``exc`` matching ``match`` with no protected validation read and no STARTED record."""
    tmp = study["tmp"]
    mp = pytest.MonkeyPatch()
    try:
        spy = _OpenSpy(mp, tmp / "never", _validation_paths(tmp))
        mp.setattr(VP.INF, "cell_inference", lambda *a, **k: pytest.fail("validation inference ran"))
        real_verify = C.verify_cache

        def verify(cache, split):                       # the train cache may be verified; validation never
            if split != "train":
                pytest.fail(f"the {split} cache was read")
            return real_verify(cache, split)
        mp.setattr(VP.C, "verify_cache", verify)
        with pytest.raises(exc, match=match):
            call()
    finally:
        mp.undo()
    assert not spy.events, spy.events[:3]
    assert not SE.records(_cfg(study), SE.VALIDATION_PASS)[0].exists()


def _cfg(study) -> dict:
    return FIT.load_all(str(study["cfg_path"]), str(study["run_path"]))


def _build_validation_cache(study) -> None:
    cfg = _cfg(study)
    tmp = study["tmp"]
    adm = C.check_partition("validation", tmp / "artifacts", lambda: FIT.verify_study_complete(cfg, CPU))
    C.build_cache(CM.load_config(study["cfg_path"]), "validation", C.split_inputs(tmp / "extracted", "validation"),
                  tmp / "cache", 1, tmp / "artifacts", {"x": "y"}, admission=adm)


def _test_paths(tmp: Path) -> list[str]:
    names = [f["name"] for f in ST.yaml.safe_load(ST.CFG_PATH.read_text())["data"]["files"]["test"].values()]
    return [*(Path(tmp / "raw" / n).as_posix() for n in names), (tmp / "extracted" / "test").as_posix(),
            (tmp / "cache" / "test_").as_posix(), (tmp / "cache" / "CACHE_RECEIPT_test").as_posix()]


class _OpenSpy:
    """Records every Python-level file open (builtins.open, io.open, ZipFile.open) with the state of a marker file."""

    def __init__(self, monkeypatch, marker: Path, watched: list[str]) -> None:
        self.events, self.marker, self.watched = [], marker, watched
        real_open, real_io, real_zip = builtins.open, io.open, zipfile.ZipFile.open

        def rec(f):
            p = Path(str(f)).as_posix() if isinstance(f, (str, Path)) else ""
            if any(p.startswith(w) for w in self.watched):
                self.events.append((p, self.marker.exists()))

        def o(f, *a, **k):
            rec(f)
            return real_open(f, *a, **k)

        def i(f, *a, **k):
            rec(f)
            return real_io(f, *a, **k)

        def z(zself, name, *a, **k):
            rec(zself.filename)
            return real_zip(zself, name, *a, **k)
        monkeypatch.setattr(builtins, "open", o)
        monkeypatch.setattr(io, "open", i)
        monkeypatch.setattr(zipfile.ZipFile, "open", z)


def _numeric_lists(obj) -> list[tuple[str, int]]:
    return [(p, len(v)) for p, v in ST.walk_numbers(obj)
            if v and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v)]


def _aggregate_only(text: str) -> None:
    assert "ISIC_" not in text
    bad = [x for x in _numeric_lists(json.loads(text)) if x[1] in (N_TRAIN, N_VAL, N_TEST)]
    assert not bad, bad


# ------------------------------------------------------------------------------------------------ unit checks
def test_opening_records_are_exclusive_and_a_started_record_stops(tmp_path):
    cfg = {"paths": {"artifacts": str(tmp_path)}}
    SE.refuse_if_started(cfg, SE.TEST_OPENING)
    started, sha = SE.write_started(cfg, SE.TEST_OPENING, {"x": 1})
    assert started.is_file() and CM.file_sha256(started) == sha and not list(tmp_path.rglob("*.tmp"))
    with pytest.raises(SE.SealStop, match="without COMPLETED: STOP"):
        SE.refuse_if_started(cfg, SE.TEST_OPENING)
    with pytest.raises(SE.SealStop):
        SE.exclusive_write_json(started, {"other": True})                  # never replaced
    assert CM.file_sha256(started) == sha
    SE.write_completed(cfg, SE.TEST_OPENING, {"y": 2})
    with pytest.raises(SE.SealStop, match="already COMPLETED"):
        SE.refuse_if_started(cfg, SE.TEST_OPENING)
    with pytest.raises(SE.SealStop):
        SE.write_completed(cfg, SE.VALIDATION_PASS, {})                     # COMPLETED needs STARTED


def test_predict_views_matches_the_ported_tta(tiny, tmp_path):
    arr = np.random.default_rng(0).integers(0, 256, size=(3, 512, 512, 3)).astype(np.uint8)
    np.save(tmp_path / "c.npy", arr)
    torch.manual_seed(0)
    model = ST.tiny_builder("rn50_grid", 2, "w", "s").eval()
    run = {"num_workers": 0, "prefetch_factor": 2, "eval_batch": 2}
    im = {"imagenet_mean": [0.485, 0.456, 0.406], "imagenet_std": [0.229, 0.224, 0.225]}
    L0, L8, A = INF.predict_views(model, tmp_path / "c.npy", 3, im, run, CPU)
    ds = T.CanvasRGBSet(tmp_path / "c.npy", np.arange(3), np.zeros((3, 2), np.float32), 0, False)
    P0, PA, _ = T.predict(model, T.loader(ds, 2, run), im, CPU)
    P8, _, _ = T.predict(model, T.loader(ds, 2, run), im, CPU, tta=True)
    assert np.allclose(L0, P0) and np.allclose(L8, P8, atol=1e-6) and np.array_equal(A, PA)
    assert not np.allclose(L0, L8)                                          # the tiny model is not D4-invariant


# ------------------------------------------------------------------------------------------------ the sealed flow
def test_validation_pass_refuses_without_the_validation_cache(study, monkeypatch):
    tmp = study["tmp"]
    spy = _OpenSpy(monkeypatch, tmp / "never", _validation_paths(tmp))
    with pytest.raises(SE.SealStop, match="validation cache admission witness is missing"):
        VP.main(_vp_full(study))
    assert not spy.events and not SE.records(_cfg(study), SE.VALIDATION_PASS)[0].exists()


def test_test_opening_refuses_without_a_freeze_receipt(study, monkeypatch):
    tmp = study["tmp"]
    spy = _OpenSpy(monkeypatch, tmp / "never", _test_paths(tmp))
    for f in ("verify", "extract"):
        monkeypatch.setattr(TO.DL, f, lambda *a, **k: pytest.fail("a test file was touched"))
    with pytest.raises(SE.SealStop, match="VALIDATION_PASS_COMPLETED"):
        TO.main(_vp_args(study))
    assert not spy.events and not SE.records(_cfg(study), SE.TEST_OPENING)[0].exists()


def test_validation_pass_crash_leaves_a_stop(study, monkeypatch, tmp_path):
    """STARTED without COMPLETED (a crash after STARTED) refuses every rerun; the real sealing tree is untouched."""
    _build_validation_cache(study)
    monkeypatch.setattr(SE, "seal_dir", lambda cfg: tmp_path / "sealing")
    monkeypatch.setattr(SE, "frozen_dir", lambda cfg: tmp_path / "frozen")
    with pytest.raises(SE.SealStop, match="code commit"):
        VP.main(_vp_args(study, "--figure-record", str(study["figure_record"])))   # refused before STARTED
    assert not (tmp_path / "sealing").exists()

    def crash(*a, **k):
        raise RuntimeError("node failure")
    monkeypatch.setattr(VP.INF, "cell_inference", crash)
    with pytest.raises(RuntimeError, match="node failure"):
        VP.main(_vp_full(study))
    assert (tmp_path / "sealing" / "VALIDATION_PASS_STARTED.json").is_file()
    assert not (tmp_path / "sealing" / "VALIDATION_PASS_COMPLETED.json").exists()
    with pytest.raises(SE.SealStop, match="without COMPLETED: STOP"):
        VP.main(_vp_full(study))
    # N-H1: after STARTED the protected receipt is re-hashed against the witness; a mismatch is a STOP after STARTED
    wf = study["tmp"] / "cache" / C.witness_name("validation")
    orig = wf.read_bytes()
    w = json.loads(orig)
    w["protected_receipt"]["sha256"] = "0" * 64
    monkeypatch.setattr(SE, "seal_dir", lambda cfg: tmp_path / "sealing2")
    try:
        wf.write_text(json.dumps(w), encoding="utf-8")
        with pytest.raises(SE.SealStop, match="differs from the digest its admission witness binds"):
            VP.main(_vp_full(study))
    finally:
        wf.write_bytes(orig)
    assert (tmp_path / "sealing2" / "VALIDATION_PASS_STARTED.json").is_file()
    assert not (tmp_path / "sealing2" / "VALIDATION_PASS_COMPLETED.json").exists()


def test_validation_pass_n_h1_reads_only_the_label_free_witness_before_started(study):
    """N-H1: the cache step published a label-free witness (no label-derived aggregate, the 24 fit hashes, the
    protected receipt's digest); a stale or altered witness refuses before STARTED with zero reads of the receipt or
    any other label-bearing validation file."""
    tmp = study["tmp"]
    wf = tmp / "cache" / C.witness_name("validation")
    orig = wf.read_bytes()
    w = json.loads(orig)
    assert w["label_free"] is True and w["schema"] == C.WITNESS_SCHEMA
    assert not {"aggregates", "members", "diagnosis_counts", "pattern_present_counts"} & set(w)
    assert "diagnosis" not in orig.decode() and "present" not in orig.decode()
    assert set(w["validation_admission"]["fits"]) == VP.study_fit_keys()
    assert w["protected_receipt"] == {"name": C.receipt_name("validation"),
                                      "sha256": CM.file_sha256(tmp / "cache" / C.receipt_name("validation"))}
    fits = w["validation_admission"]["fits"]
    bad_fits = {**w["validation_admission"], "fits": {**fits, "rn50_gap/2": "0" * 64}}
    try:
        for change, match in ((dict(w, config_sha256="0" * 64), "binds another config"),
                              (dict(w, train_cache_receipt_sha256="0" * 64), "binds another train cache"),
                              (dict(w, validation_audit_sha256="0" * 64), "binds another validation audit"),
                              (dict(w, validation_admission=bad_fits), "not admitted by exactly"),
                              (dict(w, label_free=False), "not a label-free"),
                              (dict(w, protected_receipt={"name": "x.json", "sha256": "0" * 64}), "not a label-free")):
            wf.write_text(json.dumps(change), encoding="utf-8")
            _refused_before_started(study, lambda: VP.main(_vp_full(study)), SE.SealStop, match)
    finally:
        wf.write_bytes(orig)


def test_validation_pass_h1_requires_exactly_the_four_cells_and_all_24_fits(study):
    """H1: a subset or duplicate --cells is refused, and the full 24-fit verifier runs whatever --cells says: an
    altered checkpoint of a cell omitted from --cells is refused. No STARTED record, no protected read."""
    _refused_before_started(study, lambda: VP.main(_vp_full(study, "--cells", "rn50_grid")), SE.SealStop,
                            "exactly the four configured cells")
    _refused_before_started(study, lambda: VP.main(_vp_full(study, "--cells", "rn50_grid", "rn50_gap", "cnxt_grid",
                                                            "cnxt_gap", "rn50_grid")), SE.SealStop, "duplicate cells")
    _refused_before_started(study, lambda: VP.main(_vp_full(study, "--cells", "rn50_grid", "rn50_grid", "cnxt_grid",
                                                            "cnxt_gap")), SE.SealStop, "duplicate cells")
    ck = INF.ckpt_file(_cfg(study), "cnxt_gap", "2")
    orig = ck.read_bytes()
    try:
        ck.write_bytes(orig + b"\0")                                        # a cell the caller leaves out
        _refused_before_started(study, lambda: VP.main(_vp_full(study, "--cells", "rn50_grid")), AD.AdapterError,
                                "cnxt_gap")
        _refused_before_started(study, lambda: VP.main(_vp_full(study)), AD.AdapterError, "cnxt_gap")
    finally:
        ck.write_bytes(orig)


def _mel(rec) -> list[dict]:
    return [q for q in rec["queried"] if q["stratum"] == "melanoma"]


def _url(i: str) -> str:
    return f"https://api.isic-archive.com/api/v2/images/{i}/"


def test_validation_pass_m1_requires_a_valid_record_with_its_a8_walk(study, tmp_path):
    """M1 / R-M1b: the A.8 record is mandatory and valid, its candidates and walk recomputed from the verified train
    Part 2 / Part 3: a selected pattern-absent image, an omitted earlier eligible candidate, missing retrieval
    evidence and unsupported shortfall or empty declarations are refused, each before STARTED and without any
    protected read; so is a valid record that is not the admitted one (R-M1a)."""
    with pytest.raises(SystemExit):                                         # --figure-record is required
        VP.main(_vp_args(study, "--code-commit", "abc"))
    cfg = _cfg(study)
    _refused_before_started(study, lambda: VP.run(cfg, T.CELL_IDS, CPU, CPU, "abc", None, CM.get_logger("t")),
                            SE.SealStop, "mandatory")
    _refused_before_started(study, lambda: VP.main(_vp_args(study, "--code-commit", "abc", "--figure-record",
                                                            str(tmp_path / "absent.json"))), SE.SealStop, "missing")
    good = json.loads(study["figure_record"].read_bytes())
    src = FG.load_train_sources(cfg, cfg["paths"]["raw"])
    order = FG.candidates(src["diagnosis"], src["requirement"], cfg["analysis"]["figures"]["salt"])["melanoma"]
    plain = sorted(i for i, d in src["diagnosis"].items() if d == "melanoma" and not src["requirement"][i])
    assert good["strata"]["melanoma"]["disposition"] == "complete" and len(order) > 4 and plain

    def variant(mutate):
        rec = copy.deepcopy(good)
        mutate(rec)
        return rec

    def absent(rec):                                    # a pattern-absent image selected (walk entry and selection)
        _mel(rec)[0].update(isic_id=plain[0], url=_url(plain[0]))
        rec["strata"]["melanoma"]["main"][0]["isic_id"] = plain[0]

    def omitted(rec):                                   # a walk over candidates 2-5: the first eligible is skipped
        new = [dict(_mel(rec)[0], isic_id=i, url=_url(i), outcome="main" if k < 2 else "supplement")
               for k, i in enumerate(order[1:5])]
        rec["queried"] = new + [q for q in rec["queried"] if q["stratum"] != "melanoma"]
        rec["strata"]["melanoma"].update(main=[{k: q[k] for k in FG.IMAGE_KEYS} for q in new[:2]],
                                         supplement=[{k: q[k] for k in FG.IMAGE_KEYS} for q in new[2:]])

    def shortfall(rec):                                 # 3 walked, no refusal, candidates left: unsupported
        last = _mel(rec)[-1]
        rec["queried"] = [q for q in rec["queried"] if q is not last]
        rec["strata"]["melanoma"].update(supplement=rec["strata"]["melanoma"]["supplement"][:1], n_eligible=3,
                                         disposition="shortfall", walk_end="exhausted", reason="only 3")

    def empty(rec):                                     # nothing walked although candidates exist: unsupported
        rec["queried"] = [q for q in rec["queried"] if q["stratum"] != "melanoma"]
        rec["strata"]["melanoma"].update(main=[], supplement=[], n_eligible=0, disposition="empty",
                                         walk_end="no_candidates", reason="none")
    cases = ((dict(good, schema="other"), "another schema"),
             (variant(lambda r: r["rule"].update(eligible_licences=["CC-0", "CC-BY", "CC-BY-NC"])), "rule differs"),
             (variant(lambda r: _mel(r)[0].update(copyright_license="CC-BY-NC")), "outcome main needs"),
             (variant(absent), "pattern-absent"), (variant(omitted), f"candidate {order[0]} .*omitted"),
             (variant(lambda r: _mel(r)[1].pop("response_sha256")), "missing retrieval evidence"),
             (variant(lambda r: _mel(r)[1].update(retrieved_utc=None)), "missing retrieval evidence"),
             (variant(shortfall), "melanoma: unsupported stop"), (variant(empty), "melanoma: unsupported stop"),
             (variant(lambda r: r["sources"]["part3"].update(bytes=1)), "part3 source identity differs"))
    for i, (rec, match) in enumerate(cases):
        f = tmp_path / f"fig{i}.json"
        f.write_text(json.dumps(rec), encoding="utf-8")
        _refused_before_started(study, lambda f=f: VP.main(_vp_args(study, "--code-commit", "abc", "--figure-record",
                                                                    str(f))), SE.SealStop, f"M1: .*{match}")
    f = tmp_path / "notjson.json"
    f.write_text("{", encoding="utf-8")
    _refused_before_started(study, lambda: VP.main(_vp_args(study, "--code-commit", "abc", "--figure-record", str(f))),
                            SE.SealStop, "not valid JSON")
    f = tmp_path / "same_content_other_bytes.json"                          # valid, but not the admitted bytes
    f.write_text(json.dumps(good, indent=1), encoding="utf-8")
    _refused_before_started(study, lambda: VP.main(_vp_args(study, "--code-commit", "abc", "--figure-record", str(f))),
                            SE.SealStop, "not the one admitted before the first fit")


def test_validation_pass_r_m1a_requires_the_admission_before_every_fit(study):
    """R-M1a: the record's admission witness exists and every fit start record (smoke and the 24 study fits) binds it
    and is later than it; a fit that started before the admission (a record admitted after the true start, or after
    the smoke fit), a missing smoke or study start, a start under another admission, a missing witness or an altered
    admitted copy refuse before STARTED without any protected read."""
    sd = study["tmp"] / "artifacts" / "sealing"
    starts = sorted((sd / FA.STARTS).glob("*.json"))
    smoke = [f for f in starts if "_smoke_" in f.name]
    one = [f for f in starts if "_study_rn50_grid_3_" in f.name]
    assert len(smoke) == 1 and len(one) == 1 and len(starts) == 25
    w = json.loads((sd / FA.WITNESS_NAME).read_bytes())
    assert w["fit_traces_found"] == [] and w["figure_record_sha256"] == CM.file_sha256(study["figure_record"])
    early = (FA.parse_us(w["utc"]) - datetime.timedelta(microseconds=1)).strftime(FA.US_FORMAT)
    hold = study["tmp"] / "hold"
    hold.mkdir()

    def refused(match):
        _refused_before_started(study, lambda: VP.main(_vp_full(study)), SE.SealStop, f"M1: .*{match}")
    for f in (smoke[0], one[0]):                       # a start before the admission: smoke, then a study fit
        orig = f.read_bytes()
        try:
            f.write_bytes(json.dumps(dict(json.loads(orig), utc=early)).encode())
            refused("before the figure admission")
            f.write_bytes(json.dumps(dict(json.loads(orig), witness_sha256="0" * 64)).encode())
            refused("another figure admission")
        finally:
            f.write_bytes(orig)
    for f, match in ((smoke[0], "no smoke-fit start record"), (one[0], "without a start record.*rn50_grid/3"),
                     (sd / FA.WITNESS_NAME, "FIGURE_ADMISSION.json is missing")):
        try:
            f.replace(hold / f.name)
            refused(match)
        finally:
            (hold / f.name).replace(f)
    copy_ = sd / FA.RECORD_NAME
    orig = copy_.read_bytes()
    try:
        copy_.write_bytes(orig + b" ")
        refused("differs from the admission witness")
    finally:
        copy_.write_bytes(orig)


def test_validation_pass_m2_requires_the_current_all_cell_train_analysis_receipt(study):
    """M2: an absent, stale (config, output) or partial ANALYZE_TRAIN receipt refuses the pass before STARTED."""
    res = study["tmp"] / "results" / "train_analysis"
    rf, out = res / AT.RECEIPT, res / "rn50_grid.json"
    orig_r, orig_o = rf.read_bytes(), out.read_bytes()
    rec = json.loads(orig_r)
    partial = dict(rec, cells=["rn50_grid", "rn50_gap"],
                   outputs={k: v for k, v in rec["outputs"].items() if k.startswith("rn50") or k == "factorial.json"},
                   fold_complete_receipts_sha256={k: v for k, v in rec["fold_complete_receipts_sha256"].items()
                                                  if k.startswith("rn50")})
    try:
        rf.unlink()
        _refused_before_started(study, lambda: VP.main(_vp_full(study)), SE.SealStop, "M2: .* is absent")
        for data, match in ((dict(rec, config_sha256="0" * 64), "stale \\(config"),
                            (partial, "partial"),
                            (dict(rec, outputs={**rec["outputs"], "rn50_grid.json": "0" * 64}), "stale: the output")):
            rf.write_bytes(json.dumps(data).encode())
            _refused_before_started(study, lambda: VP.main(_vp_full(study)), SE.SealStop, f"M2: .*{match}")
        rf.write_bytes(orig_r)
        out.write_bytes(orig_o + b" ")                                      # a changed aggregate output
        _refused_before_started(study, lambda: VP.main(_vp_full(study)), SE.SealStop, "M2: .*stale: the output")
    finally:
        rf.write_bytes(orig_r)
        out.write_bytes(orig_o)


def test_changed_analysis_decisions_payload_is_refused_at_validation(study, monkeypatch, tmp_path):
    """M3: a payload with other machine values stops at load; a re-worded payload (other SHA-256) no longer matches
    the train-analysis receipt and the decision records, so the validation pass refuses before STARTED."""
    real = AN.DECISIONS_FILE
    raw = real.read_bytes()
    assert b"criterion2_min_lower: 0.70" in raw
    other = tmp_path / "decisions_values.yaml"
    other.write_bytes(raw.replace(b"criterion2_min_lower: 0.70", b"criterion2_min_lower: 0.75"))
    monkeypatch.setattr(AN, "DECISIONS_FILE", other)
    _refused_before_started(study, lambda: VP.main(_vp_full(study)), AN.AnalysisStop, "A10")
    reworded = tmp_path / "decisions_text.yaml"
    reworded.write_bytes(raw + b"# a re-worded payload: the same values, another SHA-256\n")
    assert AN.load_decisions(reworded)[1] != AN.load_decisions(real)[1]
    monkeypatch.setattr(AN, "DECISIONS_FILE", reworded)
    _refused_before_started(study, lambda: VP.main(_vp_full(study)), SE.SealStop,
                            "M2: .*stale \\(settings, analysis decisions payload")


def test_validation_pass_freezes_everything(study, monkeypatch):
    tmp = study["tmp"]
    cfg = _cfg(study)
    started, completed = SE.records(cfg, SE.VALIDATION_PASS)
    spy = _OpenSpy(monkeypatch, started, _validation_paths(tmp))
    calls, real_fit, real_book = [], AN.fit_transition, AN.fit_rulebook
    sha = AN.settings(cfg)["analysis_decisions_sha256"]

    def ordered(real):                                  # the full-train record (with the payload) precedes both
        def f(*a, **k):
            recs = list(SE.frozen_dir(cfg).rglob("decision_record.json"))
            calls.append(len(recs))
            assert recs and all(json.loads(r.read_text())["analysis_decisions_sha256"] == sha for r in recs)
            return real(*a, **k)
        return f
    monkeypatch.setattr(AN, "fit_transition", ordered(real_fit))
    monkeypatch.setattr(AN, "fit_rulebook", ordered(real_book))
    fig = study["figure_record"]
    assert VP.main(_vp_full(study)) == 0
    assert calls == [1, 1, 2, 2, 3, 3, 4, 4]
    assert spy.events and all(s for _, s in spy.events)                     # every validation read after STARTED
    receipt = (tmp / "cache" / C.receipt_name("validation")).as_posix()     # N-H1: the receipt too, after STARTED
    assert any(p == receipt for p, _ in spy.events) and all(s for p, s in spy.events if p == receipt)
    assert started.is_file() and completed.is_file()
    body = json.loads((SE.frozen_dir(cfg) / SE.FREEZE_NAME).read_text())
    assert json.loads(completed.read_text())["freeze_receipt_sha256"] == CM.file_sha256(SE.frozen_dir(cfg) / SE.FREEZE_NAME)
    assert body["code_commit"] == "abc123" and body["config_sha256"] == cfg["_config_sha256"]
    assert body["figure_selection_record_sha256"] == CM.file_sha256(fig)
    assert CM.file_sha256(SE.frozen_dir(cfg) / VP.FIGURE_RECORD) == CM.file_sha256(fig)
    fs = body["figure_selection"]                                           # R-M1a: admission and fit starts
    seal = tmp / "artifacts" / "sealing"
    assert fs["schema"] == FG.SCHEMA and fs["admission"]["witness_sha256"] == CM.file_sha256(seal / FA.WITNESS_NAME)
    assert body["bound_files"][str(seal / FA.WITNESS_NAME)] == fs["admission"]["witness_sha256"]
    assert fs["fit_starts"]["n_start_records"] == 25 and fs["fit_starts"]["n_study_fits_covered"] == 24
    assert fs["fit_starts"]["first_start_utc"] > fs["admission"]["utc"]
    assert sum(1 for f in body["bound_files"] if Path(f).parent.name == FA.STARTS) == 25
    assert fs["derived_first_study_fit_training_start"]["utc"] >= fs["admission"]["utc"][:19]
    st_rec = json.loads(started.read_text())                                # N-H1: STARTED binds the witness
    wsha = CM.file_sha256(tmp / "cache" / C.witness_name("validation"))
    assert st_rec["validation_cache_witness_sha256"] == wsha == body["validation_cache_witness_sha256"]
    assert st_rec["validation_cache_receipt_sha256"] == CM.file_sha256(tmp / "cache" / C.receipt_name("validation"))
    assert st_rec["figure_admission_sha256"] == fs["admission"]["witness_sha256"]
    assert body["analysis_decisions_sha256"] == sha == AN.sha256_bytes(AN.DECISIONS_FILE.read_bytes())
    atr = tmp / "results" / "train_analysis" / AT.RECEIPT
    assert body["analyze_train_receipt_sha256"] == CM.file_sha256(atr) and body["bound_files"][str(atr)]
    assert str(AN.DECISIONS_FILE) in body["bound_files"]
    assert sorted(body["per_cell"]) == sorted(T.CELL_IDS) and len(body["study_fits"]) == 24
    sens = body["sensitivity_seeds"]                                        # PI FINAL 1526: reported, not bound
    assert sens == json.loads(started.read_text())["sensitivity_seeds"] and sens["primary_seed"] == 1
    assert {k: v["status"] for k, v in sens["seeds"].items()} == {"seed2": "not_run", "seed3": "not_run"}
    assert sens["declaration"] is None and sens["start_records"] == {} and "sensitivity" in sens["role"]
    assert "sensitivity_files" not in fs["fit_starts"] and "sensitivity_started" not in fs["fit_starts"]
    assert set(body["study_fits"]) == VP.study_fit_keys()
    ck = [f for f in body["bound_files"] if f.endswith("best.pt")]
    assert len(ck) == 24                                                    # every weight hash
    for cell, e in body["per_cell"].items():
        assert set(e["variants"]) == set(INF.VARIANTS)
        assert all(set(v["temperatures"]) == set(AD.HEADS) and 0 < v["t_model"] <= 1 for v in e["variants"].values())
        rec = AN.load_decision_record(SE.frozen_dir(cfg) / cell / "decision_record.json", e["decision_record_sha256"])
        assert rec["T0"] == e["variants"]["full"]["temperatures"]["Y_melanoma"]
        assert rec["t_model"] == e["variants"]["full"]["t_model"] and rec["analysis_decisions_sha256"] == sha
        assert set(e["decoders"]) == set(AN.PRESENCE) and isinstance(e["cut_points"], dict)
        assert e["qualified_label"] == AN.QUALIFIED_LABEL
    text = (tmp / "results" / "validation_pass" / VP.RESULTS).read_text()
    assert "CERTIFIED" not in text and AN.QUALIFIED_LABEL in text           # never certification on validation
    res = json.loads(text)["cells"]["rn50_grid"]
    assert all(g["label"] == AN.QUALIFIED_LABEL for g in res["validation_agreement"]["full_split"])
    assert res["rulebook"]["rule_attributes"] == list(AN.RULE_TARGETS)      # A1, and A2/A3 with reasons
    assert all(d["reason"] for d in res["rulebook"]["dropped_attributes"])
    _aggregate_only(text)
    with pytest.raises(SE.SealStop, match="already COMPLETED"):
        VP.main(_vp_full(study))


def test_test_opening_refuses_a_tampered_freeze(study, monkeypatch):
    tmp = study["tmp"]
    cfg = _cfg(study)
    for f in ("verify", "extract"):
        monkeypatch.setattr(TO.DL, f, lambda *a, **k: pytest.fail("a test file was touched"))
    monkeypatch.setattr(TO.SE, "build_test_cache", lambda *a, **k: pytest.fail("the test cache was built"))
    spy = _OpenSpy(monkeypatch, tmp / "never", _test_paths(tmp))
    receipt = SE.frozen_dir(cfg) / SE.FREEZE_NAME
    book = SE.frozen_dir(cfg) / "rn50_grid" / "rulebook.json"
    orig_r, orig_b = receipt.read_bytes(), book.read_bytes()
    body = json.loads(orig_r)
    body["per_cell"]["rn50_grid"]["variants"]["full"]["t_model"] = 0.01   # a changed threshold
    resealed = dict(body, body_sha256=SE.body_sha256(body))
    try:
        for data, match in ((json.dumps(body).encode(), "differs from the one the validation pass completed"),
                            (json.dumps(resealed).encode(), "differs from the one the validation pass completed")):
            receipt.write_bytes(data)
            with pytest.raises(SE.SealStop, match=match):
                TO.main(_vp_args(study))
        receipt.write_bytes(orig_r)
        book.write_bytes(orig_b + b" ")                                     # a changed frozen rulebook
        with pytest.raises(SE.SealStop, match="frozen file differs"):
            TO.main(_vp_args(study))
    finally:
        receipt.write_bytes(orig_r)
        book.write_bytes(orig_b)
    cfg2 = copy.deepcopy(study["cfg"])
    cfg2["analysis"]["rules"]["discovery"]["max_rules"] = 49                 # another config: not the frozen one
    cp, rp = ST.write_cfg(tmp / "otherconfig", cfg2, study["run_path"])
    with pytest.raises(SE.SealStop, match="config differs"):
        TO.main(["--config", str(cp), "--run-config", str(rp), "--allow-cpu", "--fit-device", "cpu"])
    # H1: exactly the four cells, each once; the full 24-fit verifier whatever --cells says
    with pytest.raises(SE.SealStop, match="exactly the four configured cells"):
        TO.main(_vp_args(study, "--cells", "rn50_grid"))
    with pytest.raises(SE.SealStop, match="duplicate cells"):
        TO.main(_vp_args(study, "--cells", "rn50_grid", "rn50_gap", "cnxt_grid", "cnxt_gap", "cnxt_gap"))
    ck = INF.ckpt_file(cfg, "cnxt_gap", "2")
    fold_a = tmp / "artifacts" / "cnxt_gap" / "fold2" / "A.npy"             # a fit member the freeze does not bind
    orig_c, orig_a = ck.read_bytes(), fold_a.read_bytes()
    try:
        ck.write_bytes(orig_c + b"\0")
        with pytest.raises(SE.SealStop, match="frozen file differs"):
            TO.main(_vp_args(study, "--cells", "rn50_grid"))
        ck.write_bytes(orig_c)
        fold_a.write_bytes(orig_a[:-8] + bytes(8))
        assert str(fold_a) not in json.loads(receipt.read_bytes())["bound_files"]
        for extra in (("--cells", "rn50_grid"), ()):
            with pytest.raises(AD.AdapterError, match="cnxt_gap"):
                TO.main(_vp_args(study, *extra))
    finally:
        ck.write_bytes(orig_c)
        fold_a.write_bytes(orig_a)
    # M3: a re-worded analysis decisions payload (another SHA-256) is not the frozen one
    reworded = tmp / "decisions_reworded.yaml"
    reworded.write_bytes(AN.DECISIONS_FILE.read_bytes() + b"# re-worded\n")
    monkeypatch.setattr(AN, "DECISIONS_FILE", reworded)
    with pytest.raises(SE.SealStop, match="analysis decisions payload differs"):
        TO.main(_vp_args(study))
    monkeypatch.setattr(AN, "DECISIONS_FILE", ISIC / "configs" / "isic2017_analysis_decisions.yaml")
    assert not spy.events and not SE.records(cfg, SE.TEST_OPENING)[0].exists()


def test_test_cache_guard_and_the_ordinary_cache_step_still_refuses_test(study, tmp_path):
    import cache as CACHE_STEP  # isic/steps/cache.py
    cfg = _cfg(study)
    with pytest.raises(SE.SealStop, match="STARTED"):                     # no opening record
        SE.build_test_cache(cfg, {}, tmp_path, 1, {"started_sha256": "0" * 64, "freeze_receipt_sha256": "0" * 64}, {})
    with pytest.raises(AD.AdapterError):
        C.check_partition("test", tmp_path)
    with pytest.raises(AD.AdapterError):
        C.build_cache(cfg, "test", {}, tmp_path, 1, tmp_path, {})
    with pytest.raises(AD.AdapterError):
        CACHE_STEP.main(["--config", str(study["cfg_path"]), "--run-config", str(study["run_path"]), "--split", "test"])
    assert not (study["tmp"] / "extracted" / "test").exists()


def test_the_single_test_opening(study, monkeypatch):
    tmp = study["tmp"]
    cfg = _cfg(study)
    started, completed = SE.records(cfg, SE.TEST_OPENING)
    spy = _OpenSpy(monkeypatch, started, _test_paths(tmp))
    real_guard = SE.check_test_opening
    guards = []

    def guard_spy(*a, **k):
        guards.append(started.exists())
        return real_guard(*a, **k)
    monkeypatch.setattr(SE, "check_test_opening", guard_spy)
    assert TO.main(_vp_args(study)) == 0
    assert spy.events and all(s for _, s in spy.events), [e for e in spy.events if not e[1]][:3]
    assert guards == [True] and completed.is_file()
    assert json.loads(completed.read_text())["started_sha256"] == CM.file_sha256(started)
    rec = C.verify_cache(tmp / "cache", "test")
    assert json.loads((tmp / "cache" / C.receipt_name("test")).read_text())["aggregates"]["test_opening"][
        "freeze_receipt_sha256"] == json.loads(started.read_text())["freeze_receipt_sha256"] and rec
    text = (tmp / "results" / "test_opening" / TO.RESULTS).read_text()
    _aggregate_only(text)
    out = json.loads(text)
    assert out["duplicate_audit"]["n_test_images"] == N_TEST and set(out["results"]) == set(TO.SUBSETS)
    full = out["results"]["full_split"]
    assert full["n_images"] == N_TEST and set(full["cells"]) == set(T.CELL_IDS)
    assert set(full["factorial"]) == {"convnext_tiny", "resnet50"}
    c = full["cells"]["cnxt_grid"]
    assert set(c["classification"]) == set(INF.VARIANTS)
    assert {"rho_mae", "rho_rmse", "presence_decoding", "localisation", "rules", "pinv_comparator"} <= set(c)
    assert "grid" in c["localisation"] and "grid" not in full["cells"]["cnxt_gap"]["localisation"]
    crit = c["rules"]["criteria"]
    assert set(crit) == {"1_qualified_rules_for_both_classes", "2_balanced_fidelity_lower_bound_ge_0.70",
                         "3_qualified_coverage", "not_computed"}
    c2 = crit[TO.CRITERION_2]                                               # A10: NE counts as not met, flagged
    assert isinstance(c2["met"], bool) and c2["met"] == (c2["lower_bound"] is not None and c2["lower_bound"] >= 0.70)
    assert c2["ne"] == (c2["lower_bound"] is None) and c2["label"] == AN.QUALIFIED_LABEL
    assert set(c["rules"]["baselines"]) == {"cart", "one_r", "majority"} and "caveat" in c["rules"]
    assert all(isinstance(b.get("criterion_2_met", False), bool) for b in c["rules"]["baselines"].values())
    assert out["analysis_decisions_sha256"] == AN.sha256_bytes(AN.DECISIONS_FILE.read_bytes())
    # A11: the randomisation control at test, both subsets, Grad-CAM for all cells and grid maps for grid cells
    n_pos = sum(1 for k in range(N_TEST) if k % 3 == 0)
    for s in TO.SUBSETS:
        for cell in T.CELL_IDS:
            loc = out["results"][s]["cells"][cell]["localisation"]
            kinds = ("gradcam", "grid") if cell.endswith("_grid") else ("gradcam",)
            assert ("randomisation_grid" in loc) == cell.endswith("_grid")
            for kind in kinds:
                rb = loc[f"randomisation_{kind}"]
                assert rb["seed"] == 1017 and rb["variants"] == ["head", "head_last_stage"]
                assert rb["n_melanoma_positives"] == n_pos and set(rb["change"]) == {"head", "head_last_stage"}
                les = rb["change"]["head_last_stage"]["lesion"]
                assert les["n_images"] == n_pos and {"n_ne", "n_rows"} <= set(les["pointing"])
                assert {"n_ne", "n_rows"} <= set(les["mass_share"])
            g = loc["gradcam"]["lesion"]                                    # A5 / A6
            assert "n_ne" in g["pointing"] and "n_ne" in g["centre_baseline"]["pointing"]
            assert g["centre_baseline"]["pointing_source"] == "full_resolution_mask_centre_pixel"
            assert g["centre_baseline"]["mass_share_grid"] == 16
    # opened once: a second run is refused before anything is touched
    with pytest.raises(SE.SealStop, match="already COMPLETED"):
        TO.main(_vp_args(study))


def test_test_randomisation_control_repeats_the_fit_step_procedure(study):
    """A11 reuses the train control's procedure: ``infer.randomisation_maps`` on a fold model and its held-out
    melanoma positives reproduces the maps the fit step's ``rand`` stage wrote, bit for bit."""
    cfg = _cfg(study)
    for cell in ("rn50_grid", "cnxt_gap"):
        out, _ = FIT.fit_dirs(cfg, cell, "1", False)
        model, _ = INF.load_model(cfg, cell, "1", CPU)
        rows = np.load(out / "rand_rows.npy")
        npy = study["tmp"] / "cache" / "train_canvas_512.npy"
        got = INF.randomisation_maps(model, rows, npy, N_TRAIN, cfg["imaging"], cfg["_run"], CPU)
        assert got["seed"] == 1017 and np.array_equal(got["rows"], rows) and len(rows) > 0
        for v in FIT.VARIANTS:
            assert np.array_equal(got["gradcam"][v], np.load(out / f"gradcam_rand_{v}.npy"))
            if FIT.is_grid(cell):
                assert np.array_equal(got["grid"][v], np.load(out / f"grid_contrib_rand_{v}.npy"))
        assert (got["grid"] is None) == (not FIT.is_grid(cell))
