"""Synthetic tests of the ISIC Modal route (allocation 20261119-114150Z item A): the spend guard and projection, the
in-container admission runner (restart cap, exit 97/99 semantics), the app wrapper and the local driver. The ``modal``
module is a STUB inserted into sys.modules: no Modal client, no token, no network, no GPU, no data.
Exploratory, not pre-registered."""
from __future__ import annotations

import contextlib
import copy
import importlib.util
import json
import signal
import sys
import types
from pathlib import Path

import pytest
import yaml

ISIC = Path(__file__).resolve().parents[1]
REPO = ISIC.parent
for _p in (str(ISIC / "modal_route"), str(ISIC / "scripts"), str(ISIC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import admission as ADM
import driver as DRV
import fetch_weights as FW
import spend as S
from download_isic2017 import DownloadStop

MCFG = S.load_modal_config(ISIC / "configs" / "isic2017_modal.yaml")
STUDY = yaml.safe_load((ISIC / "configs" / "isic2017.yaml").read_text(encoding="utf-8"))
COMMIT = "c" * 40
START = "2026-11-21T12:00:00Z"


# ------------------------------------------------------------------------------------------------ stub modal
class _Image:
    def __init__(self, calls):
        self.calls = calls

    @classmethod
    def debian_slim(cls, python_version=None):
        return cls([("debian_slim", python_version)])

    def __getattr__(self, name):
        def method(*args, **kw):
            self.calls.append((name, args, kw))
            return self
        return method


class _Volume:
    commits = 0

    @classmethod
    def from_name(cls, name, create_if_missing=False):
        v = cls()
        v.name, v.create = name, create_if_missing
        return v

    def commit(self):
        type(self).commits += 1


class _Call:
    def __init__(self, object_id, result=None):
        self.object_id, self.result = object_id, result

    def get(self, timeout=None):
        if isinstance(self.result, BaseException):
            raise self.result
        return self.result


class _Fn:
    def __init__(self, fn, options):
        self.fn, self.options, self.spawned = fn, options, []

    def __call__(self, *a, **kw):
        return self.fn(*a, **kw)

    def spawn(self, **kw):
        self.spawned.append(kw)
        return _Call(f"fc-stub-{len(self.spawned)}")


class _App:
    def __init__(self, name):
        self.name, self.functions, self.runs = name, {}, []

    def function(self, **options):
        def deco(fn):
            f = _Fn(fn, options)
            self.functions[fn.__name__] = f
            return f
        return deco

    @contextlib.contextmanager
    def run(self, detach=False):
        self.runs.append(detach)
        yield self


def _stub_modal(results=None):
    m = types.ModuleType("modal")
    m.App, m.Image, m.Volume = _App, _Image, _Volume
    m.Retries = lambda **kw: ("Retries", kw)
    m.current_function_call_id = lambda: "fc-in-container"
    m.FunctionCall = types.SimpleNamespace(from_id=lambda cid: _Call(cid, (results or {}).get(cid)))
    return m


@pytest.fixture
def app_mod(monkeypatch):
    monkeypatch.setitem(sys.modules, "modal", _stub_modal())
    monkeypatch.setenv("ISIC_MODAL_CODE_COMMIT", COMMIT)
    monkeypatch.setenv("ISIC_MODAL_CODE_DIR", str(REPO))
    monkeypatch.setenv("ISIC_MODAL_MANIFEST", str(REPO / "no-manifest.json"))
    spec = importlib.util.spec_from_file_location("isic_modal_app_test", ISIC / "modal_route" / "app.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ------------------------------------------------------------------------------------------------ config, spend
def test_modal_config_invariants():
    m = MCFG["modal"]
    assert m["mount"] == STUDY["paths"]["root"] and m["max_restarts"] == 3 and m["deadline_margin_s"] == 600
    assert MCFG["budget"]["cap_usd"] == 40.0
    for name, s in MCFG["steps"].items():
        assert s["timeout_s"] >= s["worst_s"] + m["deadline_margin_s"], name       # the deadline signal fits
        assert s["hours_cap"] * 3600 >= s["timeout_s"], name                         # one full attempt fits the cap
        assert s["expected_s"] <= s["worst_s"], name
    assert sum(s["count"] for k, s in MCFG["steps"].items() if k.startswith("fit_")) == 24
    assert {k for k, s in MCFG["steps"].items() if not s.get("available", True)} == {"validation_pass", "test_opening"}


def test_rates_and_the_1_dec_boundary():
    assert S.gpu_rate(MCFG, "L40S", "2026-11-30T09:59:59Z") == 1.95
    assert S.gpu_rate(MCFG, "L40S", "2026-11-30T10:00:01Z") == 1.99          # earliest possible change (UTC+14)
    assert S.gpu_rate(MCFG, "A100-40GB", "2026-12-02T00:00:00Z") == 2.19
    with pytest.raises(S.SpendStop):
        S.gpu_rate(MCFG, "H100", START)
    cfg = copy.deepcopy(MCFG)
    cfg["rates"]["gpu_usd_per_hour"]["L40S"]["after"] = None
    with pytest.raises(S.SpendStop):                                          # an unknown new rate refuses
        S.hourly_usd(cfg, "smoke", "2026-12-05T00:00:00Z")
    assert S.hourly_usd(MCFG, "smoke", START) == pytest.approx(1.95 + 8 * 0.0473 + 32 * 0.008)
    assert S.hourly_usd(MCFG, "cache_train", START) == pytest.approx(16 * 0.0473 + 32 * 0.008)


def test_projection_within_the_cap():
    p = S.check_projection(MCFG, START)
    assert p["label"] == "ESTIMATE" and p["gpu"] == "L40S"
    assert p["totals"]["expected"] * 1.5 <= 40.0 and p["totals"]["worst"] <= 40.0
    assert p["totals"]["expected"] == pytest.approx(25.44, abs=0.05)
    assert p["totals"]["worst"] == pytest.approx(39.34, abs=0.05)
    with pytest.raises(S.SpendStop):                                          # less left than the gate needs
        S.check_projection(MCFG, START, remaining=30.0)
    late = S.projection(MCFG, "2026-11-30T09:00:00Z")                        # a window crossing the boundary
    assert late["totals"]["expected"] > S.projection(MCFG, "2026-11-20T00:00:00Z")["totals"]["expected"]


def test_ledger_guard(tmp_path):
    led = tmp_path / "ledger.jsonl"
    usd = S.reservation_usd(MCFG, "fit_cnxt_fold", START)
    assert usd == pytest.approx((1.025 + 4 * 300 / 3600) * (1.95 + 8 * 0.0473 + 32 * 0.008), abs=1e-3)
    keys = []
    while True:                                                               # reserve until the cap refuses
        k = f"k{len(keys)}"
        try:
            S.reserve(led, MCFG, "fit_cnxt_fold", k, START, {"cell": "cnxt_grid"})
        except S.SpendStop as exc:
            assert "exceeds the remaining cap" in str(exc)
            break
        keys.append(k)
    assert len(keys) == int(40.0 // usd)
    assert S.remaining_usd(MCFG, S.read_ledger(led)) < usd
    S.settle(led, keys[0], 0.9, "attempt_records_upper_bound")              # a settlement frees the difference
    S.reserve(led, MCFG, "fit_cnxt_fold", "after-settle", START)
    with pytest.raises(S.SpendStop):
        S.reserve(led, MCFG, "fit_cnxt_fold", "after-settle", START)       # duplicate key
    with pytest.raises(S.SpendStop):
        S.settle(led, "unknown", 1.0, "billing_report")
    led.write_text(led.read_text() + "not json\n")
    with pytest.raises(S.SpendStop):                                          # fail closed on a damaged ledger
        S.read_ledger(led)


def test_attempts_upper_bound():
    t0 = 1795262400.0                                                         # 2026-11-21T12:00:00Z
    att = [{"start_ts": t0, "heartbeat_ts": t0 + 600, "end_ts": None},       # killed: counts to its heartbeat
           {"start_ts": t0 + 900, "heartbeat_ts": t0 + 1500, "end_ts": t0 + 1700}]
    rate = S.hourly_usd(MCFG, "fit_rn50_fold", START)
    assert S.attempts_upper_usd(MCFG, "fit_rn50_fold", att) == pytest.approx((600 + 800 + 600) / 3600 * rate, abs=1e-3)


# ------------------------------------------------------------------------------------------------ admission
class _Proc:
    def __init__(self, rc, polls=2, on_term=None):
        self.rc, self.polls, self.on_term, self.signals = rc, polls, on_term, []

    def poll(self):
        if self.polls > 0:
            self.polls -= 1
            return None
        return self.rc

    def wait(self):
        return self.rc

    def send_signal(self, sig):
        self.signals.append(sig)
        if self.on_term is not None:
            self.rc, self.polls = self.on_term, 0


class _Clock:
    def __init__(self, t=1795262400.0, step=1.0):
        self.t, self.step = t, step

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.t += self.step


def _run(tmp_path, prior=0, rcs=(0,), verify_rc=0, commit=None, clock=None, prior_seconds=10.0, **kw):
    root = tmp_path / "root"
    sid = "fit_cnxt_fold.cnxt_grid.0.test"
    if prior:
        att = [{"n": i, "start_ts": 0.0, "heartbeat_ts": prior_seconds, "end_ts": None} for i in range(prior)]
        ADM._save(ADM.attempts_file(root, sid), sid, att)
    procs, calls = [], []
    rcs = list(rcs)

    def popen(argv, **pkw):
        calls.append(argv)
        if any("code_archive.py" in x for x in argv):
            return _Proc(verify_rc, 0)
        p = kw.pop("proc", None) or _Proc(rcs.pop(0))
        procs.append(p)
        return p
    clock = clock or _Clock()
    commits = []
    res = ADM.run_step([["isic/steps/fit.py", "--cell", "cnxt_grid"]] * len(rcs or [0]) if rcs else [["x.py"]],
                       root=root, code_dir=tmp_path, manifest=tmp_path / "m.json", submission_id=sid,
                       timeout_s=kw.get("timeout_s", 2460), hours_cap=kw.get("hours_cap", 1.025),
                       commit=commit or (lambda: commits.append(1)), heartbeat_s=kw.get("heartbeat_s", 60),
                       popen=popen, clock=clock, sleep=clock.sleep, log=lambda m: None)
    return res, calls, procs, commits


@pytest.mark.parametrize(("prior", "rc", "want", "started", "requeue"), [
    (0, 0, 0, True, False),        # a first run that completes
    (3, 0, 0, True, False),        # a count AT the bound is admitted
    (4, 0, 97, False, False),      # a provider restart above the bound: STOP before any step starts
    (9, 99, 97, False, False),
    (2, 99, 99, True, True),       # cooperative requeue below the bound: Modal retries the input
    (3, 99, 97, True, False),      # cooperative requeue at the bound: STOP
    (0, 5, 5, True, False),        # any other failure is passed on
])
def test_admission_parity_with_run_step(tmp_path, prior, rc, want, started, requeue):
    res, calls, procs, commits = _run(tmp_path, prior=prior, rcs=(rc,))
    assert res["exit"] == want and res["requeue"] == requeue
    assert (len(procs) == 1) == started
    rec = json.loads(ADM.attempts_file(tmp_path / "root", res["submission_id"]).read_text())
    assert len(rec["attempts"]) == prior + (1 if started else 0)
    if started:
        assert rec["attempts"][-1]["exit"] == want and commits                 # recorded and committed
        assert calls[0][-4:-2] == ["--code-dir", str(tmp_path)]                # the code check ran first


def test_admission_refuses_without_a_durable_record_or_code(tmp_path):
    def boom():
        raise OSError("volume unavailable")
    res, _, procs, _ = _run(tmp_path, commit=boom)
    assert res["exit"] == 2 and not procs
    res, _, procs, _ = _run(tmp_path / "b", verify_rc=2)
    assert res["exit"] == 2 and not procs


def test_admission_budget_cap(tmp_path):
    res, _, procs, _ = _run(tmp_path, prior=2, prior_seconds=1700.0)       # 3400 s used of 3690 s
    assert res["exit"] == 97 and "budget" in res["reason"] and not procs


def test_admission_deadline_sends_sigterm_and_requeues(tmp_path):
    clock = _Clock(step=100.0)
    proc = _Proc(None, polls=10**6, on_term=99)                              # runs until signalled, then exits 99
    res, _, _procs, commits = _run(tmp_path, rcs=(0,), clock=clock, proc=proc, timeout_s=1800, hours_cap=2.0)
    assert proc.signals == [signal.SIGTERM] and res["exit"] == 99 and res["requeue"]
    assert 1800 - 600 <= res["attempts"][-1]["end_ts"] - res["attempts"][-1]["start_ts"] <= 1800 - 600 + 200
    assert len(commits) > 3                                                   # heartbeats committed the Volume


def test_admission_stops_a_sequence_at_the_first_failure(tmp_path):
    res, _, procs, _ = _run(tmp_path, rcs=(0, 3, 0))
    assert res["exit"] == 3 and len(procs) == 2


# ------------------------------------------------------------------------------------------------ app wrapper
def test_app_functions_image_and_volume(app_mod):
    fns = app_mod.app.functions
    assert set(fns) == set(app_mod.FUNCTIONS) and not set(fns) & {"validation_pass", "test_opening"}
    for name, f in fns.items():
        o, s = f.options, MCFG["steps"][name]
        assert o["timeout"] == s["timeout_s"] and o["volumes"] == {STUDY["paths"]["root"]: app_mod.volume}
        assert o["retries"] == ("Retries", {"max_retries": 3, "initial_delay": 10.0, "backoff_coefficient": 2.0})
        assert o["single_use_containers"] is True
        assert (o.get("gpu") == "L40S") == (s["kind"] == "gpu")
    calls = app_mod.image.calls
    assert calls[0] == ("debian_slim", "3.12")
    pip = next(c for c in calls if c[0] == "pip_install_from_requirements")
    assert pip[1][0].endswith("isic2017_linux_x86_64_cp312.txt") and pip[2]["extra_options"] == "--require-hashes"
    code = next(c for c in calls if c[0] == "add_local_dir")
    assert code[2] == {"remote_path": f"/opt/isic_code/{COMMIT}", "copy": True}


def test_app_commands_equal_the_slurm_files(app_mod):
    args = ["--config", "isic/configs/isic2017.yaml", "--run-config", "isic/configs/isic2017_run.yaml"]
    smoke = [ln.split()[1:] for ln in (ISIC / "slurm" / "smoke.sbatch").read_text().splitlines()
             if ln.startswith("$RUN ")]
    assert app_mod.FIT_SCRIPT == "isic/steps/fit_start.py"                 # increment 3 start wrapper (R-M1a)
    assert {s[0] for s in smoke} == {app_mod.FIT_SCRIPT}                    # the same entry point as the job files
    assert app_mod.commands("smoke", {}) == [[s[0], *args, *s[2:]] for s in smoke]
    for f in ("fit_fold.sbatch", "fit_full.sbatch"):
        assert f"run_step.sh\" {app_mod.FIT_SCRIPT} " in (ISIC / "slurm" / f).read_text()
    assert app_mod.commands("fit_rn50_full", {"cell": "rn50_gap", "fold": "full"}) == [
        [app_mod.FIT_SCRIPT, *args, "--cell", "rn50_gap", "--fold", "full"]]
    with pytest.raises(ValueError):
        app_mod.commands("fit_rn50_fold", {"cell": "cnxt_grid", "fold": "0"})
    for hook in ("validation_pass", "test_opening"):
        with pytest.raises(RuntimeError, match="not on this branch"):
            app_mod.commands(hook, {})
    fa = (ISIC / "slurm" / "figure_admission.sbatch").read_text()           # as the admission job file
    assert ('run_step.sh" isic/steps/figure_admission.py \\\n'
            '    --config isic/configs/isic2017.yaml --record "$RECORD"') in fa
    assert app_mod.commands("figure_admission", {}) == [
        ["isic/steps/figure_admission.py", "--config", "isic/configs/isic2017.yaml", "--record", app_mod.RECORD_FILE]]
    assert app_mod.RECORD_FILE.startswith(STUDY["paths"]["root"] + "/")
    dl = app_mod.commands("prepare_data", {})
    assert dl[0][-1] == "--download" and dl[1][-1] == "--extract" and dl[2][0] == "isic/scripts/fetch_weights.py"


def test_app_run_raises_for_requeue_only(app_mod, monkeypatch):
    seen = {}

    def fake(cmds, **kw):
        seen.update(kw, cmds=cmds)
        return {"exit": seen.get("rc", 0), "requeue": seen.get("rq", False), "restart_count": 1, "reason": "r",
                "attempts": [], "submission_id": kw["submission_id"]}
    monkeypatch.setattr(app_mod, "run_step", fake)
    out = app_mod.fit_cnxt_fold("sid1", "cnxt_gap", "3")
    assert out["exit"] == 0 and seen["root"] == STUDY["paths"]["root"] and seen["max_restarts"] == 3
    assert seen["call_id"] == "fc-in-container" and seen["hours_cap"] == 1.025
    seen.update(rc=99, rq=True)
    with pytest.raises(ADM.RequeueRequested):
        app_mod.smoke("sid2")


# ------------------------------------------------------------------------------------------------ driver
def _args(tmp_path, **kw):
    go = tmp_path / "go.txt"
    go.write_text(MCFG["launch"]["go_line"] + "\n")
    base = {"step": "prepare_data", "cell": None, "fold": None, "ledger": str(tmp_path / "led.jsonl"),
            "go_file": str(go), "gate_file": None, "record": None, "code_dir": str(tmp_path),
            "manifest": str(tmp_path / "m.json"), "start_utc": START, "dry_run": True}
    base.update(kw)
    return types.SimpleNamespace(**base)


def _result(led, key, step, params, code=0):
    S._append(led, {"event": "reserve", "key": key, "step": step, "params": params, "usd": 0.0})
    S.record_result(led, key, {"exit": code})


def test_driver_gates(tmp_path, monkeypatch):
    monkeypatch.setattr(DRV, "verify_code", lambda d, m: COMMIT)
    out = []
    with pytest.raises(S.SpendStop, match="hook"):
        DRV.submit(_args(tmp_path, step="test_opening"), MCFG)
    with pytest.raises(S.SpendStop, match="go"):
        DRV.submit(_args(tmp_path, step="smoke", go_file=None), MCFG)
    with pytest.raises(S.SpendStop, match="gate"):
        DRV.submit(_args(tmp_path), MCFG)
    with pytest.raises(S.SpendStop, match="figure_admission first"):        # R-M1a: no smoke before the admission
        DRV.submit(_args(tmp_path, step="smoke"), MCFG)
    with pytest.raises(S.SpendStop, match="--record"):
        DRV.submit(_args(tmp_path, step="figure_admission"), MCFG)
    with pytest.raises(S.SpendStop, match="belongs to"):
        DRV.submit(_args(tmp_path, step="fit_cnxt_fold", cell="rn50_grid", fold="0"), MCFG)
    led = tmp_path / "led.jsonl"
    _result(led, "s", "smoke", {})                                           # even a recorded smoke result ...
    with pytest.raises(S.SpendStop, match="figure_admission first"):         # ... does not admit a fit
        DRV.submit(_args(tmp_path, step="fit_cnxt_fold", cell="cnxt_grid", fold="4"), MCFG)
    _result(led, "fa", "figure_admission", {})
    for k in range(4):
        _result(led, f"f{k}", "fit_cnxt_fold", {"cell": "cnxt_grid", "fold": str(k)})
    with pytest.raises(S.SpendStop, match="five"):
        DRV.submit(_args(tmp_path, step="fit_cnxt_full", cell="cnxt_grid", fold="full"), MCFG)
    with pytest.raises(S.SpendStop, match="already has an exit-0"):
        DRV.submit(_args(tmp_path, step="fit_cnxt_fold", cell="cnxt_grid", fold="0"), MCFG)
    assert DRV.submit(_args(tmp_path, step="fit_cnxt_fold", cell="cnxt_grid", fold="4"), MCFG, out.append) == 0
    assert json.loads(out[-1])["admitted"] is True
    assert not any(e["event"] == "reserve" and e["key"].startswith("fit_cnxt_fold.cnxt_grid.4")
                   for e in S.read_ledger(led))                              # a dry run writes nothing
    S.settle(led, "s", 39.0, "billing_report")                                # almost the whole cap is spent
    assert DRV.submit(_args(tmp_path, step="fit_cnxt_fold", cell="cnxt_grid", fold="4"), MCFG, out.append) == 2
    with pytest.raises(S.SpendStop, match="Modal route not admitted"):      # integrator 144600Z: no real submit
        DRV.submit(_args(tmp_path, step="fit_cnxt_fold", cell="cnxt_grid", fold="4", dry_run=False), MCFG)


def test_driver_refuses_seeds_2_and_3(tmp_path, monkeypatch):
    """PI FINAL 20261119-1526: the Modal route runs seed 1 only; seeds 2-3 are refused before any gate."""
    monkeypatch.setattr(DRV, "verify_code", lambda d, m: pytest.fail("a gate ran"))
    for seed in ("2", "3"):
        with pytest.raises(S.SpendStop, match="seed 1 only"):
            DRV.submit(_args(tmp_path, step="fit_cnxt_fold", cell="cnxt_grid", fold="0", seed=seed), MCFG)
    assert DRV.main(["submit", "--step", "fit_cnxt_fold", "--cell", "cnxt_grid", "--fold", "0", "--seed", "2",
                     "--ledger", str(tmp_path / "l.jsonl"), "--code-dir", str(tmp_path),
                     "--manifest", str(tmp_path / "m.json"), "--dry-run"]) == 2
    assert not (tmp_path / "l.jsonl").exists()


def test_driver_admission_precedes_the_smoke(tmp_path, monkeypatch):
    monkeypatch.setattr(DRV, "verify_code", lambda d, m: COMMIT)
    assert DRV.PREDECESSOR["figure_admission"] == "audit_validation" and DRV.PREDECESSOR["smoke"] == "figure_admission"
    assert set(DRV.NEEDS_ADMISSION) == {"smoke"} | {k for k in MCFG["steps"] if k.startswith("fit_")}
    led = tmp_path / "led.jsonl"
    rec = tmp_path / "figure_selection.json"
    rec.write_bytes(b'{"schema": "synthetic"}\n')
    for step in ("prepare_data", "cache_train"):
        _result(led, step[:2], step, {})
    with pytest.raises(S.SpendStop, match="audit_validation first"):       # the admission follows the audit
        DRV.submit(_args(tmp_path, step="figure_admission", record=str(rec)), MCFG)
    _result(led, "au", "audit_validation", {})
    with pytest.raises(S.SpendStop, match="figure_admission first"):
        DRV.submit(_args(tmp_path, step="smoke"), MCFG)
    with pytest.raises(S.SpendStop, match="Modal route not admitted"):       # integrator 144600Z: no real submit
        DRV.submit(_args(tmp_path, step="figure_admission", record=str(rec), dry_run=False), MCFG)
    out = []
    assert DRV.submit(_args(tmp_path, step="figure_admission", record=str(rec)), MCFG, out.append) == 0
    assert json.loads(out[-1])["admitted"] is True                            # the dry run passes every gate
    _result(led, "fa0", "figure_admission", {}, code=2)                       # a refused admission admits nothing
    with pytest.raises(S.SpendStop, match="figure_admission first"):
        DRV.submit(_args(tmp_path, step="smoke"), MCFG)
    _result(led, "fa", "figure_admission", {})
    out = []
    assert DRV.submit(_args(tmp_path, step="smoke"), MCFG, out.append) == 0  # dry run: now admitted
    assert json.loads(out[-1])["admitted"] is True


def test_app_admission_function_writes_the_record_once(app_mod, monkeypatch, tmp_path):
    import hashlib
    monkeypatch.setattr(app_mod, "RECORD_FILE", str(tmp_path / "receipts" / "figure_selection.json"))
    seen = []
    monkeypatch.setattr(app_mod, "_run", lambda step, sid, params: seen.append(step) or {"exit": 0})
    text = '{"schema": "synthetic"}\n'
    sha = hashlib.sha256(text.encode()).hexdigest()
    assert app_mod.figure_admission("sid", text, "0" * 64)["exit"] == 2 and not seen   # digest mismatch
    assert app_mod.figure_admission("sid", text, sha)["exit"] == 0 and seen == ["figure_admission"]
    assert (tmp_path / "receipts" / "figure_selection.json").read_text() == text
    other = '{"schema": "other"}\n'
    out = app_mod.figure_admission("sid2", other, hashlib.sha256(other.encode()).hexdigest())
    assert out["exit"] == 2 and "never overwritten" in out["reason"] and seen == ["figure_admission"]


def test_driver_refuses_every_real_modal_call_until_the_spend_guard_is_re_reviewed(tmp_path, monkeypatch, capsys):
    """Integrator 20261119-144600Z ruling 1: a non-dry-run submit is refused before any gate (no code check, ledger
    read, reservation, app import or spawn); collect and settle are refused too; the dry run still works."""
    touched = []
    monkeypatch.setattr(DRV, "verify_code", lambda d, m: touched.append("verify_code") or COMMIT)
    monkeypatch.setattr(DRV, "load_app", lambda d, m, c: touched.append("load_app"))
    monkeypatch.setattr(S, "reserve", lambda *a, **k: touched.append("reserve"))
    led = tmp_path / "led.jsonl"
    _result(led, "p", "prepare_data", {})
    before = led.read_bytes()
    with pytest.raises(S.SpendStop, match="Modal route not admitted: spend guard under re-review"):
        DRV.submit(_args(tmp_path, step="cache_train", dry_run=False), MCFG)
    assert touched == [] and led.read_bytes() == before
    out = []
    assert DRV.submit(_args(tmp_path, step="cache_train"), MCFG, out.append) == 0      # --dry-run stays usable
    assert json.loads(out[-1])["dry_run"] and touched == ["verify_code"] and led.read_bytes() == before
    go = tmp_path / "go.txt"
    for argv in (["submit", "--step", "cache_train", "--ledger", str(led), "--code-dir", str(tmp_path),
                  "--manifest", str(tmp_path / "m.json"), "--go-file", str(go)],
                 ["submit", "--step", "cache_train", "--ledger", str(led), "--code-dir", str(tmp_path),
                  "--manifest", str(tmp_path / "m.json"), "--go-file", str(go), "--start-utc", START],
                 ["collect", "--ledger", str(led), "--key", "p"],
                 ["settle", "--ledger", str(led), "--key", "p", "--usd", "1.0"]):
        assert DRV.main(argv) == 2, argv
        assert "MODAL_STOP Modal route not admitted" in capsys.readouterr().out
    assert touched == ["verify_code"] and led.read_bytes() == before
    assert DRV.main(["remaining", "--ledger", str(led)]) == 0                         # remaining stays usable


def test_driver_project_cli(capsys):
    assert DRV.main(["project", "--start-utc", START]) == 0
    p = json.loads(capsys.readouterr().out)
    assert p["gate_usd"] <= 40.0 and {r["step"] for r in p["rows"]} == set(MCFG["steps"])


# ------------------------------------------------------------------------------------------------ weights
def test_fetch_weights_pins_and_verification(tmp_path):
    cfg = yaml.safe_load((ISIC / "configs" / "isic2017.yaml").read_text())
    models = yaml.safe_load((REPO / "configs" / "v4" / "models.yaml").read_text())
    items = FW.plan(cfg, models)
    assert [i["file"] for i in items] == ["resnet50-11ad3fa6.pth", "convnext_tiny-983f1562.pth"]
    payload = b"synthetic weights"
    import hashlib
    item = {"file": "w.pth", "url": "https://example.invalid/w.pth", "bytes": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest()}

    def fetcher(url, dest, data=payload):
        dest.write_bytes(data)
        return {"bytes": len(data), "http_status": 200}
    FW.fetch_all([item], tmp_path, fetcher, log=lambda m: None)
    f = tmp_path / "w.pth"
    assert f.read_bytes() == payload and not (f.stat().st_mode & 0o222)
    bad = {**item, "file": "bad.pth"}
    with pytest.raises(DownloadStop, match="removed"):
        FW.fetch_all([bad], tmp_path, lambda u, d: fetcher(u, d, b"other"), log=lambda m: None)
    assert not (tmp_path / "bad.pth").exists()
    models["backbones"]["resnet50"]["sha256"] = "0" * 64
    with pytest.raises(DownloadStop, match="differs"):
        FW.plan(cfg, models)
