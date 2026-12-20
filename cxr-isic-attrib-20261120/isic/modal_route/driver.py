#!/usr/bin/env python3
"""Local driver of the ISIC Modal route (allocation 20261119-114150Z item A). PREPARED ONLY: ``project``,
``remaining`` and ``submit --dry-run`` never import Modal; ``submit`` and ``collect`` contact Modal and are run only
after the PI's HG-16 read and go, relayed by the integrator. Exploratory, not pre-registered.

    python isic/modal_route/driver.py project [--start-utc 2026-11-21T12:00:00Z] [--ledger L]
    python isic/modal_route/driver.py remaining --ledger L
    python isic/modal_route/driver.py submit --step fit_cnxt_fold --cell cnxt_grid --fold 0 --ledger L \
        --go-file G --code-dir <unpacked>/<commit> --manifest <isic-code-<c12>.tar.manifest.json> [--dry-run]
    python isic/modal_route/driver.py submit --step figure_admission --record <figure_selection.json> ... (as above)
    python isic/modal_route/driver.py collect --ledger L --key K
    python isic/modal_route/driver.py settle --ledger L --key K --usd X --basis billing_report

Gates of ``submit``, in order, each a refusal (exit 2) before anything is started: the step exists and is not a
hook (validation pass, test opening); the go file's first line is the configured go line; the code folder verifies
against its code-archive manifest; the study order holds (each step needs its predecessor's exit-0 result in the
ledger; the smoke and every fit need the A.8 figure admission's exit-0 result (review R-M1a); a full-train fit
needs the five exit-0 fold results of its cell; no open submission of the same step and
parameters); the spend guard reserves the submission's ceiling within the remaining cap. Exit 3 from ``project``: the
expected total times the safety factor exceeds the remaining cap. There is no retry loop: a non-zero result is a STOP
reported to the integrator; a resubmission is a new ``submit`` after a new go.

NOT ADMITTED (integrator 20261119-144600Z ruling 1, after the Codex review 20261119-143820Z H1-H6/M1 of the spend
guard): every real Modal call is refused unconditionally before any gate, with ``ROUTE_NOT_ADMITTED``: ``submit``
without ``--dry-run``, ``collect`` and ``settle``. Only ``project``, ``remaining`` and ``submit --dry-run`` stay
usable, and ``--start-utc`` is accepted only by ``project`` and ``submit --dry-run`` (review H3). The refusal is
lifted only by a separate reviewed change of the spend guard.

Seeds (PI FINAL 20261119-1526 decision 2): the Modal route runs seed 1 (the primary run) only. ``--seed`` other than 1
is refused before any gate: seeds 2-3 run only on MeluXina, packed and within its node-hour cap, and no Modal step,
cost projection or go covers them.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import importlib.util
import json
import os
import secrets
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ISIC = HERE.parent
for _p in (str(HERE), str(ISIC / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import spend as S

MODAL_CFG = ISIC / "configs" / "isic2017_modal.yaml"
HOOK_STEPS = ("validation_pass", "test_opening")
CELLS = ("cnxt_grid", "cnxt_gap", "rn50_grid", "rn50_gap")
PREDECESSOR = {"cache_train": "prepare_data", "audit_validation": "cache_train",
               "figure_admission": "audit_validation", "smoke": "figure_admission",
               "fit_cnxt_fold": "smoke", "fit_rn50_fold": "smoke"}
# Review R-M1a: no memory probe, smoke or study fit before the A.8 figure admission has an exit-0 result.
NEEDS_ADMISSION = ("smoke", "fit_cnxt_fold", "fit_rn50_fold", "fit_cnxt_full", "fit_rn50_full")
# Integrator 20261119-144600Z ruling 1: no real Modal call until the spend guard is re-reviewed (module docstring).
ROUTE_NOT_ADMITTED = "Modal route not admitted: spend guard under re-review (integrator 144600Z)"


def _now() -> str:
    return _dt.datetime.now(_dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _ok_results(entries: list[dict]) -> dict[str, dict]:
    """key -> its reservation, for every submission whose LAST result has exit 0."""
    res = {}
    for e in entries:
        if e["event"] == "result":
            res[e["key"]] = e["exit"]
    return {e["key"]: e for e in entries if e["event"] == "reserve" and res.get(e["key"]) == 0}


def check_order(entries: list[dict], step: str, params: dict) -> None:
    ok = _ok_results(entries)
    closed = {e["key"] for e in entries if e["event"] == "result"}
    for e in entries:
        if e["event"] == "reserve" and e["step"] == step and e.get("params") == params and e["key"] not in closed:
            raise S.SpendStop(f"{step} {params}: submission {e['key']} is still open (no result collected)")
    if any(e["step"] == step and e.get("params") == params for e in ok.values()):
        raise S.SpendStop(f"{step} {params} already has an exit-0 result")
    if step in NEEDS_ADMISSION and not any(e["step"] == "figure_admission" for e in ok.values()):
        raise S.SpendStop(f"{step} needs an exit-0 result of figure_admission first (review R-M1a)")
    if step in PREDECESSOR:
        if not any(e["step"] == PREDECESSOR[step] for e in ok.values()):
            raise S.SpendStop(f"{step} needs an exit-0 result of {PREDECESSOR[step]} first")
    elif step.endswith("_full"):
        folds = {e["params"].get("fold") for e in ok.values()
                 if e["step"].endswith("_fold") and e["params"].get("cell") == params["cell"]}
        if folds != {"0", "1", "2", "3", "4"}:
            raise S.SpendStop(f"{params['cell']} full-train fit needs the five exit-0 fold results first")


def fit_params(step: str, cell: str | None, fold: str | None) -> dict:
    if not step.startswith("fit_"):
        if cell or fold:
            raise S.SpendStop(f"{step} takes no --cell/--fold")
        return {}
    if cell not in CELLS or fold not in ("0", "1", "2", "3", "4", "full"):
        raise S.SpendStop("a fit needs --cell (one of the 4 cells) and --fold (0-4 or full)")
    want = f"fit_{cell[:4]}_{'full' if fold == 'full' else 'fold'}"
    if want != step:
        raise S.SpendStop(f"{cell} fold {fold} belongs to {want}, not {step}")
    return {"cell": cell, "fold": fold}


def check_go(go_file: str | None, cfg: dict) -> None:
    p = Path(go_file) if go_file else None
    if not p or not p.is_file() or p.read_text(encoding="utf-8").splitlines()[:1] != [cfg["launch"]["go_line"]]:
        raise S.SpendStop("no launch go: the go file's first line must be the configured go line")


def verify_code(code_dir: str, manifest: str) -> str:
    import code_archive as CA
    try:
        return CA.verify_tree(code_dir, manifest)
    except (CA.ArchiveStop, OSError, ValueError) as exc:
        raise S.SpendStop(f"code folder does not verify: {exc}") from None


def load_app(code_dir: str, manifest: str, commit: str):
    """Import app.py FROM the verified code folder (the file Modal mounts is then the reviewed one)."""
    os.environ.update(ISIC_MODAL_CODE_COMMIT=commit, ISIC_MODAL_CODE_DIR=str(Path(code_dir)),
                      ISIC_MODAL_MANIFEST=str(Path(manifest)))
    spec = importlib.util.spec_from_file_location("isic_modal_app", Path(code_dir) / "isic" / "modal_route" / "app.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def submit(a, cfg: dict, log=print) -> int:
    if not a.dry_run:                                   # integrator 144600Z ruling 1: before any gate, always
        raise S.SpendStop(ROUTE_NOT_ADMITTED)
    if a.step in HOOK_STEPS:
        raise S.SpendStop(f"{a.step} is a hook only: one-shot and sealed, not on this branch")
    if a.step not in cfg["steps"] or not cfg["steps"][a.step].get("available", True):
        raise S.SpendStop(f"unknown or unavailable step {a.step!r}")
    if str(getattr(a, "seed", "1")) != "1":
        raise S.SpendStop("the Modal route runs seed 1 only (PI FINAL 20261119-1526); seeds 2-3 run on MeluXina")
    params = fit_params(a.step, a.cell, a.fold)
    check_go(a.go_file, cfg)
    gate_line = None
    if a.step == "prepare_data":
        if not a.gate_file or not Path(a.gate_file).is_file():
            raise S.SpendStop("prepare_data needs --gate-file (the licence gate the lane writes after the go)")
        gate_line = Path(a.gate_file).read_text(encoding="utf-8").splitlines()[0]
    record = None
    if a.step == "figure_admission":
        if not a.record or not Path(a.record).is_file():
            raise S.SpendStop("figure_admission needs --record (the A.8 figure-selection record made on the PC)")
        data = Path(a.record).read_bytes()
        record = {"record_text": data.decode("utf-8"), "record_sha256": hashlib.sha256(data).hexdigest()}
    commit = verify_code(a.code_dir, a.manifest)
    entries = S.read_ledger(a.ledger)
    check_order(entries, a.step, params)
    start = a.start_utc or _now()
    tag = ".".join([a.step, *params.values()])
    key = f"{tag}.{start.replace(':', '').replace('-', '')}.{secrets.token_hex(3)}"
    usd = S.reservation_usd(cfg, a.step, start)
    left = S.remaining_usd(cfg, entries)
    if a.dry_run:
        log(json.dumps({"dry_run": True, "key": key, "step": a.step, "params": params, "commit": commit,
                        "reservation_usd": usd, "remaining_usd": left, "admitted": usd <= left}, sort_keys=True))
        return 0 if usd <= left else 2
    S.reserve(a.ledger, cfg, a.step, key, start, params)           # refuses above the remaining cap
    mod = load_app(a.code_dir, a.manifest, commit)
    fn = mod.FUNCTIONS[a.step]
    kwargs = {"submission_id": key, **params}
    if gate_line is not None:
        kwargs["gate_line"] = gate_line
    if record is not None:
        kwargs.update(record)
    with mod.app.run(detach=True):
        call = fn.spawn(**kwargs)
    S.record_submitted(a.ledger, key, call.object_id)
    log(json.dumps({"submitted": key, "call_id": call.object_id, "reservation_usd": usd}, sort_keys=True))
    return 0


def collect(a, cfg: dict, log=print) -> int:
    entries = S.read_ledger(a.ledger)
    res_entry = next((e for e in entries if e["key"] == a.key and e["event"] == "reserve"), None)
    sub = next((e for e in entries if e["key"] == a.key and e["event"] == "submitted"), None)
    if not res_entry or not sub:
        raise S.SpendStop(f"{a.key}: no reservation or no submitted call")
    import modal
    try:
        result = modal.FunctionCall.from_id(sub["call_id"]).get(timeout=0)
    except TimeoutError:
        log(f"{a.key}: still running")
        return 0
    except Exception as exc:  # noqa: BLE001 - a failed call (retries used up) is a STOP; the reservation stays
        log(f"STOP {a.key}: the call failed: {type(exc).__name__}: {str(exc)[:300]}")
        return 4
    S.record_result(a.ledger, a.key, result)
    usd = S.attempts_upper_usd(cfg, res_entry["step"], result.get("attempts") or [])
    S.settle(a.ledger, a.key, usd, "attempt_records_upper_bound")
    log(json.dumps({"key": a.key, "exit": result["exit"], "reason": result.get("reason"),
                    "restart_count": result.get("restart_count"), "settled_usd": usd}, sort_keys=True))
    return 0 if result["exit"] == 0 else 4


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--modal-config", default=str(MODAL_CFG))
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("project")
    p.add_argument("--start-utc", default=None)
    p.add_argument("--ledger", default=None)
    p = sub.add_parser("remaining")
    p.add_argument("--ledger", required=True)
    p = sub.add_parser("submit")
    for k in ("--step", "--ledger", "--code-dir", "--manifest"):
        p.add_argument(k, required=True)
    for k in ("--cell", "--fold", "--go-file", "--gate-file", "--record", "--start-utc"):
        p.add_argument(k, default=None)
    p.add_argument("--seed", default="1", help="1 only: seeds 2-3 are refused on the Modal route")
    p.add_argument("--dry-run", action="store_true")
    p = sub.add_parser("collect")
    p.add_argument("--ledger", required=True)
    p.add_argument("--key", required=True)
    p = sub.add_parser("settle")
    p.add_argument("--ledger", required=True)
    p.add_argument("--key", required=True)
    p.add_argument("--usd", type=float, required=True)
    p.add_argument("--basis", default="billing_report")
    a = ap.parse_args(argv)
    cfg = S.load_modal_config(a.modal_config)
    try:
        if a.cmd in ("collect", "settle") or (a.cmd == "submit" and not a.dry_run):
            raise S.SpendStop(ROUTE_NOT_ADMITTED)       # integrator 144600Z ruling 1, before any gate
        if a.cmd == "project":
            left = S.remaining_usd(cfg, S.read_ledger(a.ledger)) if a.ledger else None
            try:
                p = S.check_projection(cfg, a.start_utc or _now(), left)
                rc = 0
            except S.SpendStop as exc:
                p, rc = S.projection(cfg, a.start_utc or _now()), 3
                print(f"PROJECTION_STOP {exc}")
            print(json.dumps(p, indent=2, sort_keys=True))
            return rc
        if a.cmd == "remaining":
            print(f"REMAINING_USD {S.remaining_usd(cfg, S.read_ledger(a.ledger)):.4f}")
            return 0
        if a.cmd == "submit":
            return submit(a, cfg)
        if a.cmd == "collect":
            return collect(a, cfg)
        S.settle(a.ledger, a.key, a.usd, a.basis)
        return 0
    except S.SpendStop as exc:
        print(f"MODAL_STOP {exc}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
