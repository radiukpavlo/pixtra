"""Modal app of the ISIC 2017 study: image, Volume and one function per step (allocation 20261119-114150Z item A).
PREPARED ONLY: nothing here has contacted Modal. It is imported only by driver.py after the launch gates, or by the
synthetic tests with a stub ``modal`` module. Exploratory, not pre-registered.

* Image: Modal's debian_slim Python 3.12, the hash-pinned requirement file (pip hash-checking mode; the PyPI torch
  2.14.0 CUDA 13.0 build with its closure pinned by hash), and the reviewed code folder (unpacked and verified by
  isic/scripts/code_archive.py) baked in at ``<code_root>/<commit>`` with its manifest. Public data only: the ISIC
  2017 archives come from their public S3 URLs inside the data step, verified against the pins in data.files, and the
  ImageNet weights from their public URLs, verified against classifier.weights.
* Volume: one Volume mounted at ``paths.root`` of the study config, so the config is used byte for byte and every fit
  identity is the one MeluXina would compute. Results, checkpoints, receipts and the attempt records live there.
* Functions run the SAME reviewed steps as the Slurm files (download/extract, weights, cache, audit, the A.8 figure
  admission, smoke, fit; every probe and fit through isic/steps/fit_start.py), each
  through admission.run_step (restart cap 3, exit 97/99 semantics, heartbeats, deadline signal). Exit 99 below the
  cap raises, so Modal retries the same input (``modal.Retries``); everything else returns its result.
* The validation pass and the test opening are one-shot, sealed openings (design plan 10) that are not on this
  branch: no function exists for them here (``HOOKS``); the driver refuses them.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import modal
import yaml

CODE_ROOT = "/opt/isic_code"
_HERE = Path(__file__).resolve().parent
COMMIT = os.environ.get("ISIC_MODAL_CODE_COMMIT", "")
if len(COMMIT) != 40 or not set(COMMIT) <= set("0123456789abcdef"):
    raise RuntimeError("ISIC_MODAL_CODE_COMMIT must be the 40-hex commit of the reviewed code folder")
REMOTE_CODE = f"{CODE_ROOT}/{COMMIT}"
REMOTE_MANIFEST = f"{CODE_ROOT}/isic-code-{COMMIT[:12]}.tar.manifest.json"
# Locally (driver) the code folder is the verified unpacked one; in the container the module is re-imported from
# /root and the baked-in copy is used.
CODE_DIR = Path(os.environ.get("ISIC_MODAL_CODE_DIR", REMOTE_CODE))
MANIFEST = Path(os.environ.get("ISIC_MODAL_MANIFEST", REMOTE_MANIFEST))
for _p in (str(CODE_DIR / "isic" / "modal_route"), str(_HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from admission import RequeueRequested, run_step

CFG_REL = "isic/configs/isic2017.yaml"
RUN_REL = "isic/configs/isic2017_run.yaml"
M_CFG = yaml.safe_load((CODE_DIR / "isic" / "configs" / "isic2017_modal.yaml").read_text(encoding="utf-8"))
STUDY = yaml.safe_load((CODE_DIR / CFG_REL).read_text(encoding="utf-8"))
M, STEPS = M_CFG["modal"], M_CFG["steps"]
MOUNT = M["mount"]
if MOUNT != STUDY["paths"]["root"] or M["code_root"] != CODE_ROOT:
    raise RuntimeError("the Modal mount must equal paths.root of the study config, and code_root must be /opt/isic_code")
GATE_FILE = f"{MOUNT}/receipts/licence_gate_modal.txt"
ARGS = ["--config", CFG_REL, "--run-config", RUN_REL]
# The fit entry point of the study job files (increment 3): the reviewed start wrapper, which requires the A.8
# figure-admission witness, writes the exclusive fit start record and then runs fit.main unchanged (review R-M1a).
# The parity test compares it with smoke.sbatch, fit_fold.sbatch and fit_full.sbatch.
FIT_SCRIPT = "isic/steps/fit_start.py"
# The A.8 figure-selection record made on the PC (isic/scripts/select_figures.py) is passed in by the driver and
# written once to this Volume path; the admission step (as isic/slurm/figure_admission.sbatch) reads it from there.
RECORD_FILE = f"{MOUNT}/receipts/figure_selection.json"
HOOKS = {
    "validation_pass": "the validation pass is a single opening with STARTED/COMPLETED records after the full "
                       "completion verifier of the 24 fits (design plan 10, 11); its step is not on this branch",
    "test_opening": "the test opening happens once, after the freeze receipt, with STARTED/COMPLETED seals (design "
                    "plan 10); its step is not on this branch",
}

app = modal.App(M["app"])
volume = modal.Volume.from_name(M["volume"], create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version=M["python"])
    .pip_install_from_requirements(str(CODE_DIR / M["requirements"]), extra_options="--require-hashes")
    .env({"ISIC_MODAL_CODE_COMMIT": COMMIT, "PYTHONDONTWRITEBYTECODE": "1"})
    .add_local_dir(str(CODE_DIR), remote_path=REMOTE_CODE, copy=True)
    .add_local_file(str(MANIFEST), remote_path=REMOTE_MANIFEST, copy=True)
)


def fit_step(cell: str, fold: str) -> str:
    """The step class (timeout and caps) of one fit."""
    if cell not in ("cnxt_grid", "cnxt_gap", "rn50_grid", "rn50_gap") or fold not in ("0", "1", "2", "3", "4", "full"):
        raise ValueError(f"no such fit: {cell} {fold}")
    return f"fit_{cell[:4]}_{'full' if fold == 'full' else 'fold'}"


def commands(step: str, params: dict) -> list[list[str]]:
    """The step argv lists, exactly those of the Slurm files (relative to the code folder)."""
    if step in HOOKS:
        raise RuntimeError(f"{step}: hook only, not on this branch: {HOOKS[step]}")
    if step == "prepare_data":
        dl = "isic/scripts/download_isic2017.py"
        return [[dl, *ARGS, "--gate-file", GATE_FILE, "--download"], [dl, *ARGS, "--extract"],
                ["isic/scripts/fetch_weights.py", "--config", CFG_REL]]
    if step == "cache_train":
        return [["isic/steps/cache.py", *ARGS, "--split", "train"]]
    if step == "audit_validation":
        return [["isic/steps/audit_validation.py", *ARGS]]
    if step == "figure_admission":                        # as isic/slurm/figure_admission.sbatch
        return [["isic/steps/figure_admission.py", "--config", CFG_REL, "--record", RECORD_FILE]]
    if step == "smoke":                                   # as isic/slurm/smoke.sbatch
        fit = [FIT_SCRIPT, *ARGS]
        return [[*fit, "--cell", "cnxt_grid", "--memprobe", "4", "--probe-mb", "16"],
                [*fit, "--cell", "rn50_grid", "--memprobe", "4", "--probe-mb", "16"],
                [*fit, "--cell", "cnxt_grid", "--fold", "0", "--smoke", "64", "--smoke-epochs", "2"],
                [*fit, "--cell", "cnxt_grid", "--fold", "0", "--smoke", "64", "--smoke-epochs", "2"]]
    if step.startswith("fit_"):
        if fit_step(params["cell"], params["fold"]) != step:
            raise ValueError(f"{params} does not belong to {step}")
        return [[FIT_SCRIPT, *ARGS, "--cell", params["cell"], "--fold", params["fold"]]]
    raise ValueError(f"unknown step {step!r}")


def _options(step: str) -> dict:
    s = STEPS[step]
    kw = {"image": image, "volumes": {MOUNT: volume}, "timeout": int(s["timeout_s"]),
          "startup_timeout": int(M["startup_timeout_s"]), "scaledown_window": int(M["scaledown_window_s"]),
          "max_containers": int(M["max_containers"]), "single_use_containers": True,
          "retries": modal.Retries(max_retries=int(M["max_restarts"]),
                                   initial_delay=float(M["retry_initial_delay_s"]),
                                   backoff_coefficient=float(M["retry_backoff_coefficient"]))}
    if s["kind"] == "gpu":
        kw.update(gpu=M["gpu"], cpu=float(M["gpu_cores"]), memory=int(M["gpu_memory_mib"]))
    else:
        kw.update(cpu=float(s["cores"]), memory=int(s["memory_gib"]) * 1024)
    return kw


def _run(step: str, submission_id: str, params: dict) -> dict:
    """Inside the container: one admitted, recorded run of ``step``; exit 99 below the cap raises (Modal retry)."""
    s = STEPS[step]
    res = run_step(commands(step, params), root=MOUNT, code_dir=REMOTE_CODE, manifest=REMOTE_MANIFEST,
                   submission_id=submission_id, timeout_s=float(s["timeout_s"]), hours_cap=float(s["hours_cap"]),
                   max_restarts=int(M["max_restarts"]), commit=volume.commit, heartbeat_s=float(M["heartbeat_s"]),
                   margin_s=float(M["deadline_margin_s"]), call_id=modal.current_function_call_id())
    res = {**res, "step": step, "params": params, "commit": COMMIT}
    if res["requeue"]:
        raise RequeueRequested(json.dumps({k: res[k] for k in ("step", "submission_id", "restart_count", "reason")}))
    return res


@app.function(**_options("prepare_data"))
def prepare_data(submission_id: str, gate_line: str) -> dict:
    run_cfg = yaml.safe_load((Path(REMOTE_CODE) / RUN_REL).read_text(encoding="utf-8"))
    if gate_line != run_cfg["download"]["gate_line"]:
        return {"exit": 2, "requeue": False, "reason": "gate line differs from the run config", "attempts": [],
                "submission_id": submission_id, "step": "prepare_data"}
    gate = Path(GATE_FILE)
    if not gate.exists():
        gate.parent.mkdir(parents=True, exist_ok=True)
        gate.write_text(gate_line + "\n", encoding="utf-8")
    return _run("prepare_data", submission_id, {})


@app.function(**_options("cache_train"))
def cache_train(submission_id: str) -> dict:
    return _run("cache_train", submission_id, {})


@app.function(**_options("audit_validation"))
def audit_validation(submission_id: str) -> dict:
    return _run("audit_validation", submission_id, {})


@app.function(**_options("figure_admission"))
def figure_admission(submission_id: str, record_text: str, record_sha256: str) -> dict:
    """The A.8 figure-record admission, once, before any memory probe, smoke or study fit (review R-M1a)."""
    data = record_text.encode("utf-8")
    refuse = {"exit": 2, "requeue": False, "attempts": [], "submission_id": submission_id, "step": "figure_admission"}
    if hashlib.sha256(data).hexdigest() != record_sha256:
        return {**refuse, "reason": "the record bytes differ from the SHA-256 the driver read"}
    rec = Path(RECORD_FILE)
    if rec.exists() and rec.read_bytes() != data:
        return {**refuse, "reason": f"{RECORD_FILE} exists with other bytes; never overwritten"}
    if not rec.exists():
        rec.parent.mkdir(parents=True, exist_ok=True)
        tmp = rec.with_name(rec.name + ".tmp")
        tmp.write_bytes(data)
        os.replace(tmp, rec)
    return _run("figure_admission", submission_id, {})


@app.function(**_options("smoke"))
def smoke(submission_id: str) -> dict:
    return _run("smoke", submission_id, {})


@app.function(**_options("fit_cnxt_fold"))
def fit_cnxt_fold(submission_id: str, cell: str, fold: str) -> dict:
    return _run("fit_cnxt_fold", submission_id, {"cell": cell, "fold": fold})


@app.function(**_options("fit_rn50_fold"))
def fit_rn50_fold(submission_id: str, cell: str, fold: str) -> dict:
    return _run("fit_rn50_fold", submission_id, {"cell": cell, "fold": fold})


@app.function(**_options("fit_cnxt_full"))
def fit_cnxt_full(submission_id: str, cell: str, fold: str) -> dict:
    return _run("fit_cnxt_full", submission_id, {"cell": cell, "fold": fold})


@app.function(**_options("fit_rn50_full"))
def fit_rn50_full(submission_id: str, cell: str, fold: str) -> dict:
    return _run("fit_rn50_full", submission_id, {"cell": cell, "fold": fold})


FUNCTIONS = {"prepare_data": prepare_data, "cache_train": cache_train, "audit_validation": audit_validation,
             "figure_admission": figure_admission, "smoke": smoke, "fit_cnxt_fold": fit_cnxt_fold, "fit_rn50_fold": fit_rn50_fold,
             "fit_cnxt_full": fit_cnxt_full, "fit_rn50_full": fit_rn50_full}
