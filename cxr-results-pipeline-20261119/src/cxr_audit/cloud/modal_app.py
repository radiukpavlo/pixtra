"""Modal app ``cxr-train`` (workspace ``radiukp``, environment ``cxr``; ADR-0004 decisions 10-12 and annex;
``configs/v4/cloud.yaml``).

``modal`` is not a project dependency: nothing in ``cxr_audit`` (CLI, tests) imports this module. Run it from the
repository root on the owner's workstation (Modal token in ``__PIXTRA_USER_PROFILE_VARIABLE_649FF648DD2E__\\.modal.toml``), with the client pinned
in ``configs/v4/cloud.yaml`` (``modal.client_version``) and PyYAML pinned as in ``uv.lock``::

    uvx --from modal==1.6.1 --with pyyaml==6.0.3 modal run --env cxr src/cxr_audit/cloud/modal_app.py::main --mode qualify
    uvx --from modal==1.6.1 --with pyyaml==6.0.3 modal run --detach --env cxr src/cxr_audit/cloud/modal_app.py::main --mode train-qualify --authorization "<PI approval, citing its coordination request>" --credits-remaining <usd>
    uvx --from modal==1.6.1 --with pyyaml==6.0.3 modal run --env cxr src/cxr_audit/cloud/modal_app.py::main --mode train-qualify-collect --submission <submission.json>
    uvx --from modal==1.6.1 --with pyyaml==6.0.3 modal run --env cxr src/cxr_audit/cloud/modal_app.py::main --mode train-qualify-reconcile --submission <submission.json> (--call-id <id> | --absent) --evidence "<what was checked>"
    uvx --from modal==1.6.1 --with pyyaml==6.0.3 modal run --detach --env cxr src/cxr_audit/cloud/modal_app.py::main --mode wave --specs <wave.json>
    uvx --from modal==1.6.1 --with pyyaml==6.0.3 modal run --env cxr src/cxr_audit/cloud/modal_app.py::main --mode collect --specs <wave.json>
    uvx --from modal==1.6.1 --with pyyaml==6.0.3 modal run --env cxr src/cxr_audit/cloud/modal_app.py::main --mode reconcile --specs <wave.json> --fit-id <id> (--call-id <id> | --absent) --evidence "<what was checked>"

Both submitting commands spend money. Every submission first passes :func:`cxr_audit.cloud.budget.approve_wave`
(the cumulative cap of ``configs/v4/cloud.yaml``, safety factor, storage reserve, and the credits remaining less the
waves still in flight) under the ledger lock and is appended to ``cloud/modal_ledger.csv`` before anything starts;
reconcile the actual cost afterwards with ``python -m cxr_audit.cli budget --reconcile <wave_id> --actual-usd <x>``.

**Waves always run with ``--detach``** (power cuts at the workstation) through the durable journal of
:mod:`cxr_audit.cloud.wave_journal` (``cloud/waves/<wave_id>/``): an immutable reservation of the exact wave before
anything is spawned, then one atomically replaced state per fit, ``pending`` before its spawn call and ``spawned``
with the call id after it. A dead client stops nothing and loses no call id; a fit left ``pending`` is *ambiguous*,
never resubmitted automatically, and is resolved by ``reconcile`` against Modal's records: the call id, or
``--absent``, which stops the wave's reserved app (``modal app stop``; only once every other fit of the wave is
collected), reads back ``modal app info --json`` and ``modal container list --app-id --json`` and accepts absence
only if the app is ``stopped`` with no container and the runs volume holds nothing for the fit; the raw outputs are
kept and hashed in the journal (review 1103 finding 1). A state still ``stopping...`` keeps the fit ambiguous:
run the same reconcile again later. ``collect`` closes the wave
and re-attaches to the recorded calls (no new fit, no new charge). Fit waves are refused until the S04
training-step qualification record (:func:`cxr_audit.cloud.wave_journal.require_training_qualification`) holds the
measured fit duration, strict-FP32 evidence, detached survival and cross-app collect, and the timeout and retry
bound that follow from them. Each container is bounded by ``modal.timeout_s`` and resumes a retried fit from its
newest verified checkpoint.

* **Image**: the Dockerfile's digest-pinned Ubuntu and uv bases, the same ``uv.lock`` synced exactly as the local
  image (``uv sync --locked --no-install-project``), its ``uv pip freeze`` hash recorded, the determinism variables
  of ``configs/runtime.env``, ``configs/`` at ``/opt/cxr/configs`` (``CXR_AUDIT_REPO=/opt/cxr``) and the
  ``cxr_audit`` source.
* **GPU**: ``L40S`` pinned, no fallback list; strict IEEE FP32 (TF32 off) in fine-tuning.
* **Volumes**: ``cxr-canvases`` (CPE-CXR-1 inputs, written only by S03; created empty on the first run if missing)
  and ``cxr-runs`` (checkpoints, fit records).
* ``qualify``: synthetic tensors only (:func:`cxr_audit.models.qualify.run_qualification`): bitwise repeat check
  and throughput for each cell; no Volume is mounted.
* ``train_qualify``: the S04 training-step qualification, synthetic tensors only through the production fit path
  (:func:`cxr_audit.models.train_qualify.run_training_qualification`); no Volume is mounted, the report is the
  call's return value. Its own envelope bounds it, one attempt of at most
  :data:`~cxr_audit.cloud.wave_journal.TRAINING_QUALIFICATION_TIMEOUT_S` seconds with no retry, which the budget
  reserves whole (review 2237 item 5). ``--mode train-qualify`` (run with ``--detach``;
  :func:`cxr_audit.cloud.wave_journal.submit_training_qualification`) refuses while an earlier attempt is ambiguous
  or uncollected, approves the budget, records ``cloud/qualification/<wave_id>/submission.json`` (``pending`` before
  the spawn, then ``spawned`` with the call id and the time the client closed) and exits; ``--mode
  train-qualify-collect``, a separate ``modal run`` and so another app, waits for that call id, keeps the report and
  the collection beside the submission and derives the measured values
  (:func:`cxr_audit.cloud.wave_journal.training_qualification_measured`) of every cell and the S09 detector (the
  study functions share one timeout); ``--mode train-qualify-reconcile`` resolves an ambiguous attempt (the call id
  found in its app, or ``--absent`` after stopping that app and verifying it). Only when the L40S, strict
  FP32, detached survival and cross-app collect are all established does it create
  ``cloud/qualification/training_step_qualification.json`` (status ``measured_pending_review``, never accepted by
  this module). ``scripts/host/s04_training_qualification.ps1`` runs both steps.
* ``finetune``: one fit spec per container, for the stages listed in ``modal.stages`` of ``configs/v4/cloud.yaml``
  (S06, S07, S09; S08 joins the list through the A7 amendment that moves it from the Colab L4 to Modal, PI decision
  of 18 October 2026). While it runs a fit keeps one full checkpoint (its predecessor only until the successor
  verifies) and its selected weights; a completed fit leaves only the selected weights, their sidecar and its fit
  record.

Restricted data never passes through this module: canvases reach ``cxr-canvases`` only through S03.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import modal

SETTINGS_ENV = "CXR_MODAL_SETTINGS"
REMOTE_REPO = "/opt/cxr"
PINNED_GPU = "L40S"
RUNTIME_ENV_KEYS = ("PYTHONHASHSEED", "PYTHONUTF8", "CUBLAS_WORKSPACE_CONFIG", "OMP_NUM_THREADS",
                    "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")


def _repo() -> Path:
    return Path(__file__).resolve().parents[3]


def _dockerfile_bases(dockerfile: Path) -> tuple[str, str]:
    found = dict(re.findall(r"^ARG (UBUNTU_IMAGE|UV_IMAGE)=(\S+)$", dockerfile.read_text(encoding="utf-8"),
                            flags=re.MULTILINE))
    for key in ("UBUNTU_IMAGE", "UV_IMAGE"):
        if "@sha256:" not in found.get(key, ""):
            raise SystemExit(f"{dockerfile}: {key} is not pinned by digest")
    return found["UBUNTU_IMAGE"], found["UV_IMAGE"]


def _runtime_env(path: Path) -> dict[str, str]:
    values = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        key, sep, value = line.strip().partition("=")
        if sep and not key.startswith("#") and key in RUNTIME_ENV_KEYS:
            values[key] = value
    return values


def _local_settings() -> dict[str, Any]:
    repo = _repo()
    sys.path.insert(0, str(repo / "src"))
    from cxr_audit.config import load_v4

    cloud = load_v4("cloud", repo)
    modal_cfg = cloud["modal"]
    pin = str(modal_cfg.get("client_version") or "")
    if modal.__version__ != pin:
        raise SystemExit(f"Modal client {modal.__version__} differs from the pinned {pin!r}: "
                         f"use uvx --from modal=={pin} --with pyyaml modal run ...")
    if modal_cfg.get("gpu") != PINNED_GPU or modal_cfg.get("gpu_fallback") not in (None, "none"):
        raise SystemExit(f"configs/v4/cloud.yaml modal.gpu must be {PINNED_GPU} with no fallback (ADR-0004 decision 11)")
    ubuntu, uv = _dockerfile_bases(repo / "Dockerfile")
    return {"cloud": cloud, "ubuntu_image": ubuntu, "uv_image": uv, "runtime_env": _runtime_env(repo / "configs" / "runtime.env")}


SETTINGS: dict[str, Any] = _local_settings() if modal.is_local() else json.loads(os.environ[SETTINGS_ENV])
CLOUD: dict[str, Any] = SETTINGS["cloud"]
MODAL_CFG: dict[str, Any] = CLOUD["modal"]
REPO = _repo() if modal.is_local() else Path("/nonexistent-local-repo")

image = (
    modal.Image.from_registry(SETTINGS["ubuntu_image"])
    .dockerfile_commands([
        # Modal's builder rejects a COPY source with both a tag and a digest, so the digest alone is used.
        f"COPY --from={re.sub(r':[^:@/]+@', '@', SETTINGS['uv_image'])} /uv /uvx /usr/local/bin/",
        ("ENV DEBIAN_FRONTEND=noninteractive LANG=C.UTF-8 TZ=Etc/UTC UV_PYTHON_INSTALL_DIR=/opt/uv/python "
         "UV_PYTHON_PREFERENCE=only-managed UV_PROJECT_ENVIRONMENT=/opt/venv UV_LINK_MODE=copy MPLBACKEND=Agg "
         "TORCH_HOME=/opt/torch"),
        "ENV PATH=/opt/venv/bin:$PATH",
        ("RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl git jq pigz "
         "&& rm -rf /var/lib/apt/lists/*"),
        "RUN uv python install 3.12",
        "ENV UV_PYTHON_DOWNLOADS=never",
    ])
    .add_local_file(REPO / "pyproject.toml", "/opt/project/pyproject.toml", copy=True)
    .add_local_file(REPO / "uv.lock", "/opt/project/uv.lock", copy=True)
    .add_local_file(REPO / ".python-version", "/opt/project/.python-version", copy=True)
    .run_commands(
        # Index variables injected by a builder would make uv see a source other than uv.lock's; clear them.
        ("cd /opt/project && env -u UV_INDEX_URL -u UV_EXTRA_INDEX_URL -u UV_DEFAULT_INDEX -u UV_INDEX "
         "-u PIP_INDEX_URL -u PIP_EXTRA_INDEX_URL -u PIP_TRUSTED_HOST uv sync --locked --no-install-project"),
        "uv pip freeze --python /opt/venv/bin/python > /opt/project/freeze.txt",
        "sha256sum /opt/project/freeze.txt | cut -d' ' -f1 > /opt/project/freeze.sha256",
    )
    .env({**SETTINGS["runtime_env"], "CXR_AUDIT_REPO": REMOTE_REPO, SETTINGS_ENV: json.dumps(SETTINGS, sort_keys=True)})
    .add_local_dir(REPO / "configs", f"{REMOTE_REPO}/configs")
    .add_local_python_source("cxr_audit")
)

app = modal.App(str(MODAL_CFG["app"]))
_env = str(MODAL_CFG["environment"])
# Created empty if missing: ``modal run`` resolves every function's Volumes, so S04 ``qualify`` (no Volume) could not
# start before S03. Only S03 ever writes to it; an empty Volume holds no data and costs nothing.
canvases_volume = modal.Volume.from_name(str(MODAL_CFG["volumes"]["canvases"]), environment_name=_env,
                                         create_if_missing=True)
runs_volume = modal.Volume.from_name(str(MODAL_CFG["volumes"]["runs"]), environment_name=_env, create_if_missing=True)
FUNCTION_ARGS: dict[str, Any] = {
    "image": image,
    "gpu": PINNED_GPU,
    "cpu": float(MODAL_CFG["cpu"]),
    "memory": int(float(MODAL_CFG["memory_gib"]) * 1024),
    "timeout": int(MODAL_CFG["timeout_s"]),
    "retries": modal.Retries(max_retries=int(MODAL_CFG["retries"]),
                             backoff_coefficient=float(MODAL_CFG["retry_backoff_coefficient"]),
                             initial_delay=float(MODAL_CFG["retry_initial_delay_s"])),
    "max_containers": int(MODAL_CFG["max_containers"]),
}
# The local client finds cxr_audit only after _local_settings() put src/ on the path.
from cxr_audit.cloud.wave_journal import (
    TRAINING_QUALIFICATION_RETRIES,
    TRAINING_QUALIFICATION_TIMEOUT_S,
)

# The synthetic qualification's own finite envelope (review 2237 item 5), not the study's timeout and retries.
QUALIFY_ARGS: dict[str, Any] = {**FUNCTION_ARGS, "timeout": TRAINING_QUALIFICATION_TIMEOUT_S,
                                "retries": TRAINING_QUALIFICATION_RETRIES}


def _backend_facts() -> dict[str, Any]:
    freeze = Path("/opt/project/freeze.sha256")
    return {"name": "modal", "app": MODAL_CFG["app"], "environment": MODAL_CFG["environment"], "gpu_type": PINNED_GPU,
            "client_version": MODAL_CFG["client_version"], "image_id": os.environ.get("MODAL_IMAGE_ID"),
            "task_id": os.environ.get("MODAL_TASK_ID"), "region": os.environ.get("MODAL_REGION"),
            "cloud_provider": os.environ.get("MODAL_CLOUD_PROVIDER"),
            "uv_pip_freeze_sha256": freeze.read_text(encoding="utf-8").strip() if freeze.is_file() else None}


def _plain(value: dict[str, Any]) -> dict[str, Any]:
    """JSON round trip: no torch or numpy object may reach the local client (it has neither)."""

    return json.loads(json.dumps(value, default=str))


@app.function(**FUNCTION_ARGS)
def qualify(settings: dict[str, Any]) -> dict[str, Any]:
    """S04 on the L40S: synthetic tensors only; nothing is read from or written to a Volume."""

    from cxr_audit.models.qualify import run_qualification

    report = run_qualification("cuda", **settings)
    report["backend"] = _backend_facts()
    return _plain(report)


@app.function(**QUALIFY_ARGS)
def train_qualify(settings: dict[str, Any]) -> dict[str, Any]:
    """S04 training-step qualification on the L40S: synthetic tensors through the production fit path; no Volume."""

    from cxr_audit.models.train_qualify import run_training_qualification

    report = run_training_qualification("cuda", **settings)
    report["backend"] = _backend_facts()
    return _plain(report)


@app.function(**FUNCTION_ARGS, volumes={str(MODAL_CFG["mounts"]["canvases"]): canvases_volume,
                                        str(MODAL_CFG["mounts"]["runs"]): runs_volume})
def finetune(item: dict[str, Any]) -> dict[str, Any]:
    """One fit spec of a stage in ``modal.stages`` (S06 lr-select, S07 finetune-full, S08 finetune-crossfit once
    amended, S09 detector-train)."""

    from cxr_audit.train.detector import DETECTOR_SPEC_SCHEMA, run_detector_spec
    from cxr_audit.train.finetune import run_fit_spec

    run = run_detector_spec if item.get("schema") == DETECTOR_SPEC_SCHEMA else run_fit_spec
    record = run(item, canvases_dir=Path(MODAL_CFG["mounts"]["canvases"]),
                 runs_dir=Path(MODAL_CFG["mounts"]["runs"]), device="cuda",
                 backend=_backend_facts(), on_checkpoint=runs_volume.commit)
    runs_volume.commit()
    return _plain(record)


def _utc_stamp() -> str:
    return datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")


def _utc_precise() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _wave(budget: Any, wave_id: str, stage: str, n_fits: int, hours: float) -> Any:
    return budget.WaveSpec(wave_id=wave_id, stage=stage, n_fits=n_fits, est_hours_per_fit=hours, gpu=PINNED_GPU,
                           cpu_cores=float(MODAL_CFG["cpu"]), memory_gib=float(MODAL_CFG["memory_gib"]))


def _outcome(call_id: str) -> tuple[str, Any]:
    """("completed", record) or ("failed", message) of a finished call; raises while its state cannot be known."""

    call = modal.FunctionCall.from_id(call_id)
    try:
        return "completed", call.get()
    except getattr(modal.exception, "FunctionTimeoutError", ()) as exc:      # the timeout ended every retry
        return "failed", f"{type(exc).__name__}: {exc}"
    except modal.exception.Error:
        raise                                       # client or service side: the fit is still unknown, collect later
    except Exception as exc:  # noqa: BLE001 -- the remote fit raised (any type): its terminal failure, retried nowhere
        return "failed", f"{type(exc).__name__}: {exc}"


def _remote_entries(run_id: str, fit_id: str) -> list[str]:
    try:
        return [entry.path for entry in runs_volume.listdir(f"{run_id}/{fit_id}")]
    except modal.exception.NotFoundError:
        return []


def _modal_cli(*args: str) -> dict[str, Any]:
    """One pinned Modal CLI command (the same client as this run); its raw output for the journal."""

    done = subprocess.run([sys.executable, "-m", "modal", *args], capture_output=True, text=True, timeout=600,
                          check=False)
    return {"argv": ["modal", *args], "returncode": done.returncode, "stdout": done.stdout, "stderr": done.stderr}


def _stop_and_inspect(app_id: str) -> dict[str, Any]:
    """Stop the wave's app (terminating its containers and queued inputs), then read its lifecycle back."""

    env = str(MODAL_CFG["environment"])
    return {"stop": _modal_cli("app", "stop", app_id, "--env", env, "--yes"),
            "info": _modal_cli("app", "info", app_id, "--env", env, "--json"),
            "containers": _modal_cli("container", "list", "--app-id", app_id, "--env", env, "--json")}


def _train_qualify_submit(budget: Any, wave_journal: Any, *, ledger: Path, client: str, credits: float | None,
                          authorization: str) -> None:
    """Approve, record and spawn the training-step qualification, then close this client (``--detach``)."""

    wave = _wave(budget, f"S04-train-qualify-{_utc_stamp()}", "S04", 1, wave_journal.TRAINING_QUALIFICATION_EST_HOURS)
    out = wave_journal.submit_training_qualification(
        REPO, ledger=ledger, cloud_cfg=CLOUD, wave=wave, credits_remaining_usd=credits, authorization=authorization,
        app_id=getattr(app, "app_id", None), client=client, pid=os.getpid(),
        settings=wave_journal.TRAINING_QUALIFICATION_SETTINGS, spawn=lambda s: train_qualify.spawn(s).object_id)
    print(json.dumps({"projection": out["projection"], "envelope": out["envelope"],
                      "authorized": out["authorized"]}, indent=2))
    print(f"spawned {out['call_id']}; collect it from a separate client with --mode train-qualify-collect "
          f"--submission {out['submission']}")


def _train_qualify_collect(budget: Any, wave_journal: Any, *, ledger: Path, client: str, submission: str) -> None:
    """Wait for the recorded call from this (another) app, then publish its evidence and the derived record in one
    transaction serialized with submitters (:func:`cxr_audit.cloud.wave_journal.collect_training_qualification`)."""

    from cxr_audit.config import load_v4, load_yaml

    submission = wave_journal.qualification_submission(REPO, submission)     # contained before anything is read
    out = wave_journal.collect_training_qualification(
        REPO, submission, outcome=_outcome, ledger=ledger, cloud_cfg=CLOUD,
        hourly_usd=budget.hourly_rate(_wave(budget, "S04-train-qualify-rate", "S04", 1, 1.0),
                                      budget.Rates.from_config(CLOUD)),
        app_id=getattr(app, "app_id", None), client=client, pid=os.getpid(), now=_utc_precise,
        finetune_cfg=load_v4("finetune", REPO), models_cfg=load_v4("models", REPO),
        detector_cfg=load_yaml(REPO / wave_journal.DETECTOR_CONFIG))
    if out["outcome"] != "completed":
        raise SystemExit(f"the training-step qualification failed: {out['error']}")
    measured = out["measured"]
    if measured is None:
        raise SystemExit(f"no qualification record: {out['error']}; the evidence is kept in {out['folder']}")
    print(json.dumps({k: measured[k] for k in ("gpu", "fit_wall_seconds_by_backbone", "fit_wall_seconds_max",
                                               "proposed_timeout_s", "microbatch_by_backbone", "strict_fp32_verified",
                                               "detached_survival_verified", "cross_app_collect_verified")}, indent=2))
    print(json.dumps(out["record"]["proposal"], indent=2))
    if not out["established"]:
        raise SystemExit(f"not established; the evidence and the candidate record are kept in {out['folder']}")
    print(f"record: {REPO / wave_journal.QUALIFICATION_PATH} (measured_pending_review: review, amendment and the "
          "PI's worst-case bound come next)")


def _train_qualify_reconcile(budget: Any, wave_journal: Any, *, ledger: Path, client: str, submission: str,
                             call_id: str, absent: bool, evidence: str) -> None:
    """Resolve an ambiguous qualification attempt: the call id found in its app, or its app stopped and verified."""

    path = wave_journal.qualification_submission(REPO, submission)
    lifecycle = None
    if absent:
        app_id = json.loads(path.read_text(encoding="utf-8")).get("app_id")
        if not (isinstance(app_id, str) and wave_journal.APP_ID.fullmatch(app_id)):
            raise SystemExit(f"{path} records no Modal app id ({app_id!r}): absence cannot be established")
        lifecycle = _stop_and_inspect(app_id)
    doc = wave_journal.reconcile_training_qualification(REPO, path, evidence=evidence, call_id=call_id or None,
                                                        absent=absent, lifecycle=lifecycle, ledger=ledger,
                                                        client=client)
    print(json.dumps({k: doc.get(k) for k in ("wave_id", "state", "call_id", "checked_utc", "reconciled_utc")},
                     indent=2))


@app.local_entrypoint()
def main(mode: str = "", specs: str = "", credits_remaining: float = -1.0, fit_id: str = "", call_id: str = "",
         absent: bool = False, evidence: str = "", authorization: str = "", submission: str = "") -> None:
    """``credits_remaining``: USD read from the Modal dashboard just before the wave (credits-only rule)."""
    from cxr_audit.cloud import budget, wave_journal

    credits = credits_remaining if credits_remaining >= 0 else None
    ledger = REPO / str(CLOUD["budget"]["ledger"])
    client = f"modal=={modal.__version__}"
    if mode == "train-qualify":
        _train_qualify_submit(budget, wave_journal, ledger=ledger, client=client, credits=credits,
                              authorization=authorization)
        return
    if mode == "train-qualify-collect":
        _train_qualify_collect(budget, wave_journal, ledger=ledger, client=client, submission=submission)
        return
    if mode == "train-qualify-reconcile":
        _train_qualify_reconcile(budget, wave_journal, ledger=ledger, client=client, submission=submission,
                                 call_id=call_id, absent=absent, evidence=evidence)
        return
    if mode == "qualify":
        q = CLOUD["modal"]["qualify"]
        wave = _wave(budget, f"S04-qualify-{_utc_stamp()}", "S04", 1, float(q["est_hours"]))
        with budget.ledger_lock(ledger):
            projection = budget.approve_wave(wave, ledger, CLOUD, credits)  # raises BudgetExceeded; nothing started
            budget.record_submission(ledger, wave, projection, run_id="qualify", client=client)
        print(json.dumps(projection.to_dict(), indent=2))
        settings = {k: q[k] for k in ("canvas", "batch", "steps", "bench_steps", "seed")}
        report = qualify.remote(settings)
        target = wave_journal.write_atomic(REPO / "cloud" / "qualification" / f"{wave.wave_id}.json", report)
        with budget.ledger_lock(ledger):
            budget.append_ledger(ledger, [{"action": "wave_completed", "wave_id": wave.wave_id, "stage": "S04",
                                           "client": client,
                                           "note": f"passed={report.get('passed')}; report {target.name}"}],
                                 budget.MODAL_LEDGER_COLUMNS, budget.MODAL_ACTIONS)
        print(json.dumps({k: report.get(k) for k in ("passed", "ieee_fp32")}, indent=2))
        print(f"report: {target}")
        if not report.get("passed"):
            raise SystemExit(1)
        return
    if mode in ("wave", "collect", "reconcile"):
        spec_path = Path(specs)
        payload = json.loads(spec_path.read_text(encoding="utf-8"))
        identity = wave_journal.wave_identity(payload)
        allowed = [str(s) for s in MODAL_CFG["stages"] if str(s) != "S04"]
        if identity["stage"] not in allowed:
            raise SystemExit(f"{spec_path}: stage {identity['stage']!r} is not in configs/v4/cloud.yaml modal.stages "
                             f"{allowed}")
        waves_root = REPO / wave_journal.WAVES_DIR
        if mode == "wave":
            wave_journal.require_production_plan(payload)
            probe = _wave(budget, identity["wave_id"], identity["stage"], len(identity["order"]), 1.0)
            from cxr_audit.config import load_v4, load_yaml

            qualified = wave_journal.require_training_qualification(
                REPO / wave_journal.QUALIFICATION_PATH, CLOUD, repo=REPO, stage=identity["stage"],
                finetune_cfg=load_v4("finetune", REPO), models_cfg=load_v4("models", REPO),
                detector_cfg=load_yaml(REPO / wave_journal.DETECTOR_CONFIG),
                hourly_usd=budget.hourly_rate(probe, budget.Rates.from_config(CLOUD)))
            wave_journal.require_qualified_microbatch(payload, qualified["microbatch_by_backbone"])
            wave_journal.require_qualified_rows(payload, qualified["plan"])
            hours = max(float(MODAL_CFG["est_hours_per_fit"]), qualified["hours_per_fit"])
            wave = _wave(budget, identity["wave_id"], identity["stage"], len(identity["order"]), hours)
            outcome = wave_journal.submit(payload, waves_root=waves_root, ledger=ledger, cloud_cfg=CLOUD, wave=wave,
                                          credits_remaining_usd=credits, client=client,
                                          app_id=getattr(app, "app_id", None),
                                          spawn=lambda item: finetune.spawn(item).object_id,
                                          note=f"qualification_sha256={qualified['record_sha256']}")
            print(json.dumps(outcome, indent=2))
            print("submitted; the fits run on detached; gather them with --mode collect --specs <the same file>")
            return
        if mode == "reconcile":
            entries, lifecycle = None, None
            if absent:
                app_id = wave_journal.absence_preconditions(payload, waves_root=waves_root, fit_id=fit_id)
                lifecycle = _stop_and_inspect(app_id)
                entries = _remote_entries(identity["run_id"], fit_id)       # after the stop: nothing can start now
            state = wave_journal.reconcile(payload, waves_root=waves_root, fit_id=fit_id, evidence=evidence,
                                           call_id=call_id or None, absent=absent, remote_entries=entries,
                                           lifecycle=lifecycle)
            print(json.dumps({k: state[k] for k in ("fit_id", "state", "utc")}, indent=2))
            return
        summary = wave_journal.collect(payload, waves_root=waves_root, outcome=_outcome, ledger=ledger, client=client)
        print(json.dumps({k: summary[k] for k in ("wave_id", "counts", "ambiguous", "unspawned", "uncollected",
                                                  "failed", "final")}, indent=2, default=str))
        print(f"summary: {waves_root / identity['wave_id'] / 'results.json'}")
        if set(summary["status"].values()) != {"completed"}:
            raise SystemExit(1)
        return
    raise SystemExit("--mode qualify | train-qualify --authorization <text> | train-qualify-collect --submission <file> "
                     "| train-qualify-reconcile --submission <file> (--call-id <id> | --absent) --evidence <text> "
                     "| wave --specs <file> | collect --specs <file> | reconcile --specs <file> "
                     "--fit-id <id> (--call-id <id> | --absent) --evidence <text> is required")
