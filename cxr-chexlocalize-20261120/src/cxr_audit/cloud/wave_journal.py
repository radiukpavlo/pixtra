"""Durable submission journal of the detached Modal waves (review 2325 finding 1; SOP-01 §3.7).

A paid wave must never run one fit twice at once, and a dead client must never leave a fit whose state is unknown
but reported as "never spawned". Everything lives under ``cloud/waves/<wave_id>/``:

* ``reservation.json``, immutable and created exclusively (complete bytes, hard-linked into place) before any budget
  row or spawn: wave id, stage, run id, the canonical SHA-256 of the wave (stage, wave id, run id and the exact
  ordered specs), the SHA-256 of every spec and the fit ids in order. A second submission of the same wave id is
  refused whatever its content; ``collect`` and ``reconcile`` refuse a wave file whose hash differs.
* ``fits/<fit_id>.json``, one file per fit, always replaced atomically (temporary file, ``fsync``, ``os.replace``),
  never truncated in place, so a later write can never lose an earlier call id. ``pending`` is written and synced
  **before** the spawn call; ``spawned`` with the Modal call id after it returns; ``completed`` or ``failed`` when
  ``collect`` receives the call's outcome; ``withdrawn`` when a late submitter finds the wave closed;
  ``absent_reconciled`` (or ``spawned``) after ``reconcile``. Each state keeps the history of the earlier ones.
* ``closed.json``, created exclusively by ``collect`` before it reads any fit state. A submitter writes ``pending``
  and only then checks for it, so whichever comes first, one of the two sees the other: a fit that ``collect`` found
  without a state file can never be spawned afterwards.
* ``results.json``: the latest collect summary (replaced atomically).

* ``journal.lock``: the wave's exclusive lock (:func:`cxr_audit.cloud.budget.ledger_lock` semantics, never broken
  automatically). The submitter holds it from a fit's ``pending`` through the closed check, the spawn call and
  ``spawned``; ``collect`` holds it to close the wave; ``reconcile`` holds it for the whole decision. So a submitter
  either records its spawn before the wave closes or sees the close and withdraws; no spawn can follow an absence
  decision (review 1103 finding 1). After a power cut during submission, check that the submitting client is gone,
  then delete a stale ``journal.lock`` by hand.
* ``lifecycle/<fit_id>-<utc>.json``: the raw output of the Modal CLI commands behind an absence decision.

What a fit's state means after a crash or power cut:

* **no state file**: the spawn call was never made for it (``pending`` is durable before the call). Once its wave is
  closed it may be planned again, as a new wave with a new id and its own budget approval.
* **pending**: *ambiguous*; the spawn may or may not have reached Modal, and a call whose reply was lost may still be
  queued or starting. It is never resubmitted automatically and never reported as unspawned. ``reconcile`` resolves
  it against Modal's remote records: the call id when one is found, or ``absent`` only when the wave's reserved app
  was stopped and verified terminal with no container left (``modal app info --json`` state ``stopped``, ``modal
  container list --app-id --json`` empty, both raw outputs hashed and kept) and the runs volume holds nothing for
  the fit. Free text and an empty directory are never enough; without a verifiable app record the fit stays
  ambiguous.

The budget approval, the journal reservation and the ledger row happen under the ledger lock
(:func:`cxr_audit.cloud.budget.ledger_lock`), so two clients can never both approve against the same headroom.
Fit waves are refused until the S04 training-step qualification record exists with measured values
(:func:`require_training_qualification`), and then run only at its qualified microbatches and row bounds.

The paid qualification itself has one folder per attempt, ``cloud/qualification/S04-train-qualify-<utc>/``, with
``submission.json`` (``pending`` before the spawn call, ``spawned`` after it), then ``collection.json`` and
``report.json`` from the collecting client, or ``reconciled.json`` when an ambiguous attempt was verified absent. A
new attempt is refused while an earlier one is ambiguous or uncollected (review 2237 item 1); the check, the budget
row and the spawn are serialized across submitters by ``cloud/qualification/attempts.lock``.

Standard library only (the Modal local entrypoint runs under ``uvx`` without the project environment).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import secrets
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from cxr_audit.cloud import budget

WAVE_SCHEMA = "cxr_audit.wave_specs/1"                 # cxr_audit.train.fit_spec.WAVE_SCHEMA (test-checked)
RESERVATION_SCHEMA = "cxr_audit.wave_reservation/1"
FIT_STATE_SCHEMA = "cxr_audit.wave_fit_state/1"
RESULTS_SCHEMA = "cxr_audit.wave_results/1"
CLOSED_SCHEMA = "cxr_audit.wave_closed/1"
LIFECYCLE_SCHEMA = "cxr_audit.wave_app_lifecycle/1"
QUALIFICATION_SCHEMA = "cxr_audit.training_step_qualification/1"
QUALIFICATION_PATH = "cloud/qualification/training_step_qualification.json"
QUALIFICATION_REPORT_SCHEMA = "cxr_audit.training_step_qualification_report/1"   # models.train_qualify
QUALIFICATION_SUBMISSION_SCHEMA = "cxr_audit.training_step_submission/1"
QUALIFICATION_COLLECTION_SCHEMA = "cxr_audit.training_step_collection/1"
QUALIFICATION_RECONCILED_SCHEMA = "cxr_audit.training_step_reconciliation/1"
QUALIFICATION_EVIDENCE_ROLES = ("report", "submission", "collection")
QUALIFICATION_DIR = "cloud/qualification"
QUALIFICATION_ATTEMPT = re.compile(r"^S04-train-qualify-[0-9]{8}T[0-9]{6}Z$")     # one folder per paid attempt
DETECTOR = "detector"                                  # the S09 Faster R-CNN entry (configs/base_model/detector.yaml)
DETECTOR_CONFIG = "configs/base_model/detector.yaml"
DETECTOR_SPEC_SCHEMA = "cxr_audit.detector_fit_spec/1"  # cxr_audit.train.detector.DETECTOR_SPEC_SCHEMA (test-checked)
CLASSIFIER_BACKBONES = ("convnext_tiny", "resnet50")   # every backbone of models.factory CELLS (test-checked)
# Every Modal function shares one timeout, so a qualification must time all three; each stage names its own.
QUALIFIED_BACKBONES = (*CLASSIFIER_BACKBONES, DETECTOR)
# The exact scope of an accepted report: every cell of models.factory CELLS (test-checked) and the detector.
QUALIFIED_CELLS = {"cnxt_grid": "convnext_tiny", "cnxt_gap": "convnext_tiny", "rn50_grid": "resnet50",
                   "rn50_gap": "resnet50", DETECTOR: DETECTOR}
# PI FINAL 20261117-1910 (P1b): the models identity of a qualification excludes exactly these two weight-identity pin
# sections. They name the weights a fit loads, not its graph or step: S04 timed randomly initialised production graphs
# (models/train_qualify.py). Every other part of models.yaml stays bound (qualification_models_sha256).
MODELS_PIN_SECTIONS = ("chexpert_pretrained_init", "detector_initializers")
MEMORY_FRACTION = 0.9                                  # a peak allocation must leave 10 % of the device free
REQUIRED_BACKBONES = {"S06": CLASSIFIER_BACKBONES, "S07": CLASSIFIER_BACKBONES, "S08": CLASSIFIER_BACKBONES,
                      "S09": (DETECTOR,)}
# Rows of the largest fit (S06/S07 and S09, the full train partition) until the S03 manifest counts exist: the pilot's
# PadChest-GR train studies (SPECIFICATION.md, provenance of version 4.0.0) and the pooled validation of
# configs/v4/study_v4.yaml (455 studies, an upper bound of validation_select).
PLANNED_TRAIN_ROWS = 3185
PLANNED_VALIDATION_SELECT_ROWS = 455
SURVIVAL_MARGIN_S = 60.0                               # the detached call works at least this long after its client
# The synthetic measurement sent to models.train_qualify (local side; the Modal client has no torch).
TRAINING_QUALIFICATION_SETTINGS = {"train_rows": 256, "validation_rows": 64, "epochs": 3, "probe_images": 100,
                                   "n_heads": 16, "seed": 17}
# The qualification call's own envelope (review 2237 item 5), not the study's modal.timeout_s/retries: one attempt of at
# most 30 minutes; the budget reserves exactly that envelope, so the worst case is the projection.
TRAINING_QUALIFICATION_TIMEOUT_S = 1800
TRAINING_QUALIFICATION_RETRIES = 0
TRAINING_QUALIFICATION_EST_HOURS = (TRAINING_QUALIFICATION_RETRIES + 1) * TRAINING_QUALIFICATION_TIMEOUT_S / 3600.0
# The PI's authorizations of paid training-step attempts, in order: (coordination request, attempts, USD cap of those
# attempts or None). 20261019-2312: the first wave (S04-train-qualify-20261019T200757Z, failed). 20261020-1025: "up to
# two more S04 qualification runs ... after Codex approves the corrected code, up to $5 of credit in total, credits
# only"; the USD 5 covers those two runs only, not the first. A further attempt needs a new PI authorization here.
TRAINING_QUALIFICATION_AUTHORIZATIONS = (("20261019-2312", 1, None), ("20261020-1025", 2, 5.0))
WAVES_DIR = "cloud/waves"
STATES = ("pending", "spawned", "completed", "failed", "withdrawn", "absent_reconciled")
# States after which the same fit may run again in a *new* wave (a failed fit resumes from its newest checkpoint).
RETRYABLE = ("failed", "withdrawn", "absent_reconciled")
TIMEOUT_FACTOR = 2.5                                   # timeout_s <= 2.5 x the longest measured fit (S04)
LOCK_TIMEOUT_S = 60.0                                  # wait for the wave's journal lock, then refuse

_SAFE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,120}$")
_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_HEX40 = re.compile(r"^[0-9a-f]{40}$")
APP_ID = re.compile(r"^ap-[A-Za-z0-9]{22}$")          # modal 1.6.1 modal/cli/app.py resolve_app_identifier
# The pinned Modal CLI commands behind an absence decision (modal 1.6.1: ``modal app stop`` sends AppStop and
# terminates the app's containers; ``modal app info --json`` prints ``lifecycle.state``; ``modal container list
# --app-id --json`` prints the app's running containers as a JSON list).
LIFECYCLE_COMMANDS = ("stop", "info", "containers")
APP_STOPPED = "stopped"


class WaveJournalError(PermissionError):
    """The wave cannot be submitted, collected or reconciled safely; nothing was spawned by this call."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise WaveJournalError(message)


def utc_now() -> str:
    return datetime.now(UTC).replace(microsecond=0).strftime("%Y-%m-%dT%H:%M:%SZ")


def canonical_sha256(obj: Any) -> str:
    data = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def qualification_models_sha256(models_cfg: Mapping[str, Any]) -> str:
    """The ``models.yaml`` identity of a training-step qualification (PI FINAL 20261117-1910, P1b): the canonical
    SHA-256 of ``models_cfg`` in its unpinned form, the form S04 measured. ``detector_initializers`` is dropped and
    every field of every ``chexpert_pretrained_init`` entry is null; the two sections' keys and field names stay bound.
    Any other change, a value elsewhere, a top-level key added, removed or renamed, a pin entry or field added or
    renamed, or another section moved under a pin section, changes the hash. The producer records it and the guard
    derives it again (:func:`training_qualification_measured`)."""

    unpinned = dict(models_cfg)
    unpinned.pop(MODELS_PIN_SECTIONS[1], None)
    init = unpinned.get(MODELS_PIN_SECTIONS[0])
    if isinstance(init, Mapping):
        unpinned[MODELS_PIN_SECTIONS[0]] = {key: ({field: None for field in entry} if isinstance(entry, Mapping)
                                                  else entry) for key, entry in init.items()}
    return canonical_sha256(unpinned)


def file_sha256(path: str | os.PathLike[str]) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


# ----------------------------------------------------------------------------- durable files


def _fsync_dir(folder: Path) -> None:
    try:                                   # directories cannot be opened on Windows; NTFS journals the rename
        fd = os.open(folder, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _tmp_file(path: Path, obj: Any) -> Path:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp")
    data = (json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    with open(tmp, "wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    return tmp


def write_atomic(path: str | os.PathLike[str], obj: Any) -> Path:
    """Replace ``path`` by complete, synced bytes; a crash leaves the old file or the new one, never a torn one."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _tmp_file(path, obj)
    try:
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    _fsync_dir(path.parent)
    return path


def create_exclusive(path: str | os.PathLike[str], obj: Any) -> Path:
    """Create ``path`` with complete, synced bytes, or raise :class:`FileExistsError`; never overwrites."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _tmp_file(path, obj)
    try:
        os.link(tmp, path)                 # atomic and exclusive; the full content appears at once
    finally:
        tmp.unlink(missing_ok=True)
    _fsync_dir(path.parent)
    return path


def _read_json(path: Path, what: str) -> dict[str, Any]:
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise WaveJournalError(f"{what} {path} cannot be read ({exc})") from exc
    _require(isinstance(doc, dict), f"{what} {path} is not a JSON object")
    return doc


# ----------------------------------------------------------------------------- wave identity


def wave_identity(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Validated identity of a planned wave: ids, the canonical wave hash and every spec's hash, in order."""

    _require(isinstance(payload, Mapping) and payload.get("schema") == WAVE_SCHEMA,
             f"a wave file needs schema {WAVE_SCHEMA}")
    stage, wave_id, run_id = payload.get("stage"), payload.get("wave_id"), payload.get("run_id")
    for value, what in ((stage, "stage"), (wave_id, "wave_id"), (run_id, "run_id")):
        _require(isinstance(value, str) and bool(_SAFE.fullmatch(value)), f"the wave's {what} must be a simple identifier")
    specs = payload.get("specs")
    _require(isinstance(specs, list) and len(specs) > 0, "the wave lists no specs")
    order = []
    for spec in specs:
        _require(isinstance(spec, Mapping), "every spec of the wave must be an object")
        fit = spec.get("fit_id")
        _require(isinstance(fit, str) and bool(_SAFE.fullmatch(fit)), "every spec needs a simple fit_id")
        _require(spec.get("stage") == stage and spec.get("run_id") == run_id,
                 f"{fit}: every spec shares the wave's stage and run id")
        order.append(fit)
    _require(len(set(order)) == len(order), "the wave names a fit twice; fit ids must be unique before any spawn")
    _require(payload.get("n_specs", len(specs)) == len(specs), "the wave's n_specs differs from its specs")
    return {"wave_id": wave_id, "stage": stage, "run_id": run_id,
            "wave_sha256": canonical_sha256({"stage": stage, "wave_id": wave_id, "run_id": run_id, "specs": specs}),
            "fits": {s["fit_id"]: canonical_sha256(s) for s in specs}, "order": order}


class WaveJournal:
    """The files of one wave under ``waves_root/<wave_id>/``."""

    def __init__(self, waves_root: str | os.PathLike[str], wave_id: str) -> None:
        _require(isinstance(wave_id, str) and bool(_SAFE.fullmatch(wave_id)), "wave_id must be a simple identifier")
        self.wave_id = wave_id
        self.dir = Path(waves_root) / wave_id
        self.reservation = self.dir / "reservation.json"
        self.closed = self.dir / "closed.json"
        self.results = self.dir / "results.json"
        self.fits = self.dir / "fits"
        self.lifecycle = self.dir / "lifecycle"

    @contextmanager
    def lock(self) -> Iterator[Path]:
        """The wave's exclusive ``journal.lock`` (never broken automatically; see the module docstring)."""

        _require(self.dir.is_dir(), f"{self.dir} does not exist: wave {self.wave_id} was never reserved")
        with budget.ledger_lock(self.dir / "journal", timeout_s=LOCK_TIMEOUT_S) as path:
            yield path

    def reserve(self, identity: Mapping[str, Any], extra: Mapping[str, Any]) -> dict[str, Any]:
        doc = {"schema": RESERVATION_SCHEMA, "reserved_utc": utc_now(), **dict(extra), **dict(identity)}
        try:
            create_exclusive(self.reservation, doc)
        except FileExistsError as exc:
            raise WaveJournalError(f"{self.reservation} exists: wave {self.wave_id} was already submitted; use "
                                   "--mode collect, never a second submission") from exc
        return doc

    def load_reservation(self, identity: Mapping[str, Any] | None = None) -> dict[str, Any]:
        _require(self.reservation.is_file(), f"{self.reservation} is missing: wave {self.wave_id} was never reserved")
        doc = _read_json(self.reservation, "reservation")
        _require(doc.get("schema") == RESERVATION_SCHEMA and doc.get("wave_id") == self.wave_id,
                 f"{self.reservation} is not the reservation of wave {self.wave_id}")
        if identity is not None:
            _require(doc.get("wave_sha256") == identity["wave_sha256"] and doc.get("order") == identity["order"],
                     f"the wave file differs from the reserved wave {self.wave_id} (hash {doc.get('wave_sha256')})")
        return doc

    def _state_path(self, fit_id: str) -> Path:
        _require(bool(_SAFE.fullmatch(fit_id)), "fit_id must be a simple identifier")
        return self.fits / f"{fit_id}.json"

    def state(self, fit_id: str) -> dict[str, Any] | None:
        path = self._state_path(fit_id)
        if not path.exists():
            return None
        doc = _read_json(path, "fit state")
        _require(doc.get("schema") == FIT_STATE_SCHEMA and doc.get("fit_id") == fit_id
                 and doc.get("wave_id") == self.wave_id and doc.get("state") in STATES,
                 f"{path} is not a valid state of fit {fit_id} in wave {self.wave_id}")
        return doc

    def set_state(self, fit_id: str, state: str, **fields: Any) -> dict[str, Any]:
        _require(state in STATES, f"unknown fit state {state!r}")
        previous = self.state(fit_id)
        history = [] if previous is None else [*previous.get("history", []),
                                               {k: v for k, v in previous.items() if k not in ("history", "schema")}]
        doc = {"schema": FIT_STATE_SCHEMA, "wave_id": self.wave_id, "fit_id": fit_id, "state": state,
               "utc": utc_now(), **fields, "history": history}
        write_atomic(self._state_path(fit_id), doc)
        return doc

    def close(self, note: str) -> None:
        try:
            create_exclusive(self.closed, {"schema": CLOSED_SCHEMA, "wave_id": self.wave_id, "closed_utc": utc_now(),
                                           "note": note})
        except FileExistsError:
            pass

    def is_closed(self) -> bool:
        return self.closed.exists()


def conflicting_fits(waves_root: str | os.PathLike[str], identity: Mapping[str, Any]) -> list[str]:
    """Fits of this wave that another wave of the same run reserved and that may still run or have completed."""

    root = Path(waves_root)
    if not root.is_dir():
        return []
    conflicts = []
    for folder in sorted(p for p in root.iterdir() if p.is_dir() and p.name != identity["wave_id"]):
        journal = WaveJournal(root, folder.name)
        if not journal.reservation.is_file():
            continue
        other = journal.load_reservation()
        if other.get("run_id") != identity["run_id"]:
            continue                                     # another run writes other fit directories
        for fit in sorted(set(other.get("order", [])) & set(identity["order"])):
            state = journal.state(fit)
            name = None if state is None else state["state"]
            if name in RETRYABLE or (name is None and journal.is_closed()):
                continue
            conflicts.append(f"{fit} ({folder.name}: {name or 'no state yet and the wave is still open'})")
    return conflicts


def require_production_plan(payload: Mapping[str, Any]) -> None:
    """Before a paid submission: the wave file was planned from the executing checkout without any synthetic
    override (``planning.synthetic_overrides`` empty; :func:`cxr_audit.train.fit_spec.require_publishable` checked it
    when the file was written), and every spec carries that plan's clean code identity (review 1235)."""

    planning = payload.get("planning") if isinstance(payload, Mapping) else None
    _require(isinstance(planning, Mapping) and planning.get("synthetic_overrides") == [],
             "this wave file was not published from a production plan (synthetic overrides or no planning record); "
             "nothing was submitted")
    code = payload.get("code")
    _require(isinstance(code, Mapping) and code.get("dirty") is False and isinstance(code.get("commit"), str)
             and bool(_HEX40.fullmatch(code["commit"])),
             "the wave's code is not a clean, known 40-hex commit (request 1300); nothing was submitted")
    _require(isinstance(code.get("source_sha256"), str)
             and bool(_HEX64.fullmatch(code["source_sha256"]))
             and all(isinstance(s, Mapping) and s.get("code") == code for s in payload.get("specs", [])),
             "the wave's specs do not all carry its clean planned code identity; nothing was submitted")


# ----------------------------------------------------------------------------- S04 training-step qualification


def _positive(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value > 0


def _nonnegative(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value >= 0


def _unique_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    keys = [k for k, _ in pairs]
    if len(keys) != len(set(keys)):
        raise ValueError(f"duplicate keys {sorted({k for k in keys if keys.count(k) > 1})}")
    return dict(pairs)


def _read_evidence(path: Path, what: str) -> dict[str, Any]:
    """A qualification document: JSON without duplicate keys (no second value can hide behind the first)."""

    try:
        doc = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_keys)
    except (OSError, ValueError) as exc:
        raise WaveJournalError(f"{what} {path} cannot be read ({exc})") from exc
    _require(isinstance(doc, dict), f"{what} {path} is not a JSON object")
    return doc


def _utc_time(value: Any, what: str) -> datetime:
    _require(isinstance(value, str), f"{what} has no UTC time")
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as exc:
        raise WaveJournalError(f"{what}: {value!r} is not an ISO 8601 time") from exc
    _require(parsed.utcoffset() is not None and not parsed.utcoffset(), f"{what}: {value!r} is not UTC")
    return parsed


def training_qualification_plan(finetune_cfg: Mapping[str, Any], detector_cfg: Mapping[str, Any]) -> dict[str, Any]:
    """The largest fit of each kind: the classifier's ``max_epochs`` (``finetune.yaml``) and the detector's single
    seed-17 fit of ``training.epochs`` (``detector.yaml``), over the planned full-train and validation rows."""

    rows = {"train_rows": PLANNED_TRAIN_ROWS, "validation_select_rows": PLANNED_VALIDATION_SELECT_ROWS}
    return {"classifier": {"max_epochs": int(finetune_cfg["max_epochs"]), **rows},
            DETECTOR: {"max_epochs": int(detector_cfg["training"]["epochs"]), **rows}}


def projected_fit_seconds(cell: Mapping[str, Any], plan: Mapping[str, int]) -> float:
    """Wall seconds of the largest fit of one measured cell: its setup and the first epoch's one-time excess (loader
    workers, first kernels), then ``max_epochs`` epochs at the slowest later epoch's training and validation seconds
    per image and the slowest epoch's checkpoint seconds."""

    epochs = cell.get("epochs")
    _require(isinstance(epochs, list) and len(epochs) >= 2, "a qualified cell needs at least two timed epochs")
    for e in epochs:
        _require(isinstance(e, Mapping) and all(_positive(e.get(k)) for k in ("train_images", "train_seconds",
                                                                             "eval_images", "eval_seconds"))
                 and _nonnegative(e.get("checkpoint_seconds")),
                 "every timed epoch needs positive images and seconds and non-negative checkpoint seconds")
    _require(_nonnegative(cell.get("setup_seconds")), "a qualified cell needs its setup seconds")
    train = max(e["train_seconds"] / e["train_images"] for e in epochs[1:])
    val = max(e["eval_seconds"] / e["eval_images"] for e in epochs[1:])
    checkpoint = max(e["checkpoint_seconds"] for e in epochs)
    first = epochs[0]
    excess = (max(0.0, first["train_seconds"] - first["train_images"] * train)
              + max(0.0, first["eval_seconds"] - first["eval_images"] * val))
    per_epoch = plan["train_rows"] * train + plan["validation_select_rows"] * val + checkpoint
    return cell["setup_seconds"] + excess + plan["max_epochs"] * per_epoch


def _int(value: Any) -> bool:
    return type(value) is int


def _utc_precise() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def microbatch_candidates(finetune_cfg: Mapping[str, Any], effective_batch: int) -> list[int]:
    """The ``finetune.yaml`` microbatch candidates that divide an effective batch, ascending."""

    return sorted(int(c) for c in finetune_cfg["microbatch_candidates"] if int(effective_batch) % int(c) == 0)


def _qualified_microbatch(report: Mapping[str, Any], cells: Mapping[str, Any], *, finetune_cfg: Mapping[str, Any],
                          detector_cfg: Mapping[str, Any]) -> dict[str, int]:
    """Each entry's microbatch, derived again from the probe and timed evidence (review 2237 items 2 and 4).

    The candidates of an entry are :func:`microbatch_candidates` of its effective batch (``finetune.yaml`` for the
    classifiers, ``detector.yaml`` for the detector). Every cell of a backbone probed every candidate once, in order,
    after its optimizer state was initialized. A candidate qualifies when its probe raised nothing, its loss was
    finite and, on the GPU, its peak allocation stayed within :data:`MEMORY_FRACTION` of the device memory; the
    entry's microbatch is the largest candidate that qualifies for every one of its cells, an integer, and the one
    reported. Every cell was then timed at that microbatch, and its timed peak is within the same margin."""

    settings = report.get("settings") if isinstance(report.get("settings"), Mapping) else {}
    _require(settings.get("memory_fraction") == MEMORY_FRACTION,
             f"the training-step report was not measured with the memory margin {MEMORY_FRACTION}")
    cuda = report.get("device") == "cuda"
    total = report.get("total_memory_bytes")
    _require((_int(total) and total > 0) if cuda else total is None,
             "the training-step report needs the device memory of its GPU (and none on the CPU)")
    limit = MEMORY_FRACTION * total if cuda else None

    def within(peak: Any) -> bool:
        return (_int(peak) and 0 < peak <= limit) if cuda else peak is None

    recipe = report.get("recipe") if isinstance(report.get("recipe"), Mapping) else {}
    expected = {b: microbatch_candidates(finetune_cfg, finetune_cfg["effective_batch"]) for b in CLASSIFIER_BACKBONES}
    expected[DETECTOR] = microbatch_candidates(finetune_cfg, detector_cfg["training"]["effective_batch"])
    _require(recipe.get("microbatch_candidates") == expected["resnet50"]
             and (recipe.get(DETECTOR) or {}).get("microbatch_candidates") == expected[DETECTOR],
             f"the training-step report probed other microbatch candidates than {expected}")
    reported = report.get("microbatch_by_backbone")
    _require(isinstance(reported, Mapping), "the training-step report has no microbatch_by_backbone")
    derived: dict[str, int] = {}
    for backbone in QUALIFIED_BACKBONES:
        qualifying: set[int] | None = None
        for cell_id in (c for c, b in QUALIFIED_CELLS.items() if b == backbone):
            probes = cells[cell_id].get("probe")
            _require(isinstance(probes, list) and all(isinstance(p, Mapping) for p in probes)
                     and [p.get("microbatch") for p in probes] == expected[backbone],
                     f"cell {cell_id}: the memory probe must try every candidate {expected[backbone]} once, in order")
            ok = set()
            for p in probes:
                if "error" in p:
                    continue
                _require(p.get("optimizer_state_initialized") is True,
                         f"cell {cell_id}: the probe at microbatch {p['microbatch']} was not measured with its "
                         "optimizer state initialized")
                if p.get("loss_finite") is True and within(p.get("peak_memory_bytes")):
                    ok.add(p["microbatch"])
            qualifying = ok if qualifying is None else qualifying & ok
        best = max(qualifying) if qualifying else None
        _require(best is not None, f"{backbone}: no microbatch candidate {expected[backbone]} qualifies in the probe "
                                   "evidence")
        _require(_int(reported.get(backbone)) and reported[backbone] == best,
                 f"{backbone}: the reported microbatch {reported.get(backbone)!r} is not {best}, the largest candidate "
                 "that qualifies in its probe evidence")
        derived[backbone] = best
    for cell_id, backbone in QUALIFIED_CELLS.items():
        cell = cells[cell_id]
        _require(cell.get("microbatch") == derived[backbone],
                 f"cell {cell_id} was not timed at the qualified microbatch {derived[backbone]}")
        _require(within(cell.get("peak_memory_bytes")),
                 f"cell {cell_id}: its timed peak {cell.get('peak_memory_bytes')!r} is missing or exceeds "
                 f"{MEMORY_FRACTION:g} of the device memory {total!r}")
    return derived


def training_qualification_measured(report: Mapping[str, Any], submission: Mapping[str, Any],
                                    collection: Mapping[str, Any], *, finetune_cfg: Mapping[str, Any],
                                    models_cfg: Mapping[str, Any], detector_cfg: Mapping[str, Any]) -> dict[str, Any]:
    """The measured values of a training-step qualification, derived from its three raw documents only.

    The producer writes them and :func:`require_training_qualification` derives them again, so no value of the
    record can be edited by hand. Refuses a report that did not pass (an error, an op without a deterministic kernel,
    no qualifying microbatch), one measured on other ``finetune``/``models``/``detector`` configs, one whose cells are
    not exactly :data:`QUALIFIED_CELLS`, and one whose microbatches or memory peaks do not follow from its own probe
    and timed evidence (:func:`_qualified_microbatch`). Detached survival: the call's work went on for at least
    :data:`SURVIVAL_MARGIN_S` after its submitting client had closed, with a phase started after that, bounded from
    the elapsed times on each clock (the call starts no earlier than the submission's ``pending_utc``). Cross-app
    collect: another Modal app, started after the submitting client had closed, received the completed result of that
    call id (workstation times only)."""

    _require(isinstance(report, Mapping) and report.get("schema") == QUALIFICATION_REPORT_SCHEMA,
             f"the training-step report needs schema {QUALIFICATION_REPORT_SCHEMA}")
    _require(report.get("passed") is True, f"the training-step report did not pass: {report.get('failures')}")
    _require(report.get("configs_sha256") == {"finetune": canonical_sha256(finetune_cfg),
                                              "models": qualification_models_sha256(models_cfg),
                                              DETECTOR: canonical_sha256(detector_cfg)},
             "the training-step report was measured on other finetune/models/detector configs; qualify again")
    plan = training_qualification_plan(finetune_cfg, detector_cfg)
    recipe = report.get("recipe") if isinstance(report.get("recipe"), Mapping) else {}
    _require(recipe.get("max_epochs") == plan["classifier"]["max_epochs"]
             and (recipe.get(DETECTOR) or {}).get("epochs") == plan[DETECTOR]["max_epochs"],
             "the training-step report's recipe differs from finetune.yaml or detector.yaml")
    cells = report.get("cells")
    _require(isinstance(cells, Mapping) and len(cells) > 0, "the training-step report measured no cell")
    by_backbone: dict[str, float] = {}
    for cell_id, cell in cells.items():
        _require(isinstance(cell, Mapping) and isinstance(cell.get("backbone"), str), f"cell {cell_id}: no backbone")
        seconds = projected_fit_seconds(cell, plan[DETECTOR if cell["backbone"] == DETECTOR else "classifier"])
        by_backbone[cell["backbone"]] = max(by_backbone.get(cell["backbone"], 0.0), seconds)
    missing = [b for b in QUALIFIED_BACKBONES if b not in by_backbone]
    _require(not missing, f"the training-step report measured no cell of backbone(s) {missing}")
    _require(set(cells) == set(QUALIFIED_CELLS) and all(cells[c]["backbone"] == b for c, b in QUALIFIED_CELLS.items()),
             f"the training-step report must measure exactly the cells {sorted(QUALIFIED_CELLS)} with their "
             f"backbones, not {sorted(cells)}")
    microbatch = _qualified_microbatch(report, cells, finetune_cfg=finetune_cfg, detector_cfg=detector_cfg)
    for doc, schema in ((submission, QUALIFICATION_SUBMISSION_SCHEMA), (collection, QUALIFICATION_COLLECTION_SCHEMA)):
        _require(isinstance(doc, Mapping) and doc.get("schema") == schema, f"a training-step {schema} is missing")
    call_id = submission.get("call_id")
    _require(submission.get("state") == "spawned" and isinstance(call_id, str) and bool(call_id)
             and collection.get("call_id") == call_id, "the submission and the collection name different calls")
    apps = (submission.get("app_id"), collection.get("app_id"))
    _require(all(isinstance(a, str) and bool(APP_ID.fullmatch(a)) for a in apps),
             f"the submitting and collecting Modal app ids {apps} are not both recorded")
    pending = _utc_time(submission.get("pending_utc"), "the submission's pending_utc")
    closed = _utc_time(submission.get("client_closed_utc"), "the submission's client_closed_utc")
    _require(pending <= closed, "the submission's client_closed_utc precedes its pending_utc")
    begun = _utc_time(report.get("started_utc"), "the report's started_utc")
    finished = _utc_time(report.get("finished_utc"), "the report's finished_utc")
    phases = report.get("phases")
    _require(isinstance(phases, list) and len(phases) > 0 and all(isinstance(p, Mapping) for p in phases),
             "the training-step report has no phase times")
    phase_times = [_utc_time(p.get("utc"), "a phase time") for p in phases]
    _require(all(begun <= t <= finished for t in phase_times),
             "the training-step report's phase times do not lie between its started_utc and finished_utc")
    # The report's times come from the container's clock, the submission's and the collection's from the
    # workstation's; no time of one clock is compared with a time of the other (review 1555 P1). The call cannot
    # start before pending_utc, written before the spawn, so its work went on after the client closed for at least
    # its own elapsed time less the submission's pending-to-close time, whatever the offset between the clocks (an
    # elapsed time between two UTC stamps assumes no wall-clock jump within it). Cross-app collect compares
    # workstation times only (attempt 2 of 20 Oct 2026 collected 2.1 s "before" the container finished, with the
    # workstation 2.2 s behind), and the "completed" outcome already means the call had finished when its result
    # was received.
    lag = (closed - pending).total_seconds()                 # the most of the call's work that may precede the close
    later = [t for t in phase_times if (t - begun).total_seconds() - lag > 0]
    detached = (finished - begun).total_seconds() - lag >= SURVIVAL_MARGIN_S and len(later) > 0
    started = _utc_time(collection.get("started_utc"), "the collection's started_utc")
    collected = _utc_time(collection.get("collected_utc"), "the collection's collected_utc")
    cross_app = apps[0] != apps[1] and collection.get("outcome") == "completed" and closed < started <= collected
    gpu_name = str((report.get("numeric_environment") or {}).get("gpu_name") or "")
    longest = max(by_backbone.values())
    return {"gpu": "L40S" if "L40S" in gpu_name else (gpu_name or None), "gpu_name": gpu_name, "plan": plan,
            "fit_wall_seconds_by_backbone": dict(sorted(by_backbone.items())), "fit_wall_seconds_max": longest,
            "proposed_timeout_s": math.ceil(TIMEOUT_FACTOR * longest),
            "microbatch_by_backbone": dict(sorted(microbatch.items())),
            "strict_fp32_verified": report.get("ieee_fp32") is True and report.get("deterministic_algorithms") is True,
            "detached_survival_verified": detached, "cross_app_collect_verified": cross_app,
            "call_id": call_id, "submission_app_id": apps[0], "collection_app_id": apps[1]}


def _is_link(path: Path) -> bool:
    junction = getattr(path, "is_junction", None)                 # Windows reparse points (Python 3.12+)
    return path.is_symlink() or (junction is not None and junction())


def _contained(repo: str | os.PathLike[str], rel: str, what: str) -> Path:
    """``rel`` (plain POSIX components) under the resolved repository root, checked before anything there is read,
    resolved or written: no component on the way is a symbolic link or junction, and the path resolves to itself
    inside the root (review 2237 item 3; review 1125 item 3 for the record, the submission and their ancestors)."""

    root = Path(repo).resolve()
    node = root
    for part in rel.split("/"):
        _require(part not in ("", ".", "..") and "\\" not in part and ":" not in part,
                 f"{what}: {rel!r} is not a plain repository path")
        node = node / part
        _require(not _is_link(node), f"{what}: {rel} passes through a link ({node})")
    _require(node.resolve() == node, f"{what}: {rel} does not resolve to itself inside {root}")
    return node


def _same_place(a: str | os.PathLike[str], b: str | os.PathLike[str]) -> bool:
    """The same spelled location, compared without following any link."""

    return os.path.normcase(os.path.abspath(a)) == os.path.normcase(os.path.abspath(b))


def evidence_path(repo: str | os.PathLike[str], rel: Any, role: str) -> Path:
    """The file of one qualification evidence entry, checked before any of its bytes are opened (review 2237 item 3):
    exactly ``cloud/qualification/S04-train-qualify-<utc>/<role>.json`` (relative, POSIX, no drive, parent, empty or
    alias component), with no symbolic link or junction on the way, resolving to itself inside the supplied
    repository."""

    _require(role in QUALIFICATION_EVIDENCE_ROLES, f"unknown evidence role {role!r}")
    parts = rel.split("/") if isinstance(rel, str) else []
    _require(len(parts) == 4 and "/".join(parts[:2]) == QUALIFICATION_DIR
             and bool(QUALIFICATION_ATTEMPT.fullmatch(parts[2])) and parts[3] == f"{role}.json",
             f"evidence {role}: {rel!r} is not {QUALIFICATION_DIR}/S04-train-qualify-<utc>/{role}.json")
    return _contained(repo, rel, f"evidence {role}")


def qualification_evidence(repo: str | os.PathLike[str], path: str | os.PathLike[str], role: str) -> dict[str, str]:
    """One evidence entry: its role, repository-relative path (as :func:`evidence_path` accepts it) and SHA-256."""

    _require(role in QUALIFICATION_EVIDENCE_ROLES, f"unknown evidence role {role!r}")
    rel = Path(path).resolve().relative_to(Path(repo).resolve()).as_posix()
    return {"role": role, "path": rel, "sha256": file_sha256(evidence_path(repo, rel, role))}


def training_qualification_record(*, measured: Mapping[str, Any], evidence: list[Mapping[str, str]],
                                  authorization: str, cloud_cfg: Mapping[str, Any], hourly_usd: float) -> dict[str, Any]:
    """The record the producer writes: never ``accepted``. After the other-vendor review, the integrator sets the
    qualified ``modal.timeout_s`` (a dated amendment row), the review reference, the PI's
    ``max_worst_case_fit_usd`` and ``status: accepted``; :func:`require_training_qualification` checks the rest."""

    timeout, retries = int(measured["proposed_timeout_s"]), int(cloud_cfg["modal"]["retries"])
    return {"schema": QUALIFICATION_SCHEMA, "status": "measured_pending_review", "authorization": authorization,
            "review": None, "measured": dict(measured), "evidence": [dict(e) for e in evidence],
            "proposal": {"timeout_s": timeout, "configured_timeout_s": float(cloud_cfg["modal"]["timeout_s"]),
                         "retries": retries, "hourly_usd": float(hourly_usd),
                         "worst_case_fit_usd": (retries + 1) * timeout / 3600.0 * float(hourly_usd),
                         "rule": "modal.timeout_s = ceil(2.5 x fit_wall_seconds_max); (retries + 1) x timeout x hourly "
                                 "rate is the worst case of one fit"},
            "max_worst_case_fit_usd": None}


def require_training_qualification(path: str | os.PathLike[str], cloud_cfg: Mapping[str, Any], *, hourly_usd: float,
                                   repo: str | os.PathLike[str], stage: str, finetune_cfg: Mapping[str, Any],
                                   models_cfg: Mapping[str, Any], detector_cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Refuse fit waves until the S04 training-step qualification has measured what a wave of ``stage`` depends on.

    The record (``cloud/qualification/training_step_qualification.json``, schema :data:`QUALIFICATION_SCHEMA`) is
    written by ``modal_app.py --mode train-qualify-collect`` from a real, authorised L40S qualification only
    (:func:`training_qualification_record`); nothing here supplies a default::

        {"schema": ..., "status": "accepted", "authorization": "<PI approval reference>", "review": "<review file>",
         "measured": <training_qualification_measured(report, submission, collection)>,
         "evidence": [{"role": "report" | "submission" | "collection", "path": "<repo-relative>", "sha256": ...}],
         "max_worst_case_fit_usd": <PI-approved bound>}

    Checks: the record is ``repo``'s canonical record with no link on its way, and every evidence path is one
    attempt's file inside ``repo`` (:func:`evidence_path`), all checked before any of their bytes are read; every evidence file hashes to its recorded value and the measured values equal those
    derived from the evidence against the current ``finetune``/``models``/``detector`` configs, so every cell and the
    S09 detector have a qualified fit duration and microbatch (:data:`QUALIFIED_CELLS`; the Modal functions share one
    timeout); the GPU is the pinned one; strict FP32, detached survival and cross-app collect are established; the
    stage has a rule (:data:`REQUIRED_BACKBONES`) and its backbones are measured; the longest is below
    ``modal.timeout_s`` and the timeout is at most ceil(2.5 x the longest); the worst case of one fit, ``(retries + 1)
    x timeout x hourly rate``, is within the approved bound. Returns the hours per fit to project with, the
    worst-case cost, and the qualified microbatches and row plan that :func:`require_qualified_microbatch` and
    :func:`require_qualified_rows` enforce on the wave."""

    _require(_same_place(path, Path(repo) / QUALIFICATION_PATH),
             f"{path} is not {QUALIFICATION_PATH} of {repo}; nothing was submitted")
    path = _contained(repo, QUALIFICATION_PATH, "the training-step qualification record")   # before any read
    _require(path.is_file(), f"{path} is missing: fit waves stay refused until the S04 training-step qualification "
                             "(measured fit duration, strict-FP32 evidence, detached survival and cross-app collect "
                             "on the L40S) is recorded and reviewed; nothing was submitted")
    doc = _read_evidence(path, "training-step qualification")
    _require(doc.get("schema") == QUALIFICATION_SCHEMA and doc.get("status") == "accepted",
             f"{path}: needs schema {QUALIFICATION_SCHEMA} and status accepted")
    for key in ("authorization", "review"):
        _require(isinstance(doc.get(key), str) and bool(doc[key].strip()), f"{path}: {key} is missing")
    measured = doc.get("measured")
    _require(isinstance(measured, dict), f"{path}: measured values are missing")
    evidence = doc.get("evidence")
    roles = [str(e.get("role")) if isinstance(e, dict) else "" for e in evidence] if isinstance(evidence, list) else []
    _require(sorted(roles) == sorted(QUALIFICATION_EVIDENCE_ROLES),
             f"{path}: the evidence must be exactly one {', '.join(QUALIFICATION_EVIDENCE_ROLES)} document each")
    targets: dict[str, tuple[Path, str]] = {}
    for entry in evidence:                                      # every path is checked before any evidence is read
        _require(isinstance(entry.get("sha256"), str) and bool(_HEX64.fullmatch(entry["sha256"])),
                 f"{path}: every evidence entry needs a path and a SHA-256")
        targets[entry["role"]] = (evidence_path(repo, entry.get("path"), entry["role"]), entry["sha256"])
    _require(len({target.parent for target, _ in targets.values()}) == 1,
             f"{path}: the evidence documents come from different attempts")
    documents: dict[str, dict[str, Any]] = {}
    for role, (target, digest) in targets.items():
        _require(target.is_file() and file_sha256(target) == digest,
                 f"{path}: evidence {role} is missing or differs from its recorded SHA-256")
        documents[role] = _read_evidence(target, f"qualification {role}")
    derived = training_qualification_measured(documents["report"], documents["submission"], documents["collection"],
                                              finetune_cfg=finetune_cfg, models_cfg=models_cfg,
                                              detector_cfg=detector_cfg)
    _require(measured == derived, f"{path}: the measured values differ from those derived from its evidence")
    modal_cfg = cloud_cfg["modal"]
    _require(measured.get("gpu") == modal_cfg["gpu"], f"{path}: measured on {measured.get('gpu')!r}, "
                                                      f"the waves run on {modal_cfg['gpu']!r}")
    for key in ("strict_fp32_verified", "detached_survival_verified", "cross_app_collect_verified"):
        _require(measured.get(key) is True, f"{path}: {key} is not established")
    required = REQUIRED_BACKBONES.get(stage)
    _require(required is not None, f"stage {stage!r} has no training-step qualification rule; nothing was submitted")
    by_backbone = measured["fit_wall_seconds_by_backbone"]
    missing = [b for b in required if b not in by_backbone]
    _require(not missing, f"{path}: no qualified fit duration for backbone(s) {missing} that {stage} waves train")
    longest = measured["fit_wall_seconds_max"]
    timeout_s, retries = float(modal_cfg["timeout_s"]), int(modal_cfg["retries"])
    _require(longest < timeout_s <= math.ceil(TIMEOUT_FACTOR * longest),
             f"modal.timeout_s {timeout_s:g} must exceed the longest measured fit ({longest:g} s) and be at most "
             f"ceil({TIMEOUT_FACTOR:g} x it)")
    worst = (retries + 1) * timeout_s / 3600.0 * float(hourly_usd)
    bound = doc.get("max_worst_case_fit_usd")
    _require(_positive(bound) and worst <= bound + 1e-9,
             f"one hung fit could cost ${worst:.2f} ((retries {retries} + 1) x {timeout_s:g} s at "
             f"${hourly_usd:.4f}/h), above the approved bound {bound!r}")
    return {"hours_per_fit": longest / 3600.0, "worst_case_fit_usd": worst, "timeout_s": timeout_s,
            "retries": retries, "record_sha256": file_sha256(path),
            "microbatch_by_backbone": dict(measured["microbatch_by_backbone"]), "plan": measured["plan"]}


def require_qualified_microbatch(payload: Mapping[str, Any], microbatch: Mapping[str, Any]) -> None:
    """Before a paid wave (review 2237 item 4): every spec runs at the qualified microbatch of its entry. The entry
    is chosen by role, not by backbone name: an S09 spec is the detector (and must carry the detector spec schema),
    whose ResNet-50 trunk never borrows the classifier's ``resnet50`` microbatch; any other spec is a classifier of
    its backbone. Any other microbatch, larger, smaller or unqualified, is refused before a spawn: the memory margin
    and the timing were measured at the qualified one only."""

    for spec in payload.get("specs", []) if isinstance(payload, Mapping) else []:
        detector = spec.get("stage") == "S09"
        _require(detector == (spec.get("schema") == DETECTOR_SPEC_SCHEMA),
                 f"{spec.get('fit_id')}: an S09 spec must be a detector spec ({DETECTOR_SPEC_SCHEMA}) and only an S09 "
                 "spec may be one; nothing was submitted")
        key = DETECTOR if detector else spec.get("backbone")
        _require(key in QUALIFIED_BACKBONES, f"{spec.get('fit_id')}: {key!r} has no qualified microbatch entry; "
                                             "nothing was submitted")
        qualified = microbatch.get(key)
        _require(_int(qualified) and _int(spec.get("microbatch")) and spec["microbatch"] == qualified,
                 f"{spec.get('fit_id')}: microbatch {spec.get('microbatch')!r} is not the qualified microbatch "
                 f"{qualified!r} of {key!r}; nothing was submitted")


def require_qualified_rows(payload: Mapping[str, Any], plan: Mapping[str, Any]) -> None:
    """Before a paid wave (review 2237, first contract answer): the accepted row counts the wave was planned on
    (``planning.rows``: positive integers ``train_rows`` and ``validation_select_rows``) are within the rows that the
    qualification projected its fit duration over (``plan``, :func:`training_qualification_plan`). A wave without
    recorded counts, or with more rows, is refused: qualify again, or review a conservative bound."""

    stage = payload.get("stage") if isinstance(payload, Mapping) else None
    planning = payload.get("planning") if isinstance(payload, Mapping) else None
    rows = planning.get("rows") if isinstance(planning, Mapping) else None
    keys = ("train_rows", "validation_select_rows")
    bound = plan[DETECTOR if stage == "S09" else "classifier"]
    _require(isinstance(rows, Mapping) and all(_int(rows.get(k)) and rows[k] > 0 for k in keys),
             f"the wave file records no accepted row counts (planning.rows: {', '.join(keys)}); the qualification "
             f"bounds {', '.join(f'{k} {bound[k]}' for k in keys)}; nothing was submitted")
    over = {k: rows[k] for k in keys if rows[k] > bound[k]}
    _require(not over, f"the accepted rows {over} exceed the qualified bound "
                       f"{ {k: bound[k] for k in keys} }; qualify again or review a conservative bound; nothing was "
                       "submitted")


# ----------------------------------------------------------------------------- S04 qualification attempts


def qualification_submission(repo: str | os.PathLike[str], submission: str | os.PathLike[str]) -> Path:
    """The ``submission.json`` of one attempt folder directly under ``repo``'s ``cloud/qualification``; anything else
    (another directory, an unnamed folder, a link at the file, the folder, ``cloud/qualification`` or ``cloud``) is
    refused before it is read or resolved (review 1125 item 3)."""

    path = Path(os.path.abspath(submission))
    message = (f"{submission} is not the submission.json of an S04-train-qualify-<utc> folder under "
               f"{Path(repo) / QUALIFICATION_DIR}")
    _require(len(path.parts) > 4 and path.name == "submission.json"
             and bool(QUALIFICATION_ATTEMPT.fullmatch(path.parent.name))
             and "/".join(path.parts[-4:-2]) == QUALIFICATION_DIR, message)
    _require(path.parents[3].resolve() == Path(repo).resolve(), message)        # the repository itself, not below it
    return _contained(repo, f"{QUALIFICATION_DIR}/{path.parent.name}/submission.json", "the qualification submission")


def _recheck_submission(repo: str | os.PathLike[str], submission: str | os.PathLike[str], checked: Path) -> Path:
    """The submission checked again after a blocking step (a lock acquisition, the outcome wait), immediately before
    the next read or write in its folder: :func:`qualification_submission` from the start, so no link has appeared on
    its way since, and the same location as before. Callers derive the folder they write from the returned path only
    (review 1258)."""

    path = qualification_submission(repo, submission)
    _require(_same_place(path, checked), f"{submission} no longer names {checked}; nothing was changed")
    return path


def _finalized_waves(ledger: str | os.PathLike[str]) -> set[str]:
    """The waves with a ``wave_completed`` ledger row. A collection writes that row last, under ``attempts.lock``, so
    a collection is final only once its row exists (review 1125 item 1)."""

    if not Path(ledger).is_file():
        return set()
    with budget.ledger_lock(ledger):
        rows = budget.read_ledger(ledger, budget.MODAL_LEDGER_COLUMNS)
    return {r["wave_id"] for r in rows if r["action"] == "wave_completed"}


def _attempt_state(folder: Path, finalized: set[str]) -> tuple[bool, str]:
    """(closed, why) of one attempt folder: closed when nothing was recorded, when its call was collected
    (``completed`` or ``failed``) and that collection was finalized by its ledger row (``finalized``), or when an
    ambiguous attempt was verified absent. A document that is a link is never read: the attempt stays open."""

    for name in ("submission.json", "reconciled.json", "collection.json"):
        if _is_link(folder / name):
            return False, f"{name} is a link: never read; resolve it by hand"
    submission = folder / "submission.json"
    if not submission.exists():
        return True, "no submission was recorded, so nothing was spawned"
    try:
        sub = _read_evidence(submission, "qualification submission")
        reconciled = _read_evidence(folder / "reconciled.json", "reconciliation") \
            if (folder / "reconciled.json").exists() else None
        collection = _read_evidence(folder / "collection.json", "collection") \
            if (folder / "collection.json").exists() else None
    except WaveJournalError as exc:
        return False, f"unreadable ({exc})"
    if sub.get("schema") != QUALIFICATION_SUBMISSION_SCHEMA or sub.get("wave_id") != folder.name:
        return False, "not a training-step submission of this folder"
    if reconciled is not None:
        good = reconciled.get("schema") == QUALIFICATION_RECONCILED_SCHEMA and reconciled.get("wave_id") == folder.name
        return good, "verified absent" if good else "an invalid reconciliation"
    if sub.get("state") == "pending":
        return False, "pending: its spawn may have reached Modal (ambiguous); reconcile it"
    if sub.get("state") == "spawned":
        if (collection is not None and collection.get("call_id") == sub.get("call_id")
                and collection.get("outcome") in ("completed", "failed")):
            if folder.name in finalized:
                return True, f"collected ({collection['outcome']})"
            return False, (f"collected ({collection['outcome']}) but not finalized (no wave_completed ledger row): run "
                           "the collection again (-Submission) to finish its publication")
        return False, f"spawned as {sub.get('call_id')} and not collected; collect it with --submission"
    return False, f"unknown state {sub.get('state')!r}"


def open_qualification_attempts(repo: str | os.PathLike[str], ledger: str | os.PathLike[str]) -> list[str]:
    """Every attempt folder under ``cloud/qualification`` that is not closed, with the reason. ``cloud/qualification``
    must be reached without a link; an entry named like an attempt that is a link, a file or misnamed is open and
    never read (review 1125 item 3)."""

    root = _contained(repo, QUALIFICATION_DIR, "the qualification folder")
    if not root.is_dir():
        return []
    finalized = _finalized_waves(ledger)
    found = []
    for entry in sorted(p for p in root.iterdir() if p.name.startswith("S04-train-qualify-")):
        if _is_link(entry) or not entry.is_dir() or not QUALIFICATION_ATTEMPT.fullmatch(entry.name):
            found.append(f"{entry.name}: a link, a file or a misnamed attempt folder; never read, resolve it by hand")
            continue
        closed, why = _attempt_state(entry, finalized)
        if not closed:
            found.append(f"{entry.name}: {why}")
    return found


def _attempt_history(repo: Path, ledger: str | os.PathLike[str]) -> list[dict[str, Any]]:
    """Every paid training-step attempt already made, in order: the ``S04-train-qualify-<utc>`` waves of the ledger's
    ``wave_submitted`` rows and every attempt folder holding a submission (a crash between the two leaves the
    folder), each with its projected worst case and, once reconciled, its actual cost."""

    rows = budget.read_ledger(ledger, budget.MODAL_LEDGER_COLUMNS)
    found: dict[str, dict[str, Any]] = {}
    for row in rows:
        wave_id = row["wave_id"]
        if not QUALIFICATION_ATTEMPT.fullmatch(wave_id or ""):
            continue
        entry = found.setdefault(wave_id, {"wave_id": wave_id, "projected_usd": None, "actual_usd": None})
        if row["action"] == "wave_submitted" and row["projected_usd"]:
            entry["projected_usd"] = float(row["projected_usd"])
        elif row["action"] == "wave_reconciled" and row["actual_usd"]:
            entry["actual_usd"] = float(row["actual_usd"])
    root = _contained(repo, QUALIFICATION_DIR, "the qualification folder")
    for folder in sorted(p for p in root.iterdir() if QUALIFICATION_ATTEMPT.fullmatch(p.name)):
        _require(not _is_link(folder) and folder.is_dir() and not _is_link(folder / "submission.json"),
                 f"{folder}: an attempt folder or submission that is a link or a file is never read")
        if (folder / "submission.json").exists() and found.get(folder.name, {}).get("projected_usd") is None:
            sub = _read_evidence(folder / "submission.json", "qualification submission")
            projected = (sub.get("projection") or {}).get("projected_usd")
            _require(_positive(projected), f"{folder.name}: neither the ledger nor its submission records a projection")
            entry = found.setdefault(folder.name, {"wave_id": folder.name, "actual_usd": None})
            entry["projected_usd"] = float(projected)
    history = [found[k] for k in sorted(found)]                  # the UTC stamp in the id orders the attempts
    _require(all(_positive(a["projected_usd"]) for a in history),
             f"an earlier training-step attempt has no projected cost: {history}")
    return history


def qualification_authorization(attempt: int) -> tuple[str, int, int, float | None]:
    """(request, first attempt, attempts, USD cap) of the recorded PI authorization that covers attempt number
    ``attempt`` (:data:`TRAINING_QUALIFICATION_AUTHORIZATIONS`), or refuses: no authorization covers it."""

    first = 1
    for reference, count, cap in TRAINING_QUALIFICATION_AUTHORIZATIONS:
        if first <= attempt < first + count:
            return reference, first, count, cap
        first += count
    raise WaveJournalError(f"training-step attempt {attempt}: the recorded PI authorizations cover {first - 1} "
                           f"attempts ({', '.join(r for r, _, _ in TRAINING_QUALIFICATION_AUTHORIZATIONS)}); a new "
                           "one is the PI's decision; nothing was submitted")


def submit_training_qualification(repo: str | os.PathLike[str], *, ledger: str | os.PathLike[str],
                                  cloud_cfg: Mapping[str, Any], wave: budget.WaveSpec,
                                  credits_remaining_usd: float | None, authorization: str, app_id: str | None,
                                  client: str, pid: int, settings: Mapping[str, Any],
                                  spawn: Callable[[Mapping[str, Any]], str],
                                  lock_timeout_s: float = LOCK_TIMEOUT_S) -> dict[str, Any]:
    """Approve, record and spawn one paid training-step qualification attempt (review 2237 items 1 and 5; the PI's
    note of 20 October 2026).

    Refused with nothing reserved or spawned:

    * no authorization text, no running app id, or a budget wave that is not this attempt's whole envelope;
    * an established record, or any earlier attempt that is not closed (ambiguous ``pending``, spawned and
      uncollected, or collected but not yet finalized by its ledger row; :func:`open_qualification_attempts`);
    * an attempt that no recorded PI authorization covers. The attempt number is one more than the attempts already
      made (:func:`_attempt_history`, ledger and folders); :func:`qualification_authorization` names the authorization
      that covers it, and the ``authorization`` text must cite that request;
    * an attempt beyond its authorization's USD cap: the actual cost of every earlier attempt under the same
      authorization once reconciled, otherwise its projected worst case, plus this attempt's guard reservation
      (projection x safety factor) must stay within the cap.

    ``cloud/qualification/attempts.lock`` serializes submitters from those checks through ``pending``, the budget
    approval and ledger row (under the ledger lock), the spawn call and ``spawned``. The budget reserves the call's
    own envelope (:data:`TRAINING_QUALIFICATION_TIMEOUT_S`, :data:`TRAINING_QUALIFICATION_RETRIES` retries); the
    submission and the ledger note record the envelope, the authorization request and its remaining attempts and
    USD. An exception from ``spawn`` propagates and leaves the attempt ``pending``: ambiguous, and every later attempt
    is refused until :func:`reconcile_training_qualification` resolves it."""

    repo = Path(repo)
    _require(isinstance(authorization, str) and bool(authorization.strip()),
             "--authorization <the PI's approval reference> is required: the training-step qualification is a paid "
             "L40S run; nothing was submitted")
    _require(isinstance(app_id, str) and bool(APP_ID.fullmatch(app_id)),
             f"the running Modal app id is {app_id!r}: run through modal run --detach; nothing was submitted")
    _require(bool(QUALIFICATION_ATTEMPT.fullmatch(wave.wave_id)) and wave.stage == "S04" and wave.n_fits == 1
             and wave.est_hours_per_fit == TRAINING_QUALIFICATION_EST_HOURS,
             f"the budget wave must be one S04-train-qualify-<utc> call reserving its whole envelope "
             f"({TRAINING_QUALIFICATION_EST_HOURS:g} h); nothing was submitted")
    root = _contained(repo, QUALIFICATION_DIR, "the qualification folder")         # no link on its way, before a write
    root.mkdir(parents=True, exist_ok=True)
    hourly = budget.hourly_rate(wave, budget.Rates.from_config(cloud_cfg))
    envelope = {"timeout_s": TRAINING_QUALIFICATION_TIMEOUT_S, "retries": TRAINING_QUALIFICATION_RETRIES,
                "hourly_usd": hourly, "worst_case_usd": TRAINING_QUALIFICATION_EST_HOURS * hourly}
    with budget.ledger_lock(root / "attempts", timeout_s=lock_timeout_s):
        record = _contained(repo, QUALIFICATION_PATH, "the training-step qualification record")
        _require(not record.exists(), f"{record} exists: a training-step qualification is already recorded; nothing "
                                      "was submitted")
        unresolved = open_qualification_attempts(repo, ledger)
        _require(not unresolved, f"an earlier training-step attempt is not closed: {unresolved}; collect a spawned one "
                                 "(-Submission) or reconcile a pending one (--mode train-qualify-reconcile) first; "
                                 "nothing was submitted")
        path = root / wave.wave_id / "submission.json"
        _require(not path.parent.exists(), f"{path.parent} exists; nothing was submitted")
        with budget.ledger_lock(ledger):
            history = _attempt_history(repo, ledger)
            number = len(history) + 1
            reference, first, count, cap = qualification_authorization(number)
            _require(reference in authorization,
                     f"attempt {number} is covered by the PI authorization of request {reference}: cite it in "
                     f"--authorization; nothing was submitted")
            projection = budget.approve_wave(wave, ledger, cloud_cfg, credits_remaining_usd)   # raises; nothing made
            earlier = history[first - 1:]                              # the attempts already made under it
            committed = float(sum(a["actual_usd"] if a["actual_usd"] is not None else a["projected_usd"]
                                  for a in earlier))
            reservation = float(projection.guarded_usd)
            _require(cap is None or committed + reservation <= cap + 1e-9,
                     f"attempt {number}: the authorization of request {reference} allows ${cap} in total; its earlier "
                     f"attempts {[a['wave_id'] for a in earlier]} hold ${committed:.4f} (actual where reconciled, "
                     f"otherwise worst case) and this one reserves ${reservation:.4f}; nothing was submitted")
            authorized = {"request": reference, "attempt": number, "attempt_under_request": number - first + 1,
                          "attempts_under_request": count, "remaining_attempts": first + count - 1 - number,
                          "cap_usd": cap, "committed_usd": committed, "reservation_usd": reservation,
                          "remaining_usd": None if cap is None else cap - committed - reservation}
            doc = {"schema": QUALIFICATION_SUBMISSION_SCHEMA, "wave_id": wave.wave_id, "state": "pending",
                   "app_id": app_id, "gpu": wave.gpu, "client": client, "pid": int(pid),
                   "authorization": authorization.strip(), "authorized": authorized, "settings": dict(settings),
                   "envelope": envelope, "projection": projection.to_dict(), "pending_utc": _utc_precise()}
            create_exclusive(path, doc)                                       # durable before the spawn call
            left = "no cap" if cap is None else f"${authorized['remaining_usd']:.4f} of ${cap:.2f} left"
            budget.record_submission(ledger, wave, projection, run_id="train-qualify", client=client,
                                     note=f"training-step qualification; {wave.wave_id}/submission.json; envelope "
                                          f"{TRAINING_QUALIFICATION_TIMEOUT_S} s x "
                                          f"{TRAINING_QUALIFICATION_RETRIES + 1} attempt, worst case "
                                          f"${envelope['worst_case_usd']:.4f}; PI authorization {reference}: attempt "
                                          f"{authorized['attempt_under_request']} of {count}, "
                                          f"{authorized['remaining_attempts']} left, {left}")
        call_id = spawn(dict(settings))
        _require(isinstance(call_id, str) and bool(call_id), f"{path}: spawn returned no call id; the attempt stays "
                                                             "pending (ambiguous): reconcile it")
        doc.update(state="spawned", call_id=call_id, spawned_utc=_utc_precise())
        write_atomic(path, doc)
        doc["client_closed_utc"] = _utc_precise()                   # nothing of this client runs after this
        write_atomic(path, doc)
    return {"submission": str(path), "call_id": call_id, "projection": projection.to_dict(), "envelope": envelope,
            "authorized": authorized}


def reconcile_training_qualification(repo: str | os.PathLike[str], submission: str | os.PathLike[str], *,
                                     evidence: str, call_id: str | None = None, absent: bool = False,
                                     lifecycle: Mapping[str, Any] | None = None,
                                     ledger: str | os.PathLike[str] | None = None, client: str = "",
                                     lock_timeout_s: float = LOCK_TIMEOUT_S) -> dict[str, Any]:
    """Resolve an ambiguous attempt against Modal's records, under ``attempts.lock``.

    ``call_id``: the call found in the attempt's app for a ``pending`` attempt, or the recorded call of a ``spawned``
    attempt whose client died before it recorded its close. The attempt becomes ``spawned`` with its close bounded by
    now (later than the true close, so the detached-survival check can only become stricter) and collect gathers it.
    ``absent`` (``pending`` only): ``lifecycle``, the raw outputs of stopping the attempt's own app and reading it back,
    passes :func:`verify_app_stopped`; ``reconciled.json`` keeps them with their hashes and closes the attempt, and
    the ledger gets its ``wave_completed`` row. ``evidence`` says what the operator checked; it is never enough
    alone. The submission path and every ancestor are checked again after the lock wait and before each write
    (review 1258)."""

    _require(isinstance(evidence, str) and bool(evidence.strip()), "say what remote records were checked (--evidence)")
    _require((call_id is not None) != bool(absent), "give exactly one of a found call id or --absent")
    path = qualification_submission(repo, submission)
    root = _contained(repo, QUALIFICATION_DIR, "the qualification folder")         # no link on its way, before the lock
    with budget.ledger_lock(root / "attempts", timeout_s=lock_timeout_s):
        path = _recheck_submission(repo, submission, path)        # after the lock wait, before the first read there
        folder = path.parent
        sub = _read_evidence(path, "qualification submission")
        _require(sub.get("schema") == QUALIFICATION_SUBMISSION_SCHEMA and sub.get("wave_id") == folder.name,
                 f"{path} is not the training-step submission of {folder.name}")
        _require(not (folder / "reconciled.json").exists() and not (folder / "collection.json").exists(),
                 f"{folder}: already collected or reconciled; nothing to reconcile")
        state = sub.get("state")
        unclosed = state == "spawned" and not sub.get("client_closed_utc")
        _require(state == "pending" or unclosed,
                 f"{path}: state {state!r} with a recorded close is not ambiguous; collect it")
        stamp = _utc_precise()
        if call_id is not None:
            _require(isinstance(call_id, str) and bool(call_id.strip()), "the call id is empty")
            _require(not unclosed or call_id.strip() == sub.get("call_id"),
                     f"{path} records call {sub.get('call_id')}, not {call_id.strip()}")
            history = [*sub.get("history", []), {k: v for k, v in sub.items() if k != "history"}]
            sub.update(state="spawned", call_id=call_id.strip(), client_closed_utc=stamp, reconciled_utc=stamp,
                       evidence=evidence.strip(), history=history)
            write_atomic(_recheck_submission(repo, submission, path), sub)
            return sub
        _require(state == "pending", f"{path}: a spawned attempt has a call; collect it, never declare it absent")
        app_id = sub.get("app_id")
        _require(isinstance(app_id, str) and bool(APP_ID.fullmatch(app_id)),
                 f"{path} records no Modal app id ({app_id!r}): absence cannot be established")
        _require(lifecycle is not None, f"{path}: absence needs the verified stop of app {app_id} (modal app stop, "
                                        "then modal app info --json and modal container list --app-id --json)")
        facts = verify_app_stopped(app_id, lifecycle)
        doc = {"schema": QUALIFICATION_RECONCILED_SCHEMA, "wave_id": folder.name, "state": "absent_reconciled",
               "checked_utc": stamp, "evidence": evidence.strip(), "facts": facts,
               "outputs": {name: dict(lifecycle[name]) for name in LIFECYCLE_COMMANDS}}
        create_exclusive(_recheck_submission(repo, submission, path).parent / "reconciled.json", doc)
        if ledger is not None:
            with budget.ledger_lock(ledger):
                budget.append_ledger(ledger, [{"action": "wave_completed", "wave_id": folder.name, "stage": "S04",
                                               "client": client,
                                               "note": "training-step attempt absent_reconciled: its app was verified "
                                                       "stopped with no container"}],
                                     budget.MODAL_LEDGER_COLUMNS, budget.MODAL_ACTIONS)
        return doc


def _completed_row(ledger: str | os.PathLike[str], wave_id: str, client: str, note: str) -> None:
    with budget.ledger_lock(ledger):
        budget.append_ledger(ledger, [{"action": "wave_completed", "wave_id": wave_id, "stage": "S04", "client": client,
                                       "note": note}], budget.MODAL_LEDGER_COLUMNS, budget.MODAL_ACTIONS)


def _collectable(path: Path) -> dict[str, Any]:
    """The spawned, closed submission of ``path`` (already contained), or a refusal; nothing is written."""

    folder = path.parent
    sub = _read_evidence(path, "qualification submission")
    reconciled = folder / "reconciled.json"
    _require(not _is_link(reconciled) and not reconciled.exists(), f"{folder} was reconciled absent: nothing to collect")
    _require(sub.get("schema") == QUALIFICATION_SUBMISSION_SCHEMA and sub.get("wave_id") == folder.name
             and sub.get("state") == "spawned" and bool(sub.get("call_id")) and bool(sub.get("client_closed_utc")),
             f"{path}: not a spawned, closed training-step submission (a pending one is ambiguous: look for its call in "
             "the Modal dashboard and reconcile it before anything else)")
    return sub


def _require_collectable(repo: Path, folder: Path, ledger: str | os.PathLike[str]) -> None:
    """Refuse a finalized attempt, or a canonical record that another attempt established; nothing is written."""

    _require(folder.name not in _finalized_waves(ledger),
             f"{folder.name} was already collected (its wave_completed ledger row exists); its evidence is kept as it "
             "is; nothing was changed")
    record = _contained(repo, QUALIFICATION_PATH, "the training-step qualification record")
    if record.exists():
        doc = _read_evidence(record, "training-step qualification")
        paths = [e.get("path") for e in doc.get("evidence") or [] if isinstance(e, Mapping)]
        _require(bool(paths) and all(isinstance(rel, str) and rel.startswith(f"{QUALIFICATION_DIR}/{folder.name}/")
                                     for rel in paths),
                 f"{record} exists for another attempt: a training-step qualification is already established; "
                 "nothing was changed")


def _derive(report: Any, sub: Mapping[str, Any], collection: Mapping[str, Any],
            **cfgs: Mapping[str, Any]) -> tuple[dict[str, Any] | None, str | None]:
    try:
        return training_qualification_measured(report, sub, collection, **cfgs), None
    except WaveJournalError as exc:
        return None, str(exc)


def _publish(path: Path, doc: Mapping[str, Any], what: str) -> None:
    """Create ``path`` exclusively, or keep the identical document an interrupted collection already wrote; a
    different one is never replaced."""

    if path.exists():
        _require(not _is_link(path) and _read_evidence(path, what) == json.loads(json.dumps(doc)),
                 f"{path} exists with other content: evidence a record binds is never replaced; nothing was changed")
        return
    create_exclusive(path, doc)


def collect_training_qualification(repo: str | os.PathLike[str], submission: str | os.PathLike[str], *,
                                   outcome: Callable[[str], tuple[str, Any]], ledger: str | os.PathLike[str],
                                   cloud_cfg: Mapping[str, Any], hourly_usd: float, app_id: str | None, client: str,
                                   pid: int, now: Callable[[], str], finetune_cfg: Mapping[str, Any],
                                   models_cfg: Mapping[str, Any], detector_cfg: Mapping[str, Any],
                                   lock_timeout_s: float = LOCK_TIMEOUT_S) -> dict[str, Any]:
    """Collect one spawned training-step attempt and publish its evidence (review 1125 items 1 and 2).

    The submission is checked in place before it is read (:func:`qualification_submission`). ``outcome(call_id)``
    returns ``("completed", report)`` or ``("failed", message)`` and raises while the call's state cannot be known
    (the attempt stays open; collect again). It may wait for the call, so it runs outside the lock, and only while
    no collection exists yet.

    The publication is one transaction under ``attempts.lock``, the lock every submitter holds. After the lock is
    acquired, the state is checked again: a finalized attempt, or a canonical record of another attempt, is refused
    with nothing written. The submission path and every ancestor are checked again after the outcome and lock waits
    and immediately before each write in the attempt folder, which is derived from that fresh path only; a link that
    appeared meanwhile refuses before anything there is read or written (review 1258). ``report.json`` and ``collection.json`` are written only when no collection exists yet;
    then the derived ``record.json`` and, when established, the canonical record; the ``wave_completed`` ledger row
    comes last. Until that row exists the attempt is not closed (:func:`open_qualification_attempts`), so no submit
    can start another paid attempt in between, and a crash leaves the attempt open. Collecting again finishes an
    interrupted collection from the kept bytes, with no second outcome lookup; an existing document is never replaced
    (a different one refuses).

    Returns ``outcome``, ``established``, the derived ``measured`` values (``None`` when they cannot be established,
    with the reason in ``error``), the ``record``, the attempt ``folder`` and whether an interrupted collection was
    ``resumed``."""

    repo = Path(repo)
    path = qualification_submission(repo, submission)             # contained before any byte there is read
    folder = path.parent
    sub = _collectable(path)
    _require_collectable(repo, folder, ledger)
    cfgs = {"finetune_cfg": finetune_cfg, "models_cfg": models_cfg, "detector_cfg": detector_cfg}
    report_path, collection_path = folder / "report.json", folder / "collection.json"
    fresh = None
    if not (_is_link(collection_path) or collection_path.exists()):
        started = now()
        state, value = outcome(sub["call_id"])                    # outside the lock: it may wait for the call
        collection = {"schema": QUALIFICATION_COLLECTION_SCHEMA, "wave_id": sub["wave_id"], "call_id": sub["call_id"],
                      "app_id": app_id, "client": client, "pid": int(pid), "started_utc": started,
                      "collected_utc": now(), "outcome": state}
        if state != "completed":
            collection["error"] = value
        fresh = (state, value, collection, _derive(value, sub, collection, **cfgs) if state == "completed" else None)
    root = _contained(repo, QUALIFICATION_DIR, "the qualification folder")         # no link on its way, before the lock
    with budget.ledger_lock(root / "attempts", timeout_s=lock_timeout_s):
        _require_collectable(repo, folder, ledger)                # again, under the lock submitters hold
        path = _recheck_submission(repo, submission, path)        # after the outcome and lock waits (review 1258)
        folder = path.parent
        report_path, collection_path = folder / "report.json", folder / "collection.json"
        _require(_collectable(path) == sub, f"{path} changed during the collection; nothing was changed")
        resumed = fresh is None or _is_link(collection_path) or collection_path.exists()
        if resumed:                                               # an interrupted collection: finish it as it is
            rel = f"{QUALIFICATION_DIR}/{folder.name}"
            collection = _read_evidence(evidence_path(repo, f"{rel}/collection.json", "collection"),
                                        "qualification collection")
            state = collection.get("outcome")
            _require(collection.get("schema") == QUALIFICATION_COLLECTION_SCHEMA
                     and collection.get("call_id") == sub["call_id"] and state in ("completed", "failed"),
                     f"{collection_path} is not a collection of call {sub['call_id']}; nothing was changed")
            value = (_read_evidence(evidence_path(repo, f"{rel}/report.json", "report"), "qualification report")
                     if state == "completed" else collection.get("error"))
            derived = _derive(value, sub, collection, **cfgs) if state == "completed" else None
        else:
            state, value, collection, derived = fresh
            folder = _recheck_submission(repo, submission, path).parent           # immediately before the writes
            if state == "completed":
                write_atomic(folder / "report.json", value)       # nothing binds it while no collection exists
            write_atomic(folder / "collection.json", collection)
        out = {"outcome": state, "established": False, "measured": None, "record": None, "folder": str(folder),
               "resumed": resumed}
        if state != "completed":
            _completed_row(ledger, folder.name, client, "training-step qualification failed remotely")
            return {**out, "error": value}
        measured, refusal = derived
        if measured is None:
            _completed_row(ledger, folder.name, client, "training-step qualification not established")
            return {**out, "error": refusal}
        evidence = [qualification_evidence(repo, target, role)
                    for role, target in (("report", report_path), ("submission", path), ("collection", collection_path))]
        record = training_qualification_record(measured=measured, evidence=evidence, authorization=sub["authorization"],
                                               cloud_cfg=cloud_cfg, hourly_usd=hourly_usd)
        _publish(_recheck_submission(repo, submission, path).parent / "record.json", record, "attempt record")
        established = measured["gpu"] == cloud_cfg["modal"]["gpu"] and all(
            measured[k] is True for k in ("strict_fp32_verified", "detached_survival_verified",
                                          "cross_app_collect_verified"))
        if established:
            _publish(_contained(repo, QUALIFICATION_PATH, "the training-step qualification record"), record,
                     "training-step qualification")
        _completed_row(ledger, folder.name, client,
                       f"training-step qualification established={established}; {folder.name}/record.json")
    return {**out, "established": established, "measured": measured, "record": record}


# ----------------------------------------------------------------------------- submit, collect, reconcile


def submit(payload: Mapping[str, Any], *, waves_root: str | os.PathLike[str], ledger: str | os.PathLike[str],
           cloud_cfg: Mapping[str, Any], wave: budget.WaveSpec, credits_remaining_usd: float | None,
           spawn: Callable[[Mapping[str, Any]], str], client: str = "", app_id: str | None = None,
           note: str = "") -> dict[str, Any]:
    """Approve, reserve, record and spawn one wave; ``spawn(spec)`` returns the Modal call id.

    ``app_id`` is the running Modal app the calls are spawned into (``ap-`` and 22 characters): it is reserved before
    any spawn because an ambiguous fit can be declared absent only after that app is verified stopped; without it
    nothing is submitted. Under the ledger lock: refuse an existing reservation or any fit another open wave of the
    run may still run, approve the projection (cap and credits, counting every in-flight wave), create the
    reservation, append the ledger row. Then, per fit and under the wave's journal lock: ``pending`` (synced), check
    the wave is not closed, spawn, ``spawned``. An exception from ``spawn`` propagates and leaves that fit
    ``pending`` (ambiguous) and the later fits without a state."""

    identity = wave_identity(payload)
    _require(wave.wave_id == identity["wave_id"] and wave.stage == identity["stage"]
             and wave.n_fits == len(identity["order"]), "the budget wave does not describe this wave file")
    _require(isinstance(app_id, str) and bool(APP_ID.fullmatch(app_id)),
             f"the running Modal app id is {app_id!r}: without it an ambiguous fit could never be verified absent, "
             "so nothing is submitted (run the wave through modal run --detach)")
    journal = WaveJournal(waves_root, identity["wave_id"])
    with budget.ledger_lock(ledger):
        _require(not journal.reservation.exists(),
                 f"{journal.reservation} exists: wave {identity['wave_id']} was already submitted; use --mode collect")
        conflicts = conflicting_fits(waves_root, identity)
        _require(not conflicts, "fits already reserved by another wave of this run (completed, spawned, ambiguous or "
                                f"still open): {conflicts}; collect or reconcile those first")
        projection = budget.approve_wave(wave, ledger, cloud_cfg, credits_remaining_usd)   # raises; nothing reserved
        journal.reserve(identity, {"app_id": app_id, "client": client, "projected_usd": projection.projected_usd,
                                   "guarded_usd": projection.guarded_usd})
        budget.record_submission(ledger, wave, projection, run_id=identity["run_id"], client=client,
                                 note="; ".join(x for x in (f"wave_sha256={identity['wave_sha256']}", note) if x))
    spawned, withdrawn = [], None
    for spec in payload["specs"]:
        fit = spec["fit_id"]
        with journal.lock():
            journal.set_state(fit, "pending", spec_sha256=identity["fits"][fit])
            if journal.is_closed():
                journal.set_state(fit, "withdrawn", spec_sha256=identity["fits"][fit],
                                  note="the wave was closed by collect before this fit was spawned")
                withdrawn = fit
                break
            call_id = spawn(spec)
            _require(isinstance(call_id, str) and bool(call_id), f"{fit}: spawn returned no call id")
            journal.set_state(fit, "spawned", spec_sha256=identity["fits"][fit], call_id=call_id)
        spawned.append(fit)
    return {"wave_id": identity["wave_id"], "wave_sha256": identity["wave_sha256"], "n_fits": len(identity["order"]),
            "spawned": spawned, "withdrawn": withdrawn, "projection": projection.to_dict()}


def collect(payload: Mapping[str, Any], *, waves_root: str | os.PathLike[str],
            outcome: Callable[[str], tuple[str, Any]], ledger: str | os.PathLike[str] | None = None,
            client: str = "") -> dict[str, Any]:
    """Close the wave, then gather every fit's outcome; never spawns or retries anything.

    ``outcome(call_id)`` returns ``("completed", fit_record)`` or ``("failed", message)`` for a call that finished,
    and raises when its state cannot be known now (a client or service error): the fit stays ``spawned`` and is
    reported ``uncollected``. The ledger's ``wave_completed`` row is appended once, when every fit is final."""

    identity = wave_identity(payload)
    journal = WaveJournal(waves_root, identity["wave_id"])
    reservation = journal.load_reservation(identity)
    with journal.lock():                    # waits for a submitter that is between pending and spawned
        journal.close("collect")
        snapshot = {fit: journal.state(fit) for fit in reservation["order"]}
    status: dict[str, str] = {}
    results, failed, errors = [], {}, {}
    for fit in reservation["order"]:
        state = snapshot[fit]
        name = None if state is None else state["state"]
        if name is None:
            status[fit] = "unspawned"
        elif name == "pending":
            status[fit] = "ambiguous"
        elif name == "spawned":
            try:
                kind, value = outcome(state["call_id"])
            except Exception as exc:  # noqa: BLE001 -- any client error leaves the fit's state unknown, never failed
                errors[fit] = f"{type(exc).__name__}: {exc}"
                status[fit] = "uncollected"
                continue
            _require(kind in ("completed", "failed"), f"{fit}: unknown outcome {kind!r}")
            fields = {"spec_sha256": state["spec_sha256"], "call_id": state["call_id"]}
            if kind == "completed":
                journal.set_state(fit, "completed", **fields, result=value)
            else:
                journal.set_state(fit, "failed", **fields, error=str(value))
            state, name = journal.state(fit), kind
        if name in ("completed", "failed", "withdrawn", "absent_reconciled"):
            status[fit] = name
        if name == "completed":
            results.append(state["result"])
        elif name == "failed":
            failed[fit] = state.get("error")
    final = all(s not in ("ambiguous", "uncollected") for s in status.values())
    summary = {"schema": RESULTS_SCHEMA, "wave_id": identity["wave_id"], "stage": identity["stage"],
               "run_id": identity["run_id"], "wave_sha256": identity["wave_sha256"], "n_specs": len(status),
               "status": status, "counts": {k: sum(v == k for v in status.values()) for k in sorted(set(status.values()))},
               "ambiguous": [f for f, s in status.items() if s == "ambiguous"],
               "unspawned": [f for f, s in status.items() if s in ("unspawned", "withdrawn", "absent_reconciled")],
               "uncollected": errors, "failed": failed, "results": results, "final": final, "utc": utc_now()}
    write_atomic(journal.results, summary)
    if ledger is not None and final:
        with budget.ledger_lock(ledger):
            rows = budget.read_ledger(ledger, budget.MODAL_LEDGER_COLUMNS)
            submitted = any(r["action"] == "wave_submitted" and r["wave_id"] == identity["wave_id"] for r in rows)
            done = any(r["action"] == "wave_completed" and r["wave_id"] == identity["wave_id"] for r in rows)
            if submitted and not done:
                counts = " ".join(f"{k}={v}" for k, v in summary["counts"].items())
                budget.append_ledger(ledger, [{"action": "wave_completed", "wave_id": identity["wave_id"],
                                               "stage": identity["stage"], "client": client,
                                               "note": f"{counts}; wave_sha256={identity['wave_sha256']}"}],
                                     budget.MODAL_LEDGER_COLUMNS, budget.MODAL_ACTIONS)
    return summary


def _ambiguous_fit(journal: WaveJournal, identity: Mapping[str, Any], fit_id: str) -> dict[str, Any]:
    journal.load_reservation(identity)
    _require(journal.is_closed(), "collect the wave first: reconcile only a closed wave, so no submitter can still "
                                  "spawn into it")
    state = journal.state(fit_id)
    _require(state is not None and state["state"] == "pending",
             f"{fit_id} is not ambiguous (state {None if state is None else state['state']!r}); nothing to reconcile")
    return state


def absence_preconditions(payload: Mapping[str, Any], *, waves_root: str | os.PathLike[str], fit_id: str) -> str:
    """The reserved app id whose stop an absence decision needs, after checking it may be stopped now: the wave is
    closed, the fit is ambiguous, and no other fit of the wave is still ``spawned`` (running or not yet collected;
    stopping the app would terminate it). Read-only; :func:`reconcile` checks everything again under the lock."""

    identity = wave_identity(payload)
    journal = WaveJournal(waves_root, identity["wave_id"])
    _ambiguous_fit(journal, identity, fit_id)
    reservation = journal.load_reservation(identity)
    app_id = reservation.get("app_id")
    _require(isinstance(app_id, str) and bool(APP_ID.fullmatch(app_id)),
             f"wave {identity['wave_id']} reserved no Modal app id ({app_id!r}): absence cannot be established; find "
             f"the call of {fit_id} in the app's records instead")
    running = [f for f in reservation["order"] if f != fit_id and (journal.state(f) or {}).get("state") == "spawned"]
    _require(not running, f"stopping app {app_id} would terminate fits that are still spawned and uncollected: "
                          f"{running}; collect them until they are final first")
    return app_id


def verify_app_stopped(app_id: str, lifecycle: Mapping[str, Any]) -> dict[str, Any]:
    """Check the raw Modal CLI outputs that the reserved app is terminal and holds no container.

    ``lifecycle`` maps each of :data:`LIFECYCLE_COMMANDS` to ``{"argv", "returncode", "stdout", "stderr"}``. The stop
    may report an app that was already stopped; the decision rests on the read-back: ``info`` (``modal app info
    <app_id> --json``) must exit 0 and show this app id with state ``stopped`` and a stop time, and ``containers``
    (``modal container list --app-id <app_id> --json``) must exit 0 and print an empty JSON list. Queued and in-flight
    inputs end with the app, so a lost spawn reply cannot run afterwards. Returns the verified facts with the
    SHA-256 of every raw output."""

    _require(isinstance(lifecycle, Mapping) and set(lifecycle) == set(LIFECYCLE_COMMANDS),
             f"the app lifecycle record needs exactly the raw outputs of {LIFECYCLE_COMMANDS}")
    for name in LIFECYCLE_COMMANDS:
        out = lifecycle[name]
        _require(isinstance(out, Mapping) and isinstance(out.get("argv"), list) and all(isinstance(a, str) for a in out["argv"])
                 and type(out.get("returncode")) is int and isinstance(out.get("stdout"), str)
                 and isinstance(out.get("stderr"), str),
                 f"lifecycle {name}: argv, integer returncode, stdout and stderr are required")
        _require(app_id in out["argv"], f"lifecycle {name} was run for another app than {app_id}")
    for name in ("info", "containers"):
        _require(lifecycle[name]["returncode"] == 0,
                 f"lifecycle {name} failed (exit {lifecycle[name]['returncode']}): the app's state is unknown, so the "
                 "fit stays ambiguous")
    try:
        info = json.loads(lifecycle["info"]["stdout"])
        containers = json.loads(lifecycle["containers"]["stdout"])
    except ValueError as exc:
        raise WaveJournalError(f"the Modal CLI output is not JSON ({exc}); the fit stays ambiguous") from exc
    state = info.get("lifecycle", {}).get("state") if isinstance(info, dict) and isinstance(info.get("lifecycle"),
                                                                                             dict) else None
    _require(isinstance(info, dict) and info.get("app_id") == app_id,
             f"modal app info describes {info.get('app_id') if isinstance(info, dict) else None!r}, not {app_id}")
    _require(state == APP_STOPPED and bool(info["lifecycle"].get("stopped_at")),
             f"app {app_id} is {state!r}, not {APP_STOPPED!r} with a stop time: queued or running inputs may still "
             "start, so the fit stays ambiguous (stop it, wait, reconcile again)")
    _require(isinstance(containers, list) and len(containers) == 0,
             f"app {app_id} still lists {len(containers) if isinstance(containers, list) else '?'} container(s)")
    return {"app_id": app_id, "state": state, "stopped_at": info["lifecycle"]["stopped_at"],
            "stopped_by": info["lifecycle"].get("stopped_by"), "n_containers": 0,
            "stop_returncode": lifecycle["stop"]["returncode"],
            "stdout_sha256": {name: hashlib.sha256(lifecycle[name]["stdout"].encode("utf-8")).hexdigest()
                              for name in LIFECYCLE_COMMANDS}}


def reconcile(payload: Mapping[str, Any], *, waves_root: str | os.PathLike[str], fit_id: str, evidence: str,
              call_id: str | None = None, absent: bool = False, remote_entries: list[str] | None = None,
              lifecycle: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Resolve one ambiguous (``pending``) fit of a collected wave against Modal's remote records, under the wave's
    journal lock.

    ``call_id``: the call found for the fit in the app's records; the fit becomes ``spawned`` and the next collect
    gathers it. ``absent``: :func:`absence_preconditions` hold, ``lifecycle`` (the raw CLI outputs, taken after
    stopping the reserved app) passes :func:`verify_app_stopped`, and ``remote_entries`` (the runs-volume listing of
    the fit's directory, taken after the stop) is empty; the raw outputs are kept under ``lifecycle/`` and their
    hashes bound in the fit's state, which becomes ``absent_reconciled`` and may run again in a new wave.
    ``evidence`` is the operator's note; it never replaces the app record."""

    identity = wave_identity(payload)
    journal = WaveJournal(waves_root, identity["wave_id"])
    _require(isinstance(evidence, str) and bool(evidence.strip()), "say what remote records were checked (--evidence)")
    _require((call_id is not None) != bool(absent), "give exactly one of a found call id or --absent")
    with journal.lock():
        state = _ambiguous_fit(journal, identity, fit_id)
        fields = {"spec_sha256": state["spec_sha256"], "reconciled_utc": utc_now(), "evidence": evidence.strip()}
        if call_id is not None:
            _require(isinstance(call_id, str) and bool(call_id.strip()), "the call id is empty")
            return journal.set_state(fit_id, "spawned", **fields, call_id=call_id.strip())
        app_id = absence_preconditions(payload, waves_root=waves_root, fit_id=fit_id)
        _require(lifecycle is not None, f"{fit_id}: absence needs the verified stop of app {app_id} (modal app stop, "
                                        "then modal app info --json and modal container list --app-id --json); an "
                                        "empty runs directory alone may hide a queued call")
        facts = verify_app_stopped(app_id, lifecycle)
        _require(remote_entries is not None, "list the fit's directory on the runs volume before declaring it absent")
        _require(len(remote_entries) == 0, f"{fit_id}: the runs volume holds {sorted(remote_entries)} for this fit: "
                                           "it started; find its call id instead")
        record = {"schema": LIFECYCLE_SCHEMA, "wave_id": identity["wave_id"], "fit_id": fit_id,
                  "checked_utc": fields["reconciled_utc"], "facts": facts, "remote_entries": [],
                  "outputs": {name: dict(lifecycle[name]) for name in LIFECYCLE_COMMANDS}}
        stamp = fields["reconciled_utc"].replace("-", "").replace(":", "")
        path = create_exclusive(journal.lifecycle / f"{fit_id}-{stamp}.json", record)
        return journal.set_state(fit_id, "absent_reconciled", **fields,
                                 absence={**facts, "record": f"lifecycle/{path.name}",
                                          "record_sha256": file_sha256(path)})
