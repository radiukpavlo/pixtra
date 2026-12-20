"""The selection-seed full-train slot: the selected S06 fit, resolved through the authenticated S06 selection.

For each factorial cell the seed-17 full-train encoder *is* the S06 learning-rate fit at the selected rate (SPEC L931;
``train/lr_select.py`` ``SELECTION_RULE``; ``train/finetune.py`` ``build_full_train_wave`` plans S07 only for the other
seeds): fit id ``S06-<cell>-s17-lr<x>`` (``train.fit_spec.lr_fit_id``), stage ``S06`` and role ``lr_select``
(``provenance.fit_record.ROLES``; ``train.fit_spec.STAGE_ROLES``). No S07 fit from the seed-17 trunk at the
selection seed (``S07-<cell>-s17``) is trained for a factorial cell, so none is named, aliased or accepted here
(integrator disposition
``requests/20261022_S3_seed17_selected_S06_identity_disposition.md``, answering Stream 3's
``requests/20261022-2217_stream3_seed17_full_encoder_fit_id_mismatch_QUESTION.md``). Every other slot keeps its id
(:func:`formula_fit_id`): ``S07-<cell>-s<seed>`` (role ``full``) for the other full-train seeds and for
``rn50_gap_v3ref`` (seed 17, fixed 1e-4, no selection; decision 22), and ``S08-<cell>-s<seed>-f<k>`` (role
``crossfit``) for the fit trained without outer fold ``k``.

* **Delivery.** The S06 selection document (``train.fit_spec.SELECTION_SCHEMA``) is delivered at the fixed
  run-root-relative path :data:`SELECTION_PATH`; truth is never inferred from the producer's default output name
  (``lr_select.py`` writes ``artifacts/<run_id>/S06/lr_selection.json`` unless ``--out`` says otherwise).
  :func:`selection_block` reads it inside the run root (:func:`run_root_file`: stream 2's ``relative_path`` rule, no
  symbolic link on the way, no escape after resolution), refuses duplicate keys and non-finite numbers, validates it
  with stream 2's own ``train.fit_spec.check_selection`` (schema; ``selection_sha256`` recomputed by
  ``selection_digest``; the record hashes of exactly the planned grid; per cell the selected fit named by
  ``lr_fit_id`` with its record hash, weights hash and epoch) and with the selection's internal run consistency
  (``run_id`` equals ``identity.spec.run_id``). That consistency only shows the document names one run; it does not
  show the selection belongs to the run whose fits are read. ``bind_selection`` binds a selection to the run and the
  *planning* context (the S07/S08 plan's own code, inputs, heads and recipe) when S07/S08 are planned, and every
  factorial S07/S08 spec then carries the selection's digest (``lr_selection_sha256``) and that run. The planning
  context does not exist at S10/S11, which run on the workstation from a later commit, so ``bind_selection`` is not
  repeated there; the readers instead tie each fit to the bound selection: ``stageio.inputs.load_checkpoint`` requires
  every factorial S07/S08 fit's record and spec run to be the selection's run and its spec's ``lr_selection_sha256``
  to be the bound digest, its record's and spec's learning rate the rate selected for its cell
  (:meth:`BoundSelection.check_planned_fit`) and its spec's ``pretrain_seed`` the primary trunk's
  (:func:`check_primary_trunk`), and the selected S06 fit to be the record the
  selection consumed in that run (:meth:`BoundSelection.check_fit`).
* **Freeze 2 binding** (S10 contract draft ``requests/20261022-2216_stream3_S10_checkpoint_pull_contract_DRAFT.md``
  §6.4 and R4; the disposition's proposed R4). The S10 writer stores the block, each slot completed with the verified
  checkpoint's hashes (:func:`inventory_block`), under the field :data:`INVENTORY_FIELD` of the inventory
  :data:`INVENTORY`, and binds the inventory file's SHA-256 in ``FROZEN_ENCODERS.json`` ``checkpoints`` under the key
  :data:`INVENTORY` (a fit id never holds ``/``), as ``stageio/freeze.py`` binds its own inventories. The field the
  readers expect::

      inventory["selection"] = {"path": "S06/lr_selection.json", "sha256": <SHA-256 of the delivered bytes>,
                                "selection_sha256": <the validated canonical digest>, "run_id": <the S06 run id>,
                                "slots": {"<cell>/s17/full": {"fit_id": "S06-<cell>-s17-lr<x>", "stage": "S06",
                                                              "role": "lr_select", "learning_rate": <x>,
                                                              "fit_record_sha256": <SHA-256 of fit_record.json>,
                                                              "checkpoint_sha256": <best_weights.pt digest>}}}

* **Readers.** :func:`read_bound_selection` reads the marker with ``provenance.gating.read_marker`` (read-only; its
  parent link included), then the inventory whose bytes the marker binds, then the delivered selection again, and
  refuses unless the bound path, bytes, digest, run and slot identities equal the delivered selection's, each
  selected fit's checkpoint hash agrees across the marker, the inventory and the selection, the marker freezes no
  ``S06-`` key other than a selected fit and lists no ``S07-<cell>-s17`` alias. :func:`resolve_fit_id` and
  :func:`resolve_slot` accept only that marker-bound :class:`BoundSelection` (or its read-only :class:`BoundSlots`)
  and refuse a plain mapping, whose slots nothing authenticates; ``stageio.inputs.load_checkpoint`` then checks the
  fit record against them (stage ``S06``, role ``lr_select``, the selected rate, the record the selection consumed,
  the frozen weights). The S10 writer needs no resolver before its marker exists: it reads the fit ids from its own
  :func:`selection_block`. A :class:`BoundSelection` is a recursively immutable snapshot taken at construction (read
  only mappings and tuples rebuilt from its inputs, so neither the object nor the caller's source dictionaries can
  change it later), and its content digest is re-checked whenever it resolves a slot or checks a fit.
* **Run root** (Codex source review ``reviews/20261023_Stream3_df4bbd3_initial_selection_source_findings.md``, S1).
  Before the selection or the inventory is read, :func:`run_root_file` refuses a run root that is not an existing
  directory reached through a regular chain: a ``..`` alias, a symbolic link, junction or other reparse point at the
  root or at any ancestor of its absolute path, a UNC or device path, or a root that resolves elsewhere; an alias is
  never normalised into acceptance. :func:`read_bound_selection`, the S10 run-root check and S18's P2 run this chain
  check before reading the marker. This is a pre-read structural identity check, not protection against concurrent
  host changes.
* **Dependency.** ``check_selection`` takes the cell ids from ``train.fit_spec._cells``, which imports
  ``models.factory`` and therefore torch, so every reader of the selection (S10, S11, S17 and S18 through
  :func:`read_bound_selection`) imports torch. Stream 2's adapter review (below, Q2) recommends keeping that import:
  these stages run in ``cxr-audit-env``, which has torch, and ``models/factory.py`` is under the PI S05b freeze; a
  torch-free cell table may follow later as its own change (``train/`` and ``models/`` are not changed here).
* **Pretraining seed** (stream 2 adapter review
  ``reviews/20261023-0428_stream2_review_S3_seed17_b418fb6_df4bbd3_adapter.md``, A1 and H2). W2b
  (``train/finetune.py`` ``build_sensitivity_wave``; SPEC §8.1.3, key secondary estimand 7) does train S07 seed-17
  fits of the factorial cells ``cnxt_grid`` and ``cnxt_gap``, from the other ConvNeXt-T trunks:
  ``S07-<cell>-pt23-s17`` and ``S07-<cell>-pt42-s17`` (``spec.pretrain_seed`` 23 or 42). Every slot here is read from
  the primary trunk only (:func:`primary_pretrain_seed`, :func:`check_primary_trunk`), and a reference-cell fit
  (ImageNet-only) carries no pretraining seed (:func:`check_reference_trunk`). Forward note: the slot key
  ``<cell>/s<seed>/<fit>`` has no pretraining-seed axis, so :func:`resolve_slot` and
  ``stageio.inputs.load_checkpoint`` cannot name or load a W2b encoder; the increment that extracts A for estimand 7
  needs that axis, with ``spec.pretrain_seed`` in the expected identity.

Implementation readings: the copied ``fit_record.json`` is the record S06 consumed, so its canonical-JSON hash equals
the selection's ``record_sha256`` (confirmed by stream 2 in the adapter review above, Q1, as a canonical-content
identity, not a byte identity: the bytes are bound by the inventory's ``fit_record_sha256``); and the factorial cells
are ``study_v4.yaml cells``, which ``check_selection`` also requires of ``models.factory.CELL_IDS``.
"""

from __future__ import annotations

import json
import os
import stat
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import Any

from cxr_audit.stageio.contract import ContractError
from cxr_audit.stageio.layout import FOLDS

SELECTION_PATH = "S06/lr_selection.json"
INVENTORY = "freeze/encoders_inventory.json"        # S10 draft §6.4; bound in FROZEN_ENCODERS.json checkpoints
INVENTORY_FIELD = "selection"
SLOT_STAGE = "S06"
SLOT_ROLE = "lr_select"                             # provenance.fit_record.ROLES; train.fit_spec.STAGE_ROLES["S06"]
IDENTITY_FIELDS = ("fit_id", "stage", "role", "learning_rate")
CHECKPOINT_FIELDS = ("fit_record_sha256", "checkpoint_sha256")      # added by the S10 writer (inventory_block)
BLOCK_FIELDS = ("path", "sha256", "selection_sha256", "run_id", "slots")


class SelectionError(ContractError):
    """The selection-seed full-train slot cannot be resolved: the S06 selection, its Freeze 2 binding or a slot
    mapping is missing, altered, duplicated or inconsistent."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise SelectionError(message)


def _finetune(finetune: Mapping[str, Any] | None) -> dict[str, Any]:
    from cxr_audit.config import load_v4

    return dict(finetune) if finetune is not None else load_v4("finetune")


def selection_seed(finetune: Mapping[str, Any] | None = None) -> int:
    """``finetune.yaml lr_selection.seed`` (17): the seed whose full-train encoders are the selected S06 fits."""

    return int(_finetune(finetune)["lr_selection"]["seed"])


def _grid(finetune: Mapping[str, Any]) -> list[float]:
    return [float(v) for v in finetune["lr_selection"]["grid"]]


def factorial_cells(study: Mapping[str, Any] | None = None) -> tuple[str, ...]:
    """The four factorial cells of ``study_v4.yaml cells`` (decision 3), the ones S06 selects a rate for; the reference
    cell (``reference_cells``) keeps its fixed rate and its S07 id. ``study`` (and ``finetune`` in the functions
    below) replace this checkout's configuration for a caller that reads and binds its own copy (S18)."""

    from cxr_audit.config import load_v4

    return tuple(str(c["id"]) for c in (load_v4("study_v4") if study is None else study)["cells"])


def slot_key(cell: str, seed: int, fit: str) -> str:
    """``<cell>/s<seed>/<fit>``, the key of one slot in the inventory's slot mapping."""

    return f"{cell}/s{int(seed)}/{fit}"


def _fold(fit: Any) -> int | None:
    if fit == "full":
        return None
    if isinstance(fit, str) and fit.startswith("fold") and fit[4:].isdigit() and int(fit[4:]) in FOLDS:
        return int(fit[4:])
    raise ValueError(f"fit must be 'full' or 'fold0'..'fold4', not {fit!r}")


def formula_fit_id(cell: str, seed: int, fit: str) -> str:
    """Stream 2's S07/S08 naming (``provenance.fit_record.fit_id``; stream-2 review of 435d1c6, finding 3):
    ``S07-<cell>-s<seed>`` for the full-train fit and ``S08-<cell>-s<seed>-f<k>`` for the fit without outer fold
    ``k`` (the stage names ``fold<k>`` map to ``f<k>`` here only). It is the id of every slot except the
    selection-seed full slot of a factorial cell, for which it names no trained fit (:func:`resolve_fit_id`)."""

    fold = _fold(fit)
    return f"S07-{cell}-s{seed}" if fold is None else f"S08-{cell}-s{seed}-f{fold}"


def is_selection_slot(cell: str, seed: int, fit: str, *, finetune: Mapping[str, Any] | None = None,
                      study: Mapping[str, Any] | None = None) -> bool:
    """The full-train slot of a factorial cell at the selection seed (the slot an S06 fit fills)."""

    _fold(fit)
    return fit == "full" and cell in factorial_cells(study) and int(seed) == selection_seed(finetune)


def s06_fit_id(cell: str, seed: int, learning_rate: float, *, finetune: Mapping[str, Any] | None = None,
               study: Mapping[str, Any] | None = None) -> str:
    """``train.fit_spec.lr_fit_id("S06", cell, seed, learning_rate)`` of a factorial cell at the selection seed and a
    rate of the frozen grid (selected or not: which one is selected is the selection document's)."""

    from cxr_audit.train.fit_spec import lr_fit_id

    ft = _finetune(finetune)
    _require(cell in factorial_cells(study) and int(seed) == selection_seed(ft),
             f"{cell}, seed {seed}: S06 fits exist only for the factorial cells at the selection seed")
    _require(isinstance(learning_rate, float) and learning_rate in _grid(ft),
             f"{cell}: learning rate {learning_rate!r} is not in the frozen grid {_grid(ft)}")
    return lr_fit_id(SLOT_STAGE, cell, int(seed), learning_rate)


def check_slots(slots: Any, *, finetune: Mapping[str, Any] | None = None, study: Mapping[str, Any] | None = None,
                require_hashes: bool = False) -> dict[str, dict[str, Any]]:
    """The slot mapping is complete and consistent: exactly one slot per factorial cell at the selection seed (none
    missing, none extra), each holding exactly :data:`IDENTITY_FIELDS` (plus :data:`CHECKPOINT_FIELDS`, required when
    ``require_hashes``), stage ``S06``, role ``lr_select``, a rate of the frozen grid and the fit id ``lr_fit_id``
    gives that cell, seed and rate (each id names its own slot's cell, so no fit fills two slots). A shape check only:
    it authenticates nothing (:func:`read_bound_selection` does). Returns a copy; raises :class:`SelectionError`."""

    from cxr_audit.provenance.hashing import is_sha256
    from cxr_audit.train.fit_spec import lr_fit_id

    ft = _finetune(finetune)
    seed, grid = selection_seed(ft), _grid(ft)
    expected = {slot_key(c, seed, "full"): c for c in factorial_cells(study)}
    _require(isinstance(slots, Mapping), "the selection-seed slots must be a mapping of slot to fit")
    missing = sorted(set(expected) - set(slots))
    extra = sorted(str(k) for k in set(slots) - set(expected))
    _require(not missing and not extra, f"the selection-seed slots must be exactly {sorted(expected)} (missing "
                                        f"{missing}, extra {extra})")
    identity, full = set(IDENTITY_FIELDS), set(IDENTITY_FIELDS) | set(CHECKPOINT_FIELDS)
    out: dict[str, dict[str, Any]] = {}
    for key, cell in sorted(expected.items()):
        entry = slots[key]
        # Mapping first, so a malformed entry (None, 42, True, [{}]) is a typed refusal (871cce8 review, LOW L1)
        shape = isinstance(entry, Mapping) and (set(entry) == full if require_hashes
                                                else set(entry) in (identity, full))
        _require(shape,
                 f"{key}: a slot holds exactly {list(IDENTITY_FIELDS)}"
                 + (f" and {list(CHECKPOINT_FIELDS)}" if require_hashes else ""))
        lr, fid = entry["learning_rate"], entry["fit_id"]
        _require(isinstance(lr, float) and lr in grid, f"{key}: learning rate {lr!r} is not in the frozen grid {grid}")
        _require(entry["stage"] == SLOT_STAGE and entry["role"] == SLOT_ROLE,
                 f"{key}: the selection-seed full-train encoder is the selected S06 fit (stage {SLOT_STAGE}, role "
                 f"{SLOT_ROLE}), not stage {entry['stage']!r} with role {entry['role']!r}")
        _require(fid == lr_fit_id(SLOT_STAGE, cell, seed, lr),
                 f"{key}: {fid!r} is not the S06 fit of {cell} at seed {seed} and learning rate {lr:g}")
        if set(entry) == full:
            _require(all(is_sha256(entry[k]) for k in CHECKPOINT_FIELDS),
                     f"{key}: {list(CHECKPOINT_FIELDS)} must be lower-case SHA-256 values")
        out[key] = dict(entry)
    return out


def _authenticated(slots: Any) -> dict[str, dict[str, Any]] | None:
    """The slot mapping of a marker-bound :class:`BoundSelection` given as itself or as its :class:`BoundSlots`;
    ``None`` stays ``None``. Anything else (a plain mapping, or a selection built without the marker) is refused."""

    if slots is None:
        return None
    bound = slots._selection if isinstance(slots, BoundSlots) else slots
    _require(isinstance(bound, BoundSelection),
             f"the selection-seed slots are accepted only from read_bound_selection (a BoundSelection or its slots), "
             f"not from a {type(slots).__name__}: nothing authenticates a hand-built mapping")
    _require(bound.marker_bound, "this BoundSelection was not read through the Freeze 2 marker (read_bound_selection); "
                                 "it may check a fit (check_fit) but never resolves a slot")
    bound.verify_snapshot()
    return bound.block["slots"]


def resolve_slot(cell: str, seed: int, fit: str, *, slots: Any = None, finetune: Mapping[str, Any] | None = None,
                 study: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """``{"key", "fit_id", "stage", "role", "fold", "learning_rate"}`` of one slot. ``slots``, when given, must be the
    marker-bound selection :func:`read_bound_selection` returns (the :class:`BoundSelection` or its
    :class:`BoundSlots`); a plain mapping is refused for every slot. The selection-seed full slot of a factorial cell
    resolves only through it (re-checked by :func:`check_slots`) and is refused without it. Every other slot keeps
    :func:`formula_fit_id` (S07 ``full``, S08 ``crossfit``) and needs no selection."""

    fold = _fold(fit)
    key = slot_key(cell, seed, fit)
    given = _authenticated(slots)
    if is_selection_slot(cell, seed, fit, finetune=finetune, study=study):
        _require(given is not None,
                 f"{key}: the selection-seed full-train encoder of {cell} is the selected S06 fit and resolves only "
                 f"through the S06 selection slots the Freeze 2 inventory binds ({INVENTORY}); no "
                 f"{formula_fit_id(cell, seed, fit)} fit (the seed-17 trunk at the selection seed) is trained")
        entry = check_slots(given, finetune=finetune, study=study)[key]
        return {"key": key, "fit_id": entry["fit_id"], "stage": SLOT_STAGE, "role": SLOT_ROLE, "fold": None,
                "learning_rate": entry["learning_rate"]}
    stage, role = ("S07", "full") if fold is None else ("S08", "crossfit")
    return {"key": key, "fit_id": formula_fit_id(cell, seed, fit), "stage": stage, "role": role, "fold": fold,
            "learning_rate": None}


def resolve_fit_id(cell: str, seed: int, fit: str, *, slots: Any = None, finetune: Mapping[str, Any] | None = None,
                   study: Mapping[str, Any] | None = None) -> str:
    """The fit id of one slot (:func:`resolve_slot`; ``slots`` only from :func:`read_bound_selection`)."""

    return str(resolve_slot(cell, seed, fit, slots=slots, finetune=finetune, study=study)["fit_id"])


def _reparse(path: Path) -> bool:
    """A symbolic link, a junction or any other reparse point (``FILE_ATTRIBUTE_REPARSE_POINT`` on Windows), read
    without following it; a path that does not exist is not one."""

    try:
        info = os.lstat(path)
    except OSError:
        return False
    if stat.S_ISLNK(info.st_mode):
        return True
    return bool(getattr(info, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400))


def run_root_chain(run_root: str | os.PathLike[str]) -> Path:
    """The run root's absolute path, refused unless it is an existing directory reached through a regular chain
    (module docstring, "Run root"): no ``..`` component, neither the root nor any ancestor of its absolute path a
    symbolic link, junction or reparse point, the root resolving to itself, and no UNC or device-path drive
    (``\\\\server\\share``, ``\\\\?\\``, ``\\\\.\\``). Nothing is normalised into acceptance."""

    given = Path(run_root)
    _require(not str(given).startswith(("\\\\", "//")) and not given.drive.startswith(("\\\\", "//")),
             f"run root {given} is a UNC or device path; a run root is a local directory")
    absolute = given if given.is_absolute() else Path.cwd() / given
    _require(not absolute.drive.startswith(("\\\\", "//")), f"run root {given} is a UNC or device path; a run root "
                                                                "is a local directory")
    _require(".." not in absolute.parts, f"run root {given} is an alias ('..' in its path); it is never normalised")
    for path in (*reversed(absolute.parents), absolute):
        _require(not _reparse(path), f"run root {given}: {path} is a symbolic link, junction or reparse point; the "
                                     "root chain is never followed")
    _require(absolute.is_dir(), f"run root {given} does not exist or is not a directory")
    real = absolute.resolve()
    _require(os.path.normcase(str(real)) == os.path.normcase(str(absolute)),
             f"run root {given} resolves to {real}: an aliased root is refused")
    return absolute


def run_root_file(run_root: str | os.PathLike[str], rel: str, what: str) -> Path:
    """The regular file at ``rel`` inside the run root: the root chain is regular (:func:`run_root_chain`), ``rel``
    must pass stream 2's ``train.fit_spec.relative_path`` (relative, normalised POSIX, no drive, backslash, ``.`` or
    ``..``), no component on the way may be a symbolic link, junction or reparse point, and the resolved file must
    still lie inside the resolved run root."""

    from cxr_audit.train.fit_spec import SpecError, relative_path

    try:
        relative_path(rel, what)
    except SpecError as exc:
        raise SelectionError(str(exc)) from exc
    root = run_root_chain(run_root)
    path = root
    for part in PurePosixPath(rel).parts:
        path = path / part
        _require(not _reparse(path),
                 f"{rel}: {path.relative_to(root).as_posix()} is a link; {what} is read only as a regular file inside "
                 "the run root")
    _require(path.is_file(), f"{rel} is missing from the run root: {what} has not been delivered at its fixed path")
    base, real = root.resolve(), path.resolve()
    _require(real != base and real.is_relative_to(base), f"{rel} resolves outside the run root")
    return path


def _parse(data: bytes, where: str) -> Any:
    """Strict JSON: UTF-8, no duplicate key at any level, no non-finite number."""

    def pairs(items: list[tuple[str, Any]]) -> dict[str, Any]:
        keys = [k for k, _ in items]
        duplicated = sorted({k for k in keys if keys.count(k) > 1})
        _require(not duplicated, f"{where}: duplicate key(s) {duplicated}")
        return dict(items)

    def constant(name: str) -> Any:
        raise SelectionError(f"{where}: non-finite number {name}")

    try:
        return json.loads(data.decode("utf-8"), object_pairs_hook=pairs, parse_constant=constant)
    except SelectionError:
        raise
    except (UnicodeError, ValueError) as exc:
        raise SelectionError(f"{where} is not UTF-8 JSON ({exc})") from exc


def _selection(run_root: str | os.PathLike[str], finetune: Mapping[str, Any] | None,
               study: Mapping[str, Any] | None, run_id: str | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    """(:func:`selection_block`, the validated selection document)."""

    from cxr_audit.provenance.hashing import sha256_bytes
    from cxr_audit.train.fit_spec import SpecError, check_selection, safe_id

    ft = _finetune(finetune)
    data = run_root_file(run_root, SELECTION_PATH, "the S06 selection").read_bytes()
    doc = _parse(data, SELECTION_PATH)
    try:
        digest = check_selection(doc, ft)
        run = safe_id(doc.get("run_id"), f"{SELECTION_PATH} run_id")
    except SpecError as exc:
        raise SelectionError(f"{SELECTION_PATH}: {exc}") from exc
    _require(doc.get("stage") == SLOT_STAGE, f"{SELECTION_PATH} is not an S06 selection (stage {doc.get('stage')!r})")
    identity = doc.get("identity")
    spec = identity.get("spec") if isinstance(identity, Mapping) else None
    _require(isinstance(spec, Mapping) and spec.get("run_id") == run,
             f"{SELECTION_PATH}: the selection's execution identity does not name its own run {run!r}")
    _require(run_id is None or run == run_id, f"{SELECTION_PATH} belongs to run {run!r}, not to run {run_id!r}")
    cells = factorial_cells(study)
    _require(set(doc["cells"]) == set(cells), f"{SELECTION_PATH}: its cells differ from study_v4.yaml {list(cells)}")
    seed = selection_seed(ft)
    slots = {slot_key(c, seed, "full"): {"fit_id": doc["cells"][c]["fit_id"], "stage": SLOT_STAGE, "role": SLOT_ROLE,
                                         "learning_rate": doc["cells"][c]["selected_learning_rate"]} for c in cells}
    block = {"path": SELECTION_PATH, "sha256": sha256_bytes(data), "selection_sha256": digest, "run_id": run,
             "slots": check_slots(slots, finetune=ft, study=study)}
    return block, doc


def selection_block(run_root: str | os.PathLike[str], *, finetune: Mapping[str, Any] | None = None,
                    study: Mapping[str, Any] | None = None, run_id: str | None = None) -> dict[str, Any]:
    """The delivered S06 selection as the Freeze 2 inventory binds it (module docstring, "Delivery"):
    ``{"path": SELECTION_PATH, "sha256": <bytes SHA-256>, "selection_sha256": <canonical digest>, "run_id": <S06 run>,
    "slots": {"<cell>/s<seed>/full": {"fit_id", "stage": "S06", "role": "lr_select", "learning_rate"}}}``, one slot
    per factorial cell. ``run_id``, when given, must be the selection's run. JSON-serialisable.

    It holds no record or weight hash of a delivered checkpoint: the S10 writer adds ``fit_record_sha256`` and
    ``checkpoint_sha256`` from the verified fit folders (:func:`inventory_block`) before the inventory is bound."""

    return _selection(run_root, finetune, study, run_id)[0]


def inventory_block(block: Mapping[str, Any], hashes: Mapping[str, Mapping[str, str]], *,
                    finetune: Mapping[str, Any] | None = None, study: Mapping[str, Any] | None = None
                    ) -> dict[str, Any]:
    """``block`` (:func:`selection_block`) with each slot completed by the S10-verified hashes of its fit,
    ``hashes[fit_id] = {"fit_record_sha256": ..., "checkpoint_sha256": ...}``, for exactly the selected fits: the
    value of :data:`INVENTORY_FIELD` in :data:`INVENTORY`."""

    _require(isinstance(block, Mapping) and set(block) == set(BLOCK_FIELDS),
             f"a selection block holds exactly {list(BLOCK_FIELDS)}")
    slots = check_slots(block["slots"], finetune=finetune, study=study)
    fits = {entry["fit_id"] for entry in slots.values()}
    _require(isinstance(hashes, Mapping) and set(hashes) == fits
             and all(isinstance(h, Mapping) and set(h) == set(CHECKPOINT_FIELDS) for h in hashes.values()),
             f"the checkpoint hashes must give exactly {list(CHECKPOINT_FIELDS)} for exactly the selected fits "
             f"{sorted(fits)}")
    completed = {key: {**{f: entry[f] for f in IDENTITY_FIELDS},
                       **{f: hashes[entry["fit_id"]][f] for f in CHECKPOINT_FIELDS}} for key, entry in slots.items()}
    return {**{k: block[k] for k in BLOCK_FIELDS if k != "slots"},
            "slots": check_slots(completed, finetune=finetune, study=study, require_hashes=True)}


_MARKER_BOUND = object()        # set only by read_bound_selection: the selection the Freeze 2 marker binds
_MARKER_DIGESTS: set[str] = set()   # snapshot digests read_bound_selection produced (defence in depth, review M1)


def _thaw(value: Any) -> Any:
    """Plain JSON containers rebuilt recursively (dictionaries and lists), so nothing is shared with ``value``."""

    if isinstance(value, Mapping):
        return {str(k): _thaw(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_thaw(v) for v in value]
    return value


def _frozen(value: Any) -> Any:
    """A recursively read-only copy of plain JSON content: mappings become ``MappingProxyType`` over new dictionaries
    and lists become tuples."""

    if isinstance(value, Mapping):
        return MappingProxyType({k: _frozen(v) for k, v in value.items()})
    if isinstance(value, list):
        return tuple(_frozen(v) for v in value)
    return value


def _content_sha256(block: Any, cells: Any) -> str:
    from cxr_audit.provenance.hashing import sha256_json

    return sha256_json({"block": _thaw(block), "cells": _thaw(cells)})


@dataclass(frozen=True)
class BoundSelection:
    """A verified selection binding. Only the one :func:`read_bound_selection` returns is *marker-bound*
    (:attr:`marker_bound`) and resolves the selection-seed slot (:func:`resolve_slot`). The S10 writer may build one
    from its own verified block and the selection's cells, ``BoundSelection(block, cells)``, to run :meth:`check_fit`
    before its marker exists; that one never resolves a slot. The marker token is no constructor argument: it is set
    after construction by :func:`read_bound_selection` only, so ``dataclasses.replace`` or ``copy.replace`` builds an
    unbound object; ``copy``/``deepcopy`` return the object itself, and pickling is refused."""

    block: Mapping[str, Any]             # the inventory's selection block, slots with the S10 hashes
    cells: Mapping[str, Mapping[str, Any]]   # the delivered selection's per-cell entries (record and weights hashes)
    _bound: object = field(default=None, init=False, repr=False, compare=False)
    _sha256: str = field(default="", init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        """Snapshot the inputs (module docstring, "Readers"; Codex source review S2): read-only mappings and tuples
        rebuilt from them, so neither this object nor the caller's dictionaries can change the binding later, and the
        snapshot's content digest for :meth:`verify_snapshot`."""

        block, cells = _thaw(self.block), _thaw(self.cells)
        object.__setattr__(self, "block", _frozen(block))
        object.__setattr__(self, "cells", _frozen(cells))
        object.__setattr__(self, "_sha256", _content_sha256(block, cells))

    @property
    def marker_bound(self) -> bool:
        """Read through the Freeze 2 marker by :func:`read_bound_selection`: its token, and a snapshot digest that
        function produced."""

        return self._bound is _MARKER_BOUND and self._sha256 in _MARKER_DIGESTS

    def __copy__(self) -> BoundSelection:
        return self

    def __deepcopy__(self, memo: Any) -> BoundSelection:
        return self

    def __reduce__(self) -> Any:
        raise SelectionError("a bound selection is not serializable: read it again with read_bound_selection")

    def __reduce_ex__(self, protocol: Any) -> Any:
        return self.__reduce__()

    def verify_snapshot(self) -> None:
        """The content is still the snapshot taken at construction (a cheap digest re-check)."""

        _require(isinstance(self.block, MappingProxyType) and isinstance(self.cells, MappingProxyType)
                 and _content_sha256(self.block, self.cells) == self._sha256,
                 "the bound selection's content changed after it was verified; it is never used")

    @property
    def slots(self) -> BoundSlots:
        """The slot mapping, read-only (:class:`BoundSlots`)."""

        return BoundSlots(self)

    def check_fit(self, cell: str, seed: int, record: Mapping[str, Any], weights_sha256: str,
                  record_file_sha256: str) -> None:
        """The loaded selection-seed fit is the one the selection selected and Freeze 2 froze: its record belongs to
        the selection's run and is the record S06 consumed (canonical-JSON hash ``record_sha256``), its weights digest
        is the selected weights hash and the inventory's ``checkpoint_sha256``, and its ``fit_record.json`` bytes hash
        to the inventory's ``fit_record_sha256``."""

        from cxr_audit.provenance.hashing import sha256_json

        self.verify_snapshot()
        entry, chosen = self.block["slots"][slot_key(cell, seed, "full")], self.cells[cell]
        where = f"checkpoints/{entry['fit_id']}"
        _require(record.get("run_id") == self.block["run_id"],
                 f"{where}: the fit belongs to run {record.get('run_id')!r}, not to the S06 selection's run "
                 f"{self.block['run_id']!r}")
        _require(sha256_json(record) == chosen["record_sha256"],
                 f"{where}/fit_record.json is not the record the S06 selection consumed (record_sha256)")
        _require(weights_sha256 == chosen["selected_weights_sha256"] == entry["checkpoint_sha256"],
                 f"{where}: the weights digest differs from the selected weights the S06 selection and the Freeze 2 "
                 "inventory bind")
        _require(record_file_sha256 == entry["fit_record_sha256"],
                 f"{where}/fit_record.json differs from the fit_record_sha256 the Freeze 2 inventory binds")

    def check_planned_fit(self, fit_id: str, record: Mapping[str, Any]) -> None:
        """A factorial S07/S08 fit was planned from this selection (``bind_selection`` and
        ``selected_learning_rates`` at planning time): its record's and its spec's ``run_id`` are the selection's run,
        its spec's ``lr_selection_sha256`` is the selection's canonical digest, and its record's and spec's
        ``learning_rate`` are the rate the selection selected for its cell (``record.cell_id``, which the caller has
        checked against the requested cell; stream 2 adapter review H1). A self-consistent selection of another run,
        bound by the marker, therefore lends no rate to this run's fits, and a spec with the right digest at another
        rate is refused."""

        self.verify_snapshot()
        where = f"checkpoints/{fit_id}"
        spec = record.get("spec") if isinstance(record, Mapping) else None
        _require(isinstance(spec, Mapping), f"{where}/fit_record.json carries no planned spec")
        run = self.block["run_id"]
        _require(record.get("run_id") == run and spec.get("run_id") == run,
                 f"{where}: the fit belongs to run {record.get('run_id')!r} (spec {spec.get('run_id')!r}), not to the "
                 f"S06 selection's run {run!r} that Freeze 2 binds")
        _require(spec.get("lr_selection_sha256") == self.block["selection_sha256"],
                 f"{where}: its spec binds the S06 selection {spec.get('lr_selection_sha256')!r}, not the one Freeze 2 "
                 f"binds ({self.block['selection_sha256']})")
        cell = record.get("cell_id")
        _require(isinstance(cell, str) and cell in self.cells,
                 f"{where}: {cell!r} is not a factorial cell the S06 selection selected a rate for")
        rate = self.cells[cell]["selected_learning_rate"]
        rates = (record.get("learning_rate"), spec.get("learning_rate"))
        _require(all(isinstance(v, float) and v == rate for v in rates),
                 f"{where}: learning rate {rates[0]!r} (spec {rates[1]!r}) is not the rate the S06 selection selected "
                 f"for {cell} ({rate!r})")


class BoundSlots(Mapping[str, dict[str, Any]]):
    """The read-only slot mapping of a :class:`BoundSelection` (each value a copy): what :func:`bound_slots` returns
    and :func:`resolve_slot` accepts beside the selection itself, only when that selection is marker-bound."""

    __slots__ = ("_selection",)

    def __init__(self, selection: BoundSelection) -> None:
        _require(isinstance(selection, BoundSelection), "BoundSlots wrap a BoundSelection")
        object.__setattr__(self, "_selection", selection)

    def __setattr__(self, name: str, value: Any) -> None:
        raise SelectionError("BoundSlots are read-only: their selection is never reassigned")

    def __delattr__(self, name: str) -> None:
        raise SelectionError("BoundSlots are read-only: their selection is never removed")

    def __getitem__(self, key: str) -> dict[str, Any]:
        return dict(self._selection.block["slots"][key])

    def __iter__(self) -> Any:
        return iter(self._selection.block["slots"])

    def __len__(self) -> int:
        return len(self._selection.block["slots"])

    def __repr__(self) -> str:
        return f"BoundSlots({_thaw(self._selection.block['slots'])!r})"


def primary_pretrain_seed(backbone: Any, *, pretraining: Mapping[str, Any] | None = None) -> int:
    """The seed of the CheXpert-pretrained trunk every factorial W2 (S07) and S08 fit starts from: the one run of
    ``configs/v4/pretraining.yaml`` ``runs`` with role ``primary`` for ``backbone`` (S05a; 17 today, which
    ``train/finetune.py`` and ``train/crossfit.py`` plan). W2b's trunks have role ``pretraining_variance_sensitivity``.
    ``pretraining`` replaces this checkout's configuration for a caller that reads its own copy."""

    from cxr_audit.config import load_v4

    cfg = load_v4("pretraining") if pretraining is None else pretraining
    runs = cfg.get("runs") if isinstance(cfg, Mapping) else None
    seeds = [r.get("seed") for r in (runs if isinstance(runs, list) else [])
             if isinstance(r, Mapping) and r.get("backbone") == backbone and r.get("role") == "primary"]
    _require(len(seeds) == 1 and type(seeds[0]) is int,
             f"configs/v4/pretraining.yaml runs must give exactly one primary trunk seed for {backbone!r}, not {seeds}")
    return int(seeds[0])


def check_primary_trunk(fit_id: str, record: Mapping[str, Any], *,
                        pretraining: Mapping[str, Any] | None = None) -> None:
    """A factorial W2 (S07) or S08 fit read through a slot starts from the primary trunk of its backbone: its spec's
    ``pretrain_seed`` is :func:`primary_pretrain_seed` of ``record.backbone`` (which the caller has checked against the
    cell). A W2b sensitivity fit (another pretraining seed) is never a slot's encoder (module docstring, "Pretraining
    seed"; stream 2 adapter review H2). The trunk's ``init`` key and path are checked at planning
    (``train.fit_spec.validate_spec_item``), not here: the fixtures carry no ``init``."""

    where = f"checkpoints/{fit_id}"
    spec = record.get("spec") if isinstance(record, Mapping) else None
    _require(isinstance(spec, Mapping), f"{where}/fit_record.json carries no planned spec")
    backbone = record.get("backbone")
    primary, seed = primary_pretrain_seed(backbone, pretraining=pretraining), spec.get("pretrain_seed")
    _require(type(seed) is int and seed == primary,
             f"{where}: its spec starts from pretraining seed {seed!r}, not from the primary {backbone} trunk (seed "
             f"{primary}); a W2b pretraining-sensitivity fit is not a slot's encoder")


def check_reference_trunk(fit_id: str, record: Mapping[str, Any]) -> None:
    """A reference-cell fit (``rn50_gap_v3ref``: ImageNet-only, decision 22) carries no CheXpert pretraining seed: its
    spec's ``pretrain_seed`` is ``None``, as ``train.fit_spec.validate_spec_item`` requires at planning."""

    where = f"checkpoints/{fit_id}"
    spec = record.get("spec") if isinstance(record, Mapping) else None
    _require(isinstance(spec, Mapping), f"{where}/fit_record.json carries no planned spec")
    _require(spec.get("pretrain_seed") is None,
             f"{where}: its spec names pretraining seed {spec.get('pretrain_seed')!r}, but a reference cell starts "
             "from ImageNet weights and has no CheXpert pretraining seed")


def read_bound_selection(run_root: str | os.PathLike[str], *, finetune: Mapping[str, Any] | None = None,
                         study: Mapping[str, Any] | None = None) -> BoundSelection:
    """The selection binding of Freeze 2, verified before any slot is used (module docstring, "Readers"):
    ``FROZEN_ENCODERS.json`` validates and links to its predecessor (``provenance.gating.read_marker``, read-only);
    its ``checkpoints[INVENTORY]`` is the SHA-256 of the inventory's bytes; the inventory's :data:`INVENTORY_FIELD`
    holds exactly :data:`BLOCK_FIELDS`; its path, bytes hash, digest and run equal those of the delivered selection
    (:func:`selection_block`, read again now); its slots pass :func:`check_slots` with the S10 hashes and name exactly
    the selected fits; each selected fit's checkpoint hash is the same in the marker, the inventory and the selection;
    the marker freezes no ``S06-`` key other than a selected fit (a non-selected grid rate, an off-grid rate or another
    seed alike) and lists no ``S07-<cell>-s<seed>`` alias of a selection-seed slot. The result is marker-bound: the
    one selection :func:`resolve_slot` accepts. Imports torch (module docstring, "Dependency")."""

    from cxr_audit.provenance import gating
    from cxr_audit.provenance.hashing import sha256_bytes

    ft = _finetune(finetune)
    root = Path(run_root)
    run_root_chain(root)                       # the root chain first, before the marker is read (review m3)
    marker = gating.read_marker(root, gating.FROZEN_ENCODERS)
    bound = marker.checkpoints.get(INVENTORY)
    _require(bound is not None, f"{gating.FROZEN_ENCODERS} binds no {INVENTORY}: the selection-seed slots are read "
                                "only from the inventory the Freeze 2 marker binds")
    data = run_root_file(root, INVENTORY, "the Freeze 2 encoder inventory").read_bytes()
    _require(sha256_bytes(data) == bound, f"{INVENTORY} is not the inventory {gating.FROZEN_ENCODERS} binds (the "
                                          "inventory-to-marker binding is altered)")
    inventory = _parse(data, INVENTORY)
    block = inventory.get(INVENTORY_FIELD) if isinstance(inventory, Mapping) else None
    _require(isinstance(block, Mapping) and set(block) == set(BLOCK_FIELDS),
             f"{INVENTORY}: the field {INVENTORY_FIELD!r} must hold exactly {list(BLOCK_FIELDS)}")
    fresh, doc = _selection(root, ft, study)
    changed = [k for k in BLOCK_FIELDS if k != "slots" and block[k] != fresh[k]]
    _require(not changed, f"{INVENTORY}: the bound {', '.join(changed)} differ from the delivered {SELECTION_PATH} "
                          "(the selection or its digest changed after Freeze 2, or another selection or run is bound)")
    slots = check_slots(block["slots"], finetune=ft, study=study, require_hashes=True)
    seed = selection_seed(ft)
    cells = factorial_cells(study)
    for cell in cells:
        key = slot_key(cell, seed, "full")
        entry, selected = slots[key], fresh["slots"][key]
        _require({f: entry[f] for f in IDENTITY_FIELDS} == selected,
                 f"{key}: the inventory maps the slot to {entry['fit_id']}, but the S06 selection selected "
                 f"{selected['fit_id']}")
        frozen = marker.checkpoints.get(entry["fit_id"])
        selected_weights = doc["cells"][cell]["selected_weights_sha256"]
        _require(frozen is not None and frozen == entry["checkpoint_sha256"] == selected_weights,
                 f"{key}: the checkpoint hash of {entry['fit_id']} differs between {gating.FROZEN_ENCODERS} "
                 f"({frozen}), the inventory and the S06 selection's selected weights")
    chosen = {entry["fit_id"] for entry in slots.values()}
    unselected = sorted(f for f in marker.checkpoints if f.startswith(f"{SLOT_STAGE}-") and f not in chosen)
    _require(not unselected, f"{gating.FROZEN_ENCODERS} freezes S06 fits the selection did not select: {unselected}")
    aliases = sorted(f for f in (formula_fit_id(c, seed, "full") for c in cells) if f in marker.checkpoints)
    _require(not aliases, f"{gating.FROZEN_ENCODERS} lists {aliases}: no S07 fit from the seed-17 trunk at the "
                          f"selection seed (S07-<cell>-s{seed}) is trained for a factorial cell, and no alias "
                          "stands in for the selected S06 fit")
    result = BoundSelection({**{k: block[k] for k in BLOCK_FIELDS if k != "slots"}, "slots": slots},
                            {c: dict(doc["cells"][c]) for c in cells})
    object.__setattr__(result, "_bound", _MARKER_BOUND)                    # set here only, never by a constructor
    _MARKER_DIGESTS.add(result._sha256)
    return result


def bound_slots(run_root: str | os.PathLike[str], *, finetune: Mapping[str, Any] | None = None,
                study: Mapping[str, Any] | None = None) -> BoundSlots:
    """The read-only slot mapping of the marker-bound selection (:func:`read_bound_selection`), which
    :func:`resolve_fit_id` accepts."""

    return read_bound_selection(run_root, finetune=finetune, study=study).slots
