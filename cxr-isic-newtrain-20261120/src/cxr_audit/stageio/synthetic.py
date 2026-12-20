"""A complete synthetic run root for the S11-S17 end-to-end integration run (synthetic data only; never evidence).

What :func:`build_synthetic_run` writes under the run root (the outputs of S01-S10 that S11-S17 read):

* ``contracts/``: B, Y, allocations, the native reference geometry and both manifests of a ``SYNTHETIC_FIXTURE``
  build to the S01 contract v2 (only the ten box-geometry features carry values, normalised by each image's own
  native width and height; every other registry feature is ``UNSUPPORTED``);
* ``canvases/padchest_gr/<partition>/``: the S02 local cache format (:mod:`cxr_audit.stageio.inputs`) of nonsquare,
  odd-sized native grey images (uint8 noise with one bright rectangle per positive study; widths and heights odd and
  unequal, so every row has its own letterbox) passed through the locked ``data.canvas.to_canvas`` (float32 in
  [0, 1], per-row scales and padding);
* ``canvases/padchest_gr/etm/<partition>/`` for train, ``validation_select`` and test: the same images under the
  §10.1 ETM renderer (``extract.etm_passes.etm_canvas``: long side 480 on a zero-padded 512 canvas);
* ``checkpoints/<fit_id>/``: stream 2's native completed fit folders (:func:`write_fit`: ``best_weights.pt`` written
  by stream 2's own ``train.checkpoint.save_weights``, its sidecar and a ``cxr_audit.fit_record/1`` record that also
  carries ``synthetic_fixture``) of tiny encoders of each cell (a 32-pixel patch convolution, so the last map is
  16 x 16, and the cell's real head class, so ``dim A`` matches the cell), whose core head is a ridge fit on that
  encoder's own training rows (all of train, or train minus its held-out fold), so cross-fitting is exercised for real.
  The selection-seed full-train encoder of a factorial cell is the selected S06 fit ``S06-<cell>-s17-lr<x>`` (stage
  ``S06``, role ``lr_select``; :mod:`cxr_audit.stageio.selection`), written for all four factorial cells as S06
  selects for each, at the declared fixture rates :data:`FIXTURE_SELECTED_LR` (never a selection result); no
  ``S07-<cell>-s17`` fit (the seed-17 trunk at the selection seed) of a factorial cell is written, and no W2b
  pretraining-sensitivity fit either. The ``rn50_gap_v3ref`` full-train fit and the other seeds stay S07;
* ``S06/lr_selection.json`` (:func:`selection_document`): a ``cxr_audit.lr_selection/1`` document that passes stream
  2's ``check_selection`` and names those selected fits by the canonical-JSON hashes of their written records and
  their weights digests; the eight non-selected grid fits are not written, and their record hashes are hashes of
  declared ``synthetic_fixture`` placeholders;
* ``freeze/encoders_inventory.json``: only the ``selection`` field of the S10 encoder inventory
  (``selection.inventory_block``), bound in ``FROZEN_ENCODERS.json`` under its own path;
* ``PROTOCOL_TAG.json`` and ``FROZEN_ENCODERS.json`` (synthetic tag commit and OSF id), and, written last,
  ``SYNTHETIC_RUN.json`` (:func:`write_marker`): the schema, the fixture seed, the cells and seeds, how Freeze 2 is
  written (``freeze2``: :data:`FREEZE2_FIXTURE`, or :data:`FREEZE2_DEFERRED` for a pre-S10 run root that the S10
  writer freezes, ``build_synthetic_run(freeze2=False)``), the SHA-256 of every input file it wrote
  (:func:`fixture_files`) and of the markers it wrote, under ``heads_frozen`` a complete
  ``cxr_audit.heads_frozen/1`` document (:func:`heads_frozen_document`: :data:`HEAD_DEFINITIONS`, core first, the
  auxiliary head with its category and the D38 exclusion mapping derived from it), and under
  ``source_category_labels`` the fixture's category-to-finding-label relationship (:data:`CATEGORY_LABELS`; request
  1521 item 1: real runs need stream 1's hash-bound S01 relationship instead).

Synthetic mode is explicit (:func:`allow_synthetic`; stream-2 review of 435d1c6, finding 1, and Codex finding 4): it
needs ``CXR_AUDIT_ALLOW_SYNTHETIC=1`` **and** a marker that :func:`verify_marker` accepts, and either half alone is
refused. In synthetic mode every reader takes fixtures only, and every freeze records the mode. A pre-S10 run root
(``freeze2`` deferred) is verified before Freeze 2 with ``before_freeze2=True`` (``FROZEN_ENCODERS.json`` must then be
absent, and the inventory too, unless an interrupted S10 freeze left it: the S10 writer resumes only from a
byte-identical recomputation, ``stageio.checkpoints.freeze_encoders``) and, once S10 has frozen it, with the default,
which checks the S10-written marker against the fixture.
"""

from __future__ import annotations

import hashlib
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from cxr_audit.stageio.layout import FOLDS, Layout, read_json, write_json

SYNTHETIC_ARCH = "tiny_patch32_conv"
MARKER = "SYNTHETIC_RUN.json"
MARKER_SCHEMA = "cxr_audit.synthetic_run/1"
ENV = "CXR_AUDIT_ALLOW_SYNTHETIC"
FIXTURE_GLOBS = ("contracts/*.manifest.json", "canvases/**/identity.json", "canvases/**/manifest.json",
                 "checkpoints/*/fit_record.json", "S06/lr_selection.json")
FREEZE2_INVENTORY = "freeze/encoders_inventory.json"     # stageio.selection.INVENTORY: written with Freeze 2
FREEZE2_FIXTURE = "fixture"                              # the fixture wrote FROZEN_ENCODERS.json and its inventory
FREEZE2_DEFERRED = "deferred"                            # a pre-S10 fixture: the S10 writer writes both later
# Declared fixture rates of the selected S06 fits (values of the frozen grid), never the outcome of a selection.
FIXTURE_SELECTED_LR = {"cnxt_grid": 1.0e-4, "cnxt_gap": 3.0e-5, "rn50_grid": 3.0e-4, "rn50_gap": 1.0e-4}
FIXTURE_WAVE = "synthetic-wave"
FIXTURE_MARKERS = ("PROTOCOL_TAG.json", "FROZEN_ENCODERS.json")     # FROZEN_ENCODERS.json only when FREEZE2_FIXTURE
CANVAS = 512
NATIVE_SIDE = (301, 701)                          # odd native widths and heights in this range, never square
ETM_PARTITIONS = ("train", "validation_select", "test")
HEADS = ("Y_pcgr_core", "Y_aux_effusion")
HEAD_DEFINITIONS = (                              # positive_train_studies is added by heads_frozen_document
    {"id": "Y_pcgr_core", "kind": "core", "source_category": None, "reference_feature": "opacity_core"},
    {"id": "Y_aux_effusion", "kind": "auxiliary", "source_category": "pleural effusion",
     "antecedent_exclusions": {"assertions": ["pleural_effusion"], "location_features": []}},
)
HEADS_KEY = "heads_frozen"
CATEGORY_LABELS_KEY = "source_category_labels"
CATEGORY_LABELS = {"pleural effusion": ["pleural effusion"]}     # the synthetic category's source finding labels
PATIENTS = {"train": 110, "validation_select": 40, "validation_gate": 40, "test": 60}
POSITIVE_RATE = 0.4
BOX_EVIDENCE = "E3_BOX_GEOMETRY"


def fixture_files(root: Path, *, freeze2: str = FREEZE2_FIXTURE) -> list[str]:
    """The input files of a run root that a synthetic fixture binds: the S01 manifests, every canvas cache identity
    and manifest, every fit record and the delivered S06 selection, and the Freeze 2 inventory when the fixture wrote
    Freeze 2 itself (``freeze2`` :data:`FREEZE2_FIXTURE`)."""

    globs = (*FIXTURE_GLOBS, FREEZE2_INVENTORY) if freeze2 == FREEZE2_FIXTURE else FIXTURE_GLOBS
    return sorted({p.relative_to(root).as_posix() for g in globs for p in Path(root).glob(g) if p.is_file()})


def fixture_markers(freeze2: str) -> tuple[str, ...]:
    """The freeze markers a fixture writes and binds: ``PROTOCOL_TAG.json``, and ``FROZEN_ENCODERS.json`` unless
    Freeze 2 is deferred to the S10 writer."""

    return FIXTURE_MARKERS if freeze2 == FREEZE2_FIXTURE else FIXTURE_MARKERS[:1]


def allow_synthetic(layout: Layout, *, before_freeze2: bool = False) -> bool:
    """Synthetic mode: ``CXR_AUDIT_ALLOW_SYNTHETIC=1`` **and** the verified marker (:func:`verify_marker`, with
    ``before_freeze2`` for S10 before it writes Freeze 2). A marker without the switch is refused (a real run root
    never holds one), and so is the switch without a valid marker (a stray or empty ``SYNTHETIC_RUN.json`` never makes
    a run root synthetic)."""

    from cxr_audit.stageio.contract import ContractError

    marker = layout.root / MARKER
    if os.environ.get(ENV) != "1":
        if marker.exists() or marker.is_symlink():
            raise ContractError(f"{MARKER} is in the run root but {ENV}=1 is not set: a real run root never holds a "
                                "synthetic marker, and synthetic mode is never implied")
        return False
    if not marker.is_file() or marker.is_symlink():
        raise ContractError(f"{ENV}=1 but the run root holds no {MARKER}: a real run root is never read in synthetic "
                            "mode")
    verify_marker(layout, before_freeze2=before_freeze2)
    return True


def verify_marker(layout: Layout, *, before_freeze2: bool = False) -> dict[str, Any]:
    """The marker :func:`write_marker` wrote for exactly the fixtures in the run root: its schema, ``synthetic: true``,
    an integer fixture seed and its ``freeze2`` mode; the SHA-256 of every input file (:func:`fixture_files`; none
    missing, none extra) and of the freeze markers it wrote (:func:`fixture_markers`); Freeze 2 as that mode says
    (:func:`_verify_freeze2`); every manifest a fixture status and every fit record a synthetic one; and its
    cells and seeds exactly those of its S07 full-train fits plus its selected S06 fits (the selection-seed full slots
    of its factorial cells, each an S06 ``lr_select`` fit) and exactly those of its S08 cross-fits. S06 fits of the
    other factorial cells at the selection seed are allowed (S06 selects for every factorial cell), no other."""

    from cxr_audit.provenance.hashing import is_sha256, sha256_file
    from cxr_audit.stageio import selection
    from cxr_audit.stageio.contract import (
        SYNTHETIC_FOLDS,
        SYNTHETIC_STATUS,
        ContractError,
    )
    from cxr_audit.stageio.inputs import SYNTHETIC_FIT

    data = read_json(layout.root / MARKER)
    if not isinstance(data, dict) or data.get("schema") != MARKER_SCHEMA or data.get("synthetic") is not True \
            or type(data.get("seed")) is not int or data.get("freeze2") not in (FREEZE2_FIXTURE, FREEZE2_DEFERRED):
        raise ContractError(f"{MARKER} is not a marker written by build_synthetic_run (schema, synthetic, seed, "
                            "freeze2)")
    mode, markers = data["freeze2"], fixture_markers(data["freeze2"])
    listed, present = data.get("fixtures"), fixture_files(layout.root, freeze2=mode)
    if not isinstance(listed, dict) or sorted(set(listed) - set(markers)) != present or not set(markers) <= set(listed):
        raise ContractError(f"{MARKER}: the run root holds input files the synthetic fixture did not write, or lacks "
                            "some it wrote")
    for rel, digest in sorted(listed.items()):
        path = layout.root / rel
        if not is_sha256(digest) or path.is_symlink() or not path.is_file() or sha256_file(path) != digest:
            raise ContractError(f"{MARKER}: {rel} differs from the file the synthetic fixture wrote")
    full, crossfit, selected, weights = set(), set(), set(), {}
    for rel in present:
        doc = read_json(layout.root / rel)
        if rel.startswith("checkpoints/"):
            if not isinstance(doc, dict) or SYNTHETIC_FIT not in doc:
                raise ContractError(f"{MARKER}: {rel} is not a synthetic fit record")
            slot, stage = (doc.get("cell_id"), doc.get("seed")), doc.get("stage")
            weights[doc.get("fit_id")] = (doc.get("outputs") or {}).get("selected_weights")
            if stage == "S07":
                full.add(slot)
            elif stage == "S08":
                crossfit.add(slot)
            elif (stage, doc.get("role")) == (selection.SLOT_STAGE, selection.SLOT_ROLE):
                selected.add(slot)
        elif rel.endswith("manifest.json") and (not isinstance(doc, dict)
                                                or doc.get("status") not in (SYNTHETIC_STATUS, SYNTHETIC_FOLDS)):
            raise ContractError(f"{MARKER}: {rel} is not a synthetic fixture manifest")
    cells, seeds = data.get("cells"), data.get("seeds")
    if not isinstance(cells, list) or not isinstance(seeds, list):
        raise ContractError(f"{MARKER}: its cells and seeds differ from those of the fixture's full-train fits")
    scope = {(c, s) for c in cells for s in seeds}
    slots = {(c, s) for c, s in scope if selection.is_selection_slot(c, s, "full")}
    sel_seed = selection.selection_seed()
    if full != scope - slots or crossfit != scope or not slots <= selected \
            or not selected <= {(c, sel_seed) for c in selection.factorial_cells()}:
        raise ContractError(f"{MARKER}: its cells and seeds differ from those of the fixture's full-train fits")
    if mode == FREEZE2_DEFERRED:
        _verify_freeze2(layout, weights, before_freeze2=before_freeze2)
    elif before_freeze2:
        raise ContractError(f"{MARKER}: this fixture wrote Freeze 2 itself, so it cannot be verified as a pre-S10 run "
                            "root")
    return data


def _verify_freeze2(layout: Layout, weights: Mapping[str, Any], *, before_freeze2: bool) -> None:
    """Freeze 2 of a pre-S10 fixture (``freeze2`` :data:`FREEZE2_DEFERRED`). Before Freeze 2 (``before_freeze2``):
    ``FROZEN_ENCODERS.json`` does not exist, and the inventory either does not exist or is the one regular file an
    interrupted S10 freeze left between the inventory and the marker (power cuts; ADR-0004 decision 36). That one state
    is allowed so the freeze can resume; it is not trusted here: ``stageio.checkpoints.freeze_encoders`` resumes only
    when the leftover equals its fresh recomputation byte for byte, refuses otherwise and never overwrites it. (The
    temporary files of the atomic writers are not Freeze 2 files: a resume overwrites them.) After it: the marker the
    S10 writer wrote
    (``stageio.checkpoints.freeze_encoders``) validates and links to the fixture-bound ``PROTOCOL_TAG.json``
    (``provenance.gating.read_marker``, read-only); it binds the inventory's bytes under the inventory's path; the
    inventory names that marker and records a synthetic freeze; and the marker freezes exactly the fixture's fits,
    each at the weights digest of its fixture-bound fit record. The selection binding itself is checked by the
    readers (``stageio.selection.read_bound_selection``)."""

    from cxr_audit.provenance import gating
    from cxr_audit.provenance.hashing import sha256_file
    from cxr_audit.stageio.contract import ContractError

    root = layout.root
    present = [n for n in (gating.FROZEN_ENCODERS, FREEZE2_INVENTORY) if (root / n).exists() or (root / n).is_symlink()]
    if before_freeze2:
        inventory = root / FREEZE2_INVENTORY
        leftover = present == [FREEZE2_INVENTORY] and inventory.is_file() and not inventory.is_symlink()
        if present and not leftover:
            raise ContractError(f"{MARKER}: {present} already exist; a pre-S10 run root holds no Freeze 2 files except "
                                f"the {FREEZE2_INVENTORY} an interrupted S10 freeze left (a regular file, with no "
                                f"{gating.FROZEN_ENCODERS})")
        return
    try:
        marker = gating.read_marker(root, gating.FROZEN_ENCODERS)
    except gating.PartitionAccessError as exc:
        raise ContractError(f"{MARKER}: Freeze 2 of this pre-S10 fixture is not written or invalid ({exc}); before "
                            "S10 the run root is verified with before_freeze2=True") from None
    inventory = root / FREEZE2_INVENTORY
    if inventory.is_symlink() or not inventory.is_file() \
            or marker.checkpoints.get(FREEZE2_INVENTORY) != sha256_file(inventory):
        raise ContractError(f"{MARKER}: {gating.FROZEN_ENCODERS} does not bind the unchanged {FREEZE2_INVENTORY}")
    doc = read_json(inventory)
    if not isinstance(doc, dict) or doc.get("marker") != gating.FROZEN_ENCODERS or doc.get("synthetic") is not True:
        raise ContractError(f"{MARKER}: {FREEZE2_INVENTORY} is not the inventory of a synthetic Freeze 2")
    frozen = {k: v for k, v in marker.checkpoints.items() if k != FREEZE2_INVENTORY}
    if frozen != dict(weights):
        raise ContractError(f"{MARKER}: {gating.FROZEN_ENCODERS} must freeze exactly the fixture's fits at the weights "
                            "of their fixture-bound records")


def fixture_fit_id(cell: str, seed: int, fit: str) -> str:
    """The fit id the fixture writes for one slot: the selected S06 fit at :data:`FIXTURE_SELECTED_LR` for the
    selection-seed full slot of a factorial cell, else ``selection.formula_fit_id`` (S07, S08)."""

    from cxr_audit.stageio import selection

    if selection.is_selection_slot(cell, seed, fit):
        return selection.s06_fit_id(cell, seed, FIXTURE_SELECTED_LR[cell])
    return selection.formula_fit_id(cell, seed, fit)


def write_fit(layout: Layout, cell: str, seed: int, fit: str, heads: Sequence[str], state: Any, *,
              synthetic_fit: bool = True, run_id: str = FIXTURE_WAVE, learning_rate: float | None = None,
              lr_selection_sha256: str | None = None) -> str:
    """One fit folder in stream 2's native completed format (``train/finetune.py`` at 06c65c2; stream-2 review of
    435d1c6, finding 3), returning the weights digest: ``best_weights.pt`` with its sidecar from stream 2's own
    writer ``train.checkpoint.save_weights``, and a ``cxr_audit.fit_record/1`` record. ``synthetic_fit`` adds
    ``synthetic_fixture`` (the fixture's architecture); tests write the real shape with ``synthetic_fit=False``.

    The selection-seed full slot of a factorial cell is an S06 learning-rate fit: ``learning_rate`` (a rate of the
    frozen grid) is then required and the fit written is ``S06-<cell>-s17-lr<x>`` with stage ``S06``, role
    ``lr_select`` and that rate in record and spec (whether it is the *selected* one is the selection document's);
    no ``S07-<cell>-s17`` fit of a factorial cell is ever written. Every other slot (S07 ``full``, S08 ``crossfit``)
    takes no ``learning_rate`` argument and is written at the rate stream 2 plans for it (``train/finetune.py``
    ``build_full_train_wave``, ``train/crossfit.py``): a factorial cell's at the fixture selection's
    :data:`FIXTURE_SELECTED_LR`, the reference cell's at its fixed ``finetune.yaml selected_lr``, in record and spec.
    Every factorial fit's spec (S06 included) carries ``pretrain_seed``, the primary trunk's seed
    (``selection.primary_pretrain_seed`` from ``configs/v4/pretraining.yaml``); the reference cell's is ``None``.

    Every spec carries ``lr_selection_sha256`` as stream 2's specs do (``train.fit_spec``): the digest of the S06
    selection a factorial S07/S08 fit was planned from (``stageio.inputs.load_checkpoint`` requires the selection
    Freeze 2 binds), ``None`` for an S06 fit and a reference cell, which refuse one."""

    from cxr_audit.config import load_v4
    from cxr_audit.models.factory import ALL_CELLS
    from cxr_audit.provenance.hashing import sha256_json
    from cxr_audit.stageio import selection
    from cxr_audit.stageio.inputs import (
        BEST_WEIGHTS,
        FIT_RECORD,
        FIT_RECORD_SCHEMA,
        SYNTHETIC_FIT,
        state_sha256,
    )
    from cxr_audit.train.checkpoint import save_weights

    if selection.is_selection_slot(cell, seed, fit):
        if learning_rate is None:
            raise selection.SelectionError(f"{selection.slot_key(cell, seed, fit)} is filled by an S06 learning-rate "
                                           "fit: pass its learning_rate (no S07-<cell>-s17 fit of a factorial cell "
                                           "exists)")
        fid = selection.s06_fit_id(cell, seed, learning_rate)
        stage, role, fold = selection.SLOT_STAGE, selection.SLOT_ROLE, None
    else:
        if learning_rate is not None:
            raise ValueError("only the selection-seed full slot of a factorial cell (an S06 fit) takes a learning rate")
        slot = selection.resolve_slot(cell, seed, fit)
        fid, stage, role, fold = slot["fit_id"], slot["stage"], slot["role"], slot["fold"]
    if lr_selection_sha256 is not None and (stage == selection.SLOT_STAGE or cell not in selection.factorial_cells()):
        raise ValueError("only a factorial S07/S08 fit binds an S06 selection (lr_selection_sha256)")
    # Planned as stream 2 plans it (train/finetune.py build_full_train_wave, train/crossfit.py): a factorial S07/S08
    # fit at the rate the fixture's selection selected (selection.BoundSelection.check_planned_fit), the reference cell
    # at its fixed rate; every factorial fit from the primary trunk (selection.check_primary_trunk), the reference
    # cell (ImageNet-only) with no pretraining seed.
    factorial = cell in selection.factorial_cells()
    rate = learning_rate if learning_rate is not None else (
        FIXTURE_SELECTED_LR[cell] if factorial else float(load_v4("finetune")["selected_lr"][cell]))
    folder = layout.fit_dir(fid)
    weights = {k: v.detach().cpu().clone() for k, v in dict(state).items()}
    digest = save_weights(folder / BEST_WEIGHTS, weights)
    state_hash = state_sha256(weights)
    spec = {"fit_id": fid, "run_id": run_id, "stage": stage, "role": role, "cell": cell,
            "backbone": ALL_CELLS[cell].backbone, "seed": seed, "fold": fold, "heads": list(heads),
            "learning_rate": rate, "lr_selection_sha256": lr_selection_sha256,
            "pretrain_seed": selection.primary_pretrain_seed(ALL_CELLS[cell].backbone) if factorial else None}
    record = {"schema": FIT_RECORD_SCHEMA, "fit_id": fid, "stage": stage, "role": role, "backend": "workstation",
              "seed": seed, "cell_id": cell, "backbone": ALL_CELLS[cell].backbone, "fold": fold,
              "learning_rate": rate, "status": "completed", "created_utc": "2026-10-19T00:00:00Z",
              "finished_utc": "2026-10-19T00:00:00Z", "config_hashes": {}, "inputs": {"spec": sha256_json(spec)},
              "outputs": {"selected_weights": digest, "selected_state": state_hash}, "selected_epoch": 1,
              "epochs_run": 1, "metrics": {"best": {"epoch": 1, "sha256": digest, "state_sha256": state_hash},
                                           "selected_weights_file": BEST_WEIGHTS},
              "numeric_environment": {"precision": "fp32", "autocast": False}, "git": {}, "resume": {"attempts": 1},
              "timings": {}, "run_id": run_id, "spec": spec, "backend_facts": {}}
    if synthetic_fit:
        record[SYNTHETIC_FIT] = {"arch": SYNTHETIC_ARCH}
    write_json(folder / FIT_RECORD, record)
    return digest


def selection_document(selected: Mapping[str, Mapping[str, Any]], *, run_id: str = FIXTURE_WAVE) -> dict[str, Any]:
    """The fixture's S06 selection: a ``cxr_audit.lr_selection/1`` document in ``train/lr_select.py``'s shape that
    passes stream 2's ``check_selection``. ``selected[cell]`` describes the selected fit of every factorial cell:
    ``{"learning_rate", "record_sha256"`` (canonical JSON of its written fit record)``, "selected_weights_sha256",
    "selected_epoch"}``. The eight non-selected grid fits are not written, so their record hashes are hashes of
    declared ``synthetic_fixture`` placeholders; no validation_select AP is given (none was measured), ``identity``
    names only the run and ``inits`` is empty. Synthetic only; never evidence."""

    from cxr_audit.config import load_v4
    from cxr_audit.provenance.hashing import sha256_json
    from cxr_audit.stageio import selection
    from cxr_audit.stageio.inputs import SYNTHETIC_FIT
    from cxr_audit.train.fit_spec import SELECTION_SCHEMA, selection_digest
    from cxr_audit.train.lr_select import SELECTION_RULE

    finetune = load_v4("finetune")
    grid = sorted(float(v) for v in finetune["lr_selection"]["grid"])
    seed = selection.selection_seed(finetune)
    records: dict[str, str] = {}
    cells: dict[str, Any] = {}
    for cell in selection.factorial_cells():
        chosen = selected[cell]
        fid = selection.s06_fit_id(cell, seed, chosen["learning_rate"], finetune=finetune)
        by_lr = {lr: selection.s06_fit_id(cell, seed, lr, finetune=finetune) for lr in grid}
        for other in by_lr.values():
            records[other] = chosen["record_sha256"] if other == fid else sha256_json(
                {SYNTHETIC_FIT: "S06 grid fit not written by the fixture", "fit_id": other})
        cells[cell] = {"selected_learning_rate": chosen["learning_rate"], "fit_id": fid,
                       "record_sha256": chosen["record_sha256"], "selected_epoch": chosen["selected_epoch"],
                       "selected_weights_sha256": chosen["selected_weights_sha256"],
                       "fit_ids_by_lr": {f"{lr:.0e}": other for lr, other in by_lr.items()}}
    doc: dict[str, Any] = {"schema": SELECTION_SCHEMA, "stage": selection.SLOT_STAGE, "rule": SELECTION_RULE,
                           "run_id": run_id, "identity": {"spec": {"run_id": run_id}, "inputs": {}, "git": {}},
                           "records_sha256": dict(sorted(records.items())), "cells": cells, "inits": {},
                           "selected_utc": "2026-10-19T00:00:00Z",
                           SYNTHETIC_FIT: {"note": "synthetic fixture; declared rates, never a selection result"}}
    doc["selection_sha256"] = selection_digest(doc)
    return doc


def write_marker(layout: Layout, *, seed: int, cells: Sequence[str], seeds: Sequence[int],
                 freeze2: str = FREEZE2_FIXTURE) -> Path:
    """``SYNTHETIC_RUN.json``, written after every fixture (see the module docstring); ``freeze2`` says whether the
    fixture wrote Freeze 2 (:data:`FREEZE2_FIXTURE`) or leaves it to the S10 writer (:data:`FREEZE2_DEFERRED`)."""

    from cxr_audit.provenance.hashing import sha256_file

    if freeze2 not in (FREEZE2_FIXTURE, FREEZE2_DEFERRED):
        raise ValueError(f"freeze2 must be {FREEZE2_FIXTURE!r} or {FREEZE2_DEFERRED!r}, not {freeze2!r}")
    fixtures = {rel: sha256_file(layout.root / rel)
                for rel in (*fixture_files(layout.root, freeze2=freeze2), *fixture_markers(freeze2))}
    return write_json(layout.root / MARKER, {
        "schema": MARKER_SCHEMA, "synthetic": True, "seed": int(seed), "cells": list(cells),
        "seeds": [int(x) for x in seeds], "freeze2": freeze2, "fixtures": fixtures,
        HEADS_KEY: heads_frozen_document(layout),
        CATEGORY_LABELS_KEY: {k: list(v) for k, v in CATEGORY_LABELS.items()},
        "note": "synthetic integration fixture; never evidence"})


def heads_frozen_document(layout: Layout) -> dict[str, Any]:
    """The fixture's frozen heads as a complete ``cxr_audit.heads_frozen/1`` document (Codex review of e766f86,
    finding 1) bound to the fixture's S01 manifest, the consumed head-selection policy and the registry. Each
    ``positive_train_studies`` is a declared fixture value at the policy threshold, never a count of anything."""

    from cxr_audit.provenance.hashing import sha256_file, sha256_json
    from cxr_audit.stageio.contract import (
        HEADS_SCHEMA,
        REGISTRY_HASH_ENCODING,
        head_selection_policy,
        load_registry,
    )

    policy = head_selection_policy()
    return {"schema": HEADS_SCHEMA, "heads_status": "FROZEN",
            "source_s01_manifest_sha256": sha256_file(layout.contract("padchest_gr", "manifest")),
            "head_selection_policy": policy, "head_selection_policy_sha256": sha256_json(policy),
            "registry_sha256": load_registry().sha256, "registry_hash_encoding": REGISTRY_HASH_ENCODING,
            "head_order": [h["id"] for h in HEAD_DEFINITIONS],
            "head_definitions": [{**h, "positive_train_studies": policy["min_positive_train_studies"]}
                                 for h in HEAD_DEFINITIONS]}


def tiny_cell(cell_id: str, n_heads: int):
    """The cell's real head on a 32-pixel patch convolution (a 16 x 16 map of a 512 canvas; ``dim A`` as the cell)."""

    from torch import nn

    from cxr_audit.models.factory import ALL_CELLS, AuditCell
    from cxr_audit.models.heads import GAPHead, GridBottleneckHead

    spec = ALL_CELLS[cell_id]
    width = 8 if spec.bottleneck == "grid" else spec.a_dim
    trunk = nn.Conv2d(3, width, kernel_size=32, stride=32, bias=False)
    head = GridBottleneckHead(width, n_heads) if spec.bottleneck == "grid" else GAPHead(width, n_heads)
    return AuditCell(spec, trunk, head)


def _seed(*parts: Any) -> int:
    return int.from_bytes(hashlib.sha256("|".join(map(str, parts)).encode()).digest()[:4], "big")


def _native_size(rng: np.random.Generator) -> tuple[int, int]:
    """An odd, nonsquare native (width, height)."""

    lo, hi = NATIVE_SIDE
    while True:
        w, h = (int(v) | 1 for v in rng.integers(lo, hi, size=2))
        if w != h:
            return w, h


def _studies(rng: np.random.Generator) -> list[dict[str, Any]]:
    rows = []
    for part, n_pat in PATIENTS.items():
        for k in range(n_pat):
            pid = f"padchest_gr/synthetic-{part}-p{k:04d}"
            for j in range(2 if part == "train" and rng.uniform() < 0.3 else 1):
                size = _native_size(rng)
                box = None
                if rng.uniform() < POSITIVE_RATE:
                    W, H = size
                    w, h = int(rng.integers(W // 8, W * 2 // 5)), int(rng.integers(H // 8, H * 2 // 5))
                    x0, y0 = int(rng.integers(W // 20, W - w - W // 20)), int(rng.integers(H // 20, H - h - H // 20))
                    box = (x0, y0, x0 + w, y0 + h)
                rows.append({"sample_id": f"padchest_gr/synthetic-{part}-{k:04d}-{j}", "patient_id": pid,
                             "split": part, "size": size, "box": box, "effusion": bool(rng.uniform() < 0.2)})
    return rows


def _native(rng: np.random.Generator, size: tuple[int, int], box: tuple[int, int, int, int] | None) -> np.ndarray:
    """A decoded native uint8 image of ``size`` = (width, height): noise, plus one bright rectangle when positive."""

    w, h = size
    img = np.clip(rng.normal(60.0, 15.0, size=(h, w)), 0, 255)
    if box is not None:
        bx0, by0, bx1, by1 = box
        img[by0:by1, bx0:bx1] = np.clip(rng.normal(200.0, 10.0, size=(by1 - by0, bx1 - bx0)), 0, 255)
    return img.astype(np.uint8)


def _box_features(box: tuple[int, int, int, int] | None, size: tuple[int, int]) -> dict[str, tuple[Any, str]]:
    """Box geometry normalised by the native width W and height H; NOT_APPLICABLE where an empty union is
    undefined."""

    if box is None:
        na = (None, "NOT_APPLICABLE")
        return {"box_n": (0, "OBSERVED"), "box_union_fraction": (0.0, "OBSERVED"), "box_centroid_x": na,
                "box_centroid_y": na, "box_span_width": na, "box_span_height": na, "box_band_top_fraction": na,
                "box_band_middle_fraction": na, "box_band_bottom_fraction": na, "box_band_count": (0, "OBSERVED")}
    W, H = size
    x0, y0, x1, y1 = box
    area = (x1 - x0) * (y1 - y0)
    thirds = [(0, H / 3), (H / 3, 2 * H / 3), (2 * H / 3, H)]
    shares = [max(0.0, min(y1, b) - max(y0, a)) * (x1 - x0) / area for a, b in thirds]

    def obs(v):
        return float(v), "OBSERVED"

    return {"box_n": (1, "OBSERVED"), "box_union_fraction": obs(area / (W * H)),
            "box_centroid_x": obs((x0 + x1) / 2 / W), "box_centroid_y": obs((y0 + y1) / 2 / H),
            "box_span_width": obs((x1 - x0) / W), "box_span_height": obs((y1 - y0) / H),
            "box_band_top_fraction": obs(shares[0]), "box_band_middle_fraction": obs(shares[1]),
            "box_band_bottom_fraction": obs(shares[2]), "box_band_count": (int(sum(s > 0 for s in shares)), "OBSERVED")}


def _fit_core_head(model, x: np.ndarray, y: np.ndarray, batch: int = 16) -> None:
    """Set the core head to a ridge fit of y (+1/-1) on this encoder's A of its own training rows."""

    import torch

    model.eval()
    with torch.no_grad():
        A = np.concatenate([model.latent(torch.from_numpy(x[i:i + batch])).numpy() for i in range(0, len(x), batch)])
    mu, sd = A.mean(0), A.std(0) + 1e-6
    Z = (A - mu) / sd
    t = 2.0 * y - 1.0
    w = np.linalg.solve(Z.T @ Z + 10.0 * np.eye(Z.shape[1]), Z.T @ (t - t.mean()))
    with torch.no_grad():
        model.head.linear.weight[0] = torch.from_numpy((w / sd).astype(np.float32))
        model.head.linear.bias[0] = float(t.mean() - (w / sd) @ mu)


def _chosen(layout: Layout, fid: str, learning_rate: float, digest: str) -> dict[str, Any]:
    """The :func:`selection_document` entry of one written selected S06 fit."""

    from cxr_audit.provenance.hashing import sha256_json
    from cxr_audit.stageio.inputs import FIT_RECORD

    rec = read_json(layout.fit_dir(fid) / FIT_RECORD)
    return {"learning_rate": learning_rate, "record_sha256": sha256_json(rec), "selected_epoch": rec["selected_epoch"],
            "selected_weights_sha256": digest}


def _write_freeze2(layout: Layout, block: Mapping[str, Any], checkpoints: Mapping[str, str]) -> None:
    """The fixture's Freeze 2: the inventory holding ``selection.inventory_block`` of ``block`` with the written
    selected fits' hashes, then ``FROZEN_ENCODERS.json`` freezing ``checkpoints`` and binding the inventory under its
    path (``PROTOCOL_TAG.json`` must exist)."""

    from cxr_audit.provenance import gating
    from cxr_audit.provenance.hashing import sha256_file
    from cxr_audit.stageio import selection
    from cxr_audit.stageio.inputs import FIT_RECORD

    hashes = {e["fit_id"]: {"fit_record_sha256": sha256_file(layout.fit_dir(e["fit_id"]) / FIT_RECORD),
                            "checkpoint_sha256": checkpoints[e["fit_id"]]} for e in block["slots"].values()}
    inventory = write_json(layout.root / selection.INVENTORY, {
        "marker": gating.FROZEN_ENCODERS, "synthetic": True,
        selection.INVENTORY_FIELD: selection.inventory_block(block, hashes),
        "note": "synthetic fixture: only the selection field of the S10 encoder inventory"})
    gating.write_marker(layout.root, gating.FrozenEncodersMarker(
        checkpoints={**checkpoints, selection.INVENTORY: sha256_file(inventory)}))


def write_frozen_selection(layout: Layout, *, heads: Sequence[str] = HEADS, seed: int = 0) -> str:
    """Only the S06 selection and its Freeze 2 binding, for a test that writes its own S07/S08 fits (which
    ``stageio.inputs.load_checkpoint`` reads only beside the bound selection): the selected S06 fit of every factorial
    cell (an untrained tiny encoder at :data:`FIXTURE_SELECTED_LR`), the selection document, ``PROTOCOL_TAG.json``
    (if absent), the inventory and ``FROZEN_ENCODERS.json`` freezing exactly those fits. Returns the
    ``selection_sha256`` a factorial S07/S08 spec binds (``write_fit(..., lr_selection_sha256=...)``). Synthetic
    fixture only; no ``SYNTHETIC_RUN.json``."""

    import torch

    from cxr_audit.provenance import gating
    from cxr_audit.stageio import selection

    sel_seed, checkpoints, chosen = selection.selection_seed(), {}, {}
    for cell in selection.factorial_cells():
        torch.manual_seed(_seed(seed, selection.formula_fit_id(cell, sel_seed, "full")))
        lr = FIXTURE_SELECTED_LR[cell]
        fid = selection.s06_fit_id(cell, sel_seed, lr)
        checkpoints[fid] = write_fit(layout, cell, sel_seed, "full", heads, tiny_cell(cell, len(heads)).state_dict(),
                                     learning_rate=lr)
        chosen[cell] = _chosen(layout, fid, lr, checkpoints[fid])
    write_json(layout.root / selection.SELECTION_PATH, selection_document(chosen))
    block = selection.selection_block(layout.root)
    if not (layout.root / gating.PROTOCOL_TAG).exists():
        gating.write_marker(layout.root, gating.ProtocolTagMarker(tag=gating.PROTOCOL_TAG_NAME, tag_commit="0" * 40,
                                                                  osf_registration_id="synthetic-osf"))
    _write_freeze2(layout, block, checkpoints)
    return str(block["selection_sha256"])


def build_synthetic_run(root: str | os.PathLike[str], *, cells: Sequence[str] = ("cnxt_grid", "cnxt_gap"),
                        seeds: Sequence[int] = (17,), seed: int = 20260924, freeze2: bool = True) -> dict[str, Any]:
    """Write the synthetic S01-S10 outputs (see the module docstring) and return a summary. ``freeze2=False`` stops
    before Freeze 2 (no inventory, no ``FROZEN_ENCODERS.json``): a pre-S10 run root marked ``freeze2`` deferred."""

    import torch

    from cxr_audit.config import load_v4
    from cxr_audit.data.canvas import to_canvas
    from cxr_audit.extract.etm_passes import etm_canvas
    from cxr_audit.provenance import gating
    from cxr_audit.stageio import selection
    from cxr_audit.stageio.contract import load_registry, write_fixture
    from cxr_audit.stageio.inputs import (
        etm_cache_geometry,
        model_input,
        write_cache,
    )
    from cxr_audit.transition.metrics import anchor_rows

    layout = Layout(Path(root))
    layout.root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    rows = _studies(rng)
    reg = load_registry()
    ids = [r["sample_id"] for r in rows]
    pats = [r["patient_id"] for r in rows]
    splits = [r["split"] for r in rows]
    anchors = anchor_rows(pats, ids)                 # patients never span partitions, so one pass serves all
    train_patients = sorted({p for p, s in zip(pats, splits, strict=True) if s == "train"},
                            key=lambda p: hashlib.sha256(f"fold|{p}".encode()).hexdigest())
    fold_of = {p: k % len(FOLDS) for k, p in enumerate(train_patients)}
    folds = [fold_of[p] if s == "train" else None for p, s in zip(pats, splits, strict=True)]
    geometry = [_box_features(r["box"], r["size"]) for r in rows]
    feats: dict[str, tuple[list, list, list]] = {}
    for name in geometry[0]:
        vals = [g[name][0] for g in geometry]
        states = [g[name][1] for g in geometry]
        feats[name] = (vals, states, [BOX_EVIDENCE if s == "OBSERVED" else None for s in states])
    labels = {"Y_pcgr_core": ([int(r["box"] is not None) for r in rows], ["OBSERVED"] * len(rows)),
              "Y_aux_effusion": ([int(r["effusion"]) for r in rows], ["OBSERVED"] * len(rows))}
    manifest = write_fixture(layout, "padchest_gr", sample_ids=ids, patient_ids=pats, splits=splits, features=feats,
                             labels=labels, anchor=anchors.tolist(), outer_fold=folds,
                             boxes=[[list(r["box"])] if r["box"] else [] for r in rows],
                             sizes=[r["size"] for r in rows], registry=reg)
    train_sel, train_imgs = [], None
    for part in PATIENTS:
        sel = sorted((r for r in rows if r["split"] == part), key=lambda r: r["sample_id"])
        natives = [_native(rng, r["size"], r["box"]) for r in sel]
        ids = [r["sample_id"] for r in sel]
        primary = [to_canvas(img) for img in natives]
        write_cache(layout.canvas_dir("padchest_gr", part), partition=part, sample_ids=ids,
                    canvases=[c for c, _ in primary], geometry=[g for _, g in primary])
        if part in ETM_PARTITIONS:
            etm = [etm_canvas(img) for img in natives]
            write_cache(layout.etm_canvas_dir("padchest_gr", part), partition=part, sample_ids=ids,
                        canvases=[c for c, _ in etm], geometry=[etm_cache_geometry(g) for _, g in etm], etm=True)
        if part == "train":
            train_sel, train_imgs = sel, np.stack([c for c, _ in primary])
    norm = load_v4("models")["input"]
    x = model_input(train_imgs, norm).numpy()
    y_core = np.array([float(r["box"] is not None) for r in train_sel])
    fold_rows = np.array([fold_of[r["patient_id"]] for r in train_sel])
    plan = [(cell, s, fit) for cell in cells for s in seeds for fit in ("full", *(f"fold{k}" for k in FOLDS))]
    sel_seed = selection.selection_seed()
    plan += [(cell, sel_seed, "full") for cell in selection.factorial_cells() if (cell, sel_seed, "full") not in plan]
    factorial = set(selection.factorial_cells())

    def train(cell: str, s: int, fit: str, **kwargs: Any) -> str:
        # The weights' RNG salt is the slot's formula id, as before the S06 identity: the fixture's encoders are
        # unchanged by it (and by the order below). It names no fit (the selected S06 fit is fixture_fit_id's).
        torch.manual_seed(_seed(seed, selection.formula_fit_id(cell, s, fit)))
        model = tiny_cell(cell, len(HEADS))
        keep = np.ones(len(train_sel), bool) if fit == "full" else fold_rows != int(fit[4:])
        _fit_core_head(model, x[keep], y_core[keep])
        return write_fit(layout, cell, s, fit, HEADS, model.state_dict(), **kwargs)

    written, chosen = {}, {}
    for cell, s, fit in (p for p in plan if selection.is_selection_slot(*p)):    # S06 precedes S07/S08
        fid, lr = fixture_fit_id(cell, s, fit), FIXTURE_SELECTED_LR[cell]
        written[fid] = train(cell, s, fit, learning_rate=lr)
        chosen[cell] = _chosen(layout, fid, lr, written[fid])
    write_json(layout.root / selection.SELECTION_PATH, selection_document(chosen))
    block = selection.selection_block(layout.root)
    for cell, s, fit in (p for p in plan if not selection.is_selection_slot(*p)):
        written[fixture_fit_id(cell, s, fit)] = train(
            cell, s, fit, lr_selection_sha256=block["selection_sha256"] if cell in factorial else None)
    checkpoints = {fixture_fit_id(*p): written[fixture_fit_id(*p)] for p in plan}
    tag_commit = hashlib.sha1(f"synthetic|{seed}".encode()).hexdigest()
    gating.write_marker(layout.root, gating.ProtocolTagMarker(tag=gating.PROTOCOL_TAG_NAME, tag_commit=tag_commit,
                                                              osf_registration_id="synthetic-osf"))
    fits = len(checkpoints)
    if freeze2:
        _write_freeze2(layout, block, checkpoints)
    write_marker(layout, seed=seed, cells=cells, seeds=seeds,               # last: it binds every fixture above
                 freeze2=FREEZE2_FIXTURE if freeze2 else FREEZE2_DEFERRED)
    return {"run_root": str(layout.root), "studies": len(rows), "checkpoints": fits,
            "manifest_status": manifest["status"], "heads": list(HEADS),
            "selection_sha256": block["selection_sha256"], "freeze2": FREEZE2_FIXTURE if freeze2 else FREEZE2_DEFERRED}


def summary(root: str | os.PathLike[str]) -> dict[str, Any]:
    return read_json(Path(root) / MARKER)
