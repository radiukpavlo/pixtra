"""S10 ``checkpoint-pull``: local verification of the pulled checkpoints, the cross-hardware comparison and the complete
Freeze 2 writer (SPECIFICATION.md §0 Freeze policy item 2 (L24), §8.3 cross-hardware check (L972, D32), §14.2
provenance and freeze markers, §15 S10 row (L1840); SOP-01 §6; SOP-04 §2), built and tested on synthetic fakes only.

Contract: stream 3's DRAFT of 22 October 2026, 22:16 ("S10 ``checkpoint-pull`` and the Freeze 2 writer"), under the
integrator's PI2140 answers of 22 October (``requests/20261022_S10_placement_tolerance_deletion_W2b_integrator_answers``:
placement, cross-hardware key, volume deletions, W2b) and the seed-17 disposition
(``requests/20261022_S3_seed17_selected_S06_identity_disposition``). The draft's placement B applies: the Modal pull,
the per-wave file deletion, the volume deletion and their ledger rows stay with the Stream 2 cloud owner and the
integrator. This module imports no ``modal``, holds no transport and deletes nothing; it gives them only the
verification interfaces they call first (:func:`confirm_local_pull`, :func:`verify_backup`,
:func:`deletion_preconditions`). No real pull, deletion, GPU run or spending follows from it. Adversarial review of the
first increment (2 major, 4 minor findings) is folded in: every entry derives the run mode from the run root, writers
hold on a real root before any write, a unit's verdict is recomputed, failures are durable, and the marker binds the
exact inventory bytes that were rechecked.

* **Built.**
  (a) Local byte and provenance verification (:func:`verify_checkpoints`) of the expected inventory (:class:`Plan`;
  never a folder glob). A real run's plan is the configuration (``configs/v4/study_v4.yaml``,
  ``configs/v4/finetune.yaml``; :func:`plan_from_config`): the integrator's "primary 20+100" (one full-train fit per
  factorial cell and fine-tuning seed, plus one cross-fit fit per excluded outer fold), each count cross-checked against
  ``counts``, and the reference-cell fits of ``reference_cells`` (SPEC L24 and ``deferral.never_deferrable``: Freeze 2
  covers every fine-tuned encoder), kept as their own group so the primary inventory stays exactly 20 + 100. A
  synthetic run's plan restricts that configuration to the fixture's declared ``cells`` x ``seeds`` of
  ``SYNTHETIC_RUN.json`` (:func:`run_plan`; the ``stageio.freeze.planned_scope`` precedent), every cell and seed of
  which must be the configuration's, plus the selected S06 fit of every factorial cell (the selection binds all four).
  The primary seed-17 full-train slot of each factorial cell is the selected S06 run resolved through the authenticated
  S06 selection (``stageio.selection.selection_block``; seed-17 disposition): its real fit id, stage S06 and role
  ``lr_select``, never an S07 alias. ``checkpoints/`` must hold exactly the expected fit folders: a missing fit, an
  unexpected entry (a stray file, a ``.partial`` pull, a non-selected S06 run, any other folder), a symbolic link or
  junction, a fit id that two slots share, or two fits with byte-identical weights refuse. Per fit, the torch-free
  checks of ``stageio.inputs.load_checkpoint`` and ``stageio.mimic._checkpoint``: exactly :data:`FIT_FILES`; the bytes
  match the sidecar; the ``cxr_audit.fit_record/1`` identity (fit id, stage, role, cell, backbone, seed, fold, status
  ``completed`` with ``finished_utc`` and ``run_id``); the spec ``inputs.spec`` binds, planned for this fit (fit id,
  run id, stage, role, cell, seed, fold, learning rate) with ``spec.heads`` the frozen head order
  (``stageio.fitting.frozen_head_order``, read here, never a caller's list); ``learning_rate`` the selected rate of the
  cell (``reference_cells`` for the reference cell); a factorial S07/S08 spec binds this selection's
  ``selection_sha256`` and every other spec none (``train.fit_spec`` ``lr_selection_sha256``); a factorial S07/S08
  spec starts from the primary trunk (``selection.check_primary_trunk``: ``spec.pretrain_seed`` is
  ``configs/v4/pretraining.yaml``'s primary seed of the backbone, as ``stageio.inputs.load_checkpoint`` requires at
  S11, so S10 never freezes a W2b-trunk spec under a W2 or S08 fit id; the inventory's ``scope`` binds those seeds,
  ``primary_pretrain_seeds``, and the read-back refuses a changed one), and a reference-cell spec names no
  pretraining seed (``selection.check_reference_trunk``); strict fp32 without
  autocast; one weights digest across the bytes, ``outputs.selected_weights`` and ``metrics.best.sha256``;
  ``outputs.selected_state`` equal to ``metrics.best.state_sha256``; a synthetic fit only in a synthetic run root. Each
  selected S06 run then passes ``selection.BoundSelection.check_fit`` (its record belongs to the selection's run and
  is the record S06 consumed, ``records_sha256``; its weights are the selected weights), and the inventory's
  ``selection`` field is ``selection.inventory_block`` of the block with the verified record and weight hashes. The
  selection itself is validated only by ``stageio.selection`` (stream 2's ``check_selection``), never again here.
  (b) The cross-hardware comparison (:func:`compare_core_outputs`, :func:`cross_hardware`), with the semantics of the
  PROPOSED block below. Its per-fit units ``s10/xhw/<fit_id>.json`` (aggregates only, no per-row value) are written
  once; a failed fit also gets a durable failure record ``s10/xhw_failures/<fit_id>.json``, created exclusively before
  its unit and never overwritten, which stops every later ``xhw`` and ``freeze`` step of that run root (SOP-01 §6 "On
  failure": recorded, resolved only by an amendment after diagnosis). A unit's stored verdict is never trusted: the
  freeze recomputes it from the unit's metrics against the bound tolerances, requires finite values and refuses a
  mismatch; its other metrics must agree with what it binds, and each unit binds its evidence (``evidence_sha256``).
  The evidence is mandatory at the freeze and at :func:`verify_freeze2`, which re-derive every unit from it, the logit
  and rank aggregates included. Every unit is recomputed and every recomputed FAIL recorded (even beside a malformed
  entry, which then refuses the step) before the stored units are compared, and a re-measurement that disagrees with
  a stored unit, at ``xhw`` or at the freeze, is itself a durable blocking failure
  (``<fit_id>.stored_unit_differs.json``). Inherent limit: until the workstation evaluator exists, nothing anchors
  the workstation logits (only the Modal logits are anchored, by the fit record's digest), so a forged evidence
  document with a matching unit is not detected.
  Interruptible (power cuts; ADR-0004 decision 36): a re-run after an interruption keeps every unit already written
  that is byte for byte the unit it recomputes, writes only the missing ones and never touches a failure record.
  (c) The complete Freeze 2 writer (:func:`freeze_encoders`): ``freeze/encoders_inventory.json`` first; its bytes are
  read once, compared byte for byte with the inventory built in memory and rechecked against every bound input; the
  marker ``FROZEN_ENCODERS.json`` then binds the SHA-256 of those same bytes and takes its fit hashes from the
  rechecked inventory, through the unchanged ``provenance.gating.write_marker``; :func:`verify_freeze2` reads it back,
  also through ``selection.read_bound_selection``, the reader of S11 and S17. Interruptible: an inventory left by an
  interrupted freeze (no marker) is resumed only when it is byte for byte the inventory recomputed now; otherwise the
  freeze refuses and never overwrites it.
  (d) The W2b boundary (:func:`supplementary_marker`). Its applicability is settled (SPEC §15 deferral rule:
  A7-SCI-20261022-K45 and K16, with the automatic date-only deferral of A7-SCI-20261023-R04W2B; integrator 93b9dc9
  finding 4): a W2b finished before Freeze 2 goes into ``FROZEN_ENCODERS.json`` with the others, outside the primary
  20 + 100, and only a deferred W2b binds through a supplementary marker written before any latent extraction for
  it. Neither branch is built here (the inventory's W2b entries and the supplementary schema; none is invented), so a
  W2b fit folder in the run root holds at :data:`PENDING_W2B_SUPPLEMENTARY_MARKER`, and so does any request to bind
  one: a typed technical hold that never omits a completed sensitivity encoder and never freezes one as primary.
  (e) The pre-deletion verification interfaces of the integrator's "Volume deletions" answer, under stream 2's Q6
  calling contract (``requests/20261023-1107_stream2_S10_Q6_deletion_contract_and_stub_ANSWER``) as adopted with its
  binding conditions (``reviews/20261023_Stream2_S10_Q6_1107_FINAL_interface_disposition``): the deletion owner, in
  its own cloud module, calls :func:`deletion_preconditions` itself, in the same process, immediately before each
  scoped operation, never reuses a result across waves, reads the mode from the nested ``local_pull.synthetic`` and
  binds the exact remote coverage, the reviewed backup volume identity and its exclusive intent and outcome records
  itself. Here both root chains are checked before anything is read, a supplied receipt is never trusted, and the
  result labels what it proves (equal content and non-containment at check time) and what it does not (physical
  volume independence, :data:`PENDING_BACKUP_VOLUME_IDENTITY`; integrator 93b9dc9 findings 1-3).
* **Mode.** Every public entry derives the run mode from the run root alone (:func:`run_mode`); a caller's
  ``synthetic`` is only a declaration that must agree. The writers (:func:`cross_hardware`, :func:`freeze_encoders`,
  :func:`checkpoint_pull`) raise :class:`S10Hold` with :func:`real_run_holds` on a real root before they write
  anything. The read-only verifiers (:func:`verify_checkpoints`, :func:`confirm_local_pull`, :func:`verify_backup`,
  :func:`deletion_preconditions`) have a real-mode path that writes nothing (the per-wave pre-deletion checks precede
  Freeze 2); a real root's verification is no Freeze 2 eligibility. :class:`Tolerances` come only from
  :func:`resolve_tolerances` (direct construction is refused, and they can be neither changed nor copied). An error
  outside the contract (malformed JSON, a missing key, a non-numeric logit) is a refusal (:class:`S10Error`, exit 4),
  never a traceback.
* **Held.** A real (non-synthetic) S10 stops before any run-root write at every hold of :func:`real_run_holds`, in
  :data:`HOLD_ORDER`: :data:`PENDING_XHW_TOLERANCE` (no frozen tolerance values in the overlay
  ``configs/v4/xhw_tolerance.yaml`` ``cross_hardware_tolerance``: Freeze 1 freezes the derivation rule, and the values
  follow from the S04 synthetic comparison; see "Freeze 1 rule form" below); :data:`PENDING_MODAL_ROW_LOGITS` (the Modal fit record holds the
  core-head AP and the SHA-256 of the core logits, ``train.finetune_loop.validation_metrics``, not the per-row logits
  SOP-01 §6 item 1 names, so neither the logit nor the rank comparison is computable: draft P2);
  :data:`PENDING_XHW_WORKSTATION_EVALUATOR` (the GTX 1080 recompute, needing torch, the ``validation_select`` canvases
  and labels behind Freeze 1 and the isolation check under HG-10, is not built here);
  :data:`PENDING_S10_DETECTOR` (the S09 folder, its sidecar name, its consumer and its cross-hardware metric are draft
  R8 and P3); :data:`PENDING_W2B_SUPPLEMENTARY_MARKER` (a technical hold, not an open decision: neither W2b branch of
  (d) is built; no schema is invented). A synthetic run takes its tolerances only from an explicit settings file
  (``--xhw-settings``, the ``--nonlinear-settings`` pattern of ``stageio.nonlinear``) and its measured outputs only
  from an explicit evidence file (``--xhw-evidence``); without either it holds or refuses, never a default.

The tolerance block lives in its own overlay, ``configs/v4/xhw_tolerance.yaml`` (:data:`TOLERANCE_FILE`; PI FINAL
20261117-2004 Q-H = B), never in ``configs/v4/cloud.yaml``, whose whole-file hash the rehearsal terms pin. The file
holds the one key ``cross_hardware_tolerance``. Its FROZEN-values form (keys and semantics only)::

    cross_hardware_tolerance:
      status:                      # FROZEN once a dated amendment freezes the values
      ap_abs_max:                  # bound on |AP_ws - AP_modal|, core head, validation_select, selected epoch
      logit_abs_max:               # bound on max_i |l_ws,i - l_modal,i| over the core-head logit vector
      rank_statistic:              # the rank-agreement statistic: spearman_rho or kendall_tau_b (P1)
      rank_min:                    # lower bound on that statistic between l_ws and l_modal
      source_qualification_sha256: # SHA-256 of the S04 L40S-versus-GTX-1080 comparison the values come from
      amendment_row:               # the dated protocol/amendments.md row that froze the values

Freeze 1 rule form (row A7-REC-20261117-XHW-TOLERANCE-RULE; PI FINALs 20261117-1933 item 1 and 1938 items 1-2): the
block freezes the derivation rule, not values, with ``status: RULE_FROZEN_VALUES_PENDING`` and exactly the keys of
:data:`RULE_KEYS` (``rule`` :data:`RULE_NAME`; ``multiplier_k`` k > 0; ``ap_abs``, ``logit_abs`` and ``rank_gap``
each ``{floor, cap}`` with real numbers 0 < floor <= cap, rank gap cap < 1; ``rank_statistic`` one of
:data:`RANK_STATISTICS`; ``backbones`` exactly :data:`RULE_BACKBONES`; ``amendment_row``). The rule is tol_s =
max(floor_s, k x m_s) and rank_min = 1 - max(gap_floor, k x (1 - r)); a derived value above its cap fails the
comparison and is never loosened. :func:`resolve_tolerances` validates that form strictly (any deviation is a
refusal) and then holds at :data:`PENDING_XHW_TOLERANCE`, because the comparison record and the code that derives the
values once from it do not exist yet; there is no default. The FROZEN-values form above is unchanged.

Semantics (:func:`compare_core_outputs`): both sides evaluate the same ``validation_select`` rows in Modal's row order
(``upload_key`` order); the Modal values are the fit record's ``metrics.best`` (``validation_select_core_ap`` and
``core_logits_sha256``) and per-row core logits that must hash, as contiguous float32, to that recorded digest; AP is
the core-head average precision by the Modal writer's own rule (``train.finetune_loop.validation_metrics``: sklearn
``average_precision_score`` on float64 logits under the core-head mask), which the workstation evaluator must reuse;
the logit difference is taken in float64 over the whole core-head vector the hash covers; the rank statistic compares
the two vectors with average ranks for ties. A fit passes only when ``ap_abs_diff <= ap_abs_max``,
``logit_max_abs_diff <= logit_abs_max`` and ``rank_value >= rank_min`` (inclusive bounds) with every value finite;
``bitwise_equal`` (the float32 hashes agree) is recorded for information only. A failure stops S10 (no Freeze 2) and is
resolved by an amendment after diagnosis, never by loosening a tolerance (SPEC L972; SOP-01 §6 "On failure").

Implementation readings (to confirm with the integrator; listed in the stream 3 report):

* Synthetic truth is ``synthetic.allow_synthetic``: ``CXR_AUDIT_ALLOW_SYNTHETIC=1`` **and** a verified
  ``SYNTHETIC_RUN.json``, either half alone refused. Before Freeze 2 it runs with ``before_freeze2=True`` (a
  ``freeze2: deferred`` fixture without ``FROZEN_ENCODERS.json`` and without an inventory, except the one an
  interrupted freeze left, which only a byte-identical recomputation resumes); once ``FROZEN_ENCODERS.json`` exists,
  the full check, which verifies the S10-written marker against the fixture. The inventory records the mode
  (``synthetic``), which the marker binds.
* The marker. ``checkpoints`` maps every frozen fit id to its weights SHA-256 (what
  ``extract.latents.require_frozen_checkpoint`` compares) and ``freeze/encoders_inventory.json`` to the inventory's
  SHA-256 (the ``stageio.freeze`` inventory-binding precedent; draft R4); fit ids never contain ``/``.
* Coverage of the cross-hardware check: every frozen fit (primary and reference); not the non-selected S06 runs
  (draft P5), which must not be in ``checkpoints/`` at all here (draft R9 is open).
* Platform facts (``backend``, ``backend_facts``) are recorded in the inventory, not checked: the image-freeze
  equality of SPEC §14.2 needs the local ``uv pip freeze`` hash and belongs to the workstation evaluator.
"""

from __future__ import annotations

import functools
import json
import math
import os
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np

from cxr_audit.eval.results_record import RecordError, contained
from cxr_audit.provenance import gating
from cxr_audit.provenance.fit_record import fit_id as record_fit_id
from cxr_audit.provenance.hashing import (
    is_sha256,
    sha256_bytes,
    sha256_file,
    sha256_json,
)
from cxr_audit.provenance.status import utc_now
from cxr_audit.stageio.contract import ContractError
from cxr_audit.stageio.inputs import (
    BEST_WEIGHTS,
    FIT_FILES,
    FIT_RECORD,
    FIT_RECORD_SCHEMA,
    SYNTHETIC_FIT,
)
from cxr_audit.stageio.layout import (
    FOLDS,
    Layout,
    fit_id,
    jsonable,
    read_json,
    write_json,
)
from cxr_audit.stageio.selection import (
    INVENTORY,
    INVENTORY_FIELD,
    SELECTION_PATH,
    BoundSelection,
    SelectionError,
    check_primary_trunk,
    check_reference_trunk,
    inventory_block,
    primary_pretrain_seed,
    read_bound_selection,
    run_root_chain,
    selection_block,
)
from cxr_audit.stageio.synthetic import MARKER as SYNTHETIC_MARKER
from cxr_audit.stageio.synthetic import SYNTHETIC_ARCH, allow_synthetic

INVENTORY_SCHEMA = "cxr_audit.encoders_inventory/1"            # PROPOSED (draft §6.4); path selection.INVENTORY
XHW_DIR = "s10/xhw"
XHW_SCHEMA = "cxr_audit.s10_xhw_unit/1"                        # PROPOSED (draft §6.2)
XHW_FAILURES = "s10/xhw_failures"                             # PROPOSED with this module: durable failure records
FAILURE_SCHEMA = "cxr_audit.s10_xhw_failure/1"                # PROPOSED with this module
STORED_UNIT_DIFFERS = "stored_unit_differs"                   # a re-measurement disagreeing with a stored unit
EVIDENCE_SCHEMA = "cxr_audit.s10_xhw_evidence/1"              # PROPOSED with this module; synthetic runs only
EVIDENCE_KEYS = ("workstation_core_ap", "workstation_core_logits", "modal_core_logits")
LOCAL_PULL_SCHEMA = "cxr_audit.s10_local_pull/1"              # PROPOSED with this module
BACKUP_SCHEMA = "cxr_audit.s10_backup_listing/1"              # PROPOSED with this module
PRECONDITIONS_SCHEMA = "cxr_audit.s10_deletion_preconditions/1"   # PROPOSED with this module
STUDY = "configs/v4/study_v4.yaml"
FINETUNE = "configs/v4/finetune.yaml"
PRETRAINING = "configs/v4/pretraining.yaml"                     # runs: the primary trunk seed of each backbone
STUDY_SECTIONS = ("cells", "reference_cells", "seeds", "fitting_design", "counts")
FINETUNE_SECTIONS = ("lr_selection", "selected_lr", "seeds", "crossfit")
CONFIG_SCOPE = f"{STUDY} + {FINETUNE}"
TOLERANCE_FILE = "configs/v4/xhw_tolerance.yaml"
TOLERANCE_KEY = "cross_hardware_tolerance"
TOLERANCE_SOURCE = f"{TOLERANCE_FILE} {TOLERANCE_KEY}"
SYNTHETIC_TOLERANCE_SOURCE = "synthetic xhw_settings"
MEASURE_KEYS = ("ap_abs_max", "logit_abs_max", "rank_statistic", "rank_min")
TOLERANCE_KEYS = ("status", *MEASURE_KEYS, "source_qualification_sha256", "amendment_row")
CHECK_NAMES = ("ap_abs_diff", "logit_max_abs_diff", "rank_value")
FROZEN_STATUS = "FROZEN"
RULE_STATUS = "RULE_FROZEN_VALUES_PENDING"
RULE_NAME = "floor_or_multiple_with_cap"
RULE_BOUNDS = ("ap_abs", "logit_abs", "rank_gap")
RULE_KEYS = ("status", "rule", "multiplier_k", "ap_abs", "logit_abs", "rank_statistic", "rank_gap", "backbones",
             "amendment_row")
RULE_BACKBONES = ("convnext_tiny", "resnet50")
RANK_STATISTICS = ("spearman_rho", "kendall_tau_b")
STEPS = ("verify", "xhw", "freeze")
PRIMARY, REFERENCE = "primary", "reference"
S06_ROLE = "lr_select"                                          # provenance.fit_record.ROLES; train.fit_spec STAGE_ROLES

PENDING_XHW_TOLERANCE = "PENDING_XHW_TOLERANCE"
PENDING_MODAL_ROW_LOGITS = "PENDING_MODAL_ROW_LOGITS"
PENDING_XHW_WORKSTATION_EVALUATOR = "PENDING_XHW_WORKSTATION_EVALUATOR"
PENDING_S10_DETECTOR = "PENDING_S10_DETECTOR"
PENDING_W2B_SUPPLEMENTARY_MARKER = "PENDING_W2B_SUPPLEMENTARY_MARKER"
HOLD_ORDER = (PENDING_XHW_TOLERANCE, PENDING_MODAL_ROW_LOGITS, PENDING_XHW_WORKSTATION_EVALUATOR, PENDING_S10_DETECTOR,
              PENDING_W2B_SUPPLEMENTARY_MARKER)
# Not an S10 hold (never in HOLD_ORDER): the deletion owner's own check that the backup root is the reviewed physical
# F: SSD (SOP-01 §3.10 item 3; draft R6), which no verifier here performs (integrator 93b9dc9 finding 3; Q6 item 3)
PENDING_BACKUP_VOLUME_IDENTITY = "PENDING_BACKUP_VOLUME_IDENTITY"
BACKUP_PROVES = ("equal_content", "not_contained", "separate_files", "unlinked_root_chains")
RECEIPT_KEYS = ("schema", "synthetic", "fits", "verified_utc")                 # exactly what confirm_local_pull returns
RECEIPT_FIT_KEYS = ("run_id", "checkpoint_sha256", "files")
RECEIPT_FILE_KEYS = ("name", "bytes", "sha256")

FIT_ID_RE = re.compile(r"^S[0-9]{2}(-[A-Za-z0-9_+]+)+$")         # a single safe path component, never "/" or ".."
W2B_RE = re.compile(r"^S07-[a-z0-9_]+-pt[0-9]+-s[0-9]+$")       # train/finetune.py build_sensitivity_wave
DETECTOR_RE = re.compile(r"^S09-")                              # train/detector.py fit ids


class S10Error(ContractError):
    """S10 refuses: a precondition, a byte or provenance check, or a binding failed (nothing is repaired)."""


class S10Hold(S10Error):
    """One or more named holds stop S10 before it writes; ``holds`` lists ``(code, reason)`` in :data:`HOLD_ORDER`."""

    def __init__(self, holds: Sequence[tuple[str, str]]):
        order = {code: k for k, code in enumerate(HOLD_ORDER)}
        self.holds = tuple(sorted(holds, key=lambda h: order.get(h[0], len(order))))
        super().__init__("; ".join(f"{code}: {reason}" for code, reason in self.holds))

    @property
    def codes(self) -> tuple[str, ...]:
        return tuple(code for code, _ in self.holds)


class CrossHardwareFailure(S10Error):
    """At least one fit failed the cross-hardware check: S10 stops and no Freeze 2 is written (SPEC L972)."""

    def __init__(self, failed: Mapping[str, Sequence[str]]):
        self.failed = {k: tuple(v) for k, v in sorted(failed.items())}
        super().__init__(f"cross-hardware check FAILED for {sorted(self.failed)}: {self.failed}; resolved only by an "
                         "amendment after diagnosis, never by loosening a tolerance (SPEC L972; SOP-01 §6)")


def _refusing(func: Callable[..., Any]) -> Callable[..., Any]:
    """An error outside the contract (malformed input: a missing key, a wrong type, a non-numeric value, an unreadable
    file) becomes a refusal, so the CLI exits 4 and never shows a traceback; contract errors pass unchanged."""

    @functools.wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        try:
            return func(*args, **kwargs)
        except (ContractError, PermissionError):
            raise
        except (ValueError, KeyError, TypeError, IndexError, AttributeError, OSError) as exc:
            raise S10Error(f"{func.__name__}: malformed or unreadable input ({type(exc).__name__}: {exc})") from exc

    return wrapper


def _fail(message: str) -> None:
    raise S10Error(message)


def _within(root: Path, rel: str) -> Path:
    """``results_record.contained``: lexically clean, no symbolic link or junction on the way, inside the root."""

    try:
        return contained(root, rel)
    except (RecordError, OSError) as exc:
        raise S10Error(f"run-root containment: {exc}") from None


def _link(path: Path) -> bool:
    return path.is_symlink() or (hasattr(path, "is_junction") and path.is_junction())


def _exists(path: Path) -> bool:
    return path.exists() or path.is_symlink()


def _chain(run_root: str | os.PathLike[str]) -> None:
    """``selection.run_root_chain``: the root and every ancestor regular, before anything is read (review m1)."""

    try:
        run_root_chain(run_root)
    except SelectionError as exc:
        raise S10Error(f"run root chain: {exc}") from None


def _root(run_root: str | os.PathLike[str]) -> Path:
    _chain(run_root)
    root = Path(run_root)
    if _link(root) or not root.is_dir():
        _fail(f"run root {root} is not a directory (a symbolic link or junction is never followed)")
    return root


def _roots(run_root: str | os.PathLike[str], backup_root: str | os.PathLike[str]) -> tuple[Path, Path]:
    """The run root and the backup root, each through the complete chain check of ``selection.run_root_chain`` (the
    root and every ancestor of its absolute path regular, no ``..``, no UNC or device path, resolving to itself), both
    before any mode, checkpoint or backup read (integrator 93b9dc9 finding 1, consistent with F1 R2; Q6 condition 1);
    then neither may contain the other. Observation-time only: a link created after the check is not seen."""

    root = _root(run_root)
    try:
        base = run_root_chain(backup_root)
    except SelectionError as exc:
        raise S10Error(f"backup root chain: {exc}") from None
    a, b = base.resolve(), root.resolve()
    if a.is_relative_to(b) or b.is_relative_to(a):
        _fail("the backup root lies inside the run root (or holds it): it is not an independent copy")
    return root, base


def _normal(obj: Any) -> Any:
    """``obj`` as it reads back from :func:`layout.write_json` (canonical JSON types)."""

    return json.loads(json.dumps(jsonable(obj), allow_nan=False))


def _json_bytes(obj: Any) -> bytes:
    """The exact bytes :func:`layout.write_json` writes for ``obj``: what a resume compares a leftover file with (every
    fresh write is checked against them too, so the two cannot drift apart unnoticed)."""

    return (json.dumps(jsonable(obj), indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")


# --- mode and configuration ----------------------------------------------------------------------------------------

def _word(synthetic: bool) -> str:
    return "synthetic" if synthetic else "real"


@_refusing
def run_mode(run_root: str | os.PathLike[str]) -> bool:
    """The run root's own mode (module docstring, "Synthetic truth"): ``synthetic.allow_synthetic`` with
    ``before_freeze2=True`` while ``FROZEN_ENCODERS.json`` is absent, the full check once it exists."""

    root = _root(run_root)
    frozen = _exists(root / gating.FROZEN_ENCODERS)
    try:
        return allow_synthetic(Layout(root), before_freeze2=not frozen)
    except S10Error:
        raise
    except ContractError as exc:
        raise S10Error(f"synthetic truth: {exc}") from None


def _declared(root: Path, synthetic: Any) -> bool:
    """A reader: the caller's declaration must be a bool equal to the run root's mode."""

    actual = run_mode(root)
    if type(synthetic) is not bool or synthetic is not actual:
        _fail(f"the caller declared synthetic={synthetic!r}, but the run root is {_word(actual)} "
              "(synthetic.allow_synthetic decides, never a caller)")
    return actual


def _configs() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    """``study_v4.yaml``, ``finetune.yaml``, the tolerance overlay and ``pretraining.yaml`` of this checkout."""

    from cxr_audit.config import load_v4

    return load_v4("study_v4"), load_v4("finetune"), load_tolerance_overlay(), load_v4("pretraining")


def load_tolerance_overlay(root: Path | None = None) -> dict[str, Any]:
    """The parsed :data:`TOLERANCE_FILE` of this checkout (or of ``root``), or ``{}`` when the file does not exist. A
    file that cannot be read as a YAML mapping is a refusal (:class:`S10Error`), never a traceback."""

    import yaml

    from cxr_audit.config import load_yaml, repo_root

    path = (root or repo_root()) / TOLERANCE_FILE
    if not path.is_file():
        return {}
    try:
        return load_yaml(path)
    except (OSError, UnicodeDecodeError, TypeError, yaml.YAMLError) as exc:
        raise S10Error(f"{TOLERANCE_FILE} cannot be read as a YAML mapping ({type(exc).__name__})") from None


def _writer(root: Path, synthetic: Any, overlay: Mapping[str, Any]) -> None:
    """A writer: a real root holds at :func:`real_run_holds` before any write; a synthetic root must be declared."""

    actual = run_mode(root)
    if not actual:
        raise S10Hold(real_run_holds(overlay))
    if synthetic is not True:
        _fail(f"the run root is synthetic, but the caller declared synthetic={synthetic!r}")


def _int_list(value: Any, where: str) -> tuple[int, ...]:
    if not (isinstance(value, list) and value and all(type(v) is int for v in value) and len(set(value)) == len(value)):
        _fail(f"{where} must list distinct integers")
    return tuple(value)


@dataclass(frozen=True)
class Slot:
    """One frozen fit: its group, cell, seed and fit (``full`` or ``fold<k>``), and the stage and role it ran as."""

    group: str
    cell: str
    seed: int
    fit: str
    stage: str
    role: str

    @property
    def fold(self) -> int | None:
        return None if self.fit == "full" else int(self.fit[4:])

    @property
    def key(self) -> str:
        return f"{self.cell}/s{self.seed}/{self.fit}"

    def to_dict(self) -> dict[str, Any]:
        return {"group": self.group, "cell": self.cell, "seed": self.seed, "fit": self.fit, "stage": self.stage,
                "role": self.role}


@dataclass(frozen=True)
class Plan:
    """The expected Freeze 2 inventory (module docstring (a)); never a folder glob."""

    cells: tuple[str, ...]                          # factorial cells whose S07/S08 fits are planned
    slot_cells: tuple[str, ...]                     # factorial cells whose selected S06 fit is planned (all four)
    backbone: Mapping[str, str]                     # factorial and reference cells
    seeds: tuple[int, ...]                          # fine-tuning seeds of the planned S07/S08 fits
    primary_seed: int                               # seeds.primary_bundle (= lr_selection.seed)
    folds: tuple[int, ...]
    grid: tuple[float, ...]                         # lr_selection.grid
    reference: Mapping[str, tuple[tuple[int, ...], tuple[str, ...], float]]   # cell -> (seeds, fits, learning rate)
    sensitivity: frozenset[str]                     # planned W2b fit ids: never in this inventory
    study_sha256: str
    finetune_sha256: str
    scope_source: str = CONFIG_SCOPE
    # backbone -> the primary pretraining seed of pretraining.yaml every factorial S07/S08 fit was verified against
    primary_trunks: Mapping[str, int] = field(kw_only=True)

    def slot_keys(self) -> list[str]:
        return [f"{c}/s{self.primary_seed}/full" for c in self.slot_cells]

    def counts(self) -> dict[str, int]:
        others = [s for s in self.seeds if s != self.primary_seed]
        return {"primary_full": len(self.slot_cells) + len(self.cells) * len(others),
                "primary_fold": len(self.cells) * len(self.seeds) * len(self.folds),
                "reference": sum(len(s) * len(f) for s, f, _ in self.reference.values())}

    def expected(self, block: Mapping[str, Any]) -> dict[str, Slot]:
        """Fit id -> slot. The primary seed-17 full slot of each factorial cell is the selected S06 run of the
        authenticated selection block (``selection.check_slots`` already ran in ``selection_block``); a fit id that two
        slots share refuses."""

        slots = block.get("slots") if isinstance(block, Mapping) else None
        if not isinstance(slots, Mapping) or sorted(slots) != sorted(self.slot_keys()):
            have = sorted(slots) if isinstance(slots, Mapping) else slots
            _fail(f"the S06 selection must name exactly the slots {self.slot_keys()}, not {have}")
        pairs: list[tuple[str, Slot]] = []
        for cell in self.slot_cells:
            entry = slots[f"{cell}/s{self.primary_seed}/full"]
            fid = entry.get("fit_id") if isinstance(entry, Mapping) else None
            if not (isinstance(fid, str) and FIT_ID_RE.match(fid) and entry.get("stage") == "S06"
                    and entry.get("role") == S06_ROLE):
                _fail(f"{cell}/s{self.primary_seed}/full: {entry!r} is not a selected S06 {S06_ROLE} fit")
            pairs.append((fid, Slot(PRIMARY, cell, self.primary_seed, "full", "S06", S06_ROLE)))
        for cell in self.cells:
            for seed in self.seeds:
                if seed != self.primary_seed:
                    pairs.append((fit_id(cell, seed, "full"), Slot(PRIMARY, cell, seed, "full", "S07", "full")))
                for k in self.folds:
                    pairs.append((fit_id(cell, seed, f"fold{k}"),
                                  Slot(PRIMARY, cell, seed, f"fold{k}", "S08", "crossfit")))
        for cell, (seeds, fits, _) in self.reference.items():
            for seed in seeds:
                for fit in fits:
                    stage, role = ("S07", "full") if fit == "full" else ("S08", "crossfit")
                    pairs.append((fit_id(cell, seed, fit), Slot(REFERENCE, cell, seed, fit, stage, role)))
        ids = [fid for fid, _ in pairs]
        duplicate = sorted({fid for fid in ids if ids.count(fid) > 1})
        if duplicate:
            _fail(f"duplicate fit ids in the expected inventory: {duplicate}")
        counts = self.counts()
        primary = [s for _, s in pairs if s.group == PRIMARY]
        if len(primary) != counts["primary_full"] + counts["primary_fold"] \
                or len(pairs) - len(primary) != counts["reference"]:
            _fail(f"the expected inventory does not have the planned counts {counts}")
        return dict(pairs)

    def to_dict(self) -> dict[str, Any]:
        return {"scope_source": self.scope_source, "sources": {"study": STUDY, "finetune": FINETUNE},
                "study_sections": list(STUDY_SECTIONS), "study_sections_sha256": self.study_sha256,
                "finetune_sections": list(FINETUNE_SECTIONS), "finetune_sections_sha256": self.finetune_sha256,
                "pretraining": PRETRAINING, "primary_pretrain_seeds": dict(sorted(self.primary_trunks.items())),
                "cells": list(self.cells), "slot_cells": list(self.slot_cells), "seeds": list(self.seeds),
                "primary_seed": self.primary_seed, "folds": list(self.folds),
                "reference": {c: {"seeds": list(s), "fits": list(f), "learning_rate": lr}
                              for c, (s, f, lr) in self.reference.items()},
                "counts": self.counts()}


@_refusing
def plan_from_config(study: Mapping[str, Any], finetune: Mapping[str, Any], pretraining: Mapping[str, Any]) -> Plan:
    """The expected inventory of a real run from ``study_v4.yaml`` and ``finetune.yaml``, every count cross-checked
    with ``counts`` (the integrator's "primary 20+100 inventory" and ``v3_reference_finetunes``), and the primary
    pretraining seed of each factorial backbone from ``pretraining.yaml`` (``selection.primary_pretrain_seed``), which
    the per-fit trunk check uses and the inventory's scope binds."""

    cells = study.get("cells")
    if not (isinstance(cells, list) and cells and all(isinstance(c, Mapping) for c in cells)):
        _fail(f"{STUDY}: cells must be a list of cells")
    ids = tuple(str(c.get("id")) for c in cells)
    backbone = {str(c.get("id")): c.get("backbone") for c in cells}
    seeds_doc = study.get("seeds") if isinstance(study.get("seeds"), Mapping) else {}
    seeds = _int_list(seeds_doc.get("finetune"), f"{STUDY}: seeds.finetune")
    if _int_list(finetune.get("seeds"), f"{FINETUNE}: seeds") != seeds:
        _fail(f"{FINETUNE} seeds differ from {STUDY} seeds.finetune")
    lr = finetune.get("lr_selection") if isinstance(finetune.get("lr_selection"), Mapping) else {}
    primary = seeds_doc.get("primary_bundle")
    if type(primary) is not int or primary not in seeds or lr.get("seed") != primary:
        _fail(f"{STUDY} seeds.primary_bundle and {FINETUNE} lr_selection.seed must name one fine-tuning seed")
    grid = lr.get("grid")
    if not (isinstance(grid, list) and grid and all(isinstance(v, float) for v in grid)):
        _fail(f"{FINETUNE}: lr_selection.grid must list learning rates")
    design = study.get("fitting_design") if isinstance(study.get("fitting_design"), Mapping) else {}
    n_folds = (design.get("crossfit") or {}).get("folds") if isinstance(design.get("crossfit"), Mapping) else None
    crossfit = finetune.get("crossfit") if isinstance(finetune.get("crossfit"), Mapping) else {}
    if type(n_folds) is not int or n_folds != crossfit.get("folds") or tuple(range(n_folds)) != FOLDS:
        _fail(f"{STUDY} fitting_design.crossfit.folds and {FINETUNE} crossfit.folds must agree with the layout's "
              f"folds {FOLDS}")
    reference: dict[str, tuple[tuple[int, ...], tuple[str, ...], float]] = {}
    selected = finetune.get("selected_lr") if isinstance(finetune.get("selected_lr"), Mapping) else {}
    for ref in study.get("reference_cells") or []:
        if not (isinstance(ref, Mapping) and isinstance(ref.get("id"), str) and isinstance(ref.get("fits"), list)
                and isinstance(ref.get("learning_rate"), float)):
            _fail(f"{STUDY}: each reference cell needs an id, its fits and its learning rate")
        rseeds = _int_list(ref.get("seeds"), f"{STUDY}: reference_cells {ref['id']} seeds")
        fits = tuple(ref["fits"])
        try:
            [fit_id(ref["id"], rseeds[0], f) for f in fits]
        except ValueError as exc:
            raise S10Error(f"{STUDY}: reference_cells {ref['id']}: {exc}") from None
        if len(set(fits)) != len(fits) or selected.get(ref["id"]) not in (None, ref["learning_rate"]):
            _fail(f"{STUDY}: reference cell {ref['id']}: duplicate fits, or a learning rate other than {FINETUNE} "
                  "selected_lr")
        reference[ref["id"]] = (rseeds, fits, float(ref["learning_rate"]))
        backbone[ref["id"]] = ref.get("backbone")
    if not all(isinstance(b, str) and b for b in backbone.values()) or len(set(ids)) != len(ids) \
            or set(ids) & set(reference):
        _fail(f"{STUDY}: every cell needs a distinct id and its backbone")
    sens = seeds_doc.get("pretraining_variance_sensitivity") or {}
    if not isinstance(sens, Mapping):
        _fail(f"{STUDY}: seeds.pretraining_variance_sensitivity maps backbones to pretraining seeds")
    sensitivity = frozenset(record_fit_id("S07", f"{c}-pt{p}", primary) for c in ids    # finetune.py: seed 17 only
                            for p in (sens.get(backbone[c]) or ()))
    counts = study.get("counts") if isinstance(study.get("counts"), Mapping) else {}
    try:
        trunks = {b: primary_pretrain_seed(b, pretraining=pretraining) for b in sorted({backbone[c] for c in ids})}
    except SelectionError as exc:
        raise S10Error(f"{PRETRAINING}: {exc}") from None
    plan = Plan(ids, ids, backbone, seeds, primary, tuple(range(n_folds)), tuple(float(v) for v in grid), reference,
                sensitivity, sha256_json({k: study.get(k) for k in STUDY_SECTIONS}),
                sha256_json({k: finetune.get(k) for k in FINETUNE_SECTIONS}), primary_trunks=trunks)
    got = plan.counts()
    configured = {"cells": len(ids), "seeds": len(seeds), "fits_per_cell_and_seed": 1 + len(plan.folds),
                  "finetunes": got["primary_full"] + got["primary_fold"], "v3_reference_finetunes": got["reference"],
                  "pretraining_sensitivity_finetunes": len(sensitivity)}
    wrong = {k: (v, counts.get(k)) for k, v in configured.items() if counts.get(k) != v}
    if wrong:
        _fail(f"{STUDY}: counts disagree with the derived inventory (derived, configured): {wrong}")
    return plan


def run_plan(root: Path, synthetic: bool, study: Mapping[str, Any], finetune: Mapping[str, Any],
             pretraining: Mapping[str, Any]) -> Plan:
    """The plan of this run root: the configuration (real), or the configuration restricted to the verified fixture's
    ``cells`` x ``seeds`` plus every selected S06 fit (synthetic; module docstring (a))."""

    base = plan_from_config(study, finetune, pretraining)
    if not synthetic:
        return base
    marker = read_json(root / SYNTHETIC_MARKER)                     # verified by run_mode (allow_synthetic)
    cells, seeds = marker.get("cells"), _int_list(marker.get("seeds"), f"{SYNTHETIC_MARKER}: seeds")
    if not (isinstance(cells, list) and cells and len(set(cells)) == len(cells)
            and set(cells) <= set(base.cells) | set(base.reference)) or not set(seeds) <= set(base.seeds):
        _fail(f"{SYNTHETIC_MARKER}: its cells {cells} and seeds {list(seeds)} must be cells and seeds of {CONFIG_SCOPE}")
    reference = {}
    for cell in (c for c in base.reference if c in cells):
        rseeds, fits, lr = base.reference[cell]
        if not set(seeds) <= set(rseeds):
            _fail(f"{SYNTHETIC_MARKER}: the reference cell {cell} has only the seeds {list(rseeds)}, not {list(seeds)}")
        reference[cell] = (tuple(s for s in rseeds if s in seeds), fits, lr)
    return Plan(tuple(c for c in base.cells if c in cells), base.slot_cells, base.backbone,
                tuple(s for s in base.seeds if s in seeds), base.primary_seed, base.folds, base.grid, reference,
                base.sensitivity, base.study_sha256, base.finetune_sha256, SYNTHETIC_MARKER,
                primary_trunks=base.primary_trunks)


def _frozen_heads(layout: Layout, synthetic: bool) -> list[str]:
    """``stageio.fitting.frozen_head_order``: the verified frozen head order of the run root."""

    from cxr_audit.stageio.common import Context
    from cxr_audit.stageio.contract import load_registry
    from cxr_audit.stageio.fitting import frozen_head_order

    try:
        heads = frozen_head_order(Context(layout, synthetic, load_registry()))
    except S10Error:
        raise
    except ContractError as exc:
        raise S10Error(f"frozen head order: {exc}") from None
    if not heads or any(not isinstance(h, str) or not h for h in heads) or len(set(heads)) != len(heads):
        _fail("the frozen head order must list unique head ids")
    return list(heads)


# --- the S06 selection ---------------------------------------------------------------------------------------------

def _selection(root: Path, finetune: Mapping[str, Any] | None) -> dict[str, Any]:
    """``stageio.selection.selection_block``: the S06 selection delivered at :data:`SELECTION_PATH`, validated by
    stream 2's ``check_selection`` (never re-validated here)."""

    try:
        block = selection_block(root, finetune=finetune)
    except SelectionError as exc:
        raise S10Error(f"S06 selection: {exc}") from None
    if not isinstance(block, Mapping) or block.get("path") != SELECTION_PATH or not is_sha256(block.get("sha256")) \
            or not is_sha256(block.get("selection_sha256")):
        _fail(f"the S06 selection block must name {SELECTION_PATH} with its byte and canonical SHA-256")
    return _normal(dict(block))


def _selection_cells(root: Path, block: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """The per-cell entries of the selection bytes the block hashed, for ``selection.BoundSelection.check_fit``
    (binding only: ``selection_block`` validated the document)."""

    path = _within(root, block["path"])
    raw = path.read_bytes() if path.is_file() else b""
    if sha256_bytes(raw) != block["sha256"]:
        _fail(f"{block['path']} changed after the S06 selection block was read")
    doc = json.loads(raw.decode("utf-8"))
    cells = doc.get("cells") if isinstance(doc, Mapping) else None
    if not isinstance(cells, Mapping) or doc.get("selection_sha256") != block["selection_sha256"]:
        _fail(f"{block['path']} does not carry the selection the block names")
    return {str(c): dict(v) for c, v in cells.items()}


def _selection_field(block: Mapping[str, Any], fits: Mapping[str, Mapping[str, Any]],
                     finetune: Mapping[str, Any] | None) -> dict[str, Any]:
    """The inventory's ``selection`` field: ``selection.inventory_block`` of the block with the verified hashes of
    exactly the selected fits (the shape ``selection.read_bound_selection`` reads)."""

    hashes = {e["fit_id"]: {"fit_record_sha256": fits[e["fit_id"]]["fit_record_sha256"],
                            "checkpoint_sha256": fits[e["fit_id"]]["checkpoint_sha256"]}
              for e in block["slots"].values()}
    try:
        return _normal(inventory_block(block, hashes, finetune=finetune))
    except SelectionError as exc:
        raise S10Error(f"S06 selection binding: {exc}") from None


# --- local byte and provenance verification ------------------------------------------------------------------------

def _present(root: Path) -> list[str]:
    folder = _within(root, "checkpoints")
    if not folder.is_dir():
        _fail("checkpoints/ is missing: nothing was pulled")
    names = []
    for entry in sorted(folder.iterdir(), key=lambda p: p.name):
        if _link(entry):
            _fail(f"checkpoints/{entry.name} is a symbolic link or junction; it is never followed")
        if not entry.is_dir():
            _fail(f"checkpoints/{entry.name} is not a promoted fit folder")
        names.append(entry.name)
    return names


def _check_presence(expected: Mapping[str, Slot], present: Sequence[str]) -> None:
    extra = sorted(set(present) - set(expected))
    w2b = [f for f in extra if W2B_RE.match(f)]
    if w2b:
        raise S10Hold([(PENDING_W2B_SUPPLEMENTARY_MARKER, (
            f"sensitivity encoders {w2b} are in checkpoints/: they never enter the primary 20 + 100; under the settled "
            "deferral rule a W2b finished before Freeze 2 goes into this freeze with the others and a deferred one "
            "binds through a supplementary marker (SPEC §15; A7-SCI-20261022-K45, K16; A7-SCI-20261023-R04W2B), and "
            "neither branch is built: a technical hold, never an omission (integrator 93b9dc9 finding 4)"))])
    detector = [f for f in extra if DETECTOR_RE.match(f)]
    if detector:
        raise S10Hold([(PENDING_S10_DETECTOR, f"the detector folder {detector} has no confirmed format (draft R8, P3)")])
    missing = sorted(set(expected) - set(present))
    if missing or extra:
        not_used = [f for f in extra if f.startswith("S06-")]
        _fail(f"checkpoints/ must hold exactly the {len(expected)} expected fits: missing {missing}, extra {extra}"
              + (f" (non-selected S06 runs {not_used}: their disposition is draft R9)" if not_used else ""))


def _sidecar_digest(folder: Path) -> str:
    digest = sha256_file(folder / BEST_WEIGHTS)
    try:
        recorded = (folder / f"{BEST_WEIGHTS}.sha256").read_text(encoding="utf-8").split()[0]
    except (OSError, UnicodeError, IndexError):
        recorded = None
    if recorded != digest:
        _fail(f"checkpoints/{folder.name}/{BEST_WEIGHTS}: its bytes do not match the SHA-256 sidecar")
    return digest


def _files(folder: Path) -> list[dict[str, Any]]:
    present = sorted(p.name for p in folder.iterdir())
    if present != sorted(FIT_FILES) or any(_link(folder / n) or not (folder / n).is_file() for n in present):
        _fail(f"checkpoints/{folder.name}: a completed fit holds exactly the files {sorted(FIT_FILES)}, not {present}")
    return [{"name": n, "bytes": (folder / n).stat().st_size, "sha256": sha256_file(folder / n)} for n in present]


def _record(folder: Path) -> dict[str, Any]:
    try:
        rec = json.loads((folder / FIT_RECORD).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        rec = None
    if not isinstance(rec, dict) or rec.get("schema") != FIT_RECORD_SCHEMA:
        _fail(f"checkpoints/{folder.name}/{FIT_RECORD} is not a {FIT_RECORD_SCHEMA} record")
    return rec


def _digests(where: str, rec: Mapping[str, Any], digest: str) -> tuple[Mapping[str, Any], Mapping[str, Any]]:
    outputs, metrics = rec.get("outputs"), rec.get("metrics")
    best = metrics.get("best") if isinstance(metrics, Mapping) else None
    if not isinstance(outputs, Mapping) or not isinstance(best, Mapping) \
            or not (outputs.get("selected_weights") == best.get("sha256") == digest) \
            or metrics.get("selected_weights_file") != BEST_WEIGHTS:
        _fail(f"{where}: the weights digest differs between the file, outputs.selected_weights and metrics.best")
    if not (is_sha256(outputs.get("selected_state")) and outputs["selected_state"] == best.get("state_sha256")):
        _fail(f"{where}: outputs.selected_state and metrics.best.state_sha256 disagree")
    return outputs, best


def _modal_values(rec: Mapping[str, Any]) -> dict[str, Any]:
    """The Modal-side cross-hardware values of a fit record (``train.finetune_loop.validation_metrics``)."""

    metrics = rec.get("metrics") if isinstance(rec.get("metrics"), Mapping) else {}
    best = metrics.get("best") if isinstance(metrics.get("best"), Mapping) else {}
    return {"core_ap": best.get("validation_select_core_ap"), "core_logits_sha256": best.get("core_logits_sha256")}


def _synthetic_fit(where: str, rec: Mapping[str, Any], synthetic: bool) -> None:
    if (SYNTHETIC_FIT in rec) is not synthetic:
        _fail(f"{where}: a synthetic fit is read only in a synthetic run root, and a real one never there")
    if synthetic and rec[SYNTHETIC_FIT] != {"arch": SYNTHETIC_ARCH}:
        _fail(f"{where}: unknown synthetic architecture {rec[SYNTHETIC_FIT]!r}")


def _verify_fit(root: Path, fid: str, slot: Slot, *, plan: Plan, heads: Sequence[str], synthetic: bool,
                block: Mapping[str, Any], pretraining: Mapping[str, Any]) -> dict[str, Any]:
    if not FIT_ID_RE.match(fid):
        _fail(f"{fid!r} is not a safe fit id")
    folder = _within(root, f"checkpoints/{fid}")
    where = f"checkpoints/{fid}"
    if not folder.is_dir():
        _fail(f"{where} is missing")
    files = _files(folder)
    digest = _sidecar_digest(folder)
    rec = _record(folder)
    lr = plan.reference[slot.cell][2] if slot.group == REFERENCE \
        else block["slots"][f"{slot.cell}/s{plan.primary_seed}/full"]["learning_rate"]   # the selected rate
    expected = {"fit_id": fid, "stage": slot.stage, "role": slot.role, "cell_id": slot.cell,
                "backbone": plan.backbone[slot.cell], "seed": slot.seed, "fold": slot.fold, "status": "completed"}
    wrong = {k: rec.get(k) for k, v in expected.items()
             if rec.get(k) != v or isinstance(rec.get(k), bool) != isinstance(v, bool)}
    if wrong:
        _fail(f"{where}/{FIT_RECORD}: {wrong} differ from the expected {slot.key} fit {expected}")
    if not (isinstance(rec.get("learning_rate"), float) and rec["learning_rate"] == lr):
        _fail(f"{where}/{FIT_RECORD}: learning_rate {rec.get('learning_rate')!r} is not the cell's rate {lr}")
    if not rec.get("finished_utc") or not (isinstance(rec.get("run_id"), str) and rec["run_id"]):
        _fail(f"{where}/{FIT_RECORD}: a completed fit needs finished_utc and its run_id")
    spec, inputs = rec.get("spec"), rec.get("inputs")
    try:
        spec_sha = sha256_json(spec) if isinstance(spec, Mapping) else None
    except (TypeError, ValueError):
        spec_sha = None
    if spec_sha is None or not isinstance(inputs, Mapping) or inputs.get("spec") != spec_sha:
        _fail(f"{where}/{FIT_RECORD}: the planned spec is missing or not the one inputs.spec binds")
    planned = {"fit_id": fid, "run_id": rec["run_id"], "stage": slot.stage, "role": slot.role, "cell": slot.cell,
               "seed": slot.seed, "fold": slot.fold, "learning_rate": lr}
    if any(spec.get(k) != v or isinstance(spec.get(k), bool) != isinstance(v, bool) for k, v in planned.items()):
        _fail(f"{where}/{FIT_RECORD}: the spec is planned for another fit ({planned})")
    bound = block["selection_sha256"] if slot.group == PRIMARY and slot.stage in ("S07", "S08") else None
    if spec.get("lr_selection_sha256") != bound:
        _fail(f"{where}/{FIT_RECORD}: spec.lr_selection_sha256 {spec.get('lr_selection_sha256')!r} is not {bound!r} "
              "(a factorial S07/S08 fit binds this S06 selection; S06 and reference fits bind none)")
    try:
        if slot.group == PRIMARY and slot.stage in ("S07", "S08"):      # the primary trunk, never a W2b one (H2)
            check_primary_trunk(fid, rec, pretraining=pretraining)
        elif slot.group == REFERENCE:                                   # ImageNet-only: no CheXpert pretraining seed
            check_reference_trunk(fid, rec)
    except SelectionError as exc:
        raise S10Error(str(exc)) from None
    if list(spec.get("heads") or []) != list(heads):
        _fail(f"{where}/{FIT_RECORD}: spec.heads {spec.get('heads')} differ from the frozen head order {list(heads)}")
    env = rec.get("numeric_environment")
    if not isinstance(env, Mapping) or env.get("precision") != "fp32" or env.get("autocast") is not False:
        _fail(f"{where}/{FIT_RECORD}: the fit did not run in strict fp32 without autocast")
    outputs, best = _digests(where, rec, digest)
    _synthetic_fit(where, rec, synthetic)
    record_json = sha256_json(rec)
    facts = rec.get("backend_facts") if isinstance(rec.get("backend_facts"), Mapping) else {}
    modal = _modal_values(rec)
    by_name = {f["name"]: f for f in files}
    return {"fit_id": fid, "slot": slot.to_dict(), "learning_rate": lr, "run_id": rec["run_id"],
            "checkpoint_sha256": digest, "state_sha256": outputs["selected_state"],
            "fit_record_sha256": by_name[FIT_RECORD]["sha256"], "fit_record_json_sha256": record_json,
            "spec_sha256": spec_sha, "selected_epoch": best.get("epoch"), "heads": list(heads),
            "numeric_environment": {"precision": env["precision"], "autocast": env["autocast"]},
            "platform": {"backend": rec.get("backend"), "gpu_type": facts.get("gpu_type"),
                         "image_id": facts.get("image_id"), "uv_pip_freeze_sha256": facts.get("uv_pip_freeze_sha256")},
            "files": files, "modal_xhw": modal}


@dataclass(frozen=True)
class Verified:
    """The output of :func:`verify_checkpoints`: the verified frozen fits (fit id -> evidence, sorted), the plan, the
    selection block and the inventory's ``selection`` field. No writer accepts one: each verifies again itself."""

    fits: Mapping[str, dict[str, Any]]
    plan: Plan
    block: Mapping[str, Any]
    selection: Mapping[str, Any]
    synthetic: bool


def _check_selected(root: Path, plan: Plan, field: Mapping[str, Any], cells: Mapping[str, Any]) -> None:
    """``selection.BoundSelection.check_fit`` on every selected S06 fit: its record belongs to the selection's run and
    is the record S06 consumed, its weights are the selected weights, its record bytes the bound ones."""

    bound = BoundSelection(dict(field), dict(cells))
    for cell in plan.slot_cells:
        entry = field["slots"][f"{cell}/s{plan.primary_seed}/full"]
        folder = _within(root, f"checkpoints/{entry['fit_id']}")
        try:
            bound.check_fit(cell, plan.primary_seed, _record(folder), _sidecar_digest(folder),
                            sha256_file(folder / FIT_RECORD))
        except SelectionError as exc:
            raise S10Error(f"S06 selection binding: {exc}") from None


def _verify(root: Path, synthetic: bool, study: Mapping[str, Any], finetune: Mapping[str, Any],
            pretraining: Mapping[str, Any]) -> Verified:
    plan = run_plan(root, synthetic, study, finetune, pretraining)
    heads = _frozen_heads(Layout(root), synthetic)
    block = _selection(root, finetune)
    expected = plan.expected(block)
    _check_presence(expected, _present(root))
    fits = {fid: _verify_fit(root, fid, expected[fid], plan=plan, heads=heads, synthetic=synthetic, block=block,
                             pretraining=pretraining)
            for fid in sorted(expected)}
    by_digest: dict[str, list[str]] = {}
    for fid, fit in fits.items():
        by_digest.setdefault(fit["checkpoint_sha256"], []).append(fid)
    duplicate = sorted(ids for ids in by_digest.values() if len(ids) > 1)
    if duplicate:
        _fail(f"byte-identical weights under several fit ids {duplicate}: a copy is not a fit")
    field = _selection_field(block, fits, finetune)
    _check_selected(root, plan, field, _selection_cells(root, block))
    return Verified(fits, plan, block, field, synthetic)


@_refusing
def verify_checkpoints(run_root: str | os.PathLike[str], *, synthetic: bool) -> Verified:
    """Module docstring (a): the complete expected inventory of the run root, verified byte by byte and record by
    record (read-only; the mode is the run root's, ``synthetic`` only declares it)."""

    root = _root(run_root)
    mode = _declared(root, synthetic)
    study, finetune, _, pretraining = _configs()
    return _verify(root, mode, study, finetune, pretraining)


# --- cross-hardware comparison -------------------------------------------------------------------------------------

_TOKEN = object()


def _check_measures(raw: Mapping[str, Any], source: str) -> None:
    if not isinstance(raw, Mapping) or any(k not in raw for k in MEASURE_KEYS):
        _fail(f"{source}: the tolerances need {list(MEASURE_KEYS)}")
    bad = [k for k in ("ap_abs_max", "logit_abs_max") if not (_real_number(raw[k]) and raw[k] >= 0)]
    if not (_real_number(raw["rank_min"]) and -1 <= raw["rank_min"] <= 1):
        bad.append("rank_min")
    if raw["rank_statistic"] not in RANK_STATISTICS:
        bad.append("rank_statistic")
    if bad:
        _fail(f"{source}: invalid {bad} (finite non-negative bounds, rank_min in [-1, 1], rank_statistic one of "
              f"{RANK_STATISTICS})")


class Tolerances:
    """A validated tolerance set, produced only by :func:`resolve_tolerances` (direct construction is refused); it
    can be neither changed nor copied."""

    __slots__ = ("_raw", "_source")

    def __init__(self, raw: Mapping[str, Any], source: str, *, _token: object = None):
        if _token is not _TOKEN:
            raise S10Error("Tolerances come only from resolve_tolerances (the frozen overlay block or a synthetic "
                           "run's explicit settings); direct construction is refused")
        if source not in (TOLERANCE_SOURCE, SYNTHETIC_TOLERANCE_SOURCE):
            raise S10Error(f"unknown tolerance source {source!r}")
        _check_measures(raw, source)
        object.__setattr__(self, "_raw", MappingProxyType(_normal(dict(raw))))
        object.__setattr__(self, "_source", source)

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError("Tolerances are immutable")

    def __delattr__(self, name: str) -> None:
        raise AttributeError("Tolerances are immutable")

    def __reduce__(self) -> Any:
        raise TypeError("Tolerances are never copied or pickled; resolve them again")

    ap_abs_max = property(lambda self: float(self._raw["ap_abs_max"]))
    logit_abs_max = property(lambda self: float(self._raw["logit_abs_max"]))
    rank_statistic = property(lambda self: str(self._raw["rank_statistic"]))
    rank_min = property(lambda self: float(self._raw["rank_min"]))
    source = property(lambda self: self._source)
    synthetic = property(lambda self: self._source == SYNTHETIC_TOLERANCE_SOURCE)
    sha256 = property(lambda self: sha256_json(dict(self._raw)))     # canonical-JSON SHA-256 of the block as given

    def to_dict(self) -> dict[str, Any]:
        return {"ap_abs_max": self.ap_abs_max, "logit_abs_max": self.logit_abs_max,
                "rank_statistic": self.rank_statistic, "rank_min": self.rank_min, "source": self.source,
                "sha256": self.sha256}


def _real_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _check_rule(block: Mapping[str, Any]) -> None:
    """The Freeze 1 rule form (module docstring): exactly :data:`RULE_KEYS`, each value of its frozen type."""

    if sorted(block) != sorted(RULE_KEYS):
        _fail(f"{TOLERANCE_SOURCE}: the frozen rule holds exactly {list(RULE_KEYS)}, not {sorted(block)}")
    if block["rule"] != RULE_NAME:
        _fail(f"{TOLERANCE_SOURCE}: rule must be {RULE_NAME!r}, not {block['rule']!r}")
    k = block["multiplier_k"]
    if not _real_number(k) or k <= 0:
        _fail(f"{TOLERANCE_SOURCE}: multiplier_k must be a real number above 0, not {k!r}")
    for name in RULE_BOUNDS:
        bound = block[name]
        if (not isinstance(bound, Mapping) or sorted(bound) != ["cap", "floor"]
                or not all(_real_number(bound[side]) for side in ("floor", "cap"))
                or not 0 < bound["floor"] <= bound["cap"] or (name == "rank_gap" and bound["cap"] >= 1)):
            _fail(f"{TOLERANCE_SOURCE}: {name} must be {{floor, cap}} with real numbers 0 < floor <= cap"
                  + (" < 1" if name == "rank_gap" else "") + f", not {bound!r}")
    if block["rank_statistic"] not in RANK_STATISTICS:
        _fail(f"{TOLERANCE_SOURCE}: rank_statistic must be one of {list(RANK_STATISTICS)}")
    if not isinstance(block["backbones"], list) or block["backbones"] != list(RULE_BACKBONES):
        _fail(f"{TOLERANCE_SOURCE}: backbones must be exactly {list(RULE_BACKBONES)}")
    if not isinstance(block["amendment_row"], str) or not block["amendment_row"].strip():
        _fail(f"{TOLERANCE_SOURCE}: amendment_row must name the dated row that froze the rule")


def _tolerances_for(tolerances: Any, synthetic: bool) -> Tolerances:
    if not isinstance(tolerances, Tolerances) or tolerances.synthetic is not synthetic:
        _fail(f"a {_word(synthetic)} run needs the Tolerances resolve_tolerances gives from "
              f"{SYNTHETIC_TOLERANCE_SOURCE if synthetic else TOLERANCE_SOURCE}")
    return tolerances


@_refusing
def resolve_tolerances(*, synthetic: bool, settings: Any, overlay: Mapping[str, Any]) -> Tolerances:
    """The tolerances of this run, or :data:`PENDING_XHW_TOLERANCE`; never a default (module docstring). ``overlay``
    is the parsed :data:`TOLERANCE_FILE` (:func:`load_tolerance_overlay`; ``{}`` when it does not exist)."""

    if not synthetic:
        if settings is not None:
            _fail(f"a real run reads the cross-hardware tolerances only from {TOLERANCE_SOURCE}")
        if not isinstance(overlay, Mapping) or set(overlay) - {TOLERANCE_KEY}:
            _fail(f"{TOLERANCE_FILE} must be a mapping holding only {TOLERANCE_KEY}")
        block = overlay.get(TOLERANCE_KEY)
        if block is None:
            raise S10Hold([(PENDING_XHW_TOLERANCE, (
                f"{TOLERANCE_SOURCE} does not exist; its values come from the S04 L40S-versus-GTX-1080 measurement "
                "and are frozen at Freeze 1 through a dated amendment (SPEC L972; SOP-01 §6; integrator answer)"))])
        if not isinstance(block, Mapping):
            _fail(f"{TOLERANCE_SOURCE} must be a mapping")
        if block.get("status") == RULE_STATUS:
            _check_rule(block)
            raise S10Hold([(PENDING_XHW_TOLERANCE, (
                f"{TOLERANCE_SOURCE} freezes the derivation rule ({block['amendment_row']}), not values; they come "
                "from the S04 synthetic L40S-versus-GTX-1080 comparison, which does not exist yet; no default"))])
        missing = [k for k in TOLERANCE_KEYS if block.get(k) is None]
        extra = sorted(set(block) - set(TOLERANCE_KEYS))
        if extra:
            _fail(f"{TOLERANCE_SOURCE}: unknown keys {extra}")
        if missing or block.get("status") != FROZEN_STATUS:
            raise S10Hold([(PENDING_XHW_TOLERANCE, (f"{TOLERANCE_SOURCE} is not frozen (status "
                                                    f"{block.get('status')!r}, missing {missing})"))])
        if not is_sha256(block["source_qualification_sha256"]) or not str(block["amendment_row"]).strip():
            _fail(f"{TOLERANCE_SOURCE}: source_qualification_sha256 and amendment_row must bind the measurement")
        return Tolerances(block, TOLERANCE_SOURCE, _token=_TOKEN)
    if settings is None:
        raise S10Hold([(PENDING_XHW_TOLERANCE, ("a synthetic run passes its tolerances only through --xhw-settings "
                                                "(module docstring); there is no default"))])
    if isinstance(settings, (str, os.PathLike)):
        try:
            settings = json.loads(Path(settings).read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise S10Error(f"the synthetic xhw settings cannot be read as JSON ({type(exc).__name__})") from None
    if not isinstance(settings, Mapping):
        _fail("the synthetic xhw settings must be a JSON object")
    missing = [k for k in MEASURE_KEYS if settings.get(k) is None]
    if missing:
        raise S10Hold([(PENDING_XHW_TOLERANCE, f"the synthetic xhw settings lack {missing}; there is no default")])
    if sorted(settings) != sorted(MEASURE_KEYS):
        _fail(f"the synthetic xhw settings must hold exactly {list(MEASURE_KEYS)}, not {sorted(settings)}")
    return Tolerances(settings, SYNTHETIC_TOLERANCE_SOURCE, _token=_TOKEN)


def _average_ranks(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    starts = np.flatnonzero(np.r_[True, xs[1:] != xs[:-1]])
    ends = np.r_[starts[1:], len(x)]
    ranks = np.empty(len(x), dtype=np.float64)
    ranks[order] = np.repeat((starts + ends + 1) / 2.0, ends - starts)
    return ranks


def spearman_rho(a: np.ndarray, b: np.ndarray) -> float:
    """Pearson correlation of the average ranks (ties averaged); NaN when either vector is constant."""

    ra, rb = _average_ranks(np.asarray(a, np.float64)), _average_ranks(np.asarray(b, np.float64))
    ra, rb = ra - ra.mean(), rb - rb.mean()
    den = math.sqrt(float((ra * ra).sum()) * float((rb * rb).sum()))
    return float((ra * rb).sum()) / den if den > 0 else math.nan


def kendall_tau_b(a: np.ndarray, b: np.ndarray) -> float:
    """Kendall's tau-b over all pairs (ties corrected); NaN when either vector is constant."""

    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    iu = np.triu_indices(len(a), 1)
    da = np.sign(a[:, None] - a[None, :])[iu]
    db = np.sign(b[:, None] - b[None, :])[iu]
    n0 = float(len(da))
    den = math.sqrt((n0 - float((da == 0).sum())) * (n0 - float((db == 0).sum())))
    return float((da * db).sum()) / den if den > 0 else math.nan


RANK_FUNCTIONS = {"spearman_rho": spearman_rho, "kendall_tau_b": kendall_tau_b}


def _float32_sha(values: np.ndarray) -> str:
    return sha256_bytes(np.ascontiguousarray(values, dtype=np.float32).tobytes())


def _failed_checks(metrics: Mapping[str, Any], tolerances: Tolerances) -> list[str]:
    """The checks a unit's metrics fail under ``tolerances`` (a missing or non-finite value fails its check)."""

    bounds = {"ap_abs_diff": lambda v: v <= tolerances.ap_abs_max,
              "logit_max_abs_diff": lambda v: v <= tolerances.logit_abs_max,
              "rank_value": lambda v: v >= tolerances.rank_min}
    return [k for k in CHECK_NAMES if not (_real_number(metrics.get(k)) and bounds[k](metrics[k]))]


@_refusing
def compare_core_outputs(*, workstation_ap: Any, workstation_logits: Any, modal_ap: Any, modal_logits: Any,
                         modal_logits_sha256: str, tolerances: Tolerances) -> dict[str, Any]:
    """The PROPOSED semantics of the module docstring on one fit. Refuses when the per-row Modal values are absent
    (:data:`PENDING_MODAL_ROW_LOGITS`) or are not the recorded ones, or when the two vectors cannot be the same rows."""

    if not isinstance(tolerances, Tolerances):
        _fail("compare_core_outputs needs Tolerances from resolve_tolerances")
    if modal_logits is None:
        raise S10Hold([(PENDING_MODAL_ROW_LOGITS, "no per-row Modal core-head logits: only their hash is recorded")])
    ws = np.asarray(workstation_logits, dtype=np.float64)
    md = np.asarray(modal_logits, dtype=np.float64)
    if ws.ndim != 1 or md.shape != ws.shape or len(ws) < 2:
        _fail(f"the workstation {ws.shape} and Modal {md.shape} core-head vectors are not the same rows")
    if _float32_sha(md) != modal_logits_sha256:
        _fail("the per-row Modal logits do not hash to the fit record's metrics.best.core_logits_sha256")
    if not (_real_number(workstation_ap) and _real_number(modal_ap)):
        _fail("both core-head APs must be finite numbers")
    finite = bool(np.isfinite(ws).all() and np.isfinite(md).all())
    rank = RANK_FUNCTIONS[tolerances.rank_statistic](ws, md) if finite else math.nan
    metrics = {"ap_abs_diff": abs(float(workstation_ap) - float(modal_ap)),
               "logit_max_abs_diff": float(np.max(np.abs(ws - md))) if finite else None,
               "rank_statistic": tolerances.rank_statistic, "rank_value": rank if math.isfinite(rank) else None,
               "bitwise_equal": _float32_sha(ws) == modal_logits_sha256, "n_rows": len(ws)}
    failed = _failed_checks(metrics, tolerances) + ([] if finite else ["non_finite_logits"])
    return {"metrics": metrics,
            "workstation": {"core_ap": float(workstation_ap), "core_logits_sha256": _float32_sha(ws)},
            "modal": {"core_ap": float(modal_ap), "core_logits_sha256": modal_logits_sha256},
            "verdict": "PASS" if not failed else "FAIL", "failed": failed}


def _unit(fit: Mapping[str, Any], evidence: Any, tolerances: Tolerances, synthetic: bool) -> dict[str, Any]:
    """The unit ``s10/xhw/<fit_id>.json`` of one verified fit (draft §6.2; aggregates only), bound to its evidence:
    ``evidence_sha256`` is the canonical-JSON SHA-256 of the fit's evidence entry (both APs and both logit vectors),
    beside the float32 SHA-256 of each logit vector."""

    modal = fit["modal_xhw"]
    if not (_real_number(modal.get("core_ap")) and is_sha256(modal.get("core_logits_sha256"))):
        _fail(f"{fit['fit_id']}: the fit record holds no Modal-side cross-hardware values (metrics.best "
              "validation_select_core_ap and core_logits_sha256; SPEC §14.2 fit record)")
    if not isinstance(evidence, Mapping) or sorted(evidence) != sorted(EVIDENCE_KEYS):
        _fail(f"{fit['fit_id']}: the evidence must hold exactly {list(EVIDENCE_KEYS)}")
    result = compare_core_outputs(workstation_ap=evidence["workstation_core_ap"],
                                  workstation_logits=evidence["workstation_core_logits"], modal_ap=modal["core_ap"],
                                  modal_logits=evidence["modal_core_logits"],
                                  modal_logits_sha256=modal["core_logits_sha256"], tolerances=tolerances)
    return _normal({"schema": XHW_SCHEMA, "synthetic": synthetic, "fit_id": fit["fit_id"],
                    "checkpoint_sha256": fit["checkpoint_sha256"], "fit_record_sha256": fit["fit_record_sha256"],
                    "evidence_sha256": sha256_json(_normal(dict(evidence))), "tolerances": tolerances.to_dict(),
                    **result})


@_refusing
def read_evidence(path: str | os.PathLike[str]) -> dict[str, Any]:
    """The synthetic evidence document (PROPOSED, :data:`EVIDENCE_SCHEMA`): per fit id, the workstation AP and core
    logits and the per-row Modal core logits."""

    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise S10Error(f"the synthetic xhw evidence cannot be read as JSON ({type(exc).__name__})") from None
    if not isinstance(data, Mapping) or data.get("schema") != EVIDENCE_SCHEMA or data.get("synthetic") is not True \
            or not isinstance(data.get("fits"), Mapping):
        _fail(f"the xhw evidence must be a synthetic {EVIDENCE_SCHEMA} document with its fits")
    return dict(data["fits"])


def _unit_path(root: Path, fid: str) -> Path:
    return _within(root, f"{XHW_DIR}/{fid}.json")


def _require_no_failures(root: Path) -> None:
    """A recorded cross-hardware failure stops S10 for good in this run root (SOP-01 §6 "On failure")."""

    folder = _within(root, XHW_FAILURES)
    if _exists(folder):
        names = sorted(p.name for p in folder.iterdir()) if folder.is_dir() and not _link(folder) else ["?"]
        if names:
            raise CrossHardwareFailure({n.removesuffix(".json"): ["recorded in " + XHW_FAILURES] for n in names})


def _record_failure(root: Path, unit: Mapping[str, Any], *, stored_unit_sha256: str | None = None,
                    differs: bool = False) -> None:
    """The durable failure record of one recomputed FAIL unit (``<fit_id>.json``), or of a re-measurement that
    disagrees with the unit already stored (``<fit_id>.stored_unit_differs.json``, with both unit hashes): created
    exclusively, never overwritten or removed here; any record stops S10 in this run root."""

    name = f"{unit['fit_id']}.{STORED_UNIT_DIFFERS}" if differs else unit["fit_id"]
    path = _within(root, f"{XHW_FAILURES}/{name}.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {"schema": FAILURE_SCHEMA, "fit_id": unit["fit_id"], "checkpoint_sha256": unit["checkpoint_sha256"],
              "kind": STORED_UNIT_DIFFERS if differs else "fail", "failed": unit["failed"], "verdict": unit["verdict"],
              "metrics": unit["metrics"], "evidence_sha256": unit["evidence_sha256"], "tolerances": unit["tolerances"],
              "recorded_utc": utc_now(), "resolution": "an amendment after diagnosis; never a looser tolerance"}
    if differs:
        record.update(stored_unit_sha256=stored_unit_sha256, recomputed_unit_sha256=sha256_bytes(_json_bytes(unit)))
    try:
        with path.open("x", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(_normal(record), indent=2, sort_keys=True) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
    except FileExistsError:
        pass                                                         # the first record stays


@_refusing
def cross_hardware(run_root: str | os.PathLike[str], evidence: Mapping[str, Any], tolerances: Tolerances, *,
                   synthetic: bool) -> dict[str, dict[str, Any]]:
    """Verify the run root, recompute every unit, record every recomputed FAIL durably, then compare the units already
    stored: a re-measurement that disagrees with one is itself recorded as a durable blocking failure. Only then are
    the missing units written, once. Any failure stops S10 with :class:`CrossHardwareFailure` (no Freeze 2 follows),
    and its record stops every later run. A real root holds first. A re-run after an interruption therefore keeps the
    units already written only when each is byte for byte the unit recomputed now (module docstring (b))."""

    root = _root(run_root)
    study, finetune, overlay, pretraining = _configs()
    _writer(root, synthetic, overlay)
    tol = _tolerances_for(tolerances, True)
    if _exists(root / gating.FROZEN_ENCODERS):
        _fail(f"{gating.FROZEN_ENCODERS} exists: the units it binds are immutable, as the marker is")
    _require_no_failures(root)
    verified = _verify(root, True, study, finetune, pretraining)
    units = _recompute(root, verified.fits, evidence, tol, True)
    failed = _disagreements(root, units, absent_differs=False)
    if not any(STORED_UNIT_DIFFERS in v for v in failed.values()):
        for fid, unit in units.items():
            path = _unit_path(root, fid)
            if not _exists(path):
                write_json(path, unit)
                if path.read_bytes() != _json_bytes(unit):
                    _fail(f"{XHW_DIR}/{fid}.json does not read back as the unit just written")
    if failed:
        raise CrossHardwareFailure(failed)
    return units


def _recompute(root: Path, fits: Mapping[str, Mapping[str, Any]], evidence: Any, tolerances: Tolerances,
               synthetic: bool) -> dict[str, dict[str, Any]]:
    """Every unit recomputed from the evidence, which must cover exactly the frozen fits. Every entry is tried; every
    FAIL computed is recorded durably, even when another entry is malformed or unusable, and only then does an unusable
    entry refuse the step (before any unit is written), so an observed failure is never lost to a bad neighbour."""

    if not isinstance(evidence, Mapping) or sorted(evidence) != sorted(fits):
        have = sorted(evidence) if isinstance(evidence, Mapping) else evidence
        _fail(f"the xhw evidence must cover exactly the {len(fits)} frozen fits, not {have}")
    units, unusable = {}, {}
    for fid, fit in fits.items():
        try:
            units[fid] = _unit(fit, evidence[fid], tolerances, synthetic)
        except (S10Error, ValueError, TypeError, KeyError) as exc:
            unusable[fid] = str(exc)
    for unit in units.values():
        if unit["verdict"] != "PASS":
            _record_failure(root, unit)
    if unusable:
        _fail(f"malformed or unusable xhw evidence for {sorted(unusable)}: {unusable}; every FAIL computed from the "
              "other entries is recorded, and no unit is written")
    return units


def _disagreements(root: Path, units: Mapping[str, Mapping[str, Any]], *, absent_differs: bool) -> dict[str, list]:
    """Every recomputed FAIL (already recorded by :func:`_recompute`) and every stored unit that is not byte for byte
    its recomputation (an absent one too when ``absent_differs``), each recorded as a durable blocking failure."""

    failed = {fid: list(unit["failed"]) for fid, unit in units.items() if unit["verdict"] != "PASS"}
    for fid, unit in units.items():
        path = _unit_path(root, fid)
        regular = path.is_file() and not _link(path)
        if (absent_differs or _exists(path)) and not (regular and path.read_bytes() == _json_bytes(unit)):
            _record_failure(root, unit, stored_unit_sha256=sha256_file(path) if regular else None, differs=True)
            failed.setdefault(fid, []).append(STORED_UNIT_DIFFERS)
    return failed


def _read_unit(root: Path, fit: Mapping[str, Any], tolerances: Tolerances, synthetic: bool) -> tuple[dict, str]:
    """A unit bound to this checkpoint, record and tolerance set, whose verdict is recomputed from its metrics and
    whose metrics agree with what the unit itself binds: the Modal values are the fit record's, ``ap_abs_diff`` is the
    difference of the two recorded APs, ``bitwise_equal`` compares the two logit hashes, and the evidence is bound.
    The logit and rank metrics are re-derived from the evidence the freeze requires (:func:`_check_evidence`)."""

    path = _unit_path(root, fit["fit_id"])
    if not path.is_file() or _link(path):
        _fail(f"{XHW_DIR}/{fit['fit_id']}.json is missing: the cross-hardware check precedes Freeze 2 (SOP-01 §6)")
    unit = read_json(path)
    same = isinstance(unit, Mapping) and unit.get("schema") == XHW_SCHEMA and unit.get("synthetic") is synthetic \
        and all(unit.get(k) == fit[k] for k in ("fit_id", "checkpoint_sha256", "fit_record_sha256")) \
        and unit.get("tolerances") == _normal(tolerances.to_dict())
    if not same:
        _fail(f"{XHW_DIR}/{fit['fit_id']}.json is not the unit of this checkpoint, record and tolerance set")
    metrics = unit.get("metrics")
    if not isinstance(metrics, Mapping) or metrics.get("rank_statistic") != tolerances.rank_statistic:
        _fail(f"{XHW_DIR}/{fit['fit_id']}.json holds no metrics of the bound rank statistic")
    failed = _failed_checks(metrics, tolerances)
    stored = unit.get("failed")
    if unit.get("verdict") != ("FAIL" if failed else "PASS") or not isinstance(stored, list) \
            or [f for f in stored if f != "non_finite_logits"] != failed:
        _fail(f"{XHW_DIR}/{fit['fit_id']}.json: its stored verdict {unit.get('verdict')!r} (failed {stored!r}) is not "
              f"the one its metrics give under the bound tolerances (failed {failed}); a verdict is never trusted")
    if failed:
        raise CrossHardwareFailure({fit["fit_id"]: failed})
    ws, md, modal = unit.get("workstation"), unit.get("modal"), fit["modal_xhw"]
    consistent = isinstance(ws, Mapping) and isinstance(md, Mapping) and is_sha256(unit.get("evidence_sha256")) \
        and _real_number(ws.get("core_ap")) and is_sha256(ws.get("core_logits_sha256")) \
        and _real_number(modal.get("core_ap")) \
        and md == {"core_ap": float(modal["core_ap"]), "core_logits_sha256": modal.get("core_logits_sha256")} \
        and metrics.get("ap_abs_diff") == abs(float(ws["core_ap"]) - float(md["core_ap"])) \
        and metrics.get("bitwise_equal") is (ws["core_logits_sha256"] == md["core_logits_sha256"])
    if not consistent:
        _fail(f"{XHW_DIR}/{fit['fit_id']}.json is not internally consistent (its Modal values against the fit record, "
              "ap_abs_diff against the two APs, bitwise_equal against the two logit hashes, or its evidence binding)")
    return dict(unit), sha256_file(path)


def _check_evidence(root: Path, fits: Mapping[str, Mapping[str, Any]], evidence: Any, tolerances: Tolerances,
                    synthetic: bool) -> None:
    """The mandatory evidence check of the freeze and of :func:`verify_freeze2`: every unit is byte for byte the unit
    its evidence gives under these tolerances (its ``evidence_sha256`` and every metric re-derived, the logit and rank
    aggregates included). A recomputed FAIL and every disagreement are recorded as durable blocking failures, exactly
    as in :func:`cross_hardware`, so a refused freeze cannot be retried around them."""

    if evidence is None:
        _fail("the freeze and its read-back need the xhw evidence (--xhw-evidence): every unit is re-derived from it")
    failed = _disagreements(root, _recompute(root, fits, evidence, tolerances, synthetic), absent_differs=True)
    if failed:
        raise CrossHardwareFailure(failed)


# --- Freeze 2 -------------------------------------------------------------------------------------------------------

def _protocol_tag(root: Path) -> str:
    try:
        gating.read_marker(root, gating.PROTOCOL_TAG)
    except gating.PartitionAccessError as exc:
        raise S10Error(f"Freeze 1: {exc}") from None
    return sha256_file(root / gating.PROTOCOL_TAG)


@_refusing
def supplementary_marker(*_: Any, **__: Any) -> None:
    """The W2b boundary (module docstring (d)): a deferred W2b binds through a distinct supplementary marker written
    before any latent extraction for it, never in the primary inventory. The applicability is settled; the schema is
    not built and none is invented, so every request holds (a technical hold; integrator 93b9dc9 finding 4)."""

    raise S10Hold([(PENDING_W2B_SUPPLEMENTARY_MARKER, (
        "a deferred W2b binds only through a distinct supplementary marker written before any latent extraction for it "
        "(SPEC §15 deferral rule; A7-SCI-20261022-K16; automatic date-only deferral, A7-SCI-20261023-R04W2B); its "
        "schema is not built and none is invented, and the primary inventory is never changed (gating has no such "
        "marker)"))])


def _inventory(verified: Verified, units: Mapping[str, tuple[dict, str]], tolerances: Tolerances,
               protocol_tag_sha256: str) -> dict[str, Any]:
    fits = []
    for fid, fit in verified.fits.items():
        unit, unit_sha = units[fid]
        fits.append({**{k: v for k, v in fit.items() if k != "modal_xhw"},
                     "xhw": {"unit": f"{XHW_DIR}/{fid}.json", "sha256": unit_sha, "verdict": unit["verdict"],
                             "metrics": unit["metrics"]}})
    return _normal({"schema": INVENTORY_SCHEMA, "marker": gating.FROZEN_ENCODERS, "synthetic": verified.synthetic,
                    "protocol_tag_sha256": protocol_tag_sha256, "scope": verified.plan.to_dict(),
                    INVENTORY_FIELD: dict(verified.selection), "fits": fits, "tolerances": tolerances.to_dict(),
                    "supplementary": {"W2b": {"status": PENDING_W2B_SUPPLEMENTARY_MARKER,
                                              "planned": sorted(verified.plan.sensitivity), "in_this_inventory": []}},
                    "not_in_this_freeze": {"detector": PENDING_S10_DETECTOR}})


def _recheck(root: Path, inventory: Mapping[str, Any], plan: Plan, finetune: Mapping[str, Any],
             pretraining: Mapping[str, Any]) -> None:
    """Every input the inventory binds, re-read just before the marker (and again by :func:`verify_freeze2`). The root
    chain is checked first and refuses with its own reason (never folded into a changed-selection refusal). The scope
    must name ``pretraining.yaml`` and bind a primary pretraining seed for exactly the factorial backbones of
    ``plan`` (the plan derived from the configuration, never the inventory's own keys: seed-17 871cce8 LOW 1), and
    those seeds, which the fits were verified against, must still be ``pretraining.yaml``'s."""

    _chain(root)
    scope = inventory.get("scope") if isinstance(inventory.get("scope"), Mapping) else {}
    bound_trunks = scope.get("primary_pretrain_seeds")
    backbones = sorted({plan.backbone[c] for c in plan.slot_cells})
    if scope.get("pretraining") != PRETRAINING or not isinstance(bound_trunks, Mapping) \
            or sorted(bound_trunks) != backbones:
        _fail(f"the Freeze 2 inventory's scope must name {PRETRAINING} and bind a primary pretraining seed for exactly "
              f"the plan's factorial backbones {backbones}, not {scope.get('pretraining')!r} with {bound_trunks!r}")
    try:
        current = {b: primary_pretrain_seed(b, pretraining=pretraining) for b in backbones}
    except SelectionError as exc:
        raise S10Error(f"{PRETRAINING}: {exc}") from None
    if current != dict(bound_trunks):
        _fail(f"{PRETRAINING}: the primary pretraining seeds {current} are not the ones the Freeze 2 inventory bound "
              f"({bound_trunks}): the trunk the fits were verified against changed after the inventory bound it")
    fits = {fit["fit_id"]: fit for fit in inventory["fits"]}
    try:
        fresh = _selection_field(_selection(root, finetune), fits, finetune)
    except (S10Error, KeyError):
        fresh = None
    if fresh != inventory.get(INVENTORY_FIELD):
        _fail("the S06 selection changed after the Freeze 2 inventory bound it")
    if sha256_file(root / gating.PROTOCOL_TAG) != inventory["protocol_tag_sha256"]:
        _fail(f"{gating.PROTOCOL_TAG} changed after the Freeze 2 inventory bound it")
    for fit in inventory["fits"]:
        folder = _within(root, f"checkpoints/{fit['fit_id']}")
        unit = _unit_path(root, fit["fit_id"])
        if fit["files"] != _files(folder) or not unit.is_file() or sha256_file(unit) != fit["xhw"]["sha256"]:
            _fail(f"checkpoints/{fit['fit_id']} or its cross-hardware unit changed after the inventory bound it")


@_refusing
def freeze_encoders(run_root: str | os.PathLike[str], *, tolerances: Tolerances, synthetic: bool,
                    evidence: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Module docstring (c). A real root holds first; the ``evidence`` is mandatory. Then verify, read and recompute
    every unit's verdict, re-derive every unit from the evidence (a disagreement is recorded and blocks,
    :func:`_check_evidence`), write the inventory (or resume from the byte-identical one an interrupted freeze left),
    read its bytes once, recheck them, and write ``FROZEN_ENCODERS.json`` once from those bytes through
    ``gating.write_marker``; then read it back (:func:`verify_freeze2`). The result says whether the freeze
    ``resumed``."""

    root = _root(run_root)
    study, finetune, overlay, pretraining = _configs()
    _writer(root, synthetic, overlay)
    tol = _tolerances_for(tolerances, True)
    if evidence is None:
        _fail("the freeze needs the xhw evidence (--xhw-evidence): every unit is re-derived from it before Freeze 2")
    if _exists(root / gating.FROZEN_ENCODERS):
        _fail(f"{gating.FROZEN_ENCODERS} exists; freeze markers are immutable (verify it with verify_freeze2)")
    _require_no_failures(root)
    tag_sha = _protocol_tag(root)
    verified = _verify(root, True, study, finetune, pretraining)
    units = {fid: _read_unit(root, fit, tol, True) for fid, fit in verified.fits.items()}
    _check_evidence(root, verified.fits, evidence, tol, True)
    inventory = _inventory(verified, units, tol, tag_sha)
    fresh = _json_bytes(inventory)
    path = _within(root, INVENTORY)
    resumed = _exists(path)                    # left by an interrupted freeze (synthetic._verify_freeze2 allows it)
    if resumed and (_link(path) or not path.is_file()):
        _fail(f"{INVENTORY} is left from an interrupted freeze but is not a regular file; it is never followed")
    if not resumed:
        write_json(path, inventory)
    raw = path.read_bytes()                                          # the bytes the marker will bind, read once
    if raw != fresh:
        _fail(f"{INVENTORY} is left from an interrupted freeze but is not, byte for byte, the inventory recomputed now; "
              "it is never overwritten or repaired: diagnose the run root" if resumed
              else f"{INVENTORY} on disk is not the inventory just built")
    bound = json.loads(raw.decode("utf-8"))
    _recheck(root, bound, verified.plan, finetune, pretraining)
    checkpoints = {fit["fit_id"]: fit["checkpoint_sha256"] for fit in bound["fits"]}
    checkpoints[INVENTORY] = sha256_bytes(raw)
    gating.write_marker(root, gating.FrozenEncodersMarker(checkpoints=checkpoints))
    return {**verify_freeze2(root, synthetic=True, evidence=evidence, tolerances=tol), "resumed": resumed}


@_refusing
def verify_freeze2(run_root: str | os.PathLike[str], *, synthetic: bool, evidence: Mapping[str, Any] | None = None,
                   tolerances: Tolerances | None = None) -> dict[str, Any]:
    """Read ``FROZEN_ENCODERS.json`` back: it validates and links to Freeze 1; it binds exactly the inventory's fits
    and the unchanged inventory; the inventory records this run's mode; and every bound checkpoint, record, unit and
    the S06 selection are unchanged (also through ``selection.read_bound_selection``); and every bound unit is
    re-derived from the mandatory ``evidence`` under the ``tolerances`` the inventory binds (a disagreement is
    recorded and blocks). The run root's own mode check (the full ``allow_synthetic`` once the marker exists) runs
    first, and since this read-back may write failure records, a real root holds there (:func:`real_run_holds`)."""

    root = _root(run_root)
    mode = _declared(root, synthetic)
    study, finetune, overlay, pretraining = _configs()
    if not mode:                          # it may write failure records: a real root holds first, as every writer
        raise S10Hold(real_run_holds(overlay))
    if evidence is None:
        _fail("verify_freeze2 needs the xhw evidence: every bound unit is re-derived from it")
    try:
        marker = gating.read_marker(root, gating.FROZEN_ENCODERS)
    except gating.PartitionAccessError as exc:
        raise S10Error(f"Freeze 2: {exc}") from None
    path = _within(root, INVENTORY)
    if not path.is_file() or marker.checkpoints.get(INVENTORY) != sha256_file(path):
        _fail(f"{gating.FROZEN_ENCODERS} does not bind the unchanged {INVENTORY}")
    inventory = read_json(path)
    if not isinstance(inventory, Mapping) or inventory.get("schema") != INVENTORY_SCHEMA \
            or inventory.get("marker") != gating.FROZEN_ENCODERS or inventory.get("synthetic") is not mode:
        _fail(f"{INVENTORY} is not a {INVENTORY_SCHEMA} inventory of a {_word(mode)} freeze")
    fits = {fit["fit_id"]: fit for fit in inventory["fits"]}
    if len(fits) != len(inventory["fits"]) or set(marker.checkpoints) != {*fits, INVENTORY}:
        _fail(f"{gating.FROZEN_ENCODERS} must bind exactly the inventory's fits and the inventory")
    if any(marker.checkpoints[fid] != fit["checkpoint_sha256"] for fid, fit in fits.items()):
        _fail(f"{gating.FROZEN_ENCODERS} and {INVENTORY} disagree on a checkpoint hash")
    if marker.parent_sha256 != inventory["protocol_tag_sha256"]:
        _fail(f"{INVENTORY} binds another {gating.PROTOCOL_TAG} than the marker")
    _require_no_failures(root)
    _recheck(root, inventory, run_plan(root, mode, study, finetune, pretraining), finetune, pretraining)
    tol = _tolerances_for(tolerances, mode)   # the Modal values re-read from the rechecked records, never a unit's
    if _normal(tol.to_dict()) != inventory["tolerances"]:
        _fail(f"the tolerances given are not the ones {INVENTORY} binds")
    _check_evidence(root, {fid: {**fit, "modal_xhw": _modal_values(_record(_within(root, f"checkpoints/{fid}")))}
                           for fid, fit in fits.items()}, evidence, tol, mode)
    try:                                  # the reader S11/S17 use (selection.read_bound_selection), read back here
        bound = read_bound_selection(root, finetune=finetune)
    except SelectionError as exc:
        raise S10Error(f"S06 selection binding: {exc}") from None
    plan_seed = inventory["scope"]["primary_seed"]
    for key, entry in bound.slots.items():
        folder = _within(root, f"checkpoints/{entry['fit_id']}")
        try:
            bound.check_fit(key.split("/")[0], plan_seed, _record(folder), _sidecar_digest(folder),
                            sha256_file(folder / FIT_RECORD))
        except SelectionError as exc:
            raise S10Error(f"S06 selection binding: {exc}") from None
    groups = {g: sum(fit["slot"]["group"] == g for fit in fits.values()) for g in (PRIMARY, REFERENCE)}
    return {"stage": "S10", "marker": gating.FROZEN_ENCODERS, "inventory": INVENTORY,
            "inventory_sha256": marker.checkpoints[INVENTORY], "synthetic": mode, "fits": len(fits),
            "groups": groups, "selection_sha256": inventory[INVENTORY_FIELD]["selection_sha256"],
            "w2b": PENDING_W2B_SUPPLEMENTARY_MARKER, "detector": PENDING_S10_DETECTOR}


# --- pre-deletion verification interfaces (integrator answer "Volume deletions"; no deletion here) -----------------

@_refusing
def confirm_local_pull(run_root: str | os.PathLike[str], fit_ids: Iterable[str], *, synthetic: bool) -> dict[str, Any]:
    """Pre-deletion check 1: each named fit (one wave, say) is a promoted, byte-verified local folder: exactly
    :data:`FIT_FILES`, no link, the bytes match the sidecar, a completed record of that fit id with its run id and one
    weights digest across the bytes, ``outputs`` and ``metrics.best``, synthetic exactly when the run root is. Returns
    the receipt (per fit the run id, the weights digest and the files with bytes and SHA-256) that :func:`verify_backup`
    checks a copy against. Read-only."""

    root = _root(run_root)
    ids = list(fit_ids)
    if not ids or len(set(ids)) != len(ids) or not all(isinstance(f, str) and FIT_ID_RE.match(f) for f in ids):
        _fail(f"confirm_local_pull needs distinct, safe fit ids, not {ids!r}")
    mode = _declared(root, synthetic)
    fits = {}
    for fid in sorted(ids):
        folder = _within(root, f"checkpoints/{fid}")
        where = f"checkpoints/{fid}"
        if not folder.is_dir():
            _fail(f"{where} is missing: the wave is not pulled")
        files = _files(folder)
        digest = _sidecar_digest(folder)
        rec = _record(folder)
        if rec.get("fit_id") != fid or rec.get("status") != "completed" or not rec.get("finished_utc") \
                or not (isinstance(rec.get("run_id"), str) and rec["run_id"]):
            _fail(f"{where}/{FIT_RECORD} is not the completed record of {fid} with its run_id")
        _digests(where, rec, digest)
        _synthetic_fit(where, rec, mode)
        fits[fid] = {"run_id": rec["run_id"], "checkpoint_sha256": digest, "files": files}
    return {"schema": LOCAL_PULL_SCHEMA, "synthetic": mode, "fits": fits, "verified_utc": utc_now()}


def _check_receipt(receipt: Any) -> None:
    """A local-pull receipt of exactly the shape :func:`confirm_local_pull` returns, checked before any name in it is
    followed (integrator 93b9dc9 finding 2; Q6 condition 2): exactly :data:`RECEIPT_KEYS`, a Boolean mode, safe fit
    ids, per fit a run id, the weights digest and exactly :data:`FIT_FILES` in order (so no separator or parent step
    is ever a file name), each with a non-negative integer byte count and a SHA-256, the weights entry carrying the
    weights digest. Shape only: :func:`verify_backup` then requires the receipt to be the local pull recomputed now."""

    if not isinstance(receipt, Mapping) or sorted(receipt) != sorted(RECEIPT_KEYS) \
            or receipt["schema"] != LOCAL_PULL_SCHEMA or type(receipt["synthetic"]) is not bool \
            or not isinstance(receipt["fits"], Mapping) or not receipt["fits"]:
        _fail(f"verify_backup needs a {LOCAL_PULL_SCHEMA} receipt with exactly {list(RECEIPT_KEYS)} and its fits")
    want = sorted(FIT_FILES)
    for fid, entry in receipt["fits"].items():
        if not (isinstance(fid, str) and FIT_ID_RE.match(fid)):
            _fail(f"{fid!r} is not a safe fit id")
        if not isinstance(entry, Mapping) or sorted(entry) != sorted(RECEIPT_FIT_KEYS) \
                or not (isinstance(entry["run_id"], str) and entry["run_id"]) \
                or not is_sha256(entry["checkpoint_sha256"]) or not isinstance(entry["files"], list):
            _fail(f"receipt {fid}: needs exactly {list(RECEIPT_FIT_KEYS)} (a run id, the weights SHA-256, the files)")
        files = entry["files"]
        if [f.get("name") if isinstance(f, Mapping) else None for f in files] != want \
                or any(sorted(f) != sorted(RECEIPT_FILE_KEYS) or type(f["bytes"]) is not int or f["bytes"] < 0
                       or not is_sha256(f["sha256"]) for f in files):
            _fail(f"receipt {fid}: the files must be exactly {want}, in that order, each with exactly "
                  f"{list(RECEIPT_FILE_KEYS)}: a non-negative integer byte count and a SHA-256")
        if files[want.index(BEST_WEIGHTS)]["sha256"] != entry["checkpoint_sha256"]:
            _fail(f"receipt {fid}: checkpoint_sha256 is not the SHA-256 of its {BEST_WEIGHTS}")


def _independence() -> dict[str, Any]:
    """What a backup listing proves, and what it does not (integrator 93b9dc9 finding 3; Q6 condition 3)."""

    return {"proves": list(BACKUP_PROVES), "physical_volume": PENDING_BACKUP_VOLUME_IDENTITY,
            "limit": ("equal content and non-containment only, observed at check time: a second directory on the same "
                      "volume or disk passes; the deletion owner binds the reviewed F: SSD volume identity before any "
                      "deletion, and a differing drive letter or st_dev alone never proves it")}


def _backup_listing(root: Path, base: Path, receipt: Mapping[str, Any]) -> dict[str, Any]:
    """``<base>/<fit_id>/`` holds exactly the receipt's files, each a regular file that is not the local file itself
    (no hard link), with the receipt's byte count and a SHA-256 recomputed from the destination bytes. The roots and
    the receipt are already checked (:func:`_roots`; the receipt is a fresh local pull of ``root``)."""

    listing = {}
    for fid, entry in sorted(receipt["fits"].items()):
        folder = _within(base, fid)
        if not folder.is_dir():
            _fail(f"backup {fid}/ is missing")
        names = sorted(p.name for p in folder.iterdir())
        want = [f["name"] for f in entry["files"]]
        if names != want:
            _fail(f"backup {fid}/ holds {names}, not exactly {want}")
        local = _within(root, f"checkpoints/{fid}")
        for f in entry["files"]:
            path = folder / f["name"]
            if _link(path) or not path.is_file() or os.path.samefile(path, local / f["name"]):
                _fail(f"backup {fid}/{f['name']} is not a separate regular file (a link, or the local file itself)")
            if path.stat().st_size != f["bytes"] or sha256_file(path) != f["sha256"]:
                _fail(f"backup {fid}/{f['name']} differs from the verified local file")
        listing[fid] = [dict(f) for f in entry["files"]]
    return {"schema": BACKUP_SCHEMA, "receipt_sha256": sha256_json(dict(receipt)), "fits": listing,
            "independence": _independence(), "verified_utc": utc_now()}


@_refusing
def verify_backup(receipt: Mapping[str, Any], backup_root: str | os.PathLike[str], *,
                  run_root: str | os.PathLike[str]) -> dict[str, Any]:
    """Pre-deletion check 2, the hash-verified backup listing. ``run_root`` is required: no call skips the
    containment check (Q6 condition 2). The receipt's shape is checked first (:func:`_check_receipt`), then both root
    chains before anything is read (:func:`_roots`), and a supplied receipt is never trusted: it must be, fit for fit,
    the local pull recomputed now from ``run_root`` (mode, run id, weights digest, sidecar, record and exactly
    :data:`FIT_FILES`; integrator 93b9dc9 finding 2), so a matching subset never passes. Then
    :func:`_backup_listing`. The result labels its limited scope (``independence``): equal content and
    non-containment, never physical independence (:data:`PENDING_BACKUP_VOLUME_IDENTITY`; finding 3)."""

    _check_receipt(receipt)
    root, base = _roots(run_root, backup_root)
    fresh = confirm_local_pull(root, list(receipt["fits"]), synthetic=receipt["synthetic"])
    if fresh["fits"] != _normal(dict(receipt["fits"])):
        _fail("the receipt is not the local pull recomputed now from the run root (a supplied receipt is never "
              "trusted: its run ids, weights digests, files, byte counts and SHA-256 must all be the verified ones)")
    return _backup_listing(root, base, receipt)


@_refusing
def deletion_preconditions(run_root: str | os.PathLike[str], fit_ids: Iterable[str], *,
                           backup_root: str | os.PathLike[str], synthetic: bool) -> dict[str, Any]:
    """Both pre-deletion checks for one set of fits: a verified local pull **and** a hash-verified backup outside the
    run root, for the deletion owner of module docstring (e) to call itself immediately before each scoped operation
    (stream 2's Q6 contract as adopted). Both root chains are checked before any read and again after the backup
    listing, and the local pull is recomputed then and must be unchanged. The result is an observation at check time
    only (``observed``),
    and ``eligible_for_deletion_owner`` means only what ``eligibility_scope`` says: the owner still binds the volume
    identity, the exact remote coverage and its intent and outcome records. Deletes nothing and authorizes nothing."""

    root, base = _roots(run_root, backup_root)
    local = confirm_local_pull(root, fit_ids, synthetic=synthetic)
    backup = _backup_listing(root, base, local)
    if _roots(run_root, backup_root) != (root, base):
        _fail("a root chain changed while the backup was verified: nothing is eligible")
    if confirm_local_pull(root, list(local["fits"]), synthetic=synthetic)["fits"] != local["fits"]:
        _fail("the local pull changed while the backup was verified: nothing is eligible")
    return {"schema": PRECONDITIONS_SCHEMA, "fit_ids": sorted(local["fits"]), "local_pull": local, "backup": backup,
            "local_pull_sha256": sha256_json(local), "backup_sha256": sha256_json(backup),
            "eligible_for_deletion_owner": True,
            "eligibility_scope": ("the local pull and the backup content of exactly these fits, observed at check "
                                  f"time; not physical backup independence ({PENDING_BACKUP_VOLUME_IDENTITY}), not "
                                  "remote coverage, not an authorization (integrator 93b9dc9 findings 2-3; Q6 "
                                  "conditions 3-5)"),
            "observed": ("at check time only: re-run immediately before each scoped operation, never reused across "
                         "waves"),
            "independence": _independence(), "deletes": "nothing"}


# --- the stage entry ------------------------------------------------------------------------------------------------

def real_run_holds(overlay: Mapping[str, Any]) -> list[tuple[str, str]]:
    """The holds a real S10 stops at today, in :data:`HOLD_ORDER` (module docstring)."""

    held: list[tuple[str, str]] = []
    try:
        resolve_tolerances(synthetic=False, settings=None, overlay=overlay)
    except S10Hold as exc:
        held += exc.holds
    held += [(PENDING_MODAL_ROW_LOGITS, ("the Modal fit record holds the core-head AP and the SHA-256 of the core "
                                         "logits only (train.finetune_loop.validation_metrics), not the per-row "
                                         "logits SOP-01 §6 item 1 names (draft P2)")),
             (PENDING_XHW_WORKSTATION_EVALUATOR, ("the GTX 1080 recompute on validation_select (isolation check, "
                                                  "HG-10, Freeze 1 labels) is not built")),
             (PENDING_S10_DETECTOR, "the S09 detector folder, sidecar, consumer and metric are draft R8 and P3"),
             (PENDING_W2B_SUPPLEMENTARY_MARKER, ("neither W2b branch of the settled deferral rule is built: a W2b "
                                                 "finished before Freeze 2 in this freeze with the others (K45), a "
                                                 "deferred one through a supplementary marker (K16; R04W2B); a "
                                                 "technical hold (integrator 93b9dc9 finding 4)"))]
    return list(S10Hold(held).holds)


@_refusing
def checkpoint_pull(**options: Any) -> dict[str, Any]:
    """S10 ``checkpoint-pull`` stage entry: ``--step verify`` (no write), ``--step xhw`` (units) or ``--step freeze``
    (inventory and marker). A real run root holds before any write (:func:`real_run_holds`); a synthetic one needs
    ``--xhw-settings`` and, for ``xhw`` and ``freeze``, ``--xhw-evidence`` (the freeze re-derives every unit from it)."""

    if not (options.get("run_root") or options.get("run_id")):
        _fail("--run-root (or --run-id) is required")
    step = options.get("step")
    if step not in STEPS:
        _fail(f"--step must be one of {list(STEPS)}")
    root = _root(Layout.from_options(options).root)
    synthetic = run_mode(root)
    _, _, overlay, _ = _configs()
    if not synthetic:
        given = [f"--{k.replace('_', '-')}" for k in ("xhw_settings", "xhw_evidence") if options.get(k) is not None]
        if given:
            _fail(f"{given} are synthetic-run options; a real run reads {TOLERANCE_SOURCE} and the workstation evaluator")
        raise S10Hold(real_run_holds(overlay))
    if step == "verify":
        verified = verify_checkpoints(root, synthetic=True)
        return {"stage": "S10", "step": step, "synthetic": True, "fits": len(verified.fits),
                "counts": verified.plan.counts(), "selection_sha256": verified.block["selection_sha256"]}
    tolerances = resolve_tolerances(synthetic=True, settings=options.get("xhw_settings"), overlay=overlay)
    if step == "xhw":
        if options.get("xhw_evidence") is None:
            _fail("--xhw-evidence is required for --step xhw in a synthetic run (no workstation evaluator is built)")
        units = cross_hardware(root, read_evidence(options["xhw_evidence"]), tolerances, synthetic=True)
        return {"stage": "S10", "step": step, "synthetic": True, "units": len(units),
                "tolerances_sha256": tolerances.sha256}
    if options.get("xhw_evidence") is None:
        _fail("--xhw-evidence is required for --step freeze: every unit is re-derived from it before Freeze 2")
    evidence = read_evidence(options["xhw_evidence"])
    return {**freeze_encoders(root, tolerances=tolerances, synthetic=True, evidence=evidence), "step": step}
