"""S18 ``mimic`` (SPECIFICATION.md §4.6 inclusion cut-off, §12.3, §12.5, §12.6; SOP-03 §4-6): the frozen
prerequisites, the holds and the stage record of the MIMIC extension, built and tested on synthetic fixtures only.

Contract: stream 3's DRAFT of 22 October 2026, 16:00 ("S18 ``mimic`` contract proposal"), §3 prerequisites P1-P8 and
§5 outputs; nothing here answers its questions Q1-Q13. The placement ``stageio/mimic.py`` is the contract's proposal
(Q6): ``data/mimic.py`` stays the untouched stub, and the ``stages.py`` S18 entry still points at it until the
integrator re-points it. The record schema ``cxr_audit.mimic_stage/1`` at ``<run_root>/results/MIMIC_STAGE.json``
(:data:`RECORD_SCHEMA`, :data:`RECORD_PATH`) is PROPOSED by the contract (§5). PROPOSED with this module: the inputs
document ``cxr_audit.mimic_stage_inputs/1`` at ``<run_root>/mimic/S18_INPUTS.json``, the scope document
``cxr_audit.mimic_scope/1`` at ``<run_root>/mimic/MIMIC_SCOPE.json``, a synthetic run's sample freeze at
``<run_root>/mimic/SYNTHETIC_SAMPLE_FREEZE.json`` (:data:`SYNTHETIC_SAMPLE_FREEZE`), the NE reason
``s18_step_not_built`` (:data:`NOT_COMPUTED`) and the hold names below other than ``PENDING_MIMIC_CROSSWALK`` and
``PENDING_MIMIC_SCOPE`` (the contract's).

* **Built.** The prerequisite checks, each a function of explicit inputs that fails closed with a named hold
  (:class:`MimicHold`) or a refusal (:class:`MimicStageError`, a ``ContractError``) before any MIMIC byte is read:
  P1 :func:`check_protocol`, P2 :func:`check_encoders`, P3 :func:`check_crosswalk`, P4 :func:`check_access_date`, P5
  :func:`check_label_blind` (and, for a real run, :func:`check_freeze_commit`), P6 :func:`check_sample_freeze`,
  :func:`manifest_path` and :func:`check_manifest_identity`, P7 :func:`check_place`, P8 :func:`check_scope`; the
  record writer (:func:`publish_mimic_stage`) and its strict reader (:func:`read_mimic_stage`); and the stage entry
  (:func:`write_mimic_stage`, :func:`mimic_stage`), which orders the checks and publishes the record only when every
  one passed (all or nothing: an S18 that did not finish publishes nothing, SPEC §4.6 "every MIMIC output").
* **Held.** A real (non-synthetic) S18 stops at :func:`check_holds`, before it reads any input but ``gates.yaml`` and
  the run root's synthetic marker, at every hold of :func:`real_run_holds`, in prerequisite order:
  P1 :data:`PENDING_TAGGED_AMENDMENTS` (no reader of the amendments at the protocol tag exists; no Git is run);
  P2 :data:`PENDING_SEED17_FIT_MAPPING` (request 2217; the integrator disposition :data:`SEED17_DISPOSITION`
  approves resolving the selection-seed full slot through the authenticated S06 selection record, which a synthetic
  run does through :mod:`cxr_audit.stageio.selection`; on a real run the hold lifts only with the integrator's
  acceptance of that increment, never by code alone); P3 :data:`PENDING_MIMIC_CROSSWALK` (Q1; Q-XW-14 reserves the
  location, but :data:`CROSSWALK_BINDING` stays empty until a reviewed amendment activates it, and no configuration
  is approved, :data:`APPROVED_CROSSWALK_CONFIGS`); P5 :data:`PENDING_LABEL_BLIND_EVIDENCE` (the times come from an
  unauthenticated run-root document); P6 :data:`PENDING_SAMPLE_FREEZE_RECORD` (the committed SHA-256 of
  ``protocol/mimic_sample_freeze.json`` appears only in the draft row A7-REC-20261021-MIMIC, :data:`SAMPLE_FREEZES`
  is empty, and no root of the real manifest is declared, :data:`MANIFEST_ROOT`); P8 :data:`PENDING_MIMIC_SCOPE`
  (Q2; :data:`APPROVED_MIMIC_SCOPES` is empty); and
  :data:`PENDING_S18_STEPS` while any SOP-03 §5 step is not built (:data:`NOT_BUILT`). The tables follow the
  authority pattern of ``eval.expected_scope``: module-level values that only a reviewed amendment can fill, never a
  run-time value and never a document's own field; the other holds are lifted only by the reviewed increment that
  builds or decides what they name. The reader refuses a non-synthetic record with the same holds
  (:func:`check_authority`). Synthetic truth comes from the run root's ``SYNTHETIC_RUN.json`` exactly as
  ``expected_scope._run_truth`` reads it, never from a caller flag; the inputs and scope documents must agree with it.
* **Not built** (each listed in the record's ``not_built`` block, :data:`NOT_BUILT`): SOP-03 §5 step 1, the reference
  tables with the frozen crosswalk and their verify-on-mount blocks (Q1; the MS-CXR denominator Q9; the registry and
  SPEC disagreement Q12); step 2, the extraction of A for each encoder and the row alignment (the MIMIC source adapter
  and its placement, Q6); step 3, the frozen T, thresholds and rulebooks (reuse of the S17 functions, Q13); steps 4 and
  5, the MIMIC estimands with patient-cluster bootstraps, reconstruction metrics and route aggregates (Q2, Q13, Q9).
  So no MIMIC estimand, reconstruction metric or route aggregate is computed and no latent is extracted: the scope
  document lists the planned output ids only, the record marks every planned output ``NE`` with reason
  :data:`NOT_COMPUTED` (never ``OK``), and its ``row_alignment`` and ``verify_on_mount`` are ``null``; a record can
  therefore never carry a planned value as a result. S18 computes no F3 adjustment (S19 does, over the bound scope;
  Q3). Read order (PI, A7 Q4/K48): MIMIC outcomes are read only after the S17 conclusions are recorded; the steps
  that would read them are not built, so this module adds no mechanism for the rule (contract Q4).

Implementation readings (to confirm with the integrator; listed in the stream 3 report):

* Order. P7 first. Then synthetic truth and the holds (a real run stops there), then P1, P2, P3, P4, P5 and P8, and
  P6 last: every hold and P8 run before the sample freeze is read, and the manifest is the last file S18 touches.
* P1. The 20 October reactivation row of ``protocol/amendments.md`` carries no identifier, so it is found by its date
  and the opening words of its Change cell (:data:`REACTIVATION_ROW`): exactly one dated table row with exactly seven
  cells. Rows are parsed by the rule of ``stageio.freeze`` (``| 20`` rows, ``|``-separated cells); its helpers read the
  checkout's file directly, so the parse is repeated here on explicit bytes. Supersession is a reviewed, structured
  reference, never a text match (the free-text scan tripped on A7-SCI-20261022-K02, which accepts the reactivation):
  :data:`SUPERSEDING_ROWS` lists the ids of the amendment rows that supersede the reactivation row (empty: none
  does), and any listed id refuses, whether a row carries exactly that id (:data:`ROW_ID_RE`, the leading id of its
  Section cell) or none does (the table and the amendments then disagree). The working copy's amendments are read,
  and their SHA-256 bound, only in a synthetic run: a real run must read them at the protocol tag and holds at
  :data:`PENDING_TAGGED_AMENDMENTS` until a reader exists. A ``(pending ...)`` Tag cell is not refused, because the tag
  itself is ``PROTOCOL_TAG.json``.
* P2. One full-train encoder per factorial cell (``configs/v4/study_v4.yaml`` ``cells``, which must be
  ``results_record.FACTORIAL``) and fine-tuning seed (``seeds.finetune``): 4 x 5 = 20 from the frozen configuration,
  never a literal. The selection-seed full slot of each cell (``configs/v4/finetune.yaml`` ``lr_selection``, read
  from the repository root and bound in the record as :data:`FINETUNE`; :func:`planned_encoders` and
  :class:`Freeze2Plan` require it and the study, so every selection reader gets the bound bytes and never this
  checkout's file: seed-17 review of 871cce8, LOW 3, and a332837 secondary review, S18) is the selected S06 run
  ``S06-<cell>-s17-lr<x>`` (SPEC L931; ``train/finetune.py``; request 2217 and :data:`SEED17_DISPOSITION`), resolved
  through ``stageio.selection.read_bound_selection``: the S06 selection delivered at ``S06/lr_selection.json``
  (stream 2's ``check_selection``), bound with its slots and their record and weights hashes by the inventory
  ``freeze/encoders_inventory.json`` that ``FROZEN_ENCODERS.json`` binds; a non-selected S06 run, an
  ``S07-<cell>-s17`` alias, a missing or inconsistent slot or an altered binding is refused. The other slots are
  ``S07-<cell>-s<seed>``. A real run holds at :data:`PENDING_SEED17_FIT_MAPPING` before it reads any of this. Every
  other ``FROZEN_ENCODERS.json`` entry must be recognized from the same configuration: a
  full-train fit of ``reference_cells`` (frozen, never an S18 encoder); a W2b pretraining-sensitivity fit
  ``S07-<cell>-pt<p>-s<seed>`` (``seeds.pretraining_variance_sensitivity`` of the cell's backbone) at the selection
  seed only, the one ``train/finetune.py`` ``build_sensitivity_wave`` plans (``lr_selection.seed``), excluded; an S08
  cross-fit fit; the S09 detector fit ``S09-<DETECTOR_KEY>-s<seed>`` (:data:`DETECTOR_KEY` mirrors
  ``train.detector.DETECTOR_KEY``, which imports torch), excluded, whose seed comes from the trainer's own frozen
  source, ``configs/base_model/detector.yaml`` ``training.seed_primary`` (:data:`DETECTOR_CONFIG`, read from the
  repository root and bound in the record), and must equal ``seeds.primary_bundle`` (a drift is refused, never
  resolved here; a332837 secondary review, S18); or the inventory itself, under its path. Anything else, a
  non-selected S06 run or a W2b fit at another seed included, is refused as extra: S18 invents no Freeze 2 form
  that no reviewed owner format plans (same review). Each planned checkpoint verifies by the torch-free
  checks of ``stageio.inputs.load_checkpoint``: exactly its three files; the bytes match the sidecar; the fit record's
  schema, fit id, stage and role (S07 ``full``; for the selected S06 run ``S06``, ``lr_select`` and the selected
  rate, in the spec too), ``cell_id``, ``backbone`` (the configuration's), ``seed``, ``fold`` null and status
  ``completed``, with ``finished_utc`` and ``run_id``; its ``spec`` is the one ``inputs.spec`` binds and is planned for
  this fit (fit id, cell, seed, fold); strict fp32 without autocast; one weights digest across the bytes,
  ``outputs.selected_weights`` and ``metrics.best.sha256`` (``metrics.selected_weights_file`` names the weights);
  ``outputs.selected_state`` equals ``metrics.best.state_sha256``; a synthetic fit (of the fixture architecture) only
  in a synthetic run root and a real one never there. Not mirrored, because they need torch or the frozen head order
  and belong to the extraction step (not built): ``spec.heads``, the loaded state's hash, its dtypes and finiteness,
  and the strict load. ``extract.latents.require_frozen_checkpoint`` then confirms the marker records that digest, and
  for the selected S06 run ``BoundSelection.check_fit`` that its record is the one the selection consumed and the
  inventory binds. ``check_selection`` takes its cell ids from ``models.factory``, which imports torch, so P2 of
  a synthetic run imports torch through ``selection.read_bound_selection`` -> ``train.fit_spec.check_selection`` ->
  ``fit_spec._cells`` -> ``models.factory`` (stream 2's adapter review 20261023-0428, Q2, recommends keeping that
  import: S18 runs in ``cxr-audit-env``; ``train/`` and ``models/`` are not changed here). As in
  ``stageio.inputs.load_checkpoint``, every S07 encoder (all of a factorial cell) must have been planned from the
  bound selection (``BoundSelection.check_planned_fit``: the record's and the spec's ``run_id`` are the selection's
  run, the spec's ``lr_selection_sha256`` is the bound digest, and the record's and the spec's ``learning_rate`` are
  the rate selected for the cell), so the selection is read even without a selection-seed slot; and, as at S10 and
  S11, it must start from the primary trunk (``selection.check_primary_trunk``: ``spec.pretrain_seed`` is the primary
  seed of the backbone in ``configs/v4/pretraining.yaml``, read from the repository root and bound in the record as
  :data:`PRETRAINING`), so a W2b-trunk spec under an S07 encoder id is refused with that reason; W2b's own
  ``S07-<cell>-pt<p>-s17`` fits are excluded above. P2 verifies no S08 fit (it only recognizes them).
* P3. ``stageio.freeze.require_freeze_mode`` (the freeze's recorded mode equals the run's) and
  ``stageio.freeze.frozen`` over every file ``FROZEN.json`` binds. Then ``stageio.mimic_crosswalk.verify_bound`` (kit
  K46, integrator Q-XW-14): the crosswalk snapshot at its mode's exact location (``other``:
  ``mimic/SYNTHETIC_CROSSWALK.json``, :data:`SYNTHETIC_CROSSWALK`, or the reserved real ``mimic/MIMIC_CROSSWALK.json``
  once :data:`CROSSWALK_BINDING` names it), whose bytes hash to the completed marker's entry and pass the content check
  (schema, canonical bytes, mode, source configuration ``configs/v4/mimic_crosswalk.yaml`` equal to the current file,
  PI record, amendment, mapping; for a real one also no PROVISIONAL row and a configuration SHA-256 that
  :data:`APPROVED_CROSSWALK_CONFIGS` maps to the amendment), on every S18 use and before any later input is read
  (``repo_root`` holds the configuration).
* P4. The access date is the reactivation row's date (2026-10-20), the very date P1 matches the row by, so P4 tests
  only the configured cut-off (``configs/v4/gates.yaml`` ``mimic.access_cutoff``; "by 6 November" includes the day)
  and the absence of ``RESULTS_FREEZE.json`` (``eval.manuscript.FREEZE_PATH``) in the run root, observed again at
  publication; the record keeps no copy of the fixed date. ``data.mimic.ACCESS_CUTOFF`` is not read, and the stale
  ``mimic.status`` (D55) is never read as a gate. Each refusal is a :class:`MimicBlocked` typed by the D46 condition
  that failed (``results_record.D46_REASONS``: ``D46_ACCESS_AFTER_CUTOFF``, an access condition, or
  ``D46_S18_NOT_FINISHED_BEFORE_S19``, an applicability condition; the labels are PROPOSED, contract Q8), so a caller
  keeps access and applicability apart and never relabels either as an estimability NE (a332837 secondary review,
  S18).
* P5. Both times come from the inputs document (SOP-03 §4 item 5) and carry a UTC offset; the freeze commit time must
  strictly precede the earliest label download as instants. That document is not authenticated, so a real run holds
  at :data:`PENDING_LABEL_BLIND_EVIDENCE` (who writes it and how both times are authenticated is a question); once
  :data:`SAMPLE_FREEZES` is filled, its ``sample_freeze_commit`` must also equal the commit of the freeze's reviewed
  row (:func:`check_freeze_commit`).
* P6. Hash comparison only; the manifest is never parsed. A synthetic run reads the sample freeze only from the run
  root (:data:`SYNTHETIC_SAMPLE_FREEZE`, which must say ``synthetic: true`` and never hash to a reviewed real freeze,
  so a copy of the repository's freeze is refused) and never reads the repository's :data:`SAMPLE_FREEZE`; the
  manifest path it records must be a relative path that resolves inside the run root (``results_record.contained``:
  no absolute path, no ``..``, no symbolic link or junction). Its committed hash is the inputs document's own value: a
  consistency check between two run-root documents, no authority. A real run reads the repository's
  :data:`SAMPLE_FREEZE`, whose SHA-256 must be in :data:`SAMPLE_FREEZES`, and the manifest at the path it records,
  which must be contained in the declared root :data:`MANIFEST_ROOT` the same way (a relative path, or an absolute
  one lexically under the root, then ``contained``); without a declared root it holds at
  :data:`PENDING_SAMPLE_FREEZE_RECORD`, and it gets there only once every hold is lifted. The declared root must be an
  existing local directory reached through an unlinked chain (``selection.run_root_chain``: neither the root nor any
  ancestor a symbolic link, junction or reparse point, no ``..``, no alias, no UNC or device path); its value comes
  only from the actual reviewed workstation source/freeze receipt (S1), never from the proposer or a synthetic path,
  and binding that receipt and the root's identity in the record is open (a332837 secondary review). ``reverify``
  resolves the manifest again through the same containment check before it re-hashes it. Limit: containment by
  resolved path cannot detect a hard link to a file outside the root (a hard link is an ordinary directory entry, not
  a link ``contained`` can see). The record cites the rule as SPEC 4.0.0 §4.3 and keeps the freeze's own ``rule``
  text ("3.0.0 Section 4.3"), as the e6ddb55 review (N1) requires.
* P7. The declared place must be a stage-graph place (``stages.WHERE``) that S18 is declared for
  (``stages.get_stage("S18").where``), the workstation; ``gates.yaml`` ``mimic.where`` must be ``workstation_only``;
  no Modal runtime identity (the variables ``cloud.modal_app`` records) may be set; and no Colab runtime may be
  detected: any ``COLAB_*`` or ``GOOGLE_COLAB_*`` environment variable (:data:`COLAB_PREFIXES`, ``COLAB_RELEASE_TAG``
  among them; Gemini review of a332837, finding 2) or an importable ``google.colab``
  (``importlib.util.find_spec``, which may import the parent namespace package ``google`` but never ``google.colab``).
  A non-workstation place is refused with the upload allowlist's own reason (``cloud.allowlist.check_item`` refuses
  every MIMIC dataset for every destination).
* Unblinded partitions. The record keeps the Unblinded cell of the reactivation row verbatim. It keeps no gate state
  at S18 start: P3 requires ``FROZEN.json``, which opens every outcome gate, so that state would always list every
  partition and say nothing about which partitions were read (contract §5 asks for the partitions unblinded at the
  start of S18: a question).
* Outputs. Each planned output id (from the scope document) is ``NE`` with reason :data:`NOT_COMPUTED` while
  :data:`NOT_BUILT` is non-empty; ``OK`` (reason ``null``) or ``NE`` with its own reason (contract §5) is reserved for
  an output a built step computed. ``BLOCKED_DATA_ACCESS`` never appears in an S18 record (contract §6, the proposed
  no-placeholder check), because a blocked branch publishes no S18 record at all: neither as a status nor as the
  reason of an ``NE`` (``results_record.is_blocked_reason``: ``BLOCKED_DATA_ACCESS`` itself, the D46 refusal texts of
  P4, which name it, the typed D46 labels, and the D55 follow-up-paper texts).
* Publication. The record is published once by the ``EXPECTED_SCOPE`` rule (fsynced partial, read back, every
  captured input rechecked and every checkpoint, bound freeze file and the manifest re-verified, then an atomic
  no-overwrite ``os.link``; an existing different record is preserved and refused). ``publish_expected_scope`` is
  bound to its own schema and path, so the rule is implemented here with its ``Capture`` and recheck.
"""

from __future__ import annotations

import os
import re
import tempfile
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime
from importlib.util import find_spec
from pathlib import Path
from typing import Any

from cxr_audit.cloud.allowlist import CloudPolicyError, UploadItem, check_item
from cxr_audit.eval.expected_scope import (
    Capture,
    ScopeError,
    _protocol,
    _run_truth,
    strict_json,
    strict_yaml,
)
from cxr_audit.eval.manuscript import FREEZE_PATH as RESULTS_FREEZE
from cxr_audit.eval.results_record import (
    D46_ACCESS_AFTER_CUTOFF,
    D46_REASONS,
    D46_S18_NOT_FINISHED_BEFORE_S19,
    FACTORIAL,
    ID_RE,
    RecordError,
    artifact_path_ok,
    contained,
    is_blocked_reason,
)
from cxr_audit.extract.latents import CheckpointNotFrozen, require_frozen_checkpoint
from cxr_audit.provenance import gating
from cxr_audit.provenance.fit_record import fit_id as record_fit_id
from cxr_audit.provenance.hashing import (
    canonical_json,
    is_sha256,
    sha256_bytes,
    sha256_file,
    sha256_json,
)
from cxr_audit.stageio import mimic_crosswalk, selection
from cxr_audit.stageio.contract import ContractError
from cxr_audit.stageio.freeze import (
    AMENDMENTS,
    BUNDLE_GROUPS,
    entries,
    frozen,
    require_freeze_mode,
)
from cxr_audit.stageio.inputs import (
    BEST_WEIGHTS,
    FIT_FILES,
    FIT_RECORD,
    FIT_RECORD_SCHEMA,
    SYNTHETIC_FIT,
)
from cxr_audit.stageio.layout import FOLDS, Layout
from cxr_audit.stageio.synthetic import SYNTHETIC_ARCH
from cxr_audit.stages import WHERE, get_stage

RECORD_SCHEMA = "cxr_audit.mimic_stage/1"                    # PROPOSED (contract §5)
RECORD_PATH = "results/MIMIC_STAGE.json"                    # PROPOSED (contract §5)
INPUTS_SCHEMA = "cxr_audit.mimic_stage_inputs/1"             # PROPOSED with this module
INPUTS_PATH = "mimic/S18_INPUTS.json"                       # PROPOSED with this module
SCOPE_SCHEMA = "cxr_audit.mimic_scope/1"                     # PROPOSED with this module (contract P8; Q2)
SCOPE_PATH = "mimic/MIMIC_SCOPE.json"                       # PROPOSED with this module (a real location is Q2)
SYNTHETIC_CROSSWALK = mimic_crosswalk.SYNTHETIC_BINDING     # (FROZEN.json map, path) of a synthetic run only
SYNTHETIC_SAMPLE_FREEZE = "mimic/SYNTHETIC_SAMPLE_FREEZE.json"      # PROPOSED: a synthetic run's sample freeze
GATES = "configs/v4/gates.yaml"                             # mimic.access_cutoff (D46) and mimic.where
STUDY = "configs/v4/study_v4.yaml"                          # cells x seeds.finetune: the planned encoders
FINETUNE = "configs/v4/finetune.yaml"                       # lr_selection: the selection-seed slots and the grid
PRETRAINING = "configs/v4/pretraining.yaml"                 # runs: the primary trunk seed of each backbone
DETECTOR_CONFIG = "configs/base_model/detector.yaml"        # training.seed_primary: the S09 trainer's own seed source
SAMPLE_FREEZE = "protocol/mimic_sample_freeze.json"         # SOP-03 §4 item 3 (committed in e6ddb55); real runs only
SAMPLE_RULE = "SPECIFICATION.md 4.0.0 §4.3"
REACTIVATION_ROW = ("2026-10-20", "Reactivate MIMIC in this paper on PI instruction")   # date, Change cell opening
ROW_ID_RE = re.compile(r"^\**(A[0-9]+-[A-Z]+-[0-9]{8}(?:-[A-Za-z0-9]+)?)\**(?![A-Za-z0-9-])")   # Section cell's id
AMENDMENT_CELLS = 7            # Date, Tag, Section or file, Change, Reason, Unblinded partitions at the time, Post hoc
SECTION_CELL = 2
UNBLINDED_CELL = 5
LR_SELECT_RE = re.compile(r"^S06-(?P<cell>[a-z0-9_]+)-s(?P<seed>[0-9]+)-lr[0-9]e[-+][0-9]+$")   # fit_record.fit_id
DETECTOR_KEY = "frcnn_r50_fpn"                              # train.detector.DETECTOR_KEY (that module imports torch)
SEED17_REQUEST = "request 20261022-2217 (seed-17 full-train fit id mismatch)"
SEED17_DISPOSITION = "requests/20261022_S3_seed17_selected_S06_identity_disposition.md"   # integrator, 22 Oct
WORKSTATION = "workstation"
WORKSTATION_ONLY = "workstation_only"                       # gates.yaml mimic.where
MODAL_RUNTIME = ("MODAL_TASK_ID", "MODAL_IMAGE_ID")         # what cloud.modal_app records as the Modal runtime
COLAB_PREFIXES = ("COLAB_", "GOOGLE_COLAB_")               # COLAB_RELEASE_TAG, GOOGLE_COLAB_* and the like
COLAB_MODULE = "google.colab"
COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")
DATE_RE = re.compile(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$")
OUTPUT_STATUSES = ("OK", "NE")
NOT_COMPUTED = "s18_step_not_built"                         # PROPOSED: the NE reason of an output no step computed
ABSENT = "absent"
PENDING_TAGGED_AMENDMENTS = "PENDING_TAGGED_AMENDMENTS"
PENDING_SEED17_FIT_MAPPING = "PENDING_SEED17_FIT_MAPPING"
PENDING_MIMIC_CROSSWALK = "PENDING_MIMIC_CROSSWALK"
PENDING_LABEL_BLIND_EVIDENCE = "PENDING_LABEL_BLIND_EVIDENCE"
PENDING_SAMPLE_FREEZE_RECORD = "PENDING_SAMPLE_FREEZE_RECORD"
PENDING_MIMIC_SCOPE = "PENDING_MIMIC_SCOPE"
PENDING_S18_STEPS = "PENDING_S18_STEPS"
HOLD_ORDER = (PENDING_TAGGED_AMENDMENTS, PENDING_SEED17_FIT_MAPPING, PENDING_MIMIC_CROSSWALK,      # P1, P2, P3,
              PENDING_LABEL_BLIND_EVIDENCE, PENDING_SAMPLE_FREEZE_RECORD, PENDING_MIMIC_SCOPE,   # P5, P6, P8,
              PENDING_S18_STEPS)                                                                  # SOP-03 §5 steps
# The authority tables. None is filled: each changes only through a PI decision and a reviewed amendment, never at run
# time and never from a document's own fields. CROSSWALK_BINDING is the (FROZEN.json map, run-root path) of the
# frozen MIMIC crosswalk (Q1); Q-XW-14 reserves mimic_crosswalk.REAL_BINDING, the only value stageio.mimic_crosswalk
# accepts, and reserving is not activating; APPROVED_CROSSWALK_CONFIGS maps the SHA-256 of each approved
# configs/v4/mimic_crosswalk.yaml (its exact bytes) to its amendment id, which must be mimic_crosswalk.AMENDMENT (K46
# review m1: content, not only location; approval is not activation); APPROVED_MIMIC_SCOPES maps the SHA-256 of each
# approved MIMIC scope document to its amendment row (Q2); SAMPLE_FREEZES maps the committed SHA-256 of
# protocol/mimic_sample_freeze.json to (its reviewed record row, the sample-freeze commit that row records)
# (A7-REC-20261021-MIMIC is a draft); MANIFEST_ROOT is the declared workstation root the real sample manifest must lie
# in (P6), filled only from the actual reviewed workstation source/freeze receipt (S1) and an unlinked root, never by
# the proposer or with a synthetic path; SUPERSEDING_ROWS maps the id of each amendment row that supersedes the 20
# October reactivation row to the reviewed record saying so (P1; none does).
CROSSWALK_BINDING: tuple[str, str] | None = None
APPROVED_CROSSWALK_CONFIGS: Mapping[str, str] = {}
APPROVED_MIMIC_SCOPES: Mapping[str, str] = {}
SAMPLE_FREEZES: Mapping[str, tuple[str, str]] = {}
MANIFEST_ROOT: str | None = None
SUPERSEDING_ROWS: Mapping[str, str] = {}
# SOP-03 §5 steps and the contract questions they await. Read order (PI, A7 Q4/K48): the MIMIC outcomes these steps
# would read are read only after the S17 conclusions are recorded; documented here, no behaviour (module docstring).
NOT_BUILT = (
    ("reference_tables", ("Q1", "Q9", "Q12")),
    ("extract_latents", ("Q6",)),
    ("apply_frozen_bundle", ("Q13",)),
    ("estimands", ("Q2", "Q13")),
    ("aggregates", ("Q2", "Q9")),
)
INPUTS_FIELDS = ("schema", "synthetic", "sample_freeze_sha256", "sample_freeze_commit", "sample_freeze_committed_utc",
                 "first_label_download_utc")
SCOPE_FIELDS = ("schema", "synthetic", "outputs")
OUTPUT_FIELDS = ("id", "status", "reason")
RECORD_FIELDS = ("schema", "synthetic", "protocol", "config", "freeze_markers", "crosswalk", "sample", "encoders",
                 "row_alignment", "label_blind", "access", "place", "unblinded", "scope", "outputs", "verify_on_mount",
                 "inputs", "not_built")
REF_FIELDS = ("root", "path", "sha256")
PROTOCOL_FIELDS = ("marker", "amendments", "reactivation_row")
MARKER_REF_FIELDS = (*REF_FIELDS, "tag", "tag_commit")
ROW_FIELDS = ("date", "sha256")
CONFIG_FIELDS = ("gates", "study", "finetune", "pretraining", "detector")
CROSSWALK_FIELDS = ("group", "path", "sha256")
SAMPLE_FIELDS = ("freeze", "manifest_sha256", "rule", "freeze_rule_text")
LABEL_BLIND_FIELDS = ("sample_freeze_commit", "sample_freeze_committed_utc", "first_label_download_utc")
ACCESS_FIELDS = ("cutoff", "results_freeze")
UNBLINDED_FIELDS = ("at_reactivation",)
NOT_BUILT_FIELDS = ("step", "questions")


class MimicStageError(ContractError):
    """An S18 prerequisite, input or record is missing, malformed or fails its check; nothing is published."""


class MimicHold(MimicStageError):
    """S18 is held by an open decision (a named hold); ``holds`` lists the hold names."""

    def __init__(self, holds: Sequence[tuple[str, str]]) -> None:
        self.holds = tuple(name for name, _ in holds)
        super().__init__("; ".join(f"{name}: {why}" for name, why in holds))


class MimicBlocked(MimicStageError):
    """A D46 condition failed (SPEC §4.6 inclusion cut-off; P4): S18 is not run and every MIMIC output is
    ``BLOCKED_DATA_ACCESS``. ``condition`` is the typed label (``results_record.D46_REASONS``) and ``kind`` what it
    tests, ``access`` or ``applicability`` (PROPOSED tags, like the labels); neither is an estimability NE."""

    def __init__(self, condition: str, message: str) -> None:
        if condition not in D46_REASONS:
            raise ValueError(f"{condition!r} is not a D46 condition {sorted(D46_REASONS)}")
        self.condition, self.kind = condition, D46_REASONS[condition]
        super().__init__(message)


# --- strict parsing ------------------------------------------------------------------------------------------------

def _json(raw: bytes, source: str) -> Any:
    try:
        return strict_json(raw, source)
    except ScopeError as exc:
        raise MimicStageError(str(exc)) from None


def _yaml(raw: bytes, source: str) -> Any:
    try:
        return strict_yaml(raw, source)
    except ScopeError as exc:
        raise MimicStageError(str(exc)) from None


def _read(cap: Capture, root: str, rel: str, what: str) -> tuple[bytes, dict[str, str]]:
    try:
        return cap.read(root, rel)
    except (RecordError, OSError) as exc:                  # ScopeError is a RecordError
        raise MimicStageError(f"{what}: {exc}") from None


def _exact(data: Any, fields: Sequence[str], where: str) -> Mapping[str, Any]:
    if not isinstance(data, Mapping) or sorted(data) != sorted(fields):
        got = sorted(data) if isinstance(data, Mapping) else type(data).__name__
        raise MimicStageError(f"{where}: the fields {got} are not exactly {sorted(fields)}")
    return data


def _day(value: Any, where: str) -> date:
    try:
        if isinstance(value, str) and DATE_RE.match(value):
            return date.fromisoformat(value)
    except ValueError:
        pass
    raise MimicStageError(f"{where}: {value!r} is not a YYYY-MM-DD date")


def _moment(value: Any, where: str) -> datetime:
    try:
        moment = datetime.fromisoformat(value) if isinstance(value, str) else None
    except ValueError:
        moment = None
    if moment is None or moment.utcoffset() is None:
        raise MimicStageError(f"{where}: {value!r} is not an ISO 8601 time with a UTC offset")
    return moment


def _name(value: Any) -> bool:
    return isinstance(value, str) and bool(ID_RE.match(value))


def _ordered(holds: Sequence[tuple[str, str]]) -> list[tuple[str, str]]:
    """The holds in :data:`HOLD_ORDER`, each name once (its first reason)."""

    first: dict[str, str] = {}
    for name, why in holds:
        first.setdefault(name, why)
    return [(name, first[name]) for name in HOLD_ORDER if name in first]


# --- configuration and inputs --------------------------------------------------------------------------------------

def mimic_config(gates: Any) -> tuple[str, str]:
    """(access cut-off, place rule) of the frozen ``gates.yaml`` ``mimic:`` block (D46; SPEC §12.5). Its stale
    ``status`` (D55) is never read as a gate."""

    block = gates.get("mimic") if isinstance(gates, Mapping) else None
    if not isinstance(block, Mapping) or not isinstance(block.get("where"), str):
        raise MimicStageError(f"{GATES}: needs a mimic block with access_cutoff and where")
    _day(block.get("access_cutoff"), f"{GATES}: mimic.access_cutoff")
    return block["access_cutoff"], block["where"]


@dataclass(frozen=True)
class Freeze2Plan:
    """The ``FROZEN_ENCODERS.json`` entries S18 recognizes, all from ``study_v4.yaml`` (module docstring, P2)."""

    encoders: Mapping[str, tuple[str, int, str]]   # planned S07 S18 encoder -> (cell, seed, backbone)
    reference: frozenset[str]                      # full-train fits of reference_cells: frozen, never S18 encoders
    sensitivity: frozenset[str]                    # W2b pretraining-sensitivity fits at the selection seed: excluded
    crossfit: frozenset[str]                       # S08 cross-fit fits: not full-train fits
    detector: frozenset[str]                       # S09-<DETECTOR_KEY>-s<detector.yaml seed>: excluded (or none)
    cells: tuple[str, ...]
    seeds: tuple[int, ...]
    # the selection-seed full slots ("<cell>/s17/full" -> (cell, seed, backbone)), filled by the selected S06 runs
    # that the marker-bound selection names (stageio.selection), and the configuration that resolves them: the bound
    # finetune.yaml and study_v4.yaml, required (never None, which the selection readers would read as "this
    # checkout's file"; seed-17 review of 871cce8, LOW 3)
    selection_slots: Mapping[str, tuple[str, int, str]] = field(default_factory=dict)
    finetune: Mapping[str, Any] = field(kw_only=True)
    study: Mapping[str, Any] = field(kw_only=True)
    pretraining: Mapping[str, Any] = field(kw_only=True)   # pretraining.yaml: the primary trunk of each backbone

    def __post_init__(self) -> None:
        unbound = [name for name in ("finetune", "study", "pretraining")
                   if not isinstance(getattr(self, name), Mapping)]
        if unbound:
            raise MimicStageError(f"P2 Freeze 2: the plan needs the bound configuration {unbound} (the bytes S18 read "
                                  "from the repository root), never a fallback to this checkout's files")

    def kind(self, fid: str) -> str | None:
        """``encoder`` (a planned S07 encoder), ``reference``, ``sensitivity``, ``crossfit``, ``detector``,
        ``lr_select`` (an S06 run of a factorial cell at a fine-tuning seed: an encoder only when the bound selection
        selected it, :func:`check_encoders`), ``inventory`` (the Freeze 2 inventory bound under its path) or ``None``
        (not recognized)."""

        if fid == selection.INVENTORY:
            return "inventory"
        for kind, ids in (("encoder", self.encoders), ("reference", self.reference),
                          ("sensitivity", self.sensitivity), ("crossfit", self.crossfit),
                          ("detector", self.detector)):
            if fid in ids:
                return kind
        match = LR_SELECT_RE.match(fid)
        if match and match["cell"] in self.cells and int(match["seed"]) in self.seeds:
            return "lr_select"
        return None


def planned_encoders(study: Any, finetune: Any, *, pretraining: Any, detector: Any = None) -> Freeze2Plan:
    """The recognized Freeze 2 entries of ``study_v4.yaml``: one full-train fit per factorial cell (``cells``, which
    must be ``results_record.FACTORIAL``, each with its ``backbone``) and fine-tuning seed (``seeds.finetune``): an
    S07 fit, except the selection-seed full slot of ``finetune`` (``finetune.yaml``, required: never this checkout's
    by default), which the selected S06 run fills (:attr:`Freeze2Plan.selection_slots`, resolved by
    :func:`check_encoders`); the full-train and cross-fit fits of ``reference_cells``; the factorial cross-fit fits;
    the W2b fits of ``seeds.pretraining_variance_sensitivity`` at the selection seed (``train/finetune.py``
    ``build_sensitivity_wave`` plans no other); and the S09 detector fit at the seed of ``detector``
    (``configs/base_model/detector.yaml``, the trainer's ``training.seed_primary``), which must equal
    ``seeds.primary_bundle``. Without ``detector`` no detector entry is recognized (any S09 entry is then extra:
    never a seed chosen here). ``pretraining`` (``pretraining.yaml``, required: never this checkout's by default) gives
    each factorial backbone its one primary trunk seed (:func:`selection.primary_pretrain_seed`)."""

    finetune_cfg, where = finetune, f"P2 Freeze 2: {STUDY}"   # ``finetune`` names the seeds below
    if not isinstance(finetune_cfg, Mapping):
        raise MimicStageError(f"P2 Freeze 2: {FINETUNE} is required (the bound bytes S18 read), never this checkout's "
                              "file by default")
    cells = study.get("cells") if isinstance(study, Mapping) else None
    ids = [c.get("id") for c in cells] if isinstance(cells, list) and all(isinstance(c, Mapping) for c in cells) \
        else None
    if ids != list(FACTORIAL):
        raise MimicStageError(f"{where}: the factorial cells {ids} are not {list(FACTORIAL)}")
    backbone = {c["id"]: c.get("backbone") for c in cells}
    if not all(_name(b) for b in backbone.values()):
        raise MimicStageError(f"{where}: each factorial cell needs its backbone")
    seeds = study.get("seeds")
    finetune = seeds.get("finetune") if isinstance(seeds, Mapping) else None
    if not (isinstance(finetune, list) and finetune and all(type(s) is int for s in finetune)
            and len(set(finetune)) == len(finetune)):
        raise MimicStageError(f"{where}: seeds.finetune must list distinct integer seeds")
    sens = seeds.get("pretraining_variance_sensitivity") or {}
    if not (isinstance(sens, Mapping) and all(isinstance(v, list) and all(type(p) is int for p in v)
                                              for v in sens.values())):
        raise MimicStageError(f"{where}: seeds.pretraining_variance_sensitivity maps backbones to integer seeds")
    primary = seeds.get("primary_bundle")
    if type(primary) is not int or primary not in finetune:
        raise MimicStageError(f"{where}: seeds.primary_bundle must be one of the fine-tuning seeds")
    lr_selection = finetune_cfg.get("lr_selection")
    if not (isinstance(lr_selection, Mapping) and type(lr_selection.get("seed")) is int
            and isinstance(lr_selection.get("grid"), list)):
        raise MimicStageError(f"P2 Freeze 2: {FINETUNE}: lr_selection needs its integer seed and its grid")
    detector_seeds: tuple[int, ...] = ()
    if detector is not None:                  # the trainer's frozen seed source is the authority (a332837 review)
        training = detector.get("training") if isinstance(detector, Mapping) else None
        seed = training.get("seed_primary") if isinstance(training, Mapping) else None
        if type(seed) is not int or seed <= 0:
            raise MimicStageError(f"P2 Freeze 2: {DETECTOR_CONFIG}: training.seed_primary must be a positive integer "
                                  "(the S09 trainer's seed)")
        if seed != primary:
            raise MimicStageError(f"P2 Freeze 2: {DETECTOR_CONFIG} training.seed_primary {seed} differs from {STUDY} "
                                  f"seeds.primary_bundle {primary}: the detector trainer's seed is the authority, and "
                                  "S18 refuses the drift instead of choosing either value")
        detector_seeds = (seed,)
    try:                                      # every factorial backbone has one primary trunk (check_primary_trunk)
        for name in sorted(set(backbone.values())):
            selection.primary_pretrain_seed(name, pretraining=pretraining)
    except selection.SelectionError as exc:
        raise MimicStageError(f"P2 Freeze 2: {PRETRAINING}: {exc}") from None
    configs = {"finetune": finetune_cfg, "study": study}

    def slot_id(cell: str, seed: int, fit: str) -> str:            # never the selection-seed full slot of a cell
        return selection.resolve_fit_id(cell, seed, fit, **configs)

    reference, crossfit = set(), {slot_id(c, s, f"fold{k}") for c in ids for s in finetune for k in FOLDS}
    refs = study.get("reference_cells") or []
    for ref in refs if isinstance(refs, list) else [refs]:
        if not (isinstance(ref, Mapping) and _name(ref.get("id")) and isinstance(ref.get("fits"), list)
                and isinstance(ref.get("seeds"), list) and all(type(s) is int for s in ref["seeds"])):
            raise MimicStageError(f"{where}: each reference cell needs an id, integer seeds and its fits")
        for fit in ref["fits"]:
            try:
                fids = {slot_id(ref["id"], s, fit) for s in ref["seeds"]}
            except (ValueError, selection.SelectionError) as exc:
                raise MimicStageError(f"{where}: {ref['id']}: {exc}") from None
            (reference if fit == "full" else crossfit).update(fids)
    s17 = lr_selection["seed"]                   # train/finetune.py build_sensitivity_wave plans W2b at it, no other
    sensitivity = {record_fit_id("S07", f"{c}-pt{p}", s17) for c in ids for p in sens.get(backbone[c], ())}
    fits = {record_fit_id("S09", DETECTOR_KEY, s) for s in detector_seeds}   # train/detector.py make_fit_id
    slots = {selection.slot_key(c, s, "full"): (c, s, backbone[c]) for c in ids for s in finetune
             if selection.is_selection_slot(c, s, "full", **configs)}
    encoders = {slot_id(c, s, "full"): (c, s, backbone[c]) for c in ids for s in finetune
                if selection.slot_key(c, s, "full") not in slots}
    return Freeze2Plan(encoders, frozenset(reference), frozenset(sensitivity), frozenset(crossfit),
                       frozenset(fits), tuple(ids), tuple(finetune), slots, finetune=finetune_cfg, study=study,
                       pretraining=pretraining)


def check_inputs(data: Any, synthetic: bool) -> dict[str, Any]:
    """The inputs document (PROPOSED): exactly its fields, its schema and the run root's synthetic truth."""

    _exact(data, INPUTS_FIELDS, INPUTS_PATH)
    if data["schema"] != INPUTS_SCHEMA or data["synthetic"] is not synthetic \
            or not is_sha256(data["sample_freeze_sha256"]):
        raise MimicStageError(f"{INPUTS_PATH}: needs schema {INPUTS_SCHEMA}, synthetic {synthetic} (the run root's "
                              "truth) and the SHA-256 of the committed sample freeze")
    return dict(data)


# --- prerequisites -------------------------------------------------------------------------------------------------

def colab_runtime(environ: Mapping[str, str]) -> list[str]:
    """What betrays a Colab runtime: the ``COLAB_*`` and ``GOOGLE_COLAB_*`` environment variables
    (:data:`COLAB_PREFIXES`) and an importable ``google.colab`` (looked up with ``importlib.util.find_spec``, never
    imported)."""

    found = sorted(k for k in environ if k.startswith(COLAB_PREFIXES))
    try:
        importable = find_spec(COLAB_MODULE) is not None
    except (ImportError, ValueError):                       # no parent package google
        importable = False
    return found + ([COLAB_MODULE] if importable else [])


def check_place(place: Any, *, environ: Mapping[str, str], config_where: Any) -> str:
    """P7, workstation only (SPEC §12.5; SOP-03 §5 "Where"; module docstring)."""

    if place not in WHERE:
        raise MimicStageError(f"P7 place: {place!r} is not a place of the stage graph {WHERE}")
    if place != WORKSTATION or place not in get_stage("S18").where:
        reason = "S18 is declared for the workstation only"
        try:
            check_item(UploadItem("mimic", "external_mimic", "manifest", SAMPLE_FREEZE, "0" * 64, 0), place)
        except CloudPolicyError as exc:
            reason = str(exc)
        raise MimicStageError(f"P7 place: S18 never runs on {place!r}: {reason}")
    if config_where != WORKSTATION_ONLY:
        raise MimicStageError(f"P7 place: {GATES} mimic.where is {config_where!r}, not {WORKSTATION_ONLY!r}")
    running = [k for k in MODAL_RUNTIME if environ.get(k)]
    if running:
        raise MimicStageError(f"P7 place: this process runs in a Modal container ({running} set); MIMIC is processed "
                              "on the workstation only (PhysioNet DUA)")
    colab = colab_runtime(environ)
    if colab:
        raise MimicStageError(f"P7 place: this process runs in a Colab runtime ({colab}); MIMIC is processed on the "
                              "workstation only (PhysioNet DUA)")
    return place


def real_run_holds() -> list[tuple[str, str]]:
    """The holds a real run stops at today, in :data:`HOLD_ORDER` (module docstring). The table-based ones lift when a
    reviewed amendment fills their table; the others only with the reviewed increment that builds or decides them."""

    held = [(PENDING_TAGGED_AMENDMENTS, (f"no reader of {AMENDMENTS} at the protocol tag exists (no Git is run), and "
                                         "the working copy's amendments are bound only in a synthetic run (P1)")),
            (PENDING_SEED17_FIT_MAPPING, ("the seed-17 full-train encoders are the selected S06 runs "
                                          "S06-<cell>-s17-lr<x> (SPEC L931; train/finetune.py), never an "
                                          f"S07-<cell>-s17 fit ({SEED17_REQUEST}); the integrator disposition "
                                          f"{SEED17_DISPOSITION} approves resolving the selection-seed full slot "
                                          "through the authenticated S06 selection record (stageio.selection, "
                                          "exercised on synthetic runs), and a real run stays held until the "
                                          "integrator accepts that increment (P2)"))]
    if CROSSWALK_BINDING is None:
        group, rel = mimic_crosswalk.REAL_BINDING
        held.append((PENDING_MIMIC_CROSSWALK, ("no reviewed amendment activates the MIMIC crosswalk: Q-XW-14 reserves "
                                               f"FROZEN.json {group}:{rel}, "
                                               "and CROSSWALK_BINDING stays None until exact reviewed code, approved "
                                               "amendment integration, an actual frozen snapshot and every gate "
                                               "permit activation (SPEC §4.6 consequence 5; P3)")))
    held.append((PENDING_LABEL_BLIND_EVIDENCE, ("the sample-freeze commit time and the earliest label download come "
                                                f"from the unauthenticated run-root document {INPUTS_PATH}; who "
                                                "writes it and how both times are authenticated (SOP-03 §4 item 5) "
                                                "is open (P5)")))
    p6 = [why for open_, why in ((not SAMPLE_FREEZES, (f"the committed SHA-256 of {SAMPLE_FREEZE} is recorded only "
                                                       "in the draft row A7-REC-20261021-MIMIC")),
                                 (MANIFEST_ROOT is None, "no root of the real sample manifest is declared")) if open_]
    if p6:
        held.append((PENDING_SAMPLE_FREEZE_RECORD, "; ".join(p6) + " (P6)"))
    if not APPROVED_MIMIC_SCOPES:
        held.append((PENDING_MIMIC_SCOPE, ("no bound inventory of the planned MIMIC outputs exists: the estimand "
                                           "list awaits Q2 (P8)")))
    if NOT_BUILT:
        held.append((PENDING_S18_STEPS, (f"the SOP-03 §5 steps {[step for step, _ in NOT_BUILT]} are not built, so "
                                         "no MIMIC output is computed and a record would carry planned outputs only "
                                         "(contract §5: all or nothing)")))
    return _ordered(held)


def check_holds(synthetic: bool) -> None:
    """The holds of a real run (:func:`real_run_holds`), before any input but the configuration and the synthetic
    marker is read."""

    if synthetic:
        return
    held = real_run_holds()
    if held:
        raise MimicHold(held)


def check_authority(doc: Mapping[str, Any]) -> None:
    """The holds on a real record: every open hold of :func:`real_run_holds`, and its crosswalk binding, scope, sample
    freeze and sample-freeze commit must be the reviewed ones."""

    held = real_run_holds()
    crosswalk, label = doc["crosswalk"], doc["label_blind"]
    if CROSSWALK_BINDING is None or (crosswalk.get("group"), crosswalk.get("path")) != CROSSWALK_BINDING:
        held.append((PENDING_MIMIC_CROSSWALK, "the crosswalk binding is not the reviewed one (Q1)"))
    if doc["scope"]["sha256"] not in APPROVED_MIMIC_SCOPES:
        held.append((PENDING_MIMIC_SCOPE, f"the MIMIC scope {doc['scope']['sha256']} is in no reviewed amendment (Q2)"))
    freeze_sha256 = doc["sample"]["freeze"]["sha256"]
    row = SAMPLE_FREEZES.get(freeze_sha256)
    if row is None or row[1] != label.get("sample_freeze_commit"):
        held.append((PENDING_SAMPLE_FREEZE_RECORD, (f"the sample freeze {freeze_sha256} and its commit are in no "
                                                    "reviewed record row")))
    if held:
        raise MimicHold(_ordered(held))


def row_id(line: str) -> str | None:
    """The identifier an amendment row carries: the leading ``A<n>-<KIND>-<YYYYMMDD>[-<suffix>]`` of its Section cell
    (bold or not), matched exactly; ``None`` for a row without one (the 20 October reactivation row has none)."""

    cells = [c.strip() for c in line.strip().strip("|").split("|")]
    match = ROW_ID_RE.match(cells[SECTION_CELL]) if len(cells) > SECTION_CELL else None
    return match.group(1) if match else None


def check_protocol(cap: Capture) -> dict[str, Any]:
    """P1, protocol identity (SPEC §4.6 reactivation item 6): the run root's ``PROTOCOL_TAG.json`` read exactly as
    the S19 expected scope reads it (``expected_scope._protocol``: ``gating.ProtocolTagMarker``, the tag
    ``protocol-v4.0.0`` and a 40-hex commit), exactly one row of the amendments that records the 20 October
    reactivation (:data:`REACTIVATION_ROW`), with seven cells, and no superseding row listed in the reviewed table
    :data:`SUPERSEDING_ROWS` (module docstring).
    Returns the bound refs, the row's date and hash and its Unblinded cell."""

    try:
        marker = _protocol(cap)
    except RecordError as exc:
        raise MimicStageError(f"P1 protocol: no valid protocol tag ({exc})") from None
    raw, ref = _read(cap, "repo", AMENDMENTS, "P1 protocol")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        raise MimicStageError(f"P1 protocol: {AMENDMENTS} is not UTF-8") from None
    day, opening = REACTIVATION_ROW
    rows, table = [], [line for line in text.splitlines() if line.startswith("| 20")]
    for k, line in enumerate(table):
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if cells[0] == day and len(cells) > 3 and cells[3].startswith(opening):
            rows.append((k, line, cells))
    if len(rows) != 1:
        raise MimicStageError(f"P1 protocol: {AMENDMENTS} holds {len(rows)} rows dated {day} whose Change opens with "
                              f"{opening!r}, not exactly one: the tagged protocol must record the reactivation")
    k, line, cells = rows[0]
    if len(cells) != AMENDMENT_CELLS:
        raise MimicStageError(f"P1 protocol: the reactivation row has {len(cells)} cells, not {AMENDMENT_CELLS}")
    if SUPERSEDING_ROWS:
        ids = {row_id(line) for line in table}
        carried = sorted(rid for rid in SUPERSEDING_ROWS if rid in ids)
        if carried:
            raise MimicStageError(f"P1 protocol: the amendment rows {carried} supersede the reactivation row "
                                  "(SUPERSEDING_ROWS): S18 runs only under a standing reactivation")
        raise MimicStageError(f"P1 protocol: SUPERSEDING_ROWS lists {sorted(SUPERSEDING_ROWS)}, which no row of "
                              f"{AMENDMENTS} carries: the reviewed table and the amendments disagree")
    return {"marker": marker, "amendments": ref,
            "reactivation_row": {"date": day, "sha256": sha256_bytes(line.encode("utf-8"))},
            "unblinded_at_reactivation": cells[UNBLINDED_CELL]}


def _checkpoint(layout: Layout, fid: str, cell: str, seed: int, backbone: str, synthetic: bool,
                slot: Mapping[str, Any] | None = None) -> tuple[str, dict[str, Any], str]:
    """The verified weights digest, the fit record and the fit record's file SHA-256 of one completed full-train fit:
    the torch-free checks of ``stageio.inputs.load_checkpoint`` (module docstring, P2); the weights are not loaded.
    ``slot`` (``stageio.selection.resolve_slot``) is given for the selected S06 run of a selection-seed slot."""

    folder, where = layout.fit_dir(fid), f"P2 Freeze 2: checkpoints/{fid}"
    if folder.is_symlink() or not folder.is_dir():
        raise MimicStageError(f"{where} is missing: S10 has not delivered {fid}")
    present = sorted(p.name for p in folder.iterdir())
    if present != sorted(FIT_FILES) or any((folder / n).is_symlink() or not (folder / n).is_file() for n in present):
        raise MimicStageError(f"{where}: a completed fit holds exactly the files {sorted(FIT_FILES)}, not {present}")
    digest = sha256_file(folder / BEST_WEIGHTS)
    try:
        recorded = (folder / f"{BEST_WEIGHTS}.sha256").read_text(encoding="utf-8").split()[0]
    except (OSError, UnicodeError, IndexError):
        recorded = None
    if recorded != digest:
        raise MimicStageError(f"{where}/{BEST_WEIGHTS}: its bytes do not match the SHA-256 sidecar")
    raw = (folder / FIT_RECORD).read_bytes()
    rec = _json(raw, f"{where}/{FIT_RECORD}")
    if not isinstance(rec, Mapping):
        raise MimicStageError(f"{where}/{FIT_RECORD} is not a JSON object")
    stage, role = (slot["stage"], slot["role"]) if slot is not None else ("S07", "full")
    expected = {"schema": FIT_RECORD_SCHEMA, "fit_id": fid, "stage": stage, "role": role, "cell_id": cell,
                "backbone": backbone, "seed": seed, "fold": None, "status": "completed"}
    if slot is not None:                                   # the selected S06 run: its rate is part of its identity
        expected["learning_rate"] = slot["learning_rate"]
    wrong = {k: rec.get(k) for k, v in expected.items()
             if rec.get(k) != v or isinstance(rec.get(k), bool) != isinstance(v, bool)}
    if wrong:
        raise MimicStageError(f"{where}/{FIT_RECORD}: {wrong} differ from the planned full-train fit")
    if not rec.get("finished_utc") or not (isinstance(rec.get("run_id"), str) and rec["run_id"]):
        raise MimicStageError(f"{where}/{FIT_RECORD}: a completed fit needs finished_utc and its run_id")
    spec, inputs = rec.get("spec"), rec.get("inputs")
    try:
        bound = isinstance(spec, Mapping) and isinstance(inputs, Mapping) and inputs.get("spec") == sha256_json(spec)
    except (TypeError, ValueError):
        bound = False
    if not bound:
        raise MimicStageError(f"{where}/{FIT_RECORD}: the planned spec is missing or not the one inputs.spec binds")
    if (spec.get("fit_id"), spec.get("cell"), spec.get("seed"), spec.get("fold")) != (fid, cell, seed, None) \
            or (slot is not None and (spec.get("stage"), spec.get("role"), spec.get("learning_rate"))
                != (stage, role, slot["learning_rate"])):
        raise MimicStageError(f"{where}/{FIT_RECORD}: the spec is planned for another fit")
    env = rec.get("numeric_environment")
    if not isinstance(env, Mapping) or env.get("precision") != "fp32" or env.get("autocast") is not False:
        raise MimicStageError(f"{where}/{FIT_RECORD}: the fit did not run in strict fp32 without autocast")
    outputs, metrics = rec.get("outputs"), rec.get("metrics")
    best = metrics.get("best") if isinstance(metrics, Mapping) else None
    if not isinstance(outputs, Mapping) or not isinstance(best, Mapping) \
            or not (outputs.get("selected_weights") == best.get("sha256") == digest) \
            or metrics.get("selected_weights_file") != BEST_WEIGHTS:
        raise MimicStageError(f"{where}: the weights digest differs between the file, outputs.selected_weights and "
                              "metrics.best")
    if not (is_sha256(outputs.get("selected_state")) and outputs["selected_state"] == best.get("state_sha256")):
        raise MimicStageError(f"{where}/{FIT_RECORD}: outputs.selected_state and metrics.best.state_sha256 disagree")
    if (SYNTHETIC_FIT in rec) is not synthetic:
        raise MimicStageError(f"{where}: a synthetic encoder is read only in a synthetic run root, and a real one "
                              "never there")
    if synthetic and rec[SYNTHETIC_FIT] != {"arch": SYNTHETIC_ARCH}:
        raise MimicStageError(f"{where}/{FIT_RECORD}: unknown synthetic architecture {rec[SYNTHETIC_FIT]!r}")
    return digest, dict(rec), sha256_bytes(raw)


def check_encoders(run_root: str | os.PathLike[str], plan: Freeze2Plan, *, synthetic: bool) -> dict[str, str]:
    """P2, Freeze 2 (SPEC §4.6 L570; SOP-03 §5 "Inputs"): ``FROZEN_ENCODERS.json`` validates; each selection-seed
    slot resolves through the marker-bound S06 selection (``stageio.selection.read_bound_selection``: the delivered
    selection, the inventory the marker binds, no non-selected S06 run frozen, no ``S07-<cell>-s17`` alias) to its
    selected S06 run; the marker lists exactly the planned encoders and otherwise only recognized fits and the
    inventory (:class:`Freeze2Plan`; any other S06 run is extra); and every planned checkpoint verifies against it, the
    selected S06 runs also against the selection and the inventory, and every S07 encoder was planned from that
    selection (``BoundSelection.check_planned_fit``: its run, ``lr_selection_sha256`` and rate) on the primary trunk
    (``selection.check_primary_trunk`` with the bound :data:`PRETRAINING`). Returns each encoder's verified SHA-256.
    A real run never reaches this check (:data:`PENDING_SEED17_FIT_MAPPING`, :func:`check_holds`)."""

    root = Path(run_root)
    try:                                       # the root chain first, before the marker is read (review m3)
        selection.run_root_chain(root)
    except selection.SelectionError as exc:
        raise MimicStageError(f"P2 Freeze 2: {exc}") from None
    try:
        marker = gating.read_marker(root, gating.FROZEN_ENCODERS)
    except gating.PartitionAccessError as exc:
        raise MimicStageError(f"P2 Freeze 2: {exc}") from None
    configs = {"finetune": plan.finetune, "study": plan.study}
    encoders: dict[str, tuple[str, int, str]] = dict(plan.encoders)
    slots: dict[str, dict[str, Any]] = {}
    bound = None
    if plan.selection_slots or encoders:          # every encoder is of a factorial cell: planned from the selection
        try:
            bound = selection.read_bound_selection(root, **configs)
            for cell, seed, backbone in plan.selection_slots.values():
                slot = selection.resolve_slot(cell, seed, "full", slots=bound, **configs)
                encoders[slot["fit_id"]], slots[slot["fit_id"]] = (cell, seed, backbone), slot
        except (selection.SelectionError, gating.PartitionAccessError) as exc:
            raise MimicStageError(f"P2 Freeze 2: {exc}") from None
    kinds = {fid: "encoder" if fid in encoders else plan.kind(fid) for fid in marker.checkpoints}
    missing = sorted(set(encoders) - set(kinds))
    extra = sorted(fid for fid, kind in kinds.items() if kind in (None, "lr_select"))
    if missing or extra:
        raise MimicStageError(f"P2 Freeze 2: {gating.FROZEN_ENCODERS} must list exactly the {len(encoders)} "
                              "planned full-train encoders (the selected S06 runs among them) and otherwise only "
                              "reference-cell, W2b sensitivity, S08 cross-fit or S09 detector fits and the inventory; "
                              f"missing {missing}, extra {extra}")
    layout, verified = Layout(root), {}
    for fid, (cell, seed, backbone) in sorted(encoders.items()):
        digest, rec, record_sha256 = _checkpoint(layout, fid, cell, seed, backbone, synthetic, slots.get(fid))
        try:
            require_frozen_checkpoint(root, fid, digest)
            if fid in slots:
                bound.check_fit(cell, seed, rec, digest, record_sha256)
            else:
                bound.check_planned_fit(fid, rec)
                selection.check_primary_trunk(fid, rec, pretraining=plan.pretraining)
        except (CheckpointNotFrozen, selection.SelectionError) as exc:
            raise MimicStageError(f"P2 Freeze 2: {exc}") from None
        verified[fid] = digest
    return verified


@dataclass(frozen=True)
class _Run:
    """The two attributes ``stageio.freeze.frozen`` and ``require_freeze_mode`` read from a stage context."""

    root: Path
    synthetic: bool


def check_crosswalk(run_root: str | os.PathLike[str], *, synthetic: bool,
                    repo_root: str | os.PathLike[str] | None = None) -> dict[str, str]:
    """P3, Freeze 3: ``FROZEN.json`` validates and records the run's mode, every file it binds is unchanged, and it
    binds the MIMIC crosswalk where :data:`CROSSWALK_BINDING` says (a synthetic run: :data:`SYNTHETIC_CROSSWALK`).
    Without a binding, or with none in the marker, S18 is held at :data:`PENDING_MIMIC_CROSSWALK` (Q1). The bound
    snapshot is then verified by ``stageio.mimic_crosswalk.verify_bound`` against the marker and the configuration of
    ``repo_root`` (default: this checkout). First of all, any :data:`CROSSWALK_BINDING` but ``None`` and the reserved
    tuple (``mimic_crosswalk.activated``: another location, a list, a string, a number, a short tuple) refuses as a
    :class:`MimicStageError`, before the marker is read."""

    try:                                                   # a malformed binding is typed, never a TypeError (K46 m1)
        mimic_crosswalk.activated()
    except mimic_crosswalk.CrosswalkError as exc:
        raise MimicStageError(f"P3 Freeze 3: {exc}") from None
    binding = SYNTHETIC_CROSSWALK if synthetic else CROSSWALK_BINDING
    if binding is None:
        raise MimicHold([(PENDING_MIMIC_CROSSWALK, "no MIMIC crosswalk binding exists (Q1)")])
    run = _Run(Path(run_root), synthetic)
    try:
        require_freeze_mode(run)
        marker = gating.read_marker(run.root, gating.FROZEN)
        for rel in sorted(entries(marker)):
            contained(run.root, rel)                       # a bound path never leaves the run root
            frozen(run, run.root / rel, gating.FROZEN)
    except (ValueError, OSError, KeyError, TypeError) as exc:    # FreezeError, RecordError, PartitionAccessError
        raise MimicStageError(f"P3 Freeze 3: {exc}") from None
    group, rel = binding
    bound = getattr(marker, group, None)
    if not isinstance(bound, Mapping) or rel not in bound:
        raise MimicHold([(PENDING_MIMIC_CROSSWALK, f"{gating.FROZEN} binds no MIMIC crosswalk at {group}:{rel} (Q1)")])
    try:                                                   # exact path, marker hash, then content (Q-XW-14)
        return mimic_crosswalk.verify_bound(run.root, marker, synthetic=synthetic, repo_root=repo_root)
    except (ValueError, OSError, KeyError, TypeError) as exc:    # CrosswalkError is a FreezeError
        raise MimicStageError(f"P3 Freeze 3: {exc}") from None


def check_access_date(recorded_on: Any, *, cutoff: Any, results_freeze_present: bool) -> dict[str, str]:
    """P4, the date rule (SPEC §4.6 inclusion cut-off, D46): access was archived by the cut-off (inclusive) and no
    results freeze has been written. Dates only, never results. A failure is a :class:`MimicBlocked` typed by its D46
    condition: :data:`~cxr_audit.eval.results_record.D46_ACCESS_AFTER_CUTOFF` (access) or
    :data:`~cxr_audit.eval.results_record.D46_S18_NOT_FINISHED_BEFORE_S19` (applicability); the labels are PROPOSED
    (contract Q8). ``recorded_on`` is the reactivation row's fixed date (module docstring), so the returned block keeps
    the cut-off and the results-freeze state only."""

    if _day(recorded_on, "P4 access date: the access record") > _day(cutoff, "P4 access date: the cut-off"):
        raise MimicBlocked(D46_ACCESS_AFTER_CUTOFF, (
            f"P4 access date: access was recorded on {recorded_on}, after the cut-off {cutoff} "
            f"({D46_ACCESS_AFTER_CUTOFF}, an access condition), so S18 is not run and every MIMIC output is "
            "BLOCKED_DATA_ACCESS/NE (SPEC §4.6) for that reason, never an estimability NE"))
    if results_freeze_present:
        raise MimicBlocked(D46_S18_NOT_FINISHED_BEFORE_S19, (
            f"P4 access date: a results freeze ({RESULTS_FREEZE}) has already been written "
            f"({D46_S18_NOT_FINISHED_BEFORE_S19}, an applicability condition), so S18 cannot finish before S19 and "
            "every MIMIC output is BLOCKED_DATA_ACCESS/NE (SPEC §4.6) for that reason, never an estimability NE"))
    return {"cutoff": cutoff, "results_freeze": ABSENT}


def check_label_blind(commit: Any, committed_utc: Any, first_label_download_utc: Any) -> dict[str, str]:
    """P5, label-blind evidence (SOP-03 §4 item 5; SPEC §4.6 reactivation item 3): the sample-freeze commit time
    strictly precedes the earliest label download, compared as instants (their UTC offsets may differ)."""

    if not (isinstance(commit, str) and COMMIT_RE.match(commit)):
        raise MimicStageError(f"P5 label-blind evidence: the sample-freeze commit {commit!r} is not a 40-hex commit")
    committed = _moment(committed_utc, "P5 label-blind evidence: the sample-freeze commit time")
    first = _moment(first_label_download_utc, "P5 label-blind evidence: the earliest label download")
    if not committed < first:
        raise MimicStageError(f"P5 label-blind evidence: the sample freeze was committed at {committed_utc}, not "
                              f"before the earliest label download at {first_label_download_utc}")
    return {"sample_freeze_commit": commit, "sample_freeze_committed_utc": committed_utc,
            "first_label_download_utc": first_label_download_utc}


def check_freeze_commit(freeze_sha256: Any, commit: Any) -> None:
    """P5 of a real run once :data:`SAMPLE_FREEZES` is filled: the inputs document's sample-freeze commit is the one
    the freeze's reviewed record row records."""

    row = SAMPLE_FREEZES.get(freeze_sha256)
    if row is None or row[1] != commit:
        raise MimicHold([(PENDING_SAMPLE_FREEZE_RECORD, (f"the sample freeze {freeze_sha256} with commit {commit!r} "
                                                         "is in no reviewed record row"))])


def check_sample_freeze(raw: bytes, source: str, *, committed: Collection[str], synthetic: bool) -> dict[str, Any]:
    """P6, the sample freeze: its bytes hash to a ``committed`` SHA-256, and it records a manifest path and SHA-256
    and its rule text; a synthetic freeze says ``synthetic: true`` and never hashes to a reviewed real freeze."""

    freeze_sha256 = sha256_bytes(raw)
    if freeze_sha256 not in committed:
        raise MimicStageError(f"P6 manifest identity: {source} hashes to {freeze_sha256}, not a committed sample "
                              "freeze")
    data = _json(raw, source)
    manifest = data.get("manifest") if isinstance(data, Mapping) else None
    if not (isinstance(manifest, Mapping) and isinstance(manifest.get("path"), str) and manifest["path"]
            and is_sha256(manifest.get("sha256")) and isinstance(data.get("rule"), str) and data["rule"].strip()):
        raise MimicStageError(f"P6 manifest identity: {source} records no manifest path and SHA-256 or no rule")
    if synthetic and (data.get("synthetic") is not True or freeze_sha256 in SAMPLE_FREEZES):
        raise MimicStageError(f"P6 manifest identity: {source} is not a synthetic sample freeze (synthetic: true); a "
                              f"synthetic run never reads the repository's {SAMPLE_FREEZE} or a copy of it")
    return {**data, "sha256": freeze_sha256}


def manifest_path(run_root: str | os.PathLike[str], freeze: Mapping[str, Any], *, synthetic: bool) -> Path:
    """The manifest the freeze hashes, contained in its declared root (``results_record.contained``: lexically clean,
    no symbolic link or junction on the way, resolving inside the root). Synthetic: a relative path inside the run
    root. Real: inside :data:`MANIFEST_ROOT` (a relative path, or an absolute one lexically under it), held at
    :data:`PENDING_SAMPLE_FREEZE_RECORD` while no root is declared; the declared root is an existing directory whose
    whole chain is unlinked and unaliased (``selection.run_root_chain``). A hard link to an outside file is not
    detectable by resolved path (module docstring, P6)."""

    recorded = freeze["manifest"]["path"]
    if synthetic:
        try:
            return contained(run_root, recorded)
        except RecordError as exc:
            raise MimicStageError(f"P6 manifest identity: a synthetic sample manifest is a relative path inside the "
                                  f"run root, never an absolute path, a parent step or a link ({exc})") from None
    if MANIFEST_ROOT is None:
        raise MimicHold([(PENDING_SAMPLE_FREEZE_RECORD, "no root of the real sample manifest is declared (P6)")])
    if not Path(MANIFEST_ROOT).is_absolute():
        raise MimicStageError(f"P6 manifest identity: the declared manifest root {MANIFEST_ROOT!r} is not an absolute "
                              "path; a relative root would resolve against the process's working directory")
    if Path(MANIFEST_ROOT).is_symlink() or not Path(MANIFEST_ROOT).is_dir():
        raise MimicStageError(f"P6 manifest identity: the declared manifest root {MANIFEST_ROOT} is missing (no such "
                              "directory, or a link)")
    try:                                    # an unlinked, unaliased local root chain (a332837 secondary review, S18)
        selection.run_root_chain(MANIFEST_ROOT)
    except selection.SelectionError as exc:
        raise MimicStageError(f"P6 manifest identity: the declared manifest root {MANIFEST_ROOT} is not an unlinked "
                              f"local directory ({exc})") from None
    rel = recorded
    try:
        if Path(recorded).is_absolute():
            rel = Path(recorded).relative_to(Path(MANIFEST_ROOT)).as_posix()
        return contained(MANIFEST_ROOT, rel)
    except (ValueError, RecordError, OSError) as exc:
        raise MimicStageError(f"P6 manifest identity: the real sample manifest lies inside the declared root "
                              f"{MANIFEST_ROOT}, never outside it, through a parent step or a link ({exc})") from None


def check_manifest_identity(freeze: Mapping[str, Any], manifest: str | os.PathLike[str]) -> dict[str, str]:
    """P6, manifest identity, by hash comparison only: the ``manifest`` file hashes to the ``manifest.sha256`` the
    checked ``freeze`` (:func:`check_sample_freeze`) records; it is never parsed."""

    path = Path(manifest)
    if path.is_symlink() or not path.is_file():
        raise MimicStageError("P6 manifest identity: the sample manifest the freeze hashes is missing")
    actual = sha256_file(path)
    if actual != freeze["manifest"]["sha256"]:
        raise MimicStageError(f"P6 manifest identity: the sample manifest hashes to {actual}, not the "
                              f"{freeze['manifest']['sha256']} the freeze records")
    return {"freeze_sha256": freeze["sha256"], "manifest_sha256": actual, "freeze_rule_text": freeze["rule"]}


def planned_outputs(value: Any, where: str) -> list[str]:
    """The planned output ids of a scope document: a non-empty list of distinct names in order, nothing else (no
    status: a scope plans outputs, it never reports them)."""

    if not isinstance(value, list) or not value or not all(_name(i) for i in value):
        raise MimicStageError(f"{where}: needs a non-empty list of planned output ids (names only, no status)")
    if value != sorted(set(value)):
        raise MimicStageError(f"{where}: output ids must be distinct and in order")
    return list(value)


def not_computed(ids: Sequence[str]) -> list[dict[str, Any]]:
    """Each planned output while a SOP-03 §5 step is not built: ``NE`` with reason :data:`NOT_COMPUTED`."""

    return [{"id": i, "status": "NE", "reason": NOT_COMPUTED} for i in ids]


def _outputs(value: Any, where: str) -> list[dict[str, Any]]:
    """Recorded outputs: a non-empty list in id order, each exactly ``id``, ``status`` and ``reason``; ``OK`` with no
    reason or ``NE`` with its own (contract §5), and, while :data:`NOT_BUILT` is non-empty, ``NE`` with reason
    :data:`NOT_COMPUTED` only. ``BLOCKED_DATA_ACCESS`` is never an S18 output."""

    if not isinstance(value, list) or not value:
        raise MimicStageError(f"{where}: needs a non-empty list of planned outputs")
    for k, out in enumerate(value):
        _exact(out, OUTPUT_FIELDS, f"{where}/{k}")
        if not _name(out["id"]):
            raise MimicStageError(f"{where}/{k}: id {out['id']!r} is not a name")
        if out["status"] not in OUTPUT_STATUSES:
            raise MimicStageError(f"{where}/{k}: status {out['status']!r} is not one of {OUTPUT_STATUSES}; an S18 "
                                  "record exists only after S18 finished, so no output is BLOCKED_DATA_ACCESS")
        if (out["status"] == "OK") is not (out["reason"] is None) or (
                out["reason"] is not None and not (isinstance(out["reason"], str) and out["reason"].strip())):
            raise MimicStageError(f"{where}/{k}: an OK output has no reason and an NE output its own reason")
        if is_blocked_reason(out["reason"]):
            raise MimicStageError(f"{where}/{k}: an S18 record exists only after S18 finished, so no output is NE "
                                  f"for a blocked reason ({out['reason']!r})")
        if NOT_BUILT and (out["status"], out["reason"]) != ("NE", NOT_COMPUTED):
            raise MimicStageError(f"{where}/{k}: while SOP-03 §5 steps are not built no step computed {out['id']!r}, "
                                  f"so it is NE with reason {NOT_COMPUTED!r}, never a planned value")
    ids = [out["id"] for out in value]
    if ids != sorted(set(ids)):
        raise MimicStageError(f"{where}: output ids must be distinct and in order")
    return [dict(out) for out in value]


def check_scope(raw: bytes, sha256: str, *, synthetic: bool) -> list[str]:
    """P8, scope: a real run needs the scope document's SHA-256 in :data:`APPROVED_MIMIC_SCOPES`
    (:data:`PENDING_MIMIC_SCOPE`, Q2); the document is exactly its fields, agrees with the run root's synthetic truth
    and lists the planned output ids (:func:`planned_outputs`)."""

    if not synthetic and sha256 not in APPROVED_MIMIC_SCOPES:
        raise MimicHold([(PENDING_MIMIC_SCOPE, f"the MIMIC scope {sha256} is in no reviewed amendment (Q2)")])
    data = _exact(_json(raw, SCOPE_PATH), SCOPE_FIELDS, f"P8 scope: {SCOPE_PATH}")
    if data["schema"] != SCOPE_SCHEMA or data["synthetic"] is not synthetic:
        raise MimicStageError(f"P8 scope: {SCOPE_PATH} needs schema {SCOPE_SCHEMA} and synthetic {synthetic}")
    return planned_outputs(data["outputs"], f"P8 scope: {SCOPE_PATH}: outputs")


# --- the record ----------------------------------------------------------------------------------------------------

def not_built() -> list[dict[str, Any]]:
    return [{"step": step, "questions": list(questions)} for step, questions in NOT_BUILT]


def record_bytes(doc: Mapping[str, Any]) -> bytes:
    """The canonical encoding (sorted keys, compact separators, one final LF), the only one the reader accepts."""

    return (canonical_json(doc) + "\n").encode("utf-8")


def record_sha256(doc: Mapping[str, Any]) -> str:
    return sha256_bytes(record_bytes(doc))


def _fields(data: Any, fields: Sequence[str], where: str, bad: list[str]) -> bool:
    if isinstance(data, Mapping) and sorted(data) == sorted(fields):
        return True
    bad.append(f"{where}: the fields must be exactly {sorted(fields)}")
    return False


def _ref(ref: Any, where: str, bad: list[str], root: str, path: str, fields: Sequence[str] = REF_FIELDS) -> None:
    if not _fields(ref, fields, where, bad):
        return
    if ref["root"] != root or ref["path"] != path or not is_sha256(ref["sha256"]):
        bad.append(f"{where}: needs root {root!r}, path {path!r} and a SHA-256")


def _check(bad: list[str], check: Callable[[], Any]) -> None:
    try:
        check()
    except MimicStageError as exc:
        bad.append(str(exc))


def _check_parts(doc: Mapping[str, Any], bad: list[str]) -> None:
    where = RECORD_PATH
    protocol = doc["protocol"]
    if _fields(protocol, PROTOCOL_FIELDS, f"{where}: protocol", bad):
        marker = protocol["marker"]
        _ref(marker, f"{where}: protocol/marker", bad, "run", gating.PROTOCOL_TAG, MARKER_REF_FIELDS)
        if not isinstance(marker, Mapping) or marker.get("tag") != gating.PROTOCOL_TAG_NAME \
                or not (isinstance(marker.get("tag_commit"), str) and COMMIT_RE.match(marker["tag_commit"])):
            bad.append(f"{where}: protocol/marker needs the tag {gating.PROTOCOL_TAG_NAME} and its 40-hex commit")
        _ref(protocol["amendments"], f"{where}: protocol/amendments", bad, "repo", AMENDMENTS)
        row = protocol["reactivation_row"]
        if _fields(row, ROW_FIELDS, f"{where}: protocol/reactivation_row", bad) and (
                row["date"] != REACTIVATION_ROW[0] or not is_sha256(row["sha256"])):
            bad.append(f"{where}: protocol/reactivation_row needs the date {REACTIVATION_ROW[0]} and a SHA-256")
    config = doc["config"]
    if _fields(config, CONFIG_FIELDS, f"{where}: config", bad):
        _ref(config["gates"], f"{where}: config/gates", bad, "repo", GATES)
        _ref(config["study"], f"{where}: config/study", bad, "repo", STUDY)
        _ref(config["finetune"], f"{where}: config/finetune", bad, "repo", FINETUNE)
        _ref(config["pretraining"], f"{where}: config/pretraining", bad, "repo", PRETRAINING)
        _ref(config["detector"], f"{where}: config/detector", bad, "repo", DETECTOR_CONFIG)
    markers = doc["freeze_markers"]
    if _fields(markers, (gating.FROZEN_ENCODERS, gating.FROZEN), f"{where}: freeze_markers", bad) \
            and not all(is_sha256(v) for v in markers.values()):
        bad.append(f"{where}: freeze_markers maps each freeze marker to its SHA-256")
    crosswalk = doc["crosswalk"]
    if _fields(crosswalk, CROSSWALK_FIELDS, f"{where}: crosswalk", bad):
        if crosswalk["group"] not in BUNDLE_GROUPS or not artifact_path_ok(crosswalk["path"]) \
                or not is_sha256(crosswalk["sha256"]):
            bad.append(f"{where}: crosswalk needs a FROZEN.json map of {BUNDLE_GROUPS}, a run-root path and a SHA-256")
        elif doc["synthetic"] is True and (crosswalk["group"], crosswalk["path"]) != SYNTHETIC_CROSSWALK:
            bad.append(f"{where}: a synthetic record binds the synthetic crosswalk {SYNTHETIC_CROSSWALK}")
        elif doc["synthetic"] is False and (crosswalk["group"], crosswalk["path"]) != mimic_crosswalk.REAL_BINDING:
            bad.append(f"{where}: a real record binds the reserved real crosswalk {mimic_crosswalk.REAL_BINDING}")
    sample = doc["sample"]
    if _fields(sample, SAMPLE_FIELDS, f"{where}: sample", bad):
        if doc["synthetic"] is True:
            _ref(sample["freeze"], f"{where}: sample/freeze", bad, "run", SYNTHETIC_SAMPLE_FREEZE)
        else:
            _ref(sample["freeze"], f"{where}: sample/freeze", bad, "repo", SAMPLE_FREEZE)
        if not is_sha256(sample["manifest_sha256"]) or sample["rule"] != SAMPLE_RULE \
                or not (isinstance(sample["freeze_rule_text"], str) and sample["freeze_rule_text"].strip()):
            bad.append(f"{where}: sample needs the manifest SHA-256, the rule {SAMPLE_RULE!r} and the freeze's rule "
                       "text")
    encoders = doc["encoders"]
    if not isinstance(encoders, Mapping) or not encoders or not all(
            isinstance(k, str) and (k.startswith("S07-") or bool(LR_SELECT_RE.match(k))) and is_sha256(v)
            for k, v in encoders.items()):
        bad.append(f"{where}: encoders maps each full-train fit id (an S07 fit or a selected S06 run) to its verified "
                   "SHA-256")
    label = doc["label_blind"]
    if _fields(label, LABEL_BLIND_FIELDS, f"{where}: label_blind", bad):
        _check(bad, lambda: check_label_blind(label["sample_freeze_commit"], label["sample_freeze_committed_utc"],
                                              label["first_label_download_utc"]))
    access = doc["access"]
    if _fields(access, ACCESS_FIELDS, f"{where}: access", bad):
        _check(bad, lambda: check_access_date(REACTIVATION_ROW[0], cutoff=access["cutoff"],
                                              results_freeze_present=access["results_freeze"] != ABSENT))
    unblinded = doc["unblinded"]
    if _fields(unblinded, UNBLINDED_FIELDS, f"{where}: unblinded", bad) \
            and not isinstance(unblinded["at_reactivation"], str):
        bad.append(f"{where}: unblinded needs the reactivation row's Unblinded cell as text")
    _ref(doc["scope"], f"{where}: scope", bad, "run", SCOPE_PATH)
    _ref(doc["inputs"], f"{where}: inputs", bad, "run", INPUTS_PATH)
    _check(bad, lambda: _outputs(doc["outputs"], f"{where}: outputs"))


def check_record(doc: Any) -> dict[str, Any]:
    """Every check of a ``cxr_audit.mimic_stage/1`` record short of its encoding: exactly its fields at every level,
    typed hashes and refs, P4 and P5 rechecked on the recorded values, outputs ``NE`` (:data:`NOT_COMPUTED`) while a
    step is not built, the not-built steps, ``null`` row alignment and verify-on-mount blocks, the workstation and,
    unless synthetic, :func:`check_authority` (which holds every real record today)."""

    _exact(doc, RECORD_FIELDS, RECORD_PATH)
    bad: list[str] = []
    if doc["schema"] != RECORD_SCHEMA:
        bad.append(f"{RECORD_PATH}: schema {doc['schema']!r} is not {RECORD_SCHEMA}")
    if not isinstance(doc["synthetic"], bool):
        bad.append(f"{RECORD_PATH}: synthetic must be a Boolean")
    if doc["place"] != WORKSTATION:
        bad.append(f"{RECORD_PATH}: place must be {WORKSTATION!r}")
    if doc["row_alignment"] is not None or doc["verify_on_mount"] is not None:
        bad.append(f"{RECORD_PATH}: row_alignment and verify_on_mount stay null: their steps are not built")
    if doc["not_built"] != not_built():
        bad.append(f"{RECORD_PATH}: not_built must be exactly {not_built()}")
    _check_parts(doc, bad)
    if bad:
        raise MimicStageError(f"{len(bad)} S18 record problem(s): " + "; ".join(bad[:25]))
    if doc["synthetic"] is False:
        check_authority(doc)
    return dict(doc)


def read_mimic_stage(path: str | os.PathLike[str]) -> dict[str, Any]:
    """The S18 record at ``path``: strict UTF-8 JSON (no repeated key, no non-finite number), every check of
    :func:`check_record` and exactly its canonical encoding."""

    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise MimicStageError(f"{RECORD_PATH} is missing: S18 has not published its record")
    raw = path.read_bytes()
    doc = check_record(_json(raw, RECORD_PATH))
    if raw != record_bytes(doc):
        raise MimicStageError(f"{RECORD_PATH} is not in its canonical encoding (sorted keys, compact separators, one "
                              "LF)")
    return doc


# --- the stage -----------------------------------------------------------------------------------------------------

def _truth(cap: Capture) -> bool:
    try:
        return _run_truth(cap)
    except RecordError as exc:
        raise MimicStageError(str(exc)) from None


def build_mimic_stage(run_root: str | os.PathLike[str], *, repo_root: str | os.PathLike[str] | None = None,
                      place: str = WORKSTATION, environ: Mapping[str, str] | None = None
                      ) -> tuple[dict[str, Any], Capture, Callable[[], None]]:
    """The S18 record of the run at ``run_root``, the captured inputs and a re-verification of the checkpoints, the
    bound freeze files and the manifest (nothing is written). ``repo_root`` (default: this checkout) holds the
    configuration and the amendments, and, for a real run only, the sample freeze; ``place`` is the declared place
    (S18 is declared for the workstation only) and ``environ`` the process environment P7 inspects (default
    ``os.environ``). The checks run in the order of the module docstring: the manifest is touched last."""

    from cxr_audit.config import repo_root as checkout

    run, repo = Path(run_root), Path(repo_root) if repo_root is not None else checkout()
    cap = Capture({"repo": repo, "run": run})
    gates_raw, gates_ref = _read(cap, "repo", GATES, "configuration")
    cutoff, where = mimic_config(_yaml(gates_raw, GATES))
    check_place(place, environ=os.environ if environ is None else environ, config_where=where)            # P7
    synthetic = _truth(cap)
    check_holds(synthetic)                                                    # a real run stops here today
    study_raw, study_ref = _read(cap, "repo", STUDY, "P2 Freeze 2")
    finetune_raw, finetune_ref = _read(cap, "repo", FINETUNE, "P2 Freeze 2")
    pretraining_raw, pretraining_ref = _read(cap, "repo", PRETRAINING, "P2 Freeze 2")
    detector_raw, detector_ref = _read(cap, "repo", DETECTOR_CONFIG, "P2 Freeze 2")
    plan = planned_encoders(_yaml(study_raw, STUDY), _yaml(finetune_raw, FINETUNE),
                            pretraining=_yaml(pretraining_raw, PRETRAINING),
                            detector=_yaml(detector_raw, DETECTOR_CONFIG))
    inputs_raw, inputs_ref = _read(cap, "run", INPUTS_PATH, "inputs")
    inputs = check_inputs(_json(inputs_raw, INPUTS_PATH), synthetic)
    protocol = check_protocol(cap)                                                                        # P1
    encoders = check_encoders(run, plan, synthetic=synthetic)                                             # P2
    crosswalk = check_crosswalk(run, synthetic=synthetic, repo_root=repo)                                 # P3
    markers = {name: _read(cap, "run", name, "P3 Freeze 3")[1]["sha256"]
               for name in (gating.FROZEN_ENCODERS, gating.FROZEN)}
    access = check_access_date(protocol["reactivation_row"]["date"], cutoff=cutoff,                      # P4
                               results_freeze_present=cap.exists("run", RESULTS_FREEZE))
    label_blind = check_label_blind(inputs["sample_freeze_commit"], inputs["sample_freeze_committed_utc"],  # P5
                                    inputs["first_label_download_utc"])
    declared = inputs["sample_freeze_sha256"]
    if not synthetic:
        check_freeze_commit(declared, inputs["sample_freeze_commit"])
    if not cap.exists("run", SCOPE_PATH):
        raise MimicHold([(PENDING_MIMIC_SCOPE, f"no MIMIC scope document at {SCOPE_PATH} (Q2)")])
    scope_raw, scope_ref = _read(cap, "run", SCOPE_PATH, "P8 scope")
    outputs = not_computed(check_scope(scope_raw, scope_ref["sha256"], synthetic=synthetic))             # P8
    freeze_root, freeze_rel = ("run", SYNTHETIC_SAMPLE_FREEZE) if synthetic else ("repo", SAMPLE_FREEZE)   # P6, last
    freeze_raw, freeze_ref = _read(cap, freeze_root, freeze_rel, "P6 manifest identity")
    freeze = check_sample_freeze(freeze_raw, freeze_rel, synthetic=synthetic,
                                 committed={declared} if synthetic or declared in SAMPLE_FREEZES else set())
    manifest = manifest_path(run, freeze, synthetic=synthetic)
    sample = check_manifest_identity(freeze, manifest)                        # the manifest, the last file touched
    doc = {"schema": RECORD_SCHEMA, "synthetic": synthetic,
           "protocol": {k: protocol[k] for k in PROTOCOL_FIELDS},
           "config": {"gates": gates_ref, "study": study_ref, "finetune": finetune_ref,
                      "pretraining": pretraining_ref, "detector": detector_ref}, "freeze_markers": markers,
           "crosswalk": crosswalk,
           "sample": {"freeze": freeze_ref, "manifest_sha256": sample["manifest_sha256"], "rule": SAMPLE_RULE,
                      "freeze_rule_text": sample["freeze_rule_text"]},
           "encoders": encoders, "row_alignment": None, "label_blind": label_blind, "access": access,
           "place": WORKSTATION, "unblinded": {"at_reactivation": protocol["unblinded_at_reactivation"]},
           "scope": scope_ref, "outputs": outputs, "verify_on_mount": None, "inputs": inputs_ref,
           "not_built": not_built()}

    def reverify() -> None:
        if check_encoders(run, plan, synthetic=synthetic) != encoders \
                or check_crosswalk(run, synthetic=synthetic, repo_root=repo) != crosswalk:
            raise MimicStageError("a checkpoint or a bound freeze file changed after it was verified, so nothing is "
                                  "published")
        again = manifest_path(run, freeze, synthetic=synthetic)        # containment rechecked (not a hard link)
        if again != manifest or again.is_symlink() or not again.is_file() \
                or sha256_file(again) != sample["manifest_sha256"]:
            raise MimicStageError("the sample manifest changed after it was verified, so nothing is published")

    return check_record(doc), cap, reverify


def _recheck(cap: Capture) -> None:
    try:
        cap.recheck()
    except RecordError as exc:
        raise MimicStageError(str(exc)) from None


def _same(out: Path, data: bytes) -> bool:
    return not out.is_symlink() and out.is_file() and out.read_bytes() == data


def publish_mimic_stage(run_root: str | os.PathLike[str], doc: Mapping[str, Any], cap: Capture,
                        reverify: Callable[[], None] | None = None) -> str:
    """Write the canonical record once (the ``EXPECTED_SCOPE`` rule): ``"published"``, or ``"reused"`` when an
    identical record is already there. The bytes go to a partial file, are fsynced and read back; every captured input
    is rechecked before the write and again, with ``reverify``, immediately before an atomic no-overwrite hard link
    makes them visible. A different existing record, one created during publication included, is preserved and
    refused; a failure at any step leaves no record and no partial (a partial is kept only as evidence beside a
    record it could not replace). The rechecks are bounded observations, not an atomic snapshot of the inputs."""

    from cxr_audit.provenance.status import fsync_dir

    data = record_bytes(check_record(doc))
    _recheck(cap)                                        # before anything is written
    out = contained(run_root, RECORD_PATH)
    if out.exists() or out.is_symlink():
        if _same(out, data):
            return "reused"
        raise MimicStageError(f"{RECORD_PATH} already holds a different S18 record; it is preserved, never replaced")
    out.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f".{out.name}.partial-", dir=out.parent)
    partial, keep, result = Path(name), False, "published"
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        if partial.read_bytes() != data:
            keep = True
            raise MimicStageError(f"{partial.name} differs from the record after writing; it is kept as evidence")
        _recheck(cap)                                    # after the write, immediately before the record is visible
        if reverify is not None:
            reverify()
        out = contained(run_root, RECORD_PATH)
        try:
            os.link(partial, out)                        # atomic and exclusive: an existing file is never replaced
        except FileExistsError:
            if not _same(out, data):
                keep = True
                raise MimicStageError(f"{RECORD_PATH} was created by another writer during publication; it is "
                                      f"preserved, never replaced, and {partial.name} is kept beside it") from None
            result = "reused"
    finally:
        if not keep:
            partial.unlink(missing_ok=True)
    fsync_dir(out.parent)
    return result


def write_mimic_stage(run_root: str | os.PathLike[str], *, repo_root: str | os.PathLike[str] | None = None,
                      place: str = WORKSTATION, environ: Mapping[str, str] | None = None) -> dict[str, Any]:
    """S18: check the prerequisites in order (module docstring), then publish ``<run_root>/results/MIMIC_STAGE.json``
    (synthetic runs only today: a real run stops at its holds)."""

    doc, cap, reverify = build_mimic_stage(run_root, repo_root=repo_root, place=place, environ=environ)
    publication = publish_mimic_stage(run_root, doc, cap, reverify)
    return {"stage": "S18", "path": RECORD_PATH, "sha256": record_sha256(doc), "synthetic": doc["synthetic"],
            "publication": publication, "encoders": len(doc["encoders"]), "outputs": len(doc["outputs"]),
            "not_built": [step for step, _ in NOT_BUILT]}


def mimic_stage(**options: Any) -> dict[str, Any]:
    """S18 ``mimic`` (the proposed re-point of the ``stages.py`` entry): the run root from ``--run-id`` or
    ``--run-root``, on the workstation, the one place S18 is declared for (P7 still refuses a Modal or Colab
    runtime)."""

    from cxr_audit.stageio.layout import run_root

    return write_mimic_stage(run_root(options.get("run_id"), options.get("run_root")))
