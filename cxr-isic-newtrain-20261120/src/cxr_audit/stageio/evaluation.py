"""Stage I/O of S15-S17: ETM, certification on the pooled validation split with the bundle freeze, and evaluation.

Implementation readings (to confirm; listed in the coordination request):

* S15 needs ``FROZEN_RULES.json`` because its Pareto choice reads ``validation_select`` reference geometry (§10.4,
  §12.6). The identity and perturbed passes, the reference polygons and the clipping test use the §10.1 ETM canvas
  cache (long side 480 centred on a zero-padded 512 canvas; ``inputs.load_canvases(..., etm=True)``), never the
  primary S02 canvas: reference boxes are the contract-v2 native rectangles mapped by each row's own recorded ETM
  scale and offset, and each row is clipped against its own content box. No real ETM cache producer exists yet, so a
  real run refuses with ``PENDING_ETM_RENDERER``. The generators use the primary step (1 pixel, 0.5 degrees) and report the residual at the double step; the finite-action defect pools every admitted family and
  every declared step and sign on ``validation_select``. The flip diagnostic (§10.5) reads test images, so it runs
  in S17.
* S16 certifies the discovery rulebook of each in-scope head on the pooled validation anchors (contract ``anchor``)
  with the full-train seed-17 bundle and ``d_model`` at the full encoder's frozen threshold (bound to the full fit's
  recorded producer read, :func:`_bound_calibration`; S17 does not yet bind it), the CART, 1R and majority baselines
  on the same rows and predicates (§11.11), and the companions: the label companion on the anchors with an observed
  label (full-train B-hat, consequent ``Y_pcgr_core``) and the two measured-B oracle lists on the
  measured B of the same anchors (consequents ``d_model`` and the label, rows with a masked label excluded).
  Each ``certification.json`` records the FROZEN_RULES hashes of the inputs it certified. One certification
  population per rulebook (:func:`certification_population`: the anchors, or a label consequent's own observed-label
  anchors) selects its decision-frame rows, target and ``certify`` input; the same object gives the §11.8
  semantic-support diagnostic its ``certified_ids`` (measured B read once per cell through the gated reader and
  joined by exact ``sample_id``), each record gains only ``semantic_support_by_feature`` and ``decided_ids_sha256``,
  and ``semantic_support_inputs`` (beside the unchanged ``inputs``) records the population and source identities
  captured at certification time, including the allocation and label reader receipts (refused when missing or
  outside their typed envelope); Freeze 3 recomputes it (``freeze._recompute_semantic_support``). Each also keeps
  ``s16_decisions`` (D3): the bound calibration source and every pooled partition's decision identity it certified
  with, or, for a label consequent, the named inapplicable decisions and its genuine Y receipt; Freeze 3 re-derives
  it (D4, ``freeze._recompute_s16_decisions``). It holds private row and file digests. ``rule-certify --freeze``
  writes ``FROZEN.json`` from the planned inventory (:mod:`cxr_audit.stageio.freeze`): every FROZEN_RULES entry
  unchanged, the thresholds, every certified rulebook, receipt and certified baseline set, every ``discovery.json``
  and the ETM outputs; a partial set is refused. S15 and S16 refuse to run once ``FROZEN.json`` exists, and S15-S17
  verify every frozen file they read (:func:`cxr_audit.stageio.freeze.frozen`).
* S17 computes, per cell at seed 17, rho and its families on the split's shared patient draws, the co-primary
  sequence (H1 then H2) when both ``cnxt_grid`` and ``cnxt_gap`` are present (the H2 contrast under the estimand, id
  form ``delta_rho.cnxt_grid-cnxt_gap.s17.all.<split>`` and cell of ``results_record.PRIMARY_TESTS``, never the
  former ``_vs_`` id no S19 record binds: a332837 secondary review, S17), and per head the rulebook adequacy,
  fidelity and the route accounting with the baselines' adequacy on identical rows next to it. The route accounting
  carries each row's ``UNSTABLE_ESTIMATE`` features (``FEATURE_UNSTABLE``; :func:`_unstable`: the five frozen mapper
  transitions on the row's ``A``, decoded with the frozen decoder), which never change the route, and names each
  antecedent value the frozen §9.5 decoder blocks (``FEATURE_DOMAIN_BLOCKED``; :func:`domain_blocked`). Every
  decision frame of S16 and S17 decodes the raw reconstructions with the decoder stored in each frozen cut-point
  record (:mod:`cxr_audit.transition.decoders`). Next to each head's route accounting, S17 reports the named
  descriptive unprojected symbolic sensitivity (PI decision A7-SCI-20261022-K40, DQ4; :func:`_unprojected_sensitivity`):
  the decision frame, the ``UNSTABLE_ESTIMATE`` features and the route accounting recomputed from the unprojected
  values, marked ``descriptive`` with no family, outside every Benjamini-Hochberg family
  (``eval.multiplicity.DESCRIPTIVE_ONLY``). S16 pooled-validation certification does not report it yet: SPEC §9.5 and
  K40 recompute the decision frames and the route accounting, so a real S16 is held under R3 of the Codex review of
  ec6e489 (``PENDING_S16_UNPROJECTED_SENSITIVITY``; :func:`require_s16_sensitivity_scope`), and whether S16 must
  report it is Stream 3's own scope question to the integrator; the DQ4 implementation is not complete. Each
  companion gets
  the same quantities against its own consequent (``Y_pcgr_core`` on test rows with an observed label, or
  ``d_model``). On internal test only: the decision-span audit and the flip diagnostic (:mod:`cxr_audit.stageio.audit`).
  The secondary estimands and the controls go through :func:`cxr_audit.stageio.secondary.secondary_stage` on the
  errors built here: a synthetic run computes the pieces whose inputs S17 passes (for crossfit optimism the frozen
  B-hat^ens reconstruction of the split of each factorial cell, read only when the gate wants it; an unbound one, or
  one whose rows are not exactly the full-train file's, is a malformed freeze and refused), a real run computes none
  (PI queue item 5), and every piece not run is listed with its holds; attribution is listed as not run. Both the
  B-hat^ens check and the control settings (read only when a control would run with the control inputs S17 passes:
  none yet) happen before the per-cell loop, so a refusal leaves no output. Estimates use the draft
  S19 record shape
  (``eval.results_record``); decision-span ids follow ``eval.manuscript`` (``decision_span_r2.<cell>.s17.<head>.test``
  and the proposed ``null_quantile.<cell>.s17.<head>.test.decision_span_r2``, the null's 95th percentile).
* Next to each cell's rho, S17 reports the descriptive decision-conditioned presence reference (PI FINAL 1426, option
  A; :mod:`cxr_audit.eval.presence_reference`; :func:`_presence`) on rho's rows, targets, families and draws: ids
  ``presence_reference.rho.<cell>.s17.all.<split>``, ``presence_reference.rho_family.<cell>.s17.all.<split>.<family>``
  and ``presence_reference.mae_{ridge,reference}.<cell>.s17.all.<split>.<target>``, marked ``descriptive`` with no
  family or p-value and bound to the accompanying rho (``reference_for``). Rho, its tests and its families are
  unchanged. The training rows of B are grouped by their out-of-fold ``Y_pcgr_core`` decision (the table of each
  row's allocation outer fold), the evaluated rows by the full-train one, each at its frozen threshold
  (``thresholds.json`` under FROZEN_RULES; ``_thresholds`` is never called). A training row observed on any primary
  target without its required out-of-fold decision makes the cell's reference ``NE`` (choice (ii) of the integrator's
  ruling c48cd7aa); a row unobserved on every primary target contributes no mean, and a row missing only from a fit
  it does not need is kept.
* Every decision S16 and S17 derive (:func:`_decisions`, :func:`_decision_inputs`) and the mapper inputs
  (:func:`_mappers`) read their latent table through :func:`cxr_audit.stageio.freeze.frozen_latent_table`: the ``A``
  table, logits companion and sidecar bound by FROZEN_RULES and unchanged before they are parsed, from exactly the fit
  of the authenticated slot, with logits in the frozen head order (PI FINALs 1500 and 1639).
"""

from __future__ import annotations

import dataclasses
import re
from collections.abc import Collection, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from cxr_audit.eval.multiplicity import UNPROJECTED_SENSITIVITY
from cxr_audit.eval.results_record import FACTORIAL, PRIMARY_TESTS
from cxr_audit.provenance.gating import FROZEN, FROZEN_RULES, read_marker
from cxr_audit.provenance.hashing import hash_ids, sha256_json
from cxr_audit.stageio.common import (
    CORE_HEAD,
    DATASET,
    PRIMARY_SEED,
    calibrated,
    context,
    load_transition,
    read_frame,
    require,
    write_frame,
)
from cxr_audit.stageio.contract import (
    REGISTRY_HASH_ENCODING,
    ContractError,
    check_receipts,
    read_allocations,
    read_b_table,
    read_y_table,
    selection_identity,
)
from cxr_audit.stageio.fitting import (
    COMPANION_SPEC,
    EXTERNAL_DATASETS,
    FITS,
    _aligned,
    companions_in_scope,
    full_bundle,
    heads_in_scope,
    label_target_with_receipt,
    manifest_heads,
    measured_frame,
    rulebook_dirs,
)
from cxr_audit.stageio.freeze import (
    BUNDLE_INVENTORY,
    HEADS_FROZEN,
    RULES_INVENTORY,
    bound_sha,
    entries,
    frozen,
    frozen_latent_table,
    latent_files,
    refuse_after,
)
from cxr_audit.stageio.layout import FOLDS, read_json, write_json
from cxr_audit.stageio.secondary import (
    SE,
    checked_control_settings,
    secondary_stage,
    wants,
)

POOLED = ("validation_select", "validation_gate")
NOT_RUN_S17 = ("attribution",)


def decision_frame(values, cut_points, *, projected: bool = True):
    from cxr_audit.semtra.discovery import decision_frame as frame

    return frame(values, cut_points, projected=projected)


def domain_blocked(values, cut_points):
    from cxr_audit.semtra.discovery import domain_blocked as blocked

    return blocked(values, cut_points)


# --- S15 ------------------------------------------------------------------------------------------------------------

def _boxes(ctx, partition: str, canv) -> dict[str, list[tuple[float, float, float, float]]]:
    """Canvas rectangles of the rows with a complete nonempty localization (native boxes through the S02 map)."""

    from cxr_audit.stageio.contract import read_reference_geometry

    geo = read_reference_geometry(ctx.layout, DATASET, [partition], allow_synthetic=ctx.synthetic)
    return {s: canv.to_canvas(s, b) for s, b in zip(geo.sample_ids, geo.boxes, strict=True) if b}


def _identity_latents(model, images: np.ndarray, norm, batch: int = 16) -> np.ndarray:
    import torch

    from cxr_audit.stageio.inputs import model_input

    parts = []
    with torch.no_grad():
        for i in range(0, len(images), batch):
            parts.append(model.latent(model_input(images[i:i + batch], norm)).double().numpy())
    return np.concatenate(parts)


def _homogeneous(coords, A: np.ndarray) -> np.ndarray:
    from cxr_audit.transition.preprocess import apply_coordinates

    Z = apply_coordinates(coords, np.asarray(A, dtype=np.float64))
    return np.column_stack([Z, np.ones(Z.shape[0])])


# --- S15 read closure (docs/protocols/NONRULE_PREFREEZE_RECORD_SCHEMA_DRAFT.md R9, section 4.2; open item O7) ------
#
# The declared closure of :func:`etm_stage` and its callees, for the real-reader and the synthetic-reader branch, with
# the classes of section 4.2: D (bound in the outcome-(ii) record by its own SHA-256), C (verified through Freeze 1
# or Freeze 2), M (synthetic mode only: verified through the D-bound SYNTHETIC_RUN.json; never stored, derived at read
# time by :func:`etm_class_m`), R (outcome (ii) only: the record and its inventory) and O (an S15 output). Under
# outcome (i) nothing here is consulted: S15 keeps the gate of 482db2d, and its gate reads
# (:data:`ETM_OUTCOME_I_GATE_READS`, and the two :data:`ETM_PRE_REFUSAL_READS` once FROZEN.json exists) stay as at main,
# outside this closure. The real branch refuses at ``contract.require_real_input_acceptance`` (reached through
# ``frozen_head_order`` -> ``contract.read_manifest``) before the master manifest is opened, so its later reads are
# declared here and compared with the callees statically only (P3); tests/test_etm_reads.py holds the real-mode
# tripwire that fails once S15 no longer refuses there. Schema R11 (45ff66d5): the deferred synthetic verifier reads the
# Freeze 2 inventory for every cell before the gate (D, never M); the section 6 attempt entries are O under outcome
# (ii); the real heads file is never read in synthetic mode, and the broad ``configs/**`` admission is intended (N1).

ETM_BRANCHES = ("real", "synthetic")
ETM_CLASSES = ("D", "C", "M", "R", "E", "O", "V")   # V has no row: etm_verification_reads (schema R27)
ETM_OUTCOMES = ("i", "ii")
ETM_REPO = "repo:"                       # prefix of a repository-relative path; every other path is run-root relative


@dataclasses.dataclass(frozen=True)
class EtmRead:
    """One declared S15 read or output of section 4.2. ``path`` is a run-root relative glob (``*`` within one path
    segment, ``**/`` any number of folders, a trailing ``/**`` every file below), or :data:`ETM_REPO` plus a
    repository-relative glob; ``{cell}`` and ``{fit_id}`` stand for the S15 cell and its seed-17 full-train fit id.
    Class M rows hold the declared class-M globs, compared with ``synthetic.py`` by :func:`etm_class_m`. ``outcomes``
    names the outcomes under which the row holds: class R and the attempt entries hold under outcome (ii) only."""

    path: str
    klass: str
    binding: str
    branches: tuple[str, ...] = ETM_BRANCHES
    factorial_only: bool = False          # read only for a factorial cell (the bound S06 selection)
    fixture_only: bool = False            # class M: only when the marker's freeze2 is "fixture"
    outcomes: tuple[str, ...] = ETM_OUTCOMES

    def __post_init__(self) -> None:
        if (self.klass not in ETM_CLASSES or not self.branches or not set(self.branches) <= set(ETM_BRANCHES)
                or not self.outcomes or not set(self.outcomes) <= set(ETM_OUTCOMES)
                or (self.klass in ("R", "E") and self.outcomes != ("ii",)) or self.klass == "V"):
            raise ValueError(f"ETM_READS row {self.path!r}: unknown class, branch or outcome (class V has no row)")


_ETM_OUT = f"etm/{{cell}}/seed{PRIMARY_SEED}"
ETM_READS: tuple[EtmRead, ...] = (
    EtmRead("PROTOCOL_TAG.json", "D", "freeze_chain"),
    EtmRead("FROZEN_ENCODERS.json", "D", "freeze_chain"),
    EtmRead("freeze/encoders_inventory.json", "D",
            "freeze_chain.encoder_inventory (read_bound_selection); also C through FROZEN_ENCODERS.json",
            branches=("real",), factorial_only=True),
    EtmRead("freeze/encoders_inventory.json", "D",
            "freeze_chain.encoder_inventory: read_bound_selection (factorial cells) and, for every cell before the "
            "gate, the deferred verifier (context -> verify_marker -> _verify_freeze2; R11)", branches=("synthetic",)),
    EtmRead("S06/lr_selection.json", "C", "Freeze 2 (FROZEN_ENCODERS.json -> inventory); also D etm_inputs "
            "s06_selection", factorial_only=True),
    EtmRead("checkpoints/{fit_id}/best_weights.pt", "D", "etm_inputs checkpoint_weights; also C through encoders"),
    EtmRead("checkpoints/{fit_id}/best_weights.pt.sha256", "D", "etm_inputs checkpoint_sidecar"),
    EtmRead("checkpoints/{fit_id}/fit_record.json", "D", "etm_inputs fit_record"),
    EtmRead(f"contracts/B_{DATASET}.manifest.json", "D", "etm_inputs master_manifest"),
    EtmRead("contracts/train_allocations.manifest.json", "D", "etm_inputs allocations_manifest"),
    EtmRead("contracts/train_allocations.parquet", "D", "etm_inputs allocations"),
    EtmRead(f"contracts/train/reference_geometry_{DATASET}.parquet", "D", "etm_inputs reference_geometry, file_sha256"),
    EtmRead(f"contracts/validation_select/reference_geometry_{DATASET}.parquet", "D",
            "etm_inputs reference_geometry, manifest_recorded_sha256 only (Phase A digest, Phase B bytes); under "
            "outcome (ii) admitted only in Phase B, after the attempt entry and outside the record checks (FIX11)"),
    EtmRead(ETM_REPO + HEADS_FROZEN, "D", "repo_inputs, bound_by protocol_tag", branches=("real",)),
    EtmRead("SYNTHETIC_RUN.json", "D", "synthetic_run_sha256 (incl. its heads_frozen document)",
            branches=("synthetic",)),
    EtmRead(ETM_REPO + "configs/**", "D", "repo_inputs; code.etm_effective_config_sha256"),
    EtmRead(ETM_REPO + "registry/**", "D", "repo_inputs; code.etm_effective_config_sha256"),
    # INC-2 FIX9; FIX10 scope (schema R28): admitted anywhere in outcome (ii), on purpose, like every D row: the record
    # binds the file's digest (code.uv_lock_sha256, compared under R13), so it is not caller-limited as class E is
    EtmRead(ETM_REPO + "uv.lock", "D", "code.uv_lock_sha256: S15's measured identity (R13, measure_code; INC-2 FIX9)",
            outcomes=("ii",)),
    EtmRead(f"transitions/{{cell}}/seed{PRIMARY_SEED}/full/transition.npz", "D",
            "locked.products, class full_transition (either S12 path)"),
    EtmRead(f"canvases/{DATASET}/etm/train/**", "D", "etm_inputs etm_canvas, one entry per file"),
    EtmRead(f"canvases/{DATASET}/etm/validation_select/**", "D", "etm_inputs etm_canvas, one entry per file"),
    EtmRead("contracts/*.manifest.json", "M", "SYNTHETIC_RUN.json fixtures", branches=("synthetic",)),
    EtmRead("canvases/**/identity.json", "M", "SYNTHETIC_RUN.json fixtures", branches=("synthetic",)),
    EtmRead("canvases/**/manifest.json", "M", "SYNTHETIC_RUN.json fixtures", branches=("synthetic",)),
    EtmRead("checkpoints/*/fit_record.json", "M", "SYNTHETIC_RUN.json fixtures", branches=("synthetic",)),
    EtmRead("S06/lr_selection.json", "M", "SYNTHETIC_RUN.json fixtures", branches=("synthetic",)),
    EtmRead("freeze/encoders_inventory.json", "M", "SYNTHETIC_RUN.json fixtures (freeze2 fixture)",
            branches=("synthetic",), fixture_only=True),
    EtmRead("NONRULE_PREFREEZE.json", "R", "the record (section 7 checks only)", outcomes=("ii",)),
    EtmRead("freeze/nonrule_inventory.json", "R", "the record's inventory field", outcomes=("ii",)),
    EtmRead("execution_evidence/*.json", "E", "S15's own container evidence: only the one path this invocation's "
            "--image-evidence names, bound to its own --image-evidence-sha256, read through the section 5.3 admission "
            "(O_PATH pin, then the /proc/self/fd reopen) by the R13 validation only; never the record's (R14-R16)",
            outcomes=("ii",)),
    EtmRead(f"{_ETM_OUT}/etm.json", "O", "S15 output"),
    EtmRead(f"{_ETM_OUT}/etm.json.tmp", "O", "S15 output: write_json's atomic temporary of etm.json"),
    EtmRead(f"{_ETM_OUT}/operators.npz", "O", "S15 output"),
    EtmRead(f"{_ETM_OUT}/stage_record.json", "O", "S15 output"),
    EtmRead(f"{_ETM_OUT}/attempts/*.json", "O", "section 6 attempt entries etm/<cell>/seed17/attempts/<utc>.json (R11)",
            outcomes=("ii",)),                      # the same template as _ETM_ATTEMPT (the Phase B boundary)
)
# Admitted only when FROZEN.json exists: context -> require_freeze_mode -> recorded_mode reads both, then S15 refuses
# (refuse_after). Under outcome (ii) a named pre-refusal exception, not class R (R15).
ETM_PRE_REFUSAL_READS = (FROZEN, BUNDLE_INVENTORY)
# Outcome (i) only: the gate reads of 482db2d, outside the closure (section 4.2, "Outcome (i)").
ETM_OUTCOME_I_GATE_READS = (FROZEN_RULES, RULES_INVENTORY)
# INC-2 FIX11 (schema R29; Codex FIX10 fix-check 2 finding 1): the sealed outcome payloads, every file under
# contracts/<partition>/ ({B,Y,reference_geometry}_<dataset>.parquet, Layout.outcome) of these partitions. Under
# outcome (ii) a read of one is refused before any row or class-V match, except the designed Phase B read below
ETM_SEALED_PARTITIONS = ("validation_select", "validation_gate", "test")
# The one Phase B read (R8b): admitted only after S15's attempt entry is written, never inside the record checks
ETM_PHASE_B_READS = (f"contracts/validation_select/reference_geometry_{DATASET}.parquet",)
_ETM_ATTEMPT = f"{_ETM_OUT}/attempts/*.json"


def _etm_path_regex(template: str, values: Mapping[str, str]) -> re.Pattern[str]:
    out, i = [], 0
    while i < len(template):
        if template.startswith("**/", i):
            out.append("(?:[^/]+/)*")
            i += 3
        elif template.startswith("**", i):
            out.append("[^/]+(?:/[^/]+)*")
            i += 2
        elif template[i] == "*":
            out.append("[^/]*")
            i += 1
        elif template[i] == "{":
            j = template.index("}", i)
            out.append(re.escape(values[template[i + 1:j]]))
            i = j + 1
        else:
            out.append(re.escape(template[i]))
            i += 1
    return re.compile("".join(out))


def _etm_path_ok(rel: str) -> bool:
    """R15's path form: relative, no drive letter, no backslash, no ``..`` segment."""

    body = rel.removeprefix(ETM_REPO)
    return bool(body) and not body.startswith("/") and "\\" not in body and ":" not in body \
        and ".." not in body.split("/")


def etm_sealed_payload(rel: str) -> bool:
    """A sealed outcome payload (INC-2 FIX11; schema R29): any run-root file under ``contracts/<partition>/`` for a
    partition of :data:`ETM_SEALED_PARTITIONS`."""

    return any(rel.startswith(f"contracts/{part}/") for part in ETM_SEALED_PARTITIONS)


def etm_attempt_entry(rel: str, cell: str) -> bool:
    """``rel`` is one of ``cell``'s section 6 attempt entries, ``etm/<cell>/seed17/attempts/<utc>.json`` (R11). Its
    observed exclusive creation as a new file (``freeze._write_once``: ``O_CREAT | O_EXCL``, write access) starts
    Phase B for the audit (INC-2 FIX11, FIX12; schemas R29, R30); a read or a non-exclusive open of the path does not."""

    return _etm_path_regex(_ETM_ATTEMPT, {"cell": cell, "fit_id": ""}).fullmatch(rel) is not None


def etm_class_m_globs(freeze2: str) -> tuple[str, ...]:
    """The class-M globs :data:`ETM_READS` declares for a synthetic marker's ``freeze2`` mode."""

    from cxr_audit.stageio.synthetic import FREEZE2_FIXTURE

    return tuple(r.path for r in ETM_READS if r.klass == "M" and (freeze2 == FREEZE2_FIXTURE or not r.fixture_only))


def etm_class_m(root: str | Path) -> frozenset[str]:
    """R9's class-M check (synthetic mode; schema R9 section 4.2 and R9). Class M is never stored: it is derived here,
    at read time, as the run-root files matching the class-M globs :data:`ETM_READS` declares, which must equal
    ``synthetic.FIXTURE_GLOBS`` (plus ``FREEZE2_INVENTORY`` in fixture mode) as ``synthetic.py`` holds them. With
    P = ``synthetic.fixture_files(root, freeze2=<the marker's freeze2>)`` and
    K = ``set(synthetic.fixture_markers(<the marker's freeze2>))`` it refuses (``R9``) unless M is exactly P, the keys of the marker's ``fixtures`` map are exactly P union K, and
    every member of P has the marker's digest. K keeps its D binding (``freeze_chain``) and is never in M. The marker's
    own digest and mode are R12's (outcome (ii)), not checked here."""

    from cxr_audit.provenance.hashing import is_sha256, sha256_file
    from cxr_audit.stageio import synthetic

    root = Path(root)
    marker = read_json(root / synthetic.MARKER)
    mode = marker.get("freeze2") if isinstance(marker, Mapping) else None
    if mode not in (synthetic.FREEZE2_FIXTURE, synthetic.FREEZE2_DEFERRED):
        raise ContractError(f"R9: {synthetic.MARKER} names no freeze2 mode, so class M cannot be derived")
    declared = etm_class_m_globs(mode)
    held = (*synthetic.FIXTURE_GLOBS, synthetic.FREEZE2_INVENTORY) if mode == synthetic.FREEZE2_FIXTURE \
        else tuple(synthetic.FIXTURE_GLOBS)
    if declared != held:
        raise ContractError(f"R9: the class-M globs ETM_READS declares {list(declared)} differ from synthetic.py's "
                            f"{list(held)} (freeze2 {mode})")
    m = {p.relative_to(root).as_posix() for g in declared for p in root.glob(g) if p.is_file()}
    p_set = set(synthetic.fixture_files(root, freeze2=mode))
    k_set = set(synthetic.fixture_markers(mode))
    if m != p_set:
        raise ContractError(f"R9: class M {sorted(m ^ p_set)} differs from synthetic.fixture_files")
    listed = marker.get("fixtures")
    keys = set(listed) if isinstance(listed, Mapping) else set()
    if not isinstance(listed, Mapping) or keys != p_set | k_set:
        raise ContractError(f"R9: the keys of the {synthetic.MARKER} fixtures map are not exactly P union K "
                            f"(extra {sorted(keys - (p_set | k_set))}, missing {sorted((p_set | k_set) - keys)})")
    for rel in sorted(p_set):
        path, digest = root / rel, listed[rel]
        if not is_sha256(digest) or path.is_symlink() or not path.is_file() or sha256_file(path) != digest:
            raise ContractError(f"R9: {rel} differs from its digest in {synthetic.MARKER}")
    return frozenset(m)


def etm_read_class(rel: str, *, cell: str, fit_id: str, synthetic: bool, outcome: str = "i",
                   frozen_present: bool = False, class_m: Collection[str] = (),
                   evidence: str | None = None, verification: Collection[str] = (),
                   phase_b: bool = False) -> str | None:
    """The section 4.2 class under which S15 may open ``rel`` (run-root relative, or :data:`ETM_REPO` plus a
    repository-relative path): a D, C, R, E or O row of :data:`ETM_READS` for the branch (D takes precedence), then
    ``"PRE_REFUSAL"`` for :data:`ETM_PRE_REFUSAL_READS` only when FROZEN.json exists, then ``"M"`` in synthetic mode
    only for a member of ``class_m`` (:func:`etm_class_m`), then ``"V"`` under outcome (ii) only for a member of
    ``verification``. ``None`` is a read R15 refuses. A row holds only under its ``outcomes``: class R, class E and the
    attempt entries under outcome (ii) only. Class E admits exactly ``evidence``, the path this S15 invocation's own
    ``--image-evidence`` names, and no other file under ``execution_evidence/`` (schema R14). Class V (schemas R27,
    R28; INC-2 FIX9, FIX10) has no row: ``verification`` is the :func:`etm_verification_reads` set captured when the
    record's section 7 checks (:func:`cxr_audit.stageio.freeze.check_nonrule_record`) returned the record they
    verified, and the caller passes it only for a read it observed inside those checks; for any other read, a write
    or outcome (i) it is empty. The outcome-(i) gate reads are not admitted here (they are
    outside the closure).

    Sealed payloads (INC-2 FIX11; schema R29): under outcome (ii) a sealed outcome payload
    (:func:`etm_sealed_payload`) is refused (``None``) before any row, class-M or class-V match. The one exception is a
    read of :data:`ETM_PHASE_B_READS` with ``phase_b``, which the caller sets only for a read it observed after S15's
    new attempt entry was created (an exclusive creation, INC-2 FIX12) and outside the record's section 7 checks;
    that read then matches its D row. Outcome
    (i) is unchanged (its gate is ``FROZEN_RULES.json``, and it has no attempt entry)."""

    if outcome not in ETM_OUTCOMES:
        raise ValueError(f"unknown outcome {outcome!r}")
    if not _etm_path_ok(rel):
        return None
    if outcome == "ii" and etm_sealed_payload(rel) and not (phase_b and rel in ETM_PHASE_B_READS):
        return None
    branch, values, factorial = ("synthetic" if synthetic else "real"), {"cell": cell, "fit_id": fit_id}, None
    for read in ETM_READS:
        if read.klass == "M" or branch not in read.branches or outcome not in read.outcomes:
            continue
        if read.klass == "E" and rel != evidence:
            continue
        if read.factorial_only:
            if factorial is None:
                from cxr_audit.stageio.selection import factorial_cells

                factorial = cell in factorial_cells()
            if not factorial:
                continue
        if _etm_path_regex(read.path, values).fullmatch(rel):
            return read.klass
    if frozen_present and rel in ETM_PRE_REFUSAL_READS:
        return "PRE_REFUSAL"
    if synthetic and rel in class_m:
        return "M"
    if outcome == "ii" and rel in verification:
        return "V"
    return None


def etm_verification_reads(ctx: Any, record: Mapping[str, Any], receipts: Mapping[str, bytes]) -> frozenset[str]:
    """Class V (schema R28 section 4.2, outcome (ii) only; INC-2 FIX9, FIX10): the files the record's section 7 checks
    (:func:`cxr_audit.stageio.freeze.check_nonrule_record`) may open to verify ``record``, as run-root or
    :data:`ETM_REPO` paths. ``record`` is the record those checks verified and returned, never a file read afterwards;
    ``receipts`` maps a full-train-only ``path_evidence`` path to bytes the caller read. Nothing is opened here.

    * every path the record binds with a SHA-256 (64 hex) in its own entry: the ``freeze_chain`` paths,
      ``SYNTHETIC_RUN.json`` when ``synthetic_run_sha256`` is one, the ``inventory`` path, each ``s12_paths``
      ``path_evidence`` path, the keys of ``locked.products``, ``locked.decoders`` (``file_sha256``) and
      ``rule_files_present``, each ``locked.repo_inputs`` key, and the ``locked.etm_inputs`` keys bound by
      ``file_sha256``. Never the sealed ``validation_select`` geometry: it is bound by ``manifest_recorded_sha256`` and
      the checks never open it (Phase A, section 4.2);
    * the files R23 re-derives through a bound full-train-only receipt (section 4.7), by
      :func:`_verified_receipt_files` only: none of them unless the receipt's bytes hash to its ``path_evidence.sha256``
      and hold the R23 structure;
    * the record's JSON schema (``NONRULE_JSON_SCHEMA``), read by R2's JSON Schema check and bound through
      ``code.code_commit`` with a clean tree (R13).

    A read of one of these is class V only when it is observed inside the section 7 checks that verified ``record``;
    the same read outside them, any other path inside them, and any write are not (:func:`etm_read_class`)."""

    from cxr_audit.stageio.freeze import FULL_TRAIN_ONLY, NONRULE_JSON_SCHEMA
    from cxr_audit.stageio.synthetic import MARKER

    def bound(entries: Any, key: str = "sha256", binding: str | None = None) -> set[str]:
        return {rel for rel, e in _obj(entries).items() if _hex64(_obj(e).get(key))
                and (binding is None or _obj(e).get("binding") == binding)}

    def path_of(entry: Any) -> set[str]:
        e = _obj(entry)
        return {e["path"]} if isinstance(e.get("path"), str) and _hex64(e.get("sha256")) else set()

    locked = _obj(record.get("locked"))
    out = {ETM_REPO + NONRULE_JSON_SCHEMA, *(ETM_REPO + rel for rel in bound(locked.get("repo_inputs")))}
    for entry in _obj(record.get("freeze_chain")).values():
        out |= path_of(entry)
    out |= path_of(record.get("inventory"))
    if _hex64(record.get("synthetic_run_sha256")):
        out.add(MARKER)
    out |= bound(locked.get("products")) | bound(locked.get("decoders"), "file_sha256")
    out |= bound(locked.get("etm_inputs"), binding="file_sha256") | bound(record.get("rule_files_present"))
    for unit, info in _obj(record.get("s12_paths")).items():
        evidence = path_of(_obj(info).get("path_evidence"))
        out |= evidence
        if evidence and _obj(info).get("path") == FULL_TRAIN_ONLY:
            (rel,) = evidence
            out |= _verified_receipt_files(ctx, unit, receipts.get(rel), _obj(info)["path_evidence"]["sha256"])
    return frozenset(p for p in out if isinstance(p, str) and p)


def _obj(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _hex64(value: Any) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _verified_receipt_files(ctx: Any, unit: str, data: bytes | None, sha256: str) -> set[str]:
    """Class V's R23 names of one bound full-train-only receipt (INC-2 FIX10, Codex fix-check 1 finding 1): the
    ``a_file``, ``logits_file`` and ``sidecar_file`` of every recorded read, and only when ``data`` hashes to the
    record's ``path_evidence.sha256`` and holds the structure R23 checks
    (:func:`cxr_audit.stageio.freeze.s12_fulltrain_history_problems`): the producer schema and producer, the reads
    ``(full, train)`` then one ``full`` read per further partition, each read's schema, atomicity and sidecar-digest
    source, three SHA-256 digests, and file names equal to the slot's latent table
    (:func:`~cxr_audit.stageio.freeze.latent_files`). Anything else grants none of its names."""

    import hashlib
    import json

    from cxr_audit.stageio import freeze
    from cxr_audit.stageio.fitting import FULL_TRAIN_ONLY_PRODUCER

    if data is None or hashlib.sha256(data).hexdigest() != sha256:
        return set()
    try:
        doc = json.loads(data.decode("utf-8"))
    except ValueError:                                  # a UnicodeDecodeError is a ValueError
        return set()
    history = _obj(_obj(doc).get("producer_receipts"))
    reads = history.get("reads")
    schema = (history.get("schema"), history.get("producer"))
    if schema != (freeze.PRODUCER_RECEIPTS_SCHEMA, FULL_TRAIN_ONLY_PRODUCER) or not (
            isinstance(reads, list) and reads and all(isinstance(r, Mapping) for r in reads)):
        return set()
    parts = [r.get("partition") for r in reads[1:]]
    if not all(isinstance(p, str) and p != "train" for p in parts) or len(set(parts)) != len(parts) or [
            (r.get("fit"), r.get("partition")) for r in reads] != list(freeze.s12_fulltrain_expected_reads(parts)):
        return set()
    cell, seed = freeze._split_unit(unit)
    out: set[str] = set()
    for r in reads:
        try:
            files = [freeze._rel(ctx, p) for p in freeze.latent_files(ctx, cell, seed, "full", r["partition"])]
        except ValueError:                              # not an A table name, or outside the run root
            return set()
        shape = (r.get("schema"), r.get("atomicity"), r.get("sidecar_digest_source"))
        named = [r.get(k) for k in ("a_file", "logits_file", "sidecar_file")]
        if shape != (freeze.PRODUCER_READ_SCHEMA, freeze.PRODUCER_ATOMICITY, freeze.PRODUCER_SIDECAR_DIGEST) or (
                named != files or not all(_hex64(r.get(k)) for k in ("a_sha256", "logits_sha256", "sidecar_sha256"))):
            return set()
        out |= set(files)
    return out


def etm_stage(**options: Any) -> dict[str, Any]:
    """S15: generators, the stacked ETM fit over the gamma grid and the Pareto choice for seed 17 of one cell.

    Under outcome (i) (``FROZEN_RULES.json``) it is exactly 482db2d's stage, and it refuses a run root that also holds
    ``NONRULE_PREFREEZE.json`` (``freeze.run_outcome``, R5). Under outcome (ii) (INC-2, O6; schema R16 sections 5.2,
    5.3 and 6) the gate is :func:`cxr_audit.stageio.freeze.s15_phase_a` (R18, the outcome-aware chain, the record side
    of section 7, R14 for this cell, R13 with S15's own class-E evidence) and its durable attempt entry; then
    :func:`~cxr_audit.stageio.freeze.s15_phase_b` (R8b) before the sealed geometry is parsed; the full-train transition
    is read through the record; and the stage record cites the admitted digest and the measured identity."""

    from cxr_audit.config import load_v4
    from cxr_audit.etm import core as etm
    from cxr_audit.extract.etm_passes import perturbed_latents
    from cxr_audit.provenance.gating import require_partition_access
    from cxr_audit.stageio import freeze
    from cxr_audit.stageio.fitting import frozen_head_order
    from cxr_audit.stageio.inputs import load_canvases, load_checkpoint

    require(options, "cell")
    ctx = context(options)
    cell, seed = options["cell"], PRIMARY_SEED
    outcome_ii = freeze.run_outcome(ctx.root) == "ii"
    if outcome_ii:
        refuse_after(ctx, FROZEN, "S15")
        gate = freeze.s15_phase_a(ctx, options, cell)            # ends with the durable attempt entry
        marker = freeze.NONRULE_PREFREEZE
    else:
        require_partition_access("validation_select", ctx.root, purpose="certification")
        refuse_after(ctx, FROZEN, "S15")
        gate, marker = None, FROZEN_RULES
    norm = load_v4("models")["input"]
    encoder = load_checkpoint(ctx.layout, cell, seed, "full", heads=frozen_head_order(ctx),
                              synthetic_allowed=ctx.synthetic)
    model, sha, fid = encoder.model, encoder.sha256, encoder.fit_id
    coords = load_transition(frozen(ctx, ctx.layout.transition(cell, seed, "full"), marker)).coords
    alloc = read_allocations(ctx.layout, allow_synthetic=ctx.synthetic)
    data: dict[str, dict[str, Any]] = {}
    for part in ("train", "validation_select"):
        if gate is not None and part == "validation_select":
            freeze.s15_phase_b(ctx, gate)                        # R8b, before the sealed geometry is parsed
        canv = load_canvases(ctx.layout, DATASET, part, synthetic_allowed=ctx.synthetic, etm=True)
        boxes = _boxes(ctx, part, canv)
        ids = [s for s in canv.sample_ids if s in boxes]
        imgs = canv.subset(ids)
        polys = {s: etm.disjoint_rectangles(boxes[s]) for s in ids}
        data[part] = {"ids": ids, "imgs": imgs, "polys": polys, "box": {s: canv.content_box(s) for s in ids},
                      "B_h": np.stack([etm.homogeneous_vector(polys[s]) for s in ids]),
                      "A_h": _homogeneous(coords, _identity_latents(model, imgs, norm)),
                      "groups": alloc.rows(ids).patient_ids if part == "train" else None}
    ref = etm.reference_action_check(data["train"]["polys"][data["train"]["ids"][0]])
    fams = etm.semantic_families()
    steps = {"translation_x": etm.TRANSLATION_STEPS_PX, "translation_y": etm.TRANSLATION_STEPS_PX,
             "rotation": etm.ROTATION_STEPS_DEG}

    def passes(part: str, family: str, step: float):
        d = data[part]
        pl = perturbed_latents(model, [(s, d["imgs"][i]) for i, s in enumerate(d["ids"])],
                               family=family, step=step, partition=part, run_root=ctx.root, fit_id=fid,
                               checkpoint_sha256=sha, content_boxes=d["box"], mean=norm["mean"],
                               std=norm["std"], polygons=d["polys"])
        pos = {s: i for i, s in enumerate(d["ids"])}
        return pl, np.array([pos[s] for s in pl.sample_ids], dtype=np.int64)

    generators, J_A, J_B, admitted, dev = {}, [], [], [], {}
    tr = data["train"]
    for family in fams:
        rec: dict[str, Any] = {"reference_action_check": bool(ref.get(family, False))}
        if not rec["reference_action_check"]:
            rec["status"] = "BLOCKED_REFERENCE_ACTION"
            generators[family] = rec
            continue
        fits = []
        for step in steps[family]:
            pl, idx = passes("train", family, step)
            dA = (_homogeneous(coords, pl.a_plus) - _homogeneous(coords, pl.a_minus)) / (2.0 * pl.step_physical)
            pen = etm.select_generator_penalty(tr["A_h"][idx], dA, tr["groups"][idx])
            J, eta = etm.fit_generator(tr["A_h"][idx], dA, pen)
            fits.append((J, eta))
            rec.setdefault("steps", []).append({"step": step, "penalty": pen, "eta": eta, "kept": int(idx.size),
                                                "rejected": len(pl.rejected_ids)})
        J, eta = fits[0]
        rec["status"] = "DROPPED_ETA" if not eta <= etm.ETA_DROP else "ADMITTED"
        generators[family] = rec
        if rec["status"] == "ADMITTED":
            admitted.append(family)
            J_A.append(J)
            J_B.append(fams[family][0])
            dev[family] = [passes("validation_select", family, step) for step in steps[family]]
    vs = data["validation_select"]
    ridge = etm.select_etm_ridge(tr["A_h"], tr["B_h"], tr["groups"])
    mean_rmse = etm.geometric_rmse(np.tile(tr["B_h"].mean(axis=0), (len(vs["ids"]), 1)), vs["B_h"])
    settings, operators = [], {}
    for gamma in (etm.GAMMA_GRID if J_A else (0.0,)):
        fit = etm.fit_etm(tr["A_h"], tr["B_h"], J_A, J_B, gamma=gamma, ridge=ridge)
        num = den = 0.0
        for family, J in zip(admitted, J_B, strict=True):
            for pl, idx in dev[family]:
                bhat_x = fit.predict(vs["A_h"][idx])
                for sign, a_g in ((1.0, pl.a_plus), (-1.0, pl.a_minus)):
                    rho = etm.action_matrix(J, sign * pl.step_physical)
                    num += float(np.sum((fit.predict(_homogeneous(coords, a_g)) - bhat_x @ rho.T) ** 2))
                    den += float(np.sum((vs["B_h"][idx] @ rho.T) ** 2))
        defect = num / (den + etm.EPS0) if J_A else float("nan")
        settings.append({"gamma": gamma, "rmse": etm.geometric_rmse(fit.predict(vs["A_h"]), vs["B_h"]),
                         "defect": defect, "istop": fit.istop, "iterations": fit.iterations,
                         "commutators": etm.commutator_norms(fit.U, J_A, J_B) if J_A else []})
        operators[f"U_gamma_{gamma:g}"] = fit.U
    if J_A:
        sel = etm.select_gamma([{k: s[k] for k in ("gamma", "rmse", "defect", "istop")} for s in settings],
                               mean_rmse)
        selection = {"status": sel.status, "gamma": sel.gamma, "h7_supported": sel.h7_supported,
                     "reasons": list(sel.reasons), "rows": sel.rows}
    else:
        selection = {"status": "NE", "gamma": None, "h7_supported": False, "reasons": ["NO_ADMITTED_GENERATOR"]}
    out = ctx.layout.etm(cell, seed)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "operators.npz").open("wb") as fh:
        np.savez(fh, **operators)
    report = {"stage": "S15", "cell": cell, "seed": seed, "n_train_localized": len(tr["ids"]),
              "n_validation_select_localized": len(vs["ids"]), "generators": generators, "admitted": admitted,
              "ridge": ridge, "mean_baseline_rmse": mean_rmse, "settings": settings, "selection": selection,
              "lie_brackets": etm.lie_bracket_compatibility(J_A, J_B) if len(J_A) > 1 else [],
              "flip_consistency": {"status": "NOT_RUN", "reason": "reads test images; run by S17 (evaluate --split test)"}}
    write_json(out / "etm.json", report)
    if gate is not None:
        freeze.write_s15_stage_record(ctx, cell, gate)
    return {k: report[k] for k in ("stage", "cell", "seed", "admitted", "selection")}


# --- S16 ------------------------------------------------------------------------------------------------------------

def _mappers(ctx, cell: str, split: str, ids: Sequence[str], bhat, cut_points) -> list[Any]:
    """The five frozen encoder-conditional mappers ``t_f`` applied to each evaluated row's full-train ``A`` (one frame
    per mapper, columns the sorted attributes of ``cut_points``; none without attributes). ``A`` is read through the
    bound reader (:func:`_decision_inputs`; R3 of PI FINAL 1639), since reproducing the frozen reconstruction alone
    does not authenticate an ``A`` that differs in the full transition's null space; that reproduction stays as a
    consistency check."""

    import pandas as pd

    from cxr_audit.stageio.freeze import MAPPER_FITS

    names = sorted(cut_points)
    if not names:
        return []
    receipt = ctx.layout.transition(cell, PRIMARY_SEED, "full").parent.parent / "transition_fit.json"
    targets = list(read_json(frozen(ctx, receipt, FROZEN_RULES))["targets"])
    cols = [targets.index(n) for n in names]
    A = _aligned(_decision_inputs(ctx, cell, "full", split), ids)

    def frame(fit: str):
        t = load_transition(frozen(ctx, ctx.layout.transition(cell, PRIMARY_SEED, fit), FROZEN_RULES))
        pred = t.predict_scores(A)
        return pd.DataFrame({n: pred[:, j] for n, j in zip(names, cols, strict=True)})

    full = frame("full")
    if not np.allclose(full.to_numpy(), bhat[names].to_numpy(dtype=np.float64), rtol=1e-9, atol=1e-12,
                       equal_nan=True):
        raise ContractError(f"{cell} {split}: the frozen full-train transition does not reproduce the frozen "
                            "reconstruction from these latents")
    return [frame(f) for f in MAPPER_FITS]


def _unstable(bhat, mappers: Sequence[Any], cut_points, *, projected: bool = True) -> tuple[list[tuple[str, ...]],
                                                                                            dict[str, Any]]:
    """Per-row ``UNSTABLE_ESTIMATE`` features of the evaluated rows (§11.4 at inference; Codex review of 435d1c6,
    finding 1): the :func:`_mappers` reconstructions, decoded with the frozen decoder (unprojected for the sensitivity
    when ``projected`` is false), against the frozen reconstruction."""

    from cxr_audit.semtra.discovery import instability_flags

    names = sorted(cut_points)
    if not names:
        return [() for _ in range(len(bhat))], {}
    return instability_flags(bhat[names].reset_index(drop=True), mappers, {n: cut_points[n] for n in names},
                             projected=projected)


def _unprojected_sensitivity(rb, bhat, mappers: Sequence[Any], cut_points) -> dict[str, Any]:
    """The named descriptive unprojected symbolic sensitivity of one rulebook (SPEC §9.5; PI decision
    A7-SCI-20261022-K40, DQ4): its decision frame, the per-row ``UNSTABLE_ESTIMATE`` features and its route accounting
    recomputed from the unprojected values (so no antecedent is ``FEATURE_DOMAIN_BLOCKED``). It is ``descriptive``
    with no family and no p-value, and no Benjamini-Hochberg family may hold it (``eval.multiplicity``)."""

    from cxr_audit.semtra.routes import account_counts, account_frame

    data = decision_frame(bhat, cut_points, projected=False).reset_index(drop=True)
    unstable, _ = _unstable(bhat, mappers, cut_points, projected=False)
    return {"name": UNPROJECTED_SENSITIVITY, "exposure": "descriptive", "family": None, "p_value": None,
            "decoder": "frozen_unprojected", "routes": account_counts(account_frame(rb, data, unstable=unstable))}


def _decision_inputs(ctx, cell: str, fit: str, partition: str):
    """The seed-17 latent table behind a frozen decision: ``A``, logits companion and sidecar bound by FROZEN_RULES and
    unchanged before they are parsed (PI FINAL 1500, route (b);
    :func:`cxr_audit.stageio.freeze.frozen_latent_table`)."""

    return frozen_latent_table(ctx, cell, PRIMARY_SEED, fit, partition, FROZEN_RULES)


def _head_decisions(table, ids: Sequence[str], head: str, th: Mapping[str, float]) -> np.ndarray:
    z = _aligned(table, ids, "logits")[:, table.heads.index(head)]
    return (calibrated(z, th["temperature"]) >= th["threshold"]).astype(int)


def _decisions(ctx, cell: str, partition: str, head: str, ids: Sequence[str], th: Mapping[str, float]) -> np.ndarray:
    """The full-train decisions of ``ids`` on ``partition`` at the frozen calibration ``th`` (S16 and S17)."""

    return _head_decisions(_decision_inputs(ctx, cell, "full", partition), ids, head, th)


S16_DECISION_IDENTITY = "cxr_audit.s16_decision_identity/1"
S16_DECISION_DIGEST_ENCODING = "sha256_json_int_list"
S16_IDENTITY_SEAMS = (
    "CALIBRATION_VALUES_SUPPLIED_BY_THE_CALLER_NOT_BOUND_HERE",   # this helper checks no thresholds.json digest
    "THRESHOLD_TO_FIT_PROVENANCE_OPEN",                           # thresholds.json keys its fit by the slot name only
    "SEQUENTIAL_REOPENS_NOT_ATOMIC",                              # marker hashes, reader parse, reader raw hashes
)
S16_CALIBRATION_SOURCE = "cxr_audit.s16_calibration_source/1"
S16_BOUND_IDENTITY_SEAMS = (                                     # with a calibration (:func:`_bound_calibration`)
    "CALIBRATION_SOURCE_SUPPLIED_BY_THE_CALLER_NOT_CHECKED_HERE",  # its thresholds_file, thresholds_sha256, seed, fit
                                                                 # and the values' origin are the caller's; Freeze 3
                                                                 # re-derives them (freeze._recompute_s16_decisions)
    "SEQUENTIAL_REOPENS_NOT_ATOMIC",
)
S16_CALIBRATION_READ_FIELDS = ("a_file", "a_sha256", "logits_file", "logits_sha256", "sidecar_file", "sidecar_sha256",
                               "fit_id", "checkpoint_sha256", "heads")


def _bound_calibration(ctx, cell: str, head: str, bundle: Mapping[str, Any]) -> dict[str, Any]:
    """The calibration S16 decides at, bound to the fit that produced it (root ruling 2 of review 1611): the full
    fit's temperature and threshold of ``head`` from the FROZEN_RULES-verified ``thresholds.json`` of ``bundle``
    (:func:`cxr_audit.stageio.fitting.full_bundle`), that file's frozen hash and the one latent read its producer
    recorded for the full fit on ``validation_select`` (``fitting._thresholds``; R2), which the freeze compared with
    the files it binds before FROZEN_RULES was written. Refused when the history is missing, is not the threshold
    producer's or does not hold exactly one full ``validation_select`` read with every bound field. Values held are
    compared; nothing is read or hashed here."""

    from cxr_audit.stageio.freeze import PRODUCER_READ_SCHEMA, PRODUCER_RECEIPTS_SCHEMA

    rel = ctx.layout.thresholds(cell, PRIMARY_SEED).relative_to(ctx.root).as_posix()
    history = bundle.get("threshold_history")
    if (not isinstance(history, Mapping) or history.get("schema") != PRODUCER_RECEIPTS_SCHEMA
            or history.get("producer") != "thresholds" or not isinstance(history.get("reads"), list)):
        raise ContractError(f"{rel}: no threshold producer read history; the calibration is not bound to its fit")
    full = [r for r in history["reads"]
            if isinstance(r, Mapping) and r.get("fit") == "full" and r.get("partition") == "validation_select"]
    if len(full) != 1:
        raise ContractError(f"{rel}: the producer history holds {len(full)} full validation_select reads, not one")
    read = full[0]
    if read.get("schema") != PRODUCER_READ_SCHEMA:
        raise ContractError(f"{rel}: its full validation_select producer read is not a {PRODUCER_READ_SCHEMA} record")
    if any(f not in read for f in S16_CALIBRATION_READ_FIELDS) or rel not in bundle["inputs"]:
        raise ContractError(f"{rel}: the full validation_select producer read or the frozen hash is incomplete")
    th = bundle["thresholds"]
    return {"schema": S16_CALIBRATION_SOURCE, "cell": cell, "seed": PRIMARY_SEED, "fit": "full", "head": head,
            "thresholds_file": rel, "thresholds_sha256": bundle["inputs"][rel],
            "temperature": float(th["temperature"]), "threshold": float(th["threshold"]),
            "producer_read": {f: (list(read[f]) if f == "heads" else read[f]) for f in S16_CALIBRATION_READ_FIELDS}}


def _check_calibration(calibration: Mapping[str, Any], binding, cell: str, partition: str, head: str,
                       th: Mapping[str, float]) -> None:
    """Refuse unless ``calibration`` (:func:`_bound_calibration`) belongs to this decision: same cell, head and
    calibration values as ``th``, and its producer read names the binding's fit id, checkpoint and heads; on
    ``validation_select``, where the producer read the very table, also the binding's three files and digests.
    It does not check ``thresholds_file``, ``thresholds_sha256``, ``seed`` or ``fit``, nor that the values came from
    that file: the source is the caller's (``CALIBRATION_SOURCE_SUPPLIED_BY_THE_CALLER_NOT_CHECKED_HERE``). S16's
    caller builds it from the FROZEN_RULES-verified bundle; Freeze 3 re-derives those fields independently
    (:func:`cxr_audit.stageio.freeze._recompute_s16_decisions`)."""

    if calibration.get("schema") != S16_CALIBRATION_SOURCE:
        raise ContractError(f"{binding.a_file}: the calibration source is not an S16 calibration binding")
    wrong = [n for n, v in (("cell", cell), ("head", head), ("temperature", float(th["temperature"])),
                            ("threshold", float(th["threshold"]))) if calibration.get(n) != v]
    read = calibration["producer_read"]
    fields = S16_CALIBRATION_READ_FIELDS if partition == "validation_select" else ("fit_id", "checkpoint_sha256",
                                                                                   "heads")
    held = binding.to_dict()                       # heads as a list, as the producer read records them
    wrong += [f"producer_read.{f}" for f in fields if read.get(f) != held[f]]
    if wrong:
        raise ContractError(f"{binding.a_file}: the calibration's {wrong} disagree with the frozen decision binding")


def _checked_latent_receipt(table, binding, cell: str, partition: str):
    """The L1 reader receipt of a frozen decision table, refused unless it agrees with the binding that
    :func:`cxr_audit.stageio.freeze.frozen_latent_table_with_binding` returned (opened file names, the ``A`` and
    logits digests against the marker's, cell, partition, fit id, checkpoint and heads) and with the table itself (its
    identity, heads, row count and ordered-identifier hash). The checks compare values already held; nothing is read
    or hashed from a file."""

    from cxr_audit.extract.latents import (
        LATENT_FILE_DIGEST_ENCODING,
        LATENT_RECEIPT_ATOMICITY,
        LATENT_RECEIPT_SCHEMA,
        LATENT_ROW_HASH_ENCODING,
        LatentReceipt,
    )

    r = table.receipt
    if not isinstance(r, LatentReceipt):
        raise ContractError(f"{binding.a_file}: the latent table carries no L1 reader receipt")
    against_binding = (("schema", LATENT_RECEIPT_SCHEMA), ("file_digest_encoding", LATENT_FILE_DIGEST_ENCODING),
                       ("row_hash_encoding", LATENT_ROW_HASH_ENCODING), ("atomicity", LATENT_RECEIPT_ATOMICITY),
                       ("a_file", Path(binding.a_file).name), ("logits_file", Path(binding.logits_file).name),
                       ("sidecar_file", Path(binding.sidecar_file).name), ("a_sha256", binding.a_sha256),
                       ("logits_sha256", binding.logits_sha256), ("cell_id", binding.cell),
                       ("cell_id", cell), ("partition", binding.partition), ("partition", partition),
                       ("fit_id", binding.fit_id), ("checkpoint_sha256", binding.checkpoint_sha256),
                       ("heads", binding.heads))
    for name, value in against_binding:
        if getattr(r, name) != value:
            raise ContractError(f"{binding.a_file}: the L1 reader receipt's {name} disagrees with the frozen binding")
    against_table = (("cell_id", table.cell_id), ("partition", table.partition), ("fit_id", table.fit_id),
                     ("checkpoint_sha256", table.checkpoint_sha256), ("heads", tuple(table.heads)),
                     ("rows", len(table.sample_ids)), ("ordered_id_sha256", hash_ids(table.sample_ids)))
    for name, value in against_table:
        if getattr(r, name) != value:
            raise ContractError(f"{binding.a_file}: the L1 reader receipt's {name} disagrees with the table")
    return r


def _decisions_with_identity(ctx, cell: str, partition: str, head: str, ids: Sequence[str],
                             th: Mapping[str, float],
                             calibration: Mapping[str, Any] | None = None) -> tuple[np.ndarray, dict[str, Any]]:
    """The full-train decisions of ``ids`` on ``partition`` at the supplied frozen calibration ``th``, computed exactly
    as :func:`_decisions` computes them (:func:`_head_decisions` on the bound table), with their owned identity.

    One bound load (:func:`cxr_audit.stageio.freeze.frozen_latent_table_with_binding`: the three FROZEN_RULES digests
    checked, then one read through the unchanged checks), then the L1 receipt checked against that binding and table
    (:func:`_checked_latent_receipt`). The selection must not repeat a row, every selected row must be in the table and
    ``head`` must be a frozen head. The identity records the binding, the receipt, the selection, the supplied
    calibration values, the decision vector's digest and the open seams. Without ``calibration`` they are
    ``S16_IDENTITY_SEAMS``: the values are the caller's, and no threshold file or threshold-to-fit provenance is bound.
    With ``calibration`` (:func:`_bound_calibration`) the values must equal it and it must belong to this binding
    (:func:`_check_calibration`); the identity records it and ``S16_BOUND_IDENTITY_SEAMS`` stays open (the
    calibration's source is the caller's, and the reopens are sequential). S16 decides through this path
    (:func:`_bound_decisions_with_record`) and persists the identities in ``certification.json`` (``s16_decisions``),
    which Freeze 3 re-derives (:func:`cxr_audit.stageio.freeze._recompute_s16_decisions`); S17 still uses
    :func:`_decisions`, which is unchanged."""

    from cxr_audit.stageio.freeze import frozen_latent_table_with_binding

    ids = list(ids)
    if len(set(ids)) != len(ids):
        raise ContractError(f"{cell} {partition}: the selected sample ids repeat a row")
    table, binding = frozen_latent_table_with_binding(ctx, cell, PRIMARY_SEED, "full", partition, FROZEN_RULES)
    receipt = _checked_latent_receipt(table, binding, cell, partition)
    if head not in binding.heads:
        raise ContractError(f"{binding.a_file}: {head} is not among the frozen heads {list(binding.heads)}")
    if calibration is not None:
        _check_calibration(calibration, binding, cell, partition, head, th)
    d = _head_decisions(table, ids, head, th)
    return d, {"schema": S16_DECISION_IDENTITY, "cell": cell, "seed": PRIMARY_SEED, "fit": "full",
               "partition": partition, "head": head, "latent": binding.to_dict(), "reader_receipt": receipt.to_dict(),
               "selection": {"n": len(ids), "ordered_sample_ids_sha256": hash_ids(ids),
                             "table_rows": len(table.sample_ids)},
               "calibration": {"temperature": float(th["temperature"]), "threshold": float(th["threshold"])},
               "decisions": {"n": int(d.size), "n_positive": int(d.sum()), "sha256": sha256_json([int(x) for x in d]),
                             "encoding": S16_DECISION_DIGEST_ENCODING},
               "calibration_source": None if calibration is None else dict(calibration),
               "seams": list(S16_IDENTITY_SEAMS if calibration is None else S16_BOUND_IDENTITY_SEAMS)}


S16_CERTIFICATION_DECISIONS = "cxr_audit.s16_certification_decisions/1"   # certification.json "s16_decisions"
S16_LABEL_CONSEQUENT_INAPPLICABLE = "NOT_APPLICABLE_LABEL_CONSEQUENT"    # a label book's target is Y, not a decision


def _bound_decisions_with_record(ctx, cell: str, head: str, bhat,
                                 bundle: Mapping[str, Any]) -> tuple[np.ndarray, dict[str, Any]]:
    """S16's full-train decisions of the pooled rows of ``bhat`` in ``POOLED`` order, each partition through
    :func:`_decisions_with_identity` with the calibration bound to its producer (:func:`_bound_calibration`), and the
    record of exactly those identities that ``certification.json`` keeps as ``s16_decisions`` (D3): the calibration
    source, each partition's decision identity and the digest of the concatenated vector. The decisions equal
    :func:`_decisions` at ``bundle["thresholds"]``. The record holds private row and file digests (G1 boundary)."""

    calibration = _bound_calibration(ctx, cell, head, bundle)
    parts = [_decisions_with_identity(ctx, cell, p, head, bhat.loc[bhat["_partition"] == p, "sample_id"].tolist(),
                                      bundle["thresholds"], calibration=calibration) for p in POOLED]
    d = np.concatenate([x[0] for x in parts])
    return d, {"schema": S16_CERTIFICATION_DECISIONS, "cell": cell, "seed": PRIMARY_SEED, "head": head,
               "consequent": "d_model", "calibration_source": dict(calibration),
               "partitions": [x[1] for x in parts],
               "decisions": {"order": list(POOLED), "n": int(d.size), "n_positive": int(d.sum()),
                             "sha256": sha256_json([int(x) for x in d]), "encoding": S16_DECISION_DIGEST_ENCODING},
               "labels": "NOT_USED"}


def _bound_decisions(ctx, cell: str, head: str, bhat, bundle: Mapping[str, Any]) -> np.ndarray:
    """The decisions of :func:`_bound_decisions_with_record` without its record."""

    return _bound_decisions_with_record(ctx, cell, head, bhat, bundle)[0]


def _label_decision_record(cell: str, head: str, labels: Mapping[str, Any]) -> dict[str, Any]:
    """``s16_decisions`` of a label-consequent book: it is certified against Y, so it has no encoder decision and no
    calibration (``S16_LABEL_CONSEQUENT_INAPPLICABLE``, never invented) and carries the genuine Y receipt identity of
    its label port (:func:`cxr_audit.stageio.fitting.label_target_with_receipt`)."""

    na = S16_LABEL_CONSEQUENT_INAPPLICABLE
    return {"schema": S16_CERTIFICATION_DECISIONS, "cell": cell, "seed": PRIMARY_SEED, "head": head,
            "consequent": "label", "calibration_source": na, "partitions": na, "decisions": na, "labels": dict(labels)}


def _pooled(ctx, cell: str, partitions: Sequence[str]):
    """Reconstruction rows of ``partitions`` (full-train bundle) with their allocation rows."""

    import pandas as pd

    frames = [read_frame(frozen(ctx, ctx.layout.reconstructed(cell, PRIMARY_SEED, p), FROZEN_RULES))
              .assign(_partition=p) for p in partitions]
    bhat = pd.concat(frames, ignore_index=True)
    alloc = read_allocations(ctx.layout, allow_synthetic=ctx.synthetic).rows(bhat["sample_id"].tolist())
    return bhat, alloc


S16_SENSITIVITY_HOLD = "PENDING_S16_UNPROJECTED_SENSITIVITY"     # Codex review of ec6e489, R3


def require_s16_sensitivity_scope(ctx) -> None:
    """A real S16 is held (``PENDING_S16_UNPROJECTED_SENSITIVITY``; Codex review of ec6e489, R3) while it does not
    report the named descriptive unprojected symbolic sensitivity (SPEC §9.5; PI decision A7-SCI-20261022-K40: the
    decision frames and the route accounting recomputed from the unprojected values). Whether S16 pooled-validation
    certification must report it is Stream 3's open scope question to the integrator; a reviewed code change lifts the
    hold. A synthetic run is unaffected."""

    if ctx.synthetic:
        return
    raise ContractError(f"{S16_SENSITIVITY_HOLD}: S16 does not report the {UNPROJECTED_SENSITIVITY} (SPEC §9.5, "
                        "A7-SCI-20261022-K40), and whether pooled-validation certification must report it is open "
                        "with the integrator (Codex review of ec6e489, R3); real certification held")


def certify_stage(**options: Any) -> dict[str, Any]:
    """S16: tiers of every in-scope rulebook of one cell on the pooled validation anchors (seed-17 bundle). A real S16
    (certification, ``--crosswalk-snapshot`` and ``--freeze``) is held by :func:`require_s16_sensitivity_scope` before
    it reads a partition or writes anything. One mode per call: ``--crosswalk-snapshot`` is the explicit producer step
    before ``--freeze`` (:func:`crosswalk_snapshot`)."""

    modes = [m for m in ("freeze", "crosswalk_snapshot") if options.get(m)]
    if len(modes) > 1:
        raise ContractError(f"rule-certify runs one of --freeze, --crosswalk-snapshot, not {modes}")
    if not modes:
        require(options, "cell")
    ctx = context(options)                       # the run root, its mode and the mode of every freeze marker
    require_s16_sensitivity_scope(ctx)
    if options.get("crosswalk_snapshot"):
        return crosswalk_snapshot(**options)
    if options.get("freeze"):
        return freeze_bundle(**options)
    from cxr_audit.provenance.gating import require_partition_access
    from cxr_audit.semtra import baselines as bl
    from cxr_audit.semtra.production_rules import MeasuredReference, certify

    cell = options["cell"]
    for part in POOLED:
        require_partition_access(part, ctx.root, purpose="certification")
    refuse_after(ctx, FROZEN, "S16")
    heads = heads_in_scope(cell, PRIMARY_SEED, manifest_heads(ctx))
    bhat, alloc = _pooled(ctx, cell, POOLED)
    ids = bhat["sample_id"].tolist()
    anchors = alloc.anchor.astype(bool)
    pats = alloc.patient_ids
    if any(anchors[pats == p].sum() != 1 for p in set(pats.tolist())):
        raise ContractError("every pooled-validation patient needs exactly one anchor (§11.1)")
    check_receipts(alloc, source="allocations", layout=ctx.layout, dataset=DATASET, selected_ids=ids)
    allocation = selection_identity(alloc)            # the full-source receipt and, separately, the pooled selection
    population = certification_population(ids, anchors)
    reconstruction = {ctx.layout.reconstructed(cell, PRIMARY_SEED, p).relative_to(ctx.root).as_posix():
                      bound_sha(ctx, ctx.layout.reconstructed(cell, PRIMARY_SEED, p), FROZEN_RULES) for p in POOLED}
    registry = {"sha256": ctx.registry.sha256, "encoding": REGISTRY_HASH_ENCODING, "version": ctx.registry.version}
    specs = feature_bindings(ctx.registry)
    measured = reference = measured_id = None
    out = {}
    for head in heads:
        bundle = full_bundle(ctx, cell, head)
        if measured is None:                     # once per cell, after the gates and the first verified bundle
            measured = _measured_b(ctx, ids)
            measured_id = _measured_b_identity(measured, ctx.layout)
            reference = MeasuredReference(measured.sample_ids, measured.names, measured.values, measured.states)
        d, decisions_record = _bound_decisions_with_record(ctx, cell, head, bhat, bundle)   # D3: persisted below
        data = decision_frame(population.rows(bhat), bundle["cut_points"]).reset_index(drop=True)
        rb = certify(bundle["rulebook"], data, population.take(d))
        rb = with_semantic_support(rb, data, population.take(bhat["sample_id"].to_numpy(dtype=object)).tolist(),
                                   population, reference, bundle["cut_points"], specs)
        rdir = ctx.layout.rules(cell, PRIMARY_SEED, head)
        bpath = rdir / "baselines.json"
        inputs = {**bundle["inputs"], bpath.relative_to(ctx.root).as_posix(): bound_sha(ctx, bpath, FROZEN_RULES)}
        support_inputs = semantic_support_inputs(
            population, cell=cell, head=head, rulebook="primary", consequent="d_model",
            consequent_kind=rb.consequent_kind, substrate="reconstructed", frozen_inputs=bundle["inputs"],
            decision_inputs=bundle["inputs"], reconstruction=reconstruction, measured_b=measured_id,
            registry=registry, allocation=allocation, labels=None)
        out[head] = _write_certified(rdir / "certified", rb, cell=cell, head=head, n_anchors=int(anchors.sum()),
                                     rulebook="primary", inputs=inputs, semantic_support_inputs=support_inputs,
                                     s16_decisions=decisions_record)
        fitted = read_json(bpath)["baselines"]
        certified = {n: bl.certify(bl.Baseline.from_dict(b), data, population.take(d), rb.policy)
                     for n, b in fitted.items()}
        write_json(rdir / "certified" / "baselines.json",
                   {"cell": cell, "seed": PRIMARY_SEED, "head": head, "split": "pooled_validation",
                    "baselines": {n: b.to_dict() for n, b in certified.items()}})
        out[head]["baselines"] = {n: [r["tier"] for r in b.certification] if b.certification else b.status
                                  for n, b in certified.items()}
        for kind in companions_in_scope(cell, PRIMARY_SEED, head):
            consequent, substrate = COMPANION_SPEC[kind]
            cb = full_bundle(ctx, cell, head, kind=kind)
            values = measured_frame(measured, list(cb["cut_points"])) if substrate == "measured" else bhat
            if consequent == "label":
                target, seen, labels = label_target_with_receipt(ctx, POOLED, ids, head)
                own = certification_population(ids, anchors, seen=seen)
            else:
                target, own, labels = d, population, None
            cdata = decision_frame(own.rows(values), cb["cut_points"]).reset_index(drop=True)
            crb = certify(cb["rulebook"], cdata, own.take(target))
            source_ids = measured.sample_ids if substrate == "measured" else bhat["sample_id"].to_numpy(dtype=object)
            crb = with_semantic_support(crb, cdata, own.take(np.asarray(source_ids, dtype=object)).tolist(), own,
                                        reference, cb["cut_points"], specs)
            support_inputs = semantic_support_inputs(
                own, cell=cell, head=head, rulebook=kind, consequent=head if consequent == "label" else "d_model",
                consequent_kind=crb.consequent_kind, substrate=substrate, frozen_inputs=cb["inputs"],
                decision_inputs=bundle["inputs"] if consequent == "d_model" else None,
                reconstruction=reconstruction, measured_b=measured_id, registry=registry,
                allocation=allocation, labels=labels)
            out[f"{head}/{kind}"] = _write_certified(rulebook_dirs(ctx, cell, PRIMARY_SEED, head, kind)[0] / "certified",
                                                     crb, cell=cell, head=head, n_anchors=int(own.mask.sum()),
                                                     rulebook=kind, consequent=head if consequent == "label"
                                                     else "d_model", substrate=substrate, inputs=cb["inputs"],
                                                     semantic_support_inputs=support_inputs,
                                                     s16_decisions=_label_decision_record(cell, head, labels)
                                                     if consequent == "label" else decisions_record)
    return {"stage": "S16", "cell": cell, "heads": out}


# --- S16 certification population and the §11.8 semantic-support diagnostic (C23 P3) ---------------------------------

SEMANTIC_SUPPORT_INPUTS = "cxr_audit.semantic_support_inputs/1"
MANIFEST_DIGEST_ENCODING = "sha256_json_validated_manifest_object"    # the reader's parsed manifest, not its raw bytes


@dataclasses.dataclass(frozen=True, eq=False)
class CertificationPopulation:
    """The rows one rulebook is certified on: the pooled reconstruction rows (``pooled_ids``, in their order)
    selected by ``mask`` (``selection``: ``anchor``, or ``anchor_and_label_observed`` for a label consequent's own
    anchors). The same object selects the decision-frame rows (:meth:`rows`), the target and ``certify`` input
    (:meth:`take`), the diagnostic's ``certified_ids`` (:attr:`ids`) and the recorded identity (:meth:`identity`).
    It holds explicit, already-authenticated values and reads nothing."""

    pooled_ids: tuple[str, ...]
    anchors: np.ndarray
    mask: np.ndarray
    selection: str

    @property
    def ids(self) -> list[str]:
        return [s for s, keep in zip(self.pooled_ids, self.mask, strict=True) if keep]

    def rows(self, frame):
        """The population rows of a frame holding one row per pooled row, in pooled order (a ``sample_id`` column,
        when present, must be exactly the pooled identifiers)."""

        if len(frame) != len(self.pooled_ids):
            raise ContractError(f"{len(frame)} frame rows for {len(self.pooled_ids)} pooled rows")
        if "sample_id" in frame.columns and frame["sample_id"].tolist() != list(self.pooled_ids):
            raise ContractError("the frame rows are not the pooled rows (identity or order differs)")
        return frame.loc[self.mask]

    def take(self, values) -> np.ndarray:
        """The population entries of a per-pooled-row vector."""

        arr = np.asarray(values)
        if arr.shape[:1] != (len(self.pooled_ids),):
            raise ContractError(f"{arr.shape[:1]} entries for {len(self.pooled_ids)} pooled rows")
        return arr[self.mask]

    def identity(self) -> dict[str, Any]:
        anchor_ids = [s for s, a in zip(self.pooled_ids, self.anchors, strict=True) if a]
        return {"selection": self.selection, "n": int(self.mask.sum()), "ordered_sample_ids_sha256": hash_ids(self.ids),
                "n_anchors": len(anchor_ids), "anchor_ids_sha256": hash_ids(anchor_ids),
                "pooled_n": len(self.pooled_ids), "pooled_ordered_sample_ids_sha256": hash_ids(self.pooled_ids)}


def certification_population(pooled_ids: Sequence[str], anchors: Any, *, seen: Any = None) -> CertificationPopulation:
    """The certification population of one rulebook from explicit values (pure; no context, layout or data read):
    the pooled identifiers in order, their anchor mask and, for a label consequent, the observed-label mask
    (``anchors & seen``). Masks are exact Boolean vectors of one entry per pooled row; identifiers are unique
    strings. The caller performs the gated reads first."""

    ids = list(pooled_ids)
    if not all(isinstance(s, str) for s in ids) or len(set(ids)) != len(ids):
        raise ContractError("the pooled sample ids must be unique strings")

    def boolean(x: Any, what: str) -> np.ndarray:
        arr = np.asarray(x)
        if arr.dtype != np.bool_ or arr.shape != (len(ids),):
            raise ContractError(f"{what} must hold one Boolean per pooled row")
        return arr.copy()

    a = boolean(anchors, "the anchor mask")
    if seen is None:
        return CertificationPopulation(tuple(ids), a, a, "anchor")
    return CertificationPopulation(tuple(ids), a, a & boolean(seen, "the observed-label mask"),
                                   "anchor_and_label_observed")


def feature_bindings(registry) -> dict[str, dict[str, str]]:
    """The registry binding (``kind``, ``dtype``, ``unit``) of every feature, from the loaded registry."""

    return {f.name: {"kind": f.kind, "dtype": f.dtype, "unit": f.unit} for f in registry.features}


def _measured_b(ctx, ids: Sequence[str]):
    """Measured B of the pooled rows: one read through the existing gated reader (its own ``outcomes`` gate, payload
    hashes and ordered-row digests), realigned to ``ids`` by the exact ``sample_id`` join. A repeated or absent
    identifier is refused, never truncated or joined by position."""

    B = read_b_table(ctx.layout, DATASET, list(POOLED), allow_synthetic=ctx.synthetic, registry=ctx.registry)
    if len(set(B.sample_ids)) != len(B.sample_ids):
        raise ContractError("measured B repeats a sample_id")
    return B.rows(ids)


def _measured_b_identity(B, layout) -> dict[str, Any]:
    """The measured-B read as its reader verified it: the validated manifest object (``sha256_json``; the reader
    returns no raw-file digest) and, per pooled partition, the manifest entry whose file hash and ordered-row digest
    the reader checked against the payload it read."""

    files = B.manifest.get("partition_files") or {}
    payloads = {}
    for part in POOLED:
        name = layout.outcome(DATASET, "B", part).name
        entry = files.get(part, {}).get(name)
        if not isinstance(entry, Mapping):
            raise ContractError(f"{part}/{name}: the measured-B payload is not bound by the manifest")
        payloads[part] = {"file": name, "sha256": entry["sha256"], "ordered_row_sha256": entry["ordered_row_sha256"]}
    return {"dataset": B.dataset, "manifest": {"digest": sha256_json(dict(B.manifest)),
                                               "encoding": MANIFEST_DIGEST_ENCODING},
            "registry_sha256": B.manifest.get("registry_sha256"), "payloads": payloads}


def with_semantic_support(rb, data, row_ids: Sequence[str], population: CertificationPopulation, reference,
                          cut_points: Mapping[str, Any], specs: Mapping[str, Any]):
    """``rb`` (just certified on ``population``) with each certification record extended by exactly
    ``semantic_support_by_feature`` and ``decided_ids_sha256`` of the §11.8 diagnostic; every other field, tier and
    the rules are unchanged. ``row_ids`` are the decision-frame rows' identifiers from their own source and
    ``population.ids`` the independently fixed ``certified_ids``. Each recorded entry then passes the structural
    validator in its explicit context (``default``, ``oracle``) or, for an ordinary rule, the frozen-binding layer
    (which applies the structural check first)."""

    from cxr_audit.semtra.production_rules import (
        check_semantic_support,
        check_semantic_support_binding,
        semantic_support,
    )

    support = semantic_support(rb, data, row_ids, reference, cut_points, specs, certified_ids=population.ids)
    if support["anchor_ids_sha256"] != population.identity()["ordered_sample_ids_sha256"]:
        raise ContractError("the diagnostic rows are not the certification population")
    records = tuple({**r, "semantic_support_by_feature": s["semantic_support_by_feature"],
                     "decided_ids_sha256": s["decided_ids_sha256"]}
                    for r, s in zip(rb.certification, support["rules"], strict=True))
    out = dataclasses.replace(rb, certification=records)
    for rule, record in zip(out.rules, out.certification, strict=True):
        predicates = [p.to_dict() for p in rule.predicates]
        entry = record["semantic_support_by_feature"]
        if rule.is_default or out.consequent_kind == "oracle":
            check_semantic_support(entry, predicates=predicates, matched=record["matched"],
                                   context="default" if rule.is_default else "oracle")
        else:
            check_semantic_support_binding(entry, predicates=predicates, matched=record["matched"],
                                           cut_records=cut_points, feature_specs=specs)
    return out


def semantic_support_inputs(population: CertificationPopulation, *, cell: str, head: str, rulebook: str,
                            consequent: str, consequent_kind: str, substrate: str, frozen_inputs: Mapping[str, str],
                            decision_inputs: Mapping[str, str] | None, reconstruction: Mapping[str, str],
                            measured_b: Mapping[str, Any], registry: Mapping[str, Any],
                            allocation: Mapping[str, Any], labels: Mapping[str, Any] | None) -> dict[str, Any]:
    """``certification.json``'s ``semantic_support_inputs`` (beside the unchanged ``inputs``), pure over explicit
    values captured at certification time: the book, its population identity, the FROZEN_RULES hashes its decision
    frame (and, for a ``d_model`` consequent, the decisions; bundle hashes, not the latents read) used, the source
    identities the readers verified and the registry. ``allocation`` and ``labels`` are the envelope-checked reader
    receipts with their selected-row identity (``labels`` also every observed selected row, no anchor mask); the
    population is the certification rows, recorded separately. This is the expected value a later independent
    recomputation must reproduce, not proof: a receipt records the reader's checks, not an authentication."""

    from cxr_audit.semtra.production_rules import SEMANTIC_SUPPORT_SPEC

    return {"schema": SEMANTIC_SUPPORT_INPUTS, "spec": SEMANTIC_SUPPORT_SPEC, "cell": cell, "seed": PRIMARY_SEED,
            "head": head, "rulebook": rulebook, "consequent": consequent, "consequent_kind": consequent_kind,
            "substrate": substrate, "population": population.identity(),
            "decision_frame": {"projection": "projected", "decoder": "frozen", "inputs": dict(frozen_inputs)},
            "decisions": None if decision_inputs is None else {"inputs": dict(decision_inputs)},
            "sources": {"reconstruction": dict(reconstruction), "measured_b": dict(measured_b),
                        "allocation": dict(allocation), "labels": "NOT_USED" if labels is None else dict(labels)},
            "registry": dict(registry)}


def _write_certified(cdir, rb, *, cell: str, head: str, n_anchors: int, **extra: Any) -> dict[str, Any]:
    from cxr_audit.semtra.production_rules import render_json, render_markdown

    cdir.mkdir(parents=True, exist_ok=True)
    (cdir / "rulebook.json").write_text(render_json(rb), encoding="utf-8", newline="\n")
    (cdir / "rulebook.md").write_text(render_markdown(rb), encoding="utf-8", newline="\n")
    summary = {"n_anchors": n_anchors, "tiers": [r["tier"] for r in rb.certification],
               "certified_minority": [bool(r["certified_minority"]) for r in rb.certification]}
    write_json(cdir / "certification.json", {"cell": cell, "seed": PRIMARY_SEED, "head": head,
                                              "split": "pooled_validation", **extra, **summary,
                                              "records": [dict(r) for r in rb.certification]})
    return summary


def crosswalk_snapshot(**options: Any) -> dict[str, Any]:
    """The MIMIC crosswalk snapshot of the run root, written once before ``--freeze``
    (:func:`cxr_audit.stageio.mimic_crosswalk.write_snapshot`; kit K46, Q-XW-14 and the K46 closure ruling): once the
    exact configuration is approved and MIMIC is in the bundle's expected scope, ``--freeze`` refuses a run root without
    it. A real one also needs that approval, and a real run is held here too (:func:`require_s16_sensitivity_scope`)."""

    from cxr_audit.stageio.mimic_crosswalk import write_snapshot

    ctx = context(options)
    require_s16_sensitivity_scope(ctx)
    return {"stage": "S16", "crosswalk": write_snapshot(ctx.root)}


def freeze_bundle(**options: Any) -> dict[str, Any]:
    """``FROZEN.json`` from the complete planned inventory (:func:`cxr_audit.stageio.freeze.freeze_bundle`). A real
    run is held here too (:func:`require_s16_sensitivity_scope`), so no direct caller skips the S16 hold. Under outcome
    (ii) (``NONRULE_PREFREEZE.json`` in the run root) it is the outcome-(ii) bundle of O8
    (:func:`cxr_audit.stageio.freeze.freeze_bundle_outcome_ii`); otherwise it is main's."""

    from cxr_audit.stageio import freeze

    ctx = context(options)
    require_s16_sensitivity_scope(ctx)
    if freeze.run_outcome(ctx.root) == "ii":
        return freeze.freeze_bundle_outcome_ii(ctx, options)
    return freeze.freeze_bundle(ctx)


# --- S17 ------------------------------------------------------------------------------------------------------------

H2 = PRIMARY_TESTS["H2"]                        # estimand delta_rho, cell cnxt_grid-cnxt_gap (= grid - gap), seed 17


def h2_estimate_id(split: str) -> str:
    """The H2 contrast's estimate id in the ``results_record`` form ``<estimand>.<cellA>-<cellB>.s<seed>.all.<split>``,
    built from :data:`H2` so that the producer and the S19 schema cannot drift apart again."""

    if H2["seed"] != PRIMARY_SEED:
        raise ContractError(f"results_record H2 reads seed {H2['seed']}, but S17 evaluates seed {PRIMARY_SEED}")
    return f"{H2['estimand']}.{H2['cell']}.s{PRIMARY_SEED}.all.{split}"


def _estimate(eid: str, estimand: str, iv, *, exposure: str, n: Mapping[str, int], pointer: str,
              **coords: Any) -> dict[str, Any]:
    """One estimate in the draft S19 record shape (``eval.results_record``)."""

    ok = iv is not None and iv.status == "ok"
    ci = None if iv is None or not ok else {"lower": iv.lower, "upper": iv.upper, "level": 0.95,
                                            "method": "patient_cluster_percentile", "n_valid": iv.n_valid,
                                            "replicates": iv.replicates}
    entry = {"estimand": estimand, "value": iv.estimate if ok else None, "ci": ci, "units": None, "n": dict(n),
             "status": "OK" if ok else "NE", "reason": "" if ok else (iv.reason if iv is not None else "missing"),
             "exposure": exposure, "family": None, "p_value": None, "p_value_status": None,
             "source": {"stage": "S17", "artifact": "evaluation", "pointer": pointer},
             "cell": None, "seed": None, "head": None, "partition": None, "feature": None, "tier": None}
    entry.update(coords)
    return entry


def _binds(ctx, path: Path, marker: str) -> bool:
    """Whether ``marker`` binds ``path``; :func:`~cxr_audit.stageio.freeze.frozen` still verifies it on read. Under
    ``NONRULE_PREFREEZE.json`` the bound files are :func:`~cxr_audit.stageio.freeze.nonrule_entries` (O14)."""

    from cxr_audit.stageio import freeze

    rel = Path(path).relative_to(ctx.root).as_posix()
    if marker == freeze.NONRULE_PREFREEZE:
        return rel in freeze.nonrule_entries(ctx)
    return rel in entries(read_marker(ctx.root, marker))


def _ensemble_frames(ctx, cells: Sequence[str], split: str, marker: str = FROZEN_RULES,
                     not_obtained: Collection[str] = ()) -> dict[str, Any]:
    """The frozen ``{split}_ens`` reconstruction of every factorial cell in ``cells`` (E26; F7 covers the factorial
    cells only), indexed by ``sample_id`` and checked before S17 writes any output.

    Both reconstructions are read only through ``frozen`` under FROZEN_RULES. FROZEN_RULES binds ``{split}_ens`` next
    to every bound ``{split}`` (``stageio.freeze.rules_items``), so an unbound ensemble reconstruction, or one whose
    rows are not exactly those of the full-train file (a row missing, extra or repeated), is a malformed freeze and is
    refused (``ContractError``); so is a bound file changed since FROZEN_RULES (``frozen``).

    Under outcome (ii) (O14) ``marker`` is ``NONRULE_PREFREEZE.json``: a joint-path cell's ``{split}`` and
    ``{split}_ens`` are read through the record (``full_reconstruction``, ``ensemble_reconstruction``); a cell of
    ``not_obtained`` (a full-train-only cell, whose ``{split}_ens`` is a NOT_OBTAINED ``crossfit_items`` entry) is
    skipped, never read or filled, and the caller types it.
    """

    name = "FROZEN_RULES" if marker == FROZEN_RULES else marker
    out = {}
    for cell in (c for c in cells if c in FACTORIAL and c not in not_obtained):
        path = ctx.layout.reconstructed(cell, PRIMARY_SEED, f"{split}_ens")
        rel = Path(path).relative_to(ctx.root).as_posix()
        if not _binds(ctx, path, marker):
            raise ContractError(f"malformed freeze: {name} binds the {split} reconstruction of {cell} but not "
                                f"its B-hat^ens counterpart {rel}")
        full = set(read_frame(frozen(ctx, ctx.layout.reconstructed(cell, PRIMARY_SEED, split), marker))
                   ["sample_id"])
        frame = read_frame(frozen(ctx, path, marker))
        if not frame["sample_id"].is_unique:
            raise ContractError(f"malformed freeze: {rel} repeats a sample_id")
        missing, extra = len(full - set(frame["sample_id"])), len(set(frame["sample_id"]) - full)
        if missing or extra:
            raise ContractError(f"malformed freeze: the rows of {rel} are not those of the full-train {split} "
                                f"reconstruction ({missing} missing, {extra} extra)")
        out[cell] = frame.set_index("sample_id")
    return out


def _ensemble_errors(frame, ids: Sequence[str], Bc, targets: Sequence[str], baseline: Mapping[str, tuple[float, float]],
                     draws) -> dict[str, Any]:
    """The B-hat^ens errors of one factorial cell (E26) from its checked ``frame`` (:func:`_ensemble_frames`) on the
    rows, reference and training baselines of its full-train errors. A target with no ensemble reconstruction on an
    observed row (unfitted in some T_k) is not estimable in the ensemble and is left out, so the contrast uses the
    targets estimable in both (``linear_contrast``)."""

    from cxr_audit.eval import estimands as est

    frame = frame.loc[list(ids)]
    out = {}
    for j, t in enumerate(targets):
        yhat = frame[t].to_numpy(dtype=np.float64)
        if not np.isfinite(yhat[Bc.M[:, j] & np.isfinite(Bc.values[:, j])]).all():
            continue
        out[t] = est.target_errors(t, Bc.values[:, j], yhat, Bc.M[:, j], *baseline[t], Bc.patient_ids, draws)
    return out


def _presence(ctx, cell: str, split: str, ids: Sequence[str], Btr, Bc, errs, rho, draws,
              targets: Sequence[str]) -> tuple[dict[str, Any], Any]:
    """The descriptive presence reference of one cell (PI FINALs 1426 and 1500;
    :mod:`cxr_audit.eval.presence_reference`) and its report block. The training population is the train rows of B with their allocation outer folds; each row's
    decision comes from its own fold's bound table (:func:`_decision_inputs`), the evaluated rows' from the full-train
    table of ``split``. A repeated id or a row outside train or the five folds is refused; a frozen core threshold that
    does not exist, or an observed training row without its required decision, makes the result ``NE`` (``None``)."""

    from cxr_audit.eval import presence_reference as pres

    th_path = ctx.layout.thresholds(cell, PRIMARY_SEED)
    used = [*((f"fold{k}", "train") for k in FOLDS), ("full", split)]
    block: dict[str, Any] = {
        "name": pres.PRESENCE_REFERENCE, "exposure": "descriptive", "family": None, "p_value": None,
        "reference_for": f"rho.{cell}.s{PRIMARY_SEED}.all.{split}", "core_head": CORE_HEAD,
        "decision_binding": "A, logits companion and sidecar of each decision table bound by FROZEN_RULES and "
                            "verified before use (PI FINAL 1500, route (b))",
        "inputs": {th_path.relative_to(ctx.root).as_posix(): bound_sha(ctx, th_path, FROZEN_RULES)},
        "definitions": dict(pres.DEFINITIONS), "limitation": pres.LIMITATION}
    fits = read_json(frozen(ctx, th_path, FROZEN_RULES)).get("fits") or {}
    absent = [f for f in FITS if CORE_HEAD not in (fits.get(f) or {})]
    if absent:
        block.update(status="NE", reason=f"frozen_core_threshold_unavailable:{','.join(absent)}")
        return block, None
    tr_ids = list(Btr.sample_ids)
    try:
        pres.require_unique(tr_ids, f"{cell} training rows of B")
        pres.require_unique(ids, f"{cell} {split} reconstruction")
    except pres.PresenceRefusal as exc:
        raise ContractError(str(exc)) from exc
    alloc = read_allocations(ctx.layout, allow_synthetic=ctx.synthetic).rows(tr_ids)
    folds = np.asarray(alloc.outer_fold)
    if (np.asarray(alloc.split) != "train").any() or not np.isin(folds, FOLDS).all():
        raise ContractError(f"{cell}: a training row of B is not a train row in one of the frozen outer folds")
    d_tr = np.full(len(tr_ids), -1, dtype=int)
    for k in FOLDS:
        fit = f"fold{k}"
        table = _decision_inputs(ctx, cell, fit, "train")
        have = set(table.sample_ids)
        rows = [i for i in np.flatnonzero(folds == k) if tr_ids[i] in have]
        if rows:
            d_tr[rows] = _head_decisions(table, [tr_ids[i] for i in rows], CORE_HEAD, fits[fit][CORE_HEAD])
    d_ev = _decisions(ctx, cell, split, CORE_HEAD, ids, fits["full"][CORE_HEAD])
    for fit, part in used:
        block["inputs"].update({p.relative_to(ctx.root).as_posix(): bound_sha(ctx, p, FROZEN_RULES)
                                for p in latent_files(ctx, cell, PRIMARY_SEED, fit, part)})
    contributes = (np.asarray(Btr.M, dtype=bool) & np.isfinite(Btr.values)).any(axis=1)
    missing = int((contributes & (d_tr < 0)).sum())
    block.update(train_rows_observed=int(contributes.sum()), train_rows_missing_required_oof_decision=missing,
                 evaluated_decision_counts={str(g): int((d_ev == g).sum()) for g in pres.DECISIONS})
    if missing:
        block.update(status="NE", reason=f"missing_required_oof_decision:{missing}")
        return block, None
    keep = d_tr >= 0                          # a row without a decision is unobserved on every target here
    try:
        means = pres.group_means(Btr.values[keep], Btr.M[keep], d_tr[keep], targets)
        ref, reasons = pres.reference_errors(errs, Bc.values, Bc.M, d_ev, means, Bc.patient_ids, draws, targets)
    except pres.PresenceRefusal as exc:
        raise ContractError(f"{cell} {split}: {exc}") from exc
    result = pres.presence_reference(errs, ref, reasons, rho, draws)
    block.update(status="OK" if result.status == "ok" else "NE", reason=result.reason,
                 group_means={t: m.to_dict() for t, m in means.items()}, result=result.to_dict())
    return block, result


def _presence_estimates(estimates: dict[str, Any], result, reason: str, *, cell: str, split: str,
                        targets: Sequence[str], draws, n: Mapping[str, int]) -> None:
    """The descriptive presence-reference estimates of one cell; with no ``result`` every one is ``NE`` for
    ``reason``. Each is bound to the accompanying rho and never joins a test or family."""

    from cxr_audit.eval import presence_reference as pres
    from cxr_audit.eval.estimands import PRIMARY_FAMILIES

    tail = f"{cell}.s{PRIMARY_SEED}.all.{split}"
    coords = {"cell": cell, "seed": PRIMARY_SEED, "partition": split, "reference_for": f"rho.{tail}"}

    def put(eid, estimand, iv, **extra):
        estimates[eid] = _estimate(eid, estimand, iv, exposure="descriptive", n=n, pointer=f"/estimates/{eid}",
                                   **coords, **extra)

    def got(table, key, why):
        return table[key] if result is not None and key in table else pres.ne_interval(draws, why)

    put(f"{pres.RHO}.{tail}", pres.RHO, result.interval if result is not None else pres.ne_interval(draws, reason))
    for fam in PRIMARY_FAMILIES:
        put(f"{pres.RHO_FAMILY}.{tail}.{fam}", pres.RHO_FAMILY,
            got(result.per_family if result else {}, fam, reason or "not_an_accompanying_rho_family"), feature=fam)
    for t in targets:
        why = reason or "not_an_accompanying_rho_target"
        put(f"{pres.MAE_RIDGE}.{tail}.{t}", pres.MAE_RIDGE, got(result.mae_ridge if result else {}, t, why), feature=t)
        put(f"{pres.MAE_REFERENCE}.{tail}.{t}", pres.MAE_REFERENCE, got(result.mae_reference if result else {}, t, why),
            feature=t)


def evaluate_stage(**options: Any) -> dict[str, Any]:
    """S17: unblinded evaluation of the frozen bundles on internal test or RSNA (§13).

    Outcome-aware (O14). Under outcome (i) every read is as at 482db2d. Under outcome (ii) the partition gate needs the
    outcome-(ii) chain (:func:`cxr_audit.stageio.freeze.require_outcome_partition_access`), the record is admitted
    first (:func:`cxr_audit.stageio.freeze.nonrule_consumer_admission`: R5, R18, the record side, ``FROZEN.json`` and
    every S15 stage record), each cell's full ``<split>`` reconstruction is read through the record (a file it does
    not bind refuses), and a full-train-only cell's ``<split>_ens`` is NOT_OBTAINED, never read. The other S17 reads
    are not rebound by O14."""

    from cxr_audit.config import load_v4
    from cxr_audit.eval import estimands as est
    from cxr_audit.eval.bootstrap import make_draws
    from cxr_audit.semtra.production_rules import first_fire
    from cxr_audit.semtra.routes import (
        account_counts,
        account_frame,
        rulebook_from_dict,
    )
    from cxr_audit.semtra.wedd import MIN_AGREE
    from cxr_audit.stageio import freeze

    require(options, "split")
    ctx = context(options)
    split = options["split"]
    dataset = EXTERNAL_DATASETS.get(split, DATASET)
    freeze.require_outcome_partition_access(split, ctx.root, purpose="outcomes")
    rec_ii = freeze.nonrule_consumer_admission(ctx, options) if freeze.run_outcome(ctx.root) == "ii" else None
    recon_marker = FROZEN_RULES if rec_ii is None else freeze.NONRULE_PREFREEZE
    ens_not_obtained = set() if rec_ii is None else freeze.full_train_only_cells(rec_ii)
    cells = sorted(p.parent.parent.parent.name for p in ctx.root.glob(f"transitions/*/seed{PRIMARY_SEED}/full/"
                                                                         "transition.npz")
                   if ctx.layout.reconstructed(p.parent.parent.parent.name, PRIMARY_SEED, split).exists())
    if not cells:
        raise ContractError(f"no seed-{PRIMARY_SEED} reconstruction of {split}: run S11 and S12 first")
    targets = list(ctx.registry.primary_target_set)
    B = read_b_table(ctx.layout, dataset, [split], allow_synthetic=ctx.synthetic, registry=ctx.registry)
    Btr = read_b_table(ctx.layout, DATASET, ["train"], allow_synthetic=ctx.synthetic,
                       registry=ctx.registry).select(targets)
    draws = make_draws(B.patient_ids)
    n = {"patients": int(np.unique(B.patient_ids).size), "rows": len(B.sample_ids)}
    estimates: dict[str, Any] = {}
    errors: dict[str, dict[str, Any]] = {}
    adequacy: dict[str, Any] = {}
    companions: dict[str, Any] = {}
    span: dict[str, Any] = {}
    flip: dict[str, Any] = {}
    audit_cfg = load_v4("audits")
    want_ens = wants(SE + "crossfit_optimism", split=split, synthetic=ctx.synthetic)   # False in a real run
    control_inputs: dict[str, Any] = {}       # S17 wires no control-input producer yet, so no control runs
    # refused here, before any output, when a control piece would run with these inputs; never read otherwise
    checked_control_settings(audit_cfg.get("controls"), split=split, synthetic=ctx.synthetic,
                             control_inputs=control_inputs)
    ens_frames = (_ensemble_frames(ctx, cells, split) if rec_ii is None else _ensemble_frames(
        ctx, cells, split, recon_marker, ens_not_obtained)) if want_ens else {}   # a malformed freeze refuses first
    errors_ens: dict[str, dict[str, Any]] = {}
    presence: dict[str, Any] = {}
    for cell in cells:
        bhat = read_frame(frozen(ctx, ctx.layout.reconstructed(cell, PRIMARY_SEED, split), recon_marker))
        ids = bhat["sample_id"].tolist()
        Bc = B.select(targets).rows(ids)
        errs = {}
        baseline: dict[str, tuple[float, float]] = {}
        for j, t in enumerate(targets):
            tr_obs = Btr.values[Btr.M[:, j], j]
            baseline[t] = (float(tr_obs.mean()) if tr_obs.size else float("nan"),
                           float(tr_obs.std(ddof=1)) if tr_obs.size > 1 else float("nan"))
            errs[t] = est.target_errors(t, Bc.values[:, j], bhat[t].to_numpy(dtype=np.float64), Bc.M[:, j],
                                        *baseline[t], Bc.patient_ids, draws)
        errors[cell] = errs
        if cell in ens_frames:
            errors_ens[cell] = _ensemble_errors(ens_frames[cell], ids, Bc, targets, baseline, draws)
        rho = est.primary_rho(errs, draws)
        eid = f"rho.{cell}.s{PRIMARY_SEED}.all.{split}"
        estimates[eid] = _estimate(eid, "rho", rho.interval, n=n, pointer=f"/estimates/{eid}",
                                   exposure="confirmatory" if cell == "cnxt_grid" else "key_secondary",
                                   cell=cell, seed=PRIMARY_SEED, partition=split)
        presence[cell], pres_result = _presence(ctx, cell, split, ids, Btr, Bc, errs, rho, draws, targets)
        _presence_estimates(estimates, pres_result, presence[cell]["reason"], cell=cell, split=split,
                            targets=targets, draws=draws, n=n)
        heads = heads_in_scope(cell, PRIMARY_SEED, manifest_heads(ctx))
        Y = read_y_table(ctx.layout, dataset, [split], allow_synthetic=ctx.synthetic).rows(ids)
        for head in heads:
            cpath = ctx.layout.rules(cell, PRIMARY_SEED, head) / "certified" / "rulebook.json"
            if head not in Y.heads:
                continue
            rb = rulebook_from_dict(read_json(frozen(ctx, cpath, FROZEN)))
            bundle = full_bundle(ctx, cell, head)
            seen = Y.states[:, Y.heads.index(head)] == "OBSERVED"
            label = np.where(seen, Y.head(head), -1).astype(int)
            d = _decisions(ctx, cell, split, head, ids, bundle["thresholds"])
            data = decision_frame(bhat, bundle["cut_points"]).reset_index(drop=True)
            fired = first_fire(rb, data)
            o = np.array([rb.rules[i].consequent for i in fired])
            mappers = _mappers(ctx, cell, split, ids, bhat, bundle["cut_points"])
            unstable, stability = _unstable(bhat, mappers, bundle["cut_points"])
            records = [dict(r) for r in rb.certification]
            adequacy[f"{cell}.{head}"] = {
                **est.rulebook_adequacy(tiers=[r["tier"] for r in records],
                                        consequents=[r.consequent for r in rb.rules], records=records, o=o, d=d,
                                        route_tier=[records[i]["tier"] for i in fired], patients=Bc.patient_ids,
                                        draws=draws),
                "routes": account_counts(account_frame(rb, data, unstable=unstable,
                                                       unavailable_reasons=domain_blocked(bhat, bundle["cut_points"]))),
                UNPROJECTED_SENSITIVITY: _unprojected_sensitivity(rb, bhat, mappers, bundle["cut_points"]),
                "feature_stability": {"status": "OK", "mappers": "encoder_conditional_outer_fold_transitions",
                                      "decoder": "frozen", "min_agree": MIN_AGREE, "features": stability},
                "accuracy_vs_reference": float(np.mean(o[seen] == label[seen])) if seen.any() else None,
                "baselines": _baseline_adequacy(frozen(ctx, ctx.layout.rules(cell, PRIMARY_SEED, head) / "certified"
                                                       / "baselines.json", FROZEN), data, d, Bc.patient_ids, draws)}
            write_frame(ctx.layout.rules(cell, PRIMARY_SEED, head) / f"routes_{split}.parquet", ids,
                        {"rule_index": fired, "o": o, "d_model": d,
                         "unstable_features": [";".join(u) for u in unstable]},
                        {"class": "restricted", "cell": cell, "head": head, "split": split})
            for kind in companions_in_scope(cell, PRIMARY_SEED, head):
                companions[f"{cell}.{head}.{kind}"] = _companion_adequacy(
                    ctx, cell, head, kind, bhat=bhat, measured=B.rows(ids), d=d, label=label, seen=seen,
                    patients=Bc.patient_ids, draws=draws)
        if split == "test" and cell in audit_cfg["decision_span"]["cells"]:
            from cxr_audit.stageio.audit import decision_span

            # SPEC D5: the audited head is the core union; auxiliary heads keep their D38 rulebooks, not this audit
            span[cell] = decision_span(ctx, cell, [CORE_HEAD], split=split, draws=draws,
                                       patients=dict(zip(B.sample_ids, B.patient_ids, strict=True)))
            for head, rec in span[cell].items():
                _span_estimates(estimates, rec, cell=cell, head=head, split=split, n=n)
        if split == "test" and audit_cfg["etm"]["flip_consistency_diagnostic"] and cell in audit_cfg["etm"]["cells"]:
            from cxr_audit.stageio.audit import flip_diagnostic

            flip[cell] = flip_diagnostic(ctx, cell, split)
    co = None
    if "cnxt_grid" in errors and "cnxt_gap" in errors:
        cp = est.co_primary(errors["cnxt_grid"], errors["cnxt_gap"], draws)
        eid = h2_estimate_id(split)
        estimates[eid] = _estimate(eid, H2["estimand"], cp.delta_rho.interval, n=n, pointer=f"/estimates/{eid}",
                                   exposure=H2["exposure"], cell=H2["cell"], seed=PRIMARY_SEED, partition=split)
        co = {"h1_accepted": cp.sequence.h1_accepted, "h2_tested": cp.sequence.h2_tested,
              "h2_accepted": cp.sequence.h2_accepted, "estimand9": cp.estimand9}
    sec = secondary_stage(split=split, errors_by_cell=errors, draws=draws, n=n, synthetic=ctx.synthetic,
                          controls_cfg=audit_cfg.get("controls"), errors_ens_by_cell=errors_ens if want_ens else None,
                          control_inputs=control_inputs)
    clash = sorted(set(sec["estimates"]) & set(estimates))
    if clash:
        raise ContractError(f"secondary estimates would replace S17 estimates: {clash}")
    estimates.update(sec["estimates"])
    for eid, fields in sec["annotations"].items():
        estimates[eid].update(fields)
    internal = {"status": "NOT_APPLICABLE", "reason": "internal test only (SPECIFICATION.md §13.5.3, §10.5)"}
    report = {"stage": "S17", "split": split, "cells": cells, "n": n, "estimates": estimates, "co_primary": co,
              "presence_reference": presence, "rulebook_adequacy": adequacy, "companions": companions,
              "decision_span": {c: {h: {k: v for k, v in r.items() if k != "_interval"} for h, r in heads.items()}
                                for c, heads in span.items()} if split == "test" else internal,
              "flip_consistency": flip if split == "test" else internal,
              "not_run": [*NOT_RUN_S17, *sec["not_run"]],
              "secondary": {k: sec[k] for k in ("pieces", "f6", "seed_paired_contrasts", "controls",
                                                "control_settings")},
              "synthetic": ctx.synthetic}
    if rec_ii is not None:                    # O14: the record and the typed full-train-only ensemble items
        crossfit_items = (rec_ii.get("not_obtained") or {}).get("crossfit_items") or {}
        report["outcome_ii"] = {"nonrule_record_sha256": options["nonrule_record_sha256"], "ensemble_not_obtained": {
            c: {"status": "NOT_OBTAINED", "item": f"{split}_ens",
                "decision_refs": (crossfit_items.get(f"{c}/s{PRIMARY_SEED}") or {}).get("decision_refs")}
            for c in sorted(ens_not_obtained) if want_ens and c in cells and c in FACTORIAL}}
    write_json(ctx.layout.metrics(split) / "evaluation.json", report)
    return {"stage": "S17", "split": split, "cells": cells, "co_primary": co,
            "estimates": {k: {"value": v["value"], "status": v["status"]} for k, v in estimates.items()},
            "adequacy": {k: {c: v[c]["met"] for c in ("criterion_1", "criterion_2")} for k, v in adequacy.items()}}


def _adequacy(tiers_records, consequents, fired, o, d, patients, draws, keep=None) -> dict[str, Any]:
    from cxr_audit.eval import estimands as est

    records = [dict(r) for r in tiers_records]
    route = np.array([records[i]["tier"] for i in fired], dtype=object)
    keep = np.ones(len(o), dtype=bool) if keep is None else keep
    return est.rulebook_adequacy(tiers=[r["tier"] for r in records], consequents=consequents, records=records,
                                 o=o[keep], d=d[keep], route_tier=route[keep], patients=np.asarray(patients)[keep],
                                 draws=draws)


def _baseline_adequacy(path, data, d: np.ndarray, patients, draws) -> dict[str, Any]:
    """The rulebook's adequacy quantities for each certified baseline on the same test rows (§11.11)."""

    from cxr_audit.semtra import baselines as bl

    out = {}
    for name, rec in read_json(path)["baselines"].items():
        b = bl.Baseline.from_dict(rec)
        if b.status != "OK" or b.certification is None:
            out[name] = {"status": b.status, "reason": b.reason or "not_certified"}
            continue
        fired = bl.decide(b, data)
        o = np.array([b.leaves[i].consequent for i in fired], dtype=int)
        out[name] = {"status": "OK", "n_leaves": len(b.leaves),
                     **_adequacy(b.certification, [leaf.consequent for leaf in b.leaves], fired, o, d, patients, draws)}
    return out


def _companion_adequacy(ctx, cell: str, head: str, kind: str, *, bhat, measured, d: np.ndarray, label: np.ndarray,
                        seen: np.ndarray, patients, draws) -> dict[str, Any]:
    """A companion's adequacy against its own consequent on the test rows (masked labels excluded)."""

    from cxr_audit.semtra.production_rules import first_fire
    from cxr_audit.semtra.routes import rulebook_from_dict

    consequent, substrate = COMPANION_SPEC[kind]
    cpath = rulebook_dirs(ctx, cell, PRIMARY_SEED, head, kind)[0] / "certified" / "rulebook.json"
    rb = rulebook_from_dict(read_json(frozen(ctx, cpath, FROZEN)))
    cuts = full_bundle(ctx, cell, head, kind=kind)["cut_points"]
    values = measured_frame(measured, list(cuts)) if substrate == "measured" else bhat
    data = decision_frame(values, cuts).reset_index(drop=True)
    fired = first_fire(rb, data)
    o = np.array([rb.rules[i].consequent for i in fired], dtype=int)
    ref, keep = (label, seen) if consequent == "label" else (d, np.ones(len(d), dtype=bool))
    return {"status": "OK", "consequent": head if consequent == "label" else "d_model", "substrate": substrate,
            "n_rows": int(keep.sum()),
            **_adequacy(rb.certification, [r.consequent for r in rb.rules], fired, o, ref, patients, draws, keep)}


def _span_estimates(estimates: dict[str, Any], rec: Mapping[str, Any], *, cell: str, head: str, split: str,
                    n: Mapping[str, int]) -> None:
    """``decision_span_r2`` (patient-cluster interval; F8 p-value for the core head) and the proposed null quantile."""

    core = rec.get("family") == "F8"
    rows = {"patients": n["patients"], "rows": rec["n_eval_rows"]}
    coords = {"cell": cell, "seed": PRIMARY_SEED, "head": head, "partition": split}
    eid = f"decision_span_r2.{cell}.s{PRIMARY_SEED}.{head}.{split}"
    entry = _estimate(eid, "decision_span_r2", rec.get("_interval"), n=rows, pointer=f"/estimates/{eid}",
                      exposure="key_secondary" if core else "secondary", **coords)
    if rec["status"] != "OK":
        entry["reason"] = rec.get("reason") or entry["reason"]
    elif core and entry["status"] == "OK":
        entry.update({"family": "F8", "p_value": rec["p_value"], "p_value_status": "PROPOSED"})
    estimates[eid] = entry
    nid = f"null_quantile.{cell}.s{PRIMARY_SEED}.{head}.{split}.decision_span_r2"
    ok = rec["status"] == "OK" and np.isfinite(rec.get("null_q95", np.nan))
    estimates[nid] = {**_estimate(nid, "null_quantile", None, n=rows, pointer=f"/estimates/{nid}",
                                  exposure="key_secondary" if core else "secondary", **coords),
                      "value": float(rec["null_q95"]) if ok else None, "status": "OK" if ok else "NE",
                      "reason": "" if ok else (rec.get("reason") or "missing")}
