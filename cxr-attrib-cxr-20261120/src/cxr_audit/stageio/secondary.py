"""S17 secondary estimands and the randomization and permutation controls (SPECIFICATION.md §3.3 "Key secondary
estimands" and "Secondary geometric estimand", §13.3, §13.5.1, §13.5.2, §13.5.5; ``configs/v4/audits.yaml``
``controls``; queue item 5 of the PI work queue of 22 October 2026, 21:50).

:func:`secondary_stage` works only on what S17 already holds, passed as arrays: the per-cell
:class:`~cxr_audit.eval.estimands.TargetErrors` on the split's shared patient draws, and optionally the B-hat^ens
errors, the other fine-tuning seeds' errors and the control inputs. It never reads the run root. It returns:

* estimates in ``stageio.evaluation._estimate``'s record shape, with the ids and coordinates of
  ``eval.results_record`` (``FAMILY_SCOPE``; the five-seed ids of ``eval.manuscript._seed_summary_id``);
* the estimand-9 F6 fields for the existing ``rho.cnxt_grid.s17.all.test`` entry;
* the S17 view of F6 under Benjamini-Hochberg, with estimand 9's direction; S19 recomputes the families;
* the seed-paired contrasts and the controls;
* every piece with its status, each piece not run listed with the open items that hold it.

**Gate.** A synthetic run computes every piece that the frozen sources define and whose inputs were passed. In a real
run, PI queue item 5 holds every S17 secondary and control piece until the A7 family scope is answered: each carries
``PENDING_A7_FAMILY_SCOPE`` while :data:`REAL_RUN_AWAITS_A7_FAMILY_SCOPE` holds, besides its other holds. A real run
also needs the piece in :data:`RELEASED_IN_REAL_MODE` (empty until the integrator and the PI decide) and keeps the
piece's own open items (``Piece.open_items``, such as ``PENDING_A7_CONTROL_SEED``) whether or not it is released, so a
release never drops a hold. Every piece of a real run is therefore ``NOT_RUN`` with its holds, and the control
settings are not even read. On a piece with ``family_dependent: False``, ``PENDING_A7_FAMILY_SCOPE`` is this blanket
queue hold, not a dependence on the family definition: consumers read ``family_dependent``, never the hold, to infer
dependence. The control settings are read only when a control piece would run with its inputs passed
(:func:`checked_control_settings`); S17 passes none yet, so its ``control_settings`` is null. Some pieces are held in
every mode, because a decision they need has not been made:

* F1-F5. Their members come from the A7 family-scope definition and decision D-F12 (``eval.expected_scope``), and no
  frozen source defines their comparison statistic (``eval.results_record``, the note on ``ESTIMAND_DOMAINS``).
* Pieces with no S17 input producer.

Implementation readings (to confirm):

1. A control's null rho, and each seed's rho inside the five-seed summaries and the seed-paired contrasts, are point
   estimates: ``linear_contrast`` on the full sample taken as one replicate, under the same estimability rule. The
   summaries carry no interval, because §13.5.1 never pools training variability with patient uncertainty. Each
   stability seed's rho is also an estimate of its own with the frozen patient-cluster bootstrap interval on the shared
   draws (§3.3 estimand 4, the §3.3 preamble), under the id ``rho.<cell>.s<seed>.all.test`` of
   ``eval.manuscript._rho_id`` extended to seeds 23, 42, 101 and 202 (to confirm: no producer registers it yet). Seed
   17's rho is S17's own ``rho.<cell>.s17.all.test``.
2. The between-seed SD uses ``ddof=1`` (as ``stageio.stability``); the range is the maximum minus the minimum. A
   summary needs rho at all five seeds (17, 23, 42, 101, 202).
3. A seed-paired contrast is the mean, SD and range over the five seeds of each seed's point contrast on the shared
   patient rows. No estimand or id is registered for it, so it is a report section, not an estimate.
4. In the permuted-B control, a target that a refitted transition leaves unfitted (NaN on an observed test row) is not
   estimable in that permutation. ``target_errors`` would raise instead.
5. rho^RMSE is reported for every split on which S17 reports rho, external splits included (SPEC L392 says "for every
   cell" and names no split).
6. The p-values use the two-sided bootstrap formula of §13.3 ("Bootstrap p-values for the Benjamini-Hochberg
   families") against theta_0 = 0: PROPOSED (PI decision recorded 2026-10-22, final HG-8 pending), so they carry
   ``p_value_status`` PROPOSED. That paragraph names theta_0 = 0 for the F6 tests only; theta_0 = 0 for F7 is a further
   reading. An NE member keeps its family and carries no p-value.
7. The controls cover the factorial cells only: ``audits.yaml`` puts the v3 reference cell outside every audit.
8. Exposure is ``descriptive`` for the per-seed rho and the five-seed summaries (§13.3: "Seed variance ... descriptive",
   as estimand 8, the pretraining contrast) and ``secondary`` for rho^RMSE.
9. The random-encoder control reports rho and the per-family reductions (§13.5.5): ``EncoderInputs.rho_fn`` returns
   both, and each sits next to the trained cell's point value.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from cxr_audit.audits import controls
from cxr_audit.eval.bootstrap import PatientDraws, bootstrap_p_value
from cxr_audit.eval.estimands import (
    ESTIMAND9_MARGIN,
    PRIMARY_FAMILIES,
    TargetErrors,
    linear_contrast,
    target_errors,
)
from cxr_audit.eval.expected_scope import PENDING_A7_FAMILY_SCOPE, PENDING_D_F12
from cxr_audit.eval.multiplicity import Q, benjamini_hochberg
from cxr_audit.eval.results_record import (
    FACTORIAL,
    FAMILY_SCOPE,
    NE_RULE,
    STABILITY_SEEDS,
)
from cxr_audit.stageio.common import PRIMARY_SEED
from cxr_audit.stageio.contract import ContractError

PENDING_REAL_MODE_RELEASE = "PENDING_REAL_MODE_RELEASE"   # integrator/PI: may this family-independent piece run real
PENDING_S17_INPUTS = "PENDING_S17_INPUTS"                 # S17 is not passed the piece's inputs (no producer wired)
PENDING_A7_CONTROL_SEED = "PENDING_A7_CONTROL_SEED"       # audits.yaml controls.seed is [proposed]; A7 null-seed reading
HOLDS = (PENDING_A7_FAMILY_SCOPE, PENDING_D_F12, PENDING_A7_CONTROL_SEED, PENDING_S17_INPUTS,
         PENDING_REAL_MODE_RELEASE)
# PI queue item 5 (coordination request 20261022-2150): in a real run every S17 secondary and control piece waits for
# the A7 family scope (PENDING_A7_FAMILY_SCOPE). A reviewed change lifts it once the PI answers, never a caller flag.
REAL_RUN_AWAITS_A7_FAMILY_SCOPE = True
# Pieces a real run may compute. Empty until the integrator and the PI decide; a reviewed change fills it, never a
# caller flag. A piece held in every mode (``Piece.held``) is never computed, whatever this set holds, and a released
# piece keeps its open items and the family-scope hold above.
RELEASED_IN_REAL_MODE: frozenset[str] = frozenset()
SPEC_PERMUTATIONS = 200                                   # SPEC §13.5.5, both permutation controls

SE, SC = "secondary_estimands.", "synthetic_controls."
TEST = ("test",)
EXTERNAL = ("external_rsna", "external_mimic")
V3REF = "rn50_gap_v3ref"
SEEDS = (PRIMARY_SEED, *STABILITY_SEEDS)                  # SPEC L1792: fine-tuning seeds 17, 23, 42, 101, 202
SEED_STATS = ("mean", "sd", "range")
ESTIMAND9_ID = f"rho.cnxt_grid.s{PRIMARY_SEED}.all.test"
F6_WEIGHTS = {                                           # SPEC §3.3 key secondary estimands 1-3 (L397-L399)
    f"delta_rho.cnxt_grid-rn50_grid.s{PRIMARY_SEED}.all.test": {"cnxt_grid": 1.0, "rn50_grid": -1.0},
    f"delta_rho.cnxt_gap-rn50_gap.s{PRIMARY_SEED}.all.test": {"cnxt_gap": 1.0, "rn50_gap": -1.0},
    f"delta_rho.rn50_grid-rn50_gap.s{PRIMARY_SEED}.all.test": {"rn50_grid": 1.0, "rn50_gap": -1.0},
    f"interaction_rho.factorial.s{PRIMARY_SEED}.all.test": {"cnxt_grid": 1.0, "cnxt_gap": -1.0, "rn50_grid": -1.0,
                                                             "rn50_gap": 1.0},
}
PRETRAINING_ID = f"delta_rho.rn50_gap-{V3REF}.s{PRIMARY_SEED}.all.test"     # estimand 8 (L404; D40)


@dataclass(frozen=True)
class Piece:
    name: str
    family: str | None
    partitions: tuple[str, ...] | None        # None: every split S17 evaluates
    held: tuple[str, ...]                     # holds in every mode: the piece cannot be computed yet
    open_items: tuple[str, ...]               # further holds of every real run, released or not
    source: str
    detail: str
    ids: tuple[str, ...] = ()                 # the fixed estimate ids the piece produces, where the SPEC fixes them
    note: str = ""

    @property
    def family_dependent(self) -> bool:
        return bool({PENDING_A7_FAMILY_SCOPE, PENDING_D_F12} & set(self.held))


_NO_FAMILY = "needs no family decision"
PIECES: tuple[Piece, ...] = (
    Piece(SE + "rho_rmse", None, None, (), (), "SPECIFICATION.md:392; configs/bootstrap.yaml:12-18",
          "secondary geometric estimand rho^RMSE per cell with its interval and no test (fixed by SPEC L392); "
          f"reporting it on every split S17 evaluates, external splits included, is a reading (5); {_NO_FAMILY}"),
    Piece(SE + "f6_key_secondary_tests", "F6", TEST, (), (),
          "SPECIFICATION.md §3.3 key secondary estimands 1-3 and 9, §13.3 (F6; \"Bootstrap p-values\"); "
          "src/cxr_audit/eval/results_record.py:88-92",
          "the four factorial contrasts at seed 17 and the estimand-9 F6 fields; the five members are fixed by SPEC "
          "§13.3 (amendment of 18 October 2026); the two-sided bootstrap p-value against theta_0 = 0 is PROPOSED (PI "
          "decision recorded 2026-10-22, final HG-8 pending), so the p-values carry status PROPOSED; the S17 view is a "
          "reading, S19 decides", tuple(sorted(set(FAMILY_SCOPE["F6"]) - {ESTIMAND9_ID})),
          f"estimand 9 ({ESTIMAND9_ID}) is not held by this piece: co_primary.estimand9 reports it with its p-value in "
          "every mode; S17's own estimate always carries its value and interval but its F6 family tag and p-value only "
          "when this piece runs; this piece adds only those fields and its place in the F6 view"),
    Piece(SE + "pretraining_contrast", None, TEST, (), (), "SPECIFICATION.md:404,1626",
          f"estimand 8, rho(rn50_gap) - rho({V3REF}) at seed 17 with its interval, descriptive, no test and no family "
          f"(fixed by SPEC L404); {_NO_FAMILY}", (PRETRAINING_ID,)),
    Piece(SE + "crossfit_optimism", "F7", TEST, (), (),
          "SPECIFICATION.md §3.3 key secondary estimand 5, §13.3 (F7; \"Bootstrap p-values\"), §13.5.2; "
          "src/cxr_audit/eval/results_record.py:93; B-hat^ens of test: src/cxr_audit/stageio/fitting.py:223-227, "
          "bound by FROZEN_RULES (src/cxr_audit/stageio/freeze.py:502-504)",
          "E26 per factorial cell, rho(full-train) - rho(B-hat^ens) with its interval (fixed by SPEC §13.5.2), one F7 "
          "test per cell (SPEC §13.3); its two-sided bootstrap p-value is PROPOSED (PI decision recorded 2026-10-22, "
          "final HG-8 pending), and theta_0 = 0 is a further reading (the SPEC names theta_0 = 0 for F6 only); the "
          f"factorial cells follow the draft eval.results_record FAMILY_SCOPE; {_NO_FAMILY}",
          tuple(sorted(FAMILY_SCOPE["F7"]))),
    Piece(SE + "encoder_training_optimism", None, TEST, (PENDING_S17_INPUTS,), (), "SPECIFICATION.md:1654",
          "train-anchor ledger versus B-hat^cf (per-target relative MAE improvement, core-head AUROC): S17 is passed "
          "no train-anchor frames; the statistic's exact form is a reading to confirm"),
    Piece(SE + "seed_variance", None, TEST, (), (), "SPECIFICATION.md:400,1616,1650; src/cxr_audit/eval/manuscript.py:133-135",
          "estimand 4, descriptive (SPEC §3.3, §13.3, §13.5.1): per stability seed, rho of each factorial cell with "
          "its interval; per cell, the five-seed mean, between-seed SD and range of rho and family rho; the "
          "seed-paired contrasts. Readings: point values per seed inside the summaries (1), SD with ddof=1, range "
          f"max - min and all five seeds required (2), the per-seed id (1); {_NO_FAMILY}"),
    Piece(SE + "pretraining_seed_variance", None, TEST, (PENDING_S17_INPUTS,), (), "SPECIFICATION.md:403,1650,1823",
          "estimand 7 (wave W2b, the only deferrable analysis): S17 is passed no pretraining-seed bundles, and no "
          "estimate id is registered"),
    Piece(SE + "f1_ridge_vs_mean", "F1", TEST, (PENDING_D_F12, PENDING_A7_FAMILY_SCOPE), (),
          "SPECIFICATION.md:359,1616; src/cxr_audit/eval/results_record.py:116-120; "
          "src/cxr_audit/eval/expected_scope.py:118-124",
          "members need D-F12 (data-support versus reconstruction-gate eligibility); no frozen source defines the "
          "comparison statistic, null or direction"),
    Piece(SE + "f2_ridge_vs_nonlinear", "F2", TEST, (PENDING_D_F12, PENDING_A7_FAMILY_SCOPE, PENDING_S17_INPUTS), (),
          "SPECIFICATION.md:1616; src/cxr_audit/eval/results_record.py:116-120; src/cxr_audit/stageio/nonlinear.py",
          "members need D-F12 (F2 takes F1's test rows and eligible targets); PI decisions Q17 and Q18 fix the test "
          "partition, the mean_error combination and the four seed-17 units, and the integrator's F2SEEDS handoff "
          "the statistic (§13.1 bootstrap and §13.3 two-sided p-value; the direction nonlinear minus ridge is a "
          "Stream 3 reading); the frozen full-train mapper's evaluation (stageio.nonlinear.f2_test_stage, synthetic "
          "only) is not wired into S17 yet, so S17 is passed no nonlinear-mapper test evaluation"),
    Piece(SE + "f3_external_transport", "F3", EXTERNAL, (PENDING_A7_FAMILY_SCOPE,), (),
          "SPECIFICATION.md:1616,1618; src/cxr_audit/eval/expected_scope.py:118-124",
          "members, statistic, null and direction need the A7 family-scope definition (D-F3a-f)"),
    Piece(SE + "f4_discretizers", "F4", TEST, (PENDING_A7_FAMILY_SCOPE,), (), "SPECIFICATION.md:1616,1630",
          "alternatives, statistic and scope need the A7 family-scope definition (D-F4a-c)"),
    Piece(SE + "f5_rule_policy", "F5", TEST, (PENDING_A7_FAMILY_SCOPE,), (), "SPECIFICATION.md:1616,1632",
          "alternatives, statistic and scope need the A7 family-scope definition (D-F5a-c)"),
    Piece(SC + "randomly_initialized_encoder", None, TEST, (), (PENDING_A7_CONTROL_SEED,),
          "SPECIFICATION.md:1685,1689,1792; configs/v4/audits.yaml:22-26; src/cxr_audit/audits/controls.py:41-57",
          "per factorial cell, rho and the per-family reductions of the randomly initialised architecture beside the "
          "trained cell's; descriptive"),
    Piece(SC + "permuted_b_transition", None, TEST, (), (PENDING_A7_CONTROL_SEED,),
          "SPECIFICATION.md:1686,1689,1792; configs/v4/audits.yaml:22-26; src/cxr_audit/audits/controls.py:60-76",
          "per factorial cell, the null of test rho with T refitted on permuted train B; descriptive"),
    Piece(SC + "permuted_label_rules", None, TEST, (), (PENDING_A7_CONTROL_SEED,),
          "SPECIFICATION.md:1687,1689,1792; configs/v4/audits.yaml:22-26; src/cxr_audit/audits/controls.py:79-91",
          "per factorial cell, the core-rulebook chain rerun on permuted out-of-fold decisions; descriptive"),
)
PIECE = {p.name: p for p in PIECES}


# --- inputs ---------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class EncoderInputs:
    """``rho_fn(model)`` runs the frozen chain on the random encoder (A extraction, full-train T, rho on test) and
    returns ``{"rho": float, "per_family": {family: float}}``: SPEC §13.5.5 reports rho and the per-family reductions."""

    n_heads: int
    rho_fn: Callable[[Any], Mapping[str, Any]]


@dataclass(frozen=True)
class PermutedBInputs:
    """The full-train fit's inputs and the test reference, with ``targets`` naming the columns of both B arrays."""

    A_train: np.ndarray
    B_train: np.ndarray
    M_train: np.ndarray
    groups: np.ndarray                         # train patient keys (patient-grouped inner folds)
    kinds: Sequence[str]
    targets: Sequence[str]
    A_test: np.ndarray
    B_test: np.ndarray
    M_test: np.ndarray
    patients_test: np.ndarray
    fit_kwargs: Mapping[str, Any] | None = None


@dataclass(frozen=True)
class LabelInputs:
    """Out-of-fold decisions on the discovery anchors and ``chain_fn``, the S13-S16 chain of one rerun."""

    decisions: np.ndarray
    chain_fn: Callable[[np.ndarray], Mapping[str, float]]
    observed: Mapping[str, float] | None = None


@dataclass(frozen=True)
class ControlInputs:
    encoder: EncoderInputs | None = None
    permuted_b: PermutedBInputs | None = None
    labels: LabelInputs | None = None


def _count(cfg: Any, *keys: str) -> int:
    value = cfg
    for key in keys:
        if not isinstance(value, Mapping) or key not in value:
            raise ContractError(f"configs/v4/audits.yaml controls: {'.'.join(keys)} is missing")
        value = value[key]
    if isinstance(value, bool) or not isinstance(value, int):
        raise ContractError(f"configs/v4/audits.yaml controls: {'.'.join(keys)} must be an integer, not {value!r}")
    return value


def control_settings(cfg: Mapping[str, Any] | None, *, synthetic: bool) -> dict[str, Any]:
    """The ``controls`` section of ``configs/v4/audits.yaml``, refused (``ContractError``) when malformed, when its
    seed is not the SPEC's (L1792) or the random-encoder control is off, and, in a run that is not synthetic, when a
    permutation count is not the SPEC's 200 (§13.5.5)."""

    seed = _count(cfg, "seed")
    if seed != controls.CONTROL_SEED:
        raise ContractError(f"controls.seed {seed} is not the SPEC controls seed {controls.CONTROL_SEED} (L1792)")
    if cfg.get("randomly_initialized_encoder") is not True:
        raise ContractError("SPEC §13.5.5 requires the randomly initialized encoder control")
    perms = {k: _count(cfg, k, "permutations") for k in ("permuted_b_transition", "permuted_label_rules")}
    if min(perms.values()) < 1:
        raise ContractError("control permutations must be positive")
    off = {k: v for k, v in perms.items() if v != SPEC_PERMUTATIONS}
    if off and not synthetic:
        raise ContractError(f"control permutations {off} are not the {SPEC_PERMUTATIONS} of SPEC §13.5.5")
    return {"seed": seed, "permuted_b": perms["permuted_b_transition"], "permuted_labels": perms["permuted_label_rules"]}


# --- gate -----------------------------------------------------------------------------------------------------------

def gate(piece: Piece, *, split: str, synthetic: bool, provided: bool = True) -> tuple[str, list[str]]:
    """``(status, holds)``: ``OK`` (compute), ``NOT_RUN`` with its holds, or ``NOT_APPLICABLE`` on this split."""

    if piece.partitions is not None and split not in piece.partitions:
        return "NOT_APPLICABLE", []
    holds = list(piece.held)
    if not synthetic:
        real = [PENDING_A7_FAMILY_SCOPE] if REAL_RUN_AWAITS_A7_FAMILY_SCOPE else []
        real += piece.open_items                          # whether released or not: a release never drops one
        if not piece.held and piece.name not in RELEASED_IN_REAL_MODE:
            real.append(PENDING_REAL_MODE_RELEASE)
        holds += [h for h in real if h not in holds]
    if not provided and PENDING_S17_INPUTS not in holds:
        holds.append(PENDING_S17_INPUTS)
    return ("NOT_RUN" if holds else "OK"), holds


def wants(name: str, *, split: str, synthetic: bool) -> bool:
    """Whether the gate would compute ``name`` once its inputs are passed (read optional inputs only then)."""

    return gate(PIECE[name], split=split, synthetic=synthetic)[0] == "OK"


def _controls_provided(control_inputs: Mapping[str, ControlInputs] | None) -> dict[str, bool]:
    ctrl = list((control_inputs or {}).values())
    return {SC + "randomly_initialized_encoder": any(c.encoder is not None for c in ctrl),
            SC + "permuted_b_transition": any(c.permuted_b is not None for c in ctrl),
            SC + "permuted_label_rules": any(c.labels is not None for c in ctrl)}


def checked_control_settings(cfg: Mapping[str, Any] | None, *, split: str, synthetic: bool,
                             control_inputs: Mapping[str, ControlInputs] | None) -> dict[str, Any] | None:
    """:func:`control_settings` when the gate would compute a control piece on ``split`` with the control inputs
    actually passed; otherwise ``None``, and ``cfg`` is not read (a real run, or a run passed no control inputs, as
    S17 today). ``evaluate_stage`` calls it before its per-cell loop with the inputs it passes, so a bad setting is
    refused before any output is written."""

    provided = _controls_provided(control_inputs)
    if not any(gate(PIECE[name], split=split, synthetic=synthetic, provided=ok)[0] == "OK"
               for name, ok in provided.items()):
        return None
    return control_settings(cfg, synthetic=synthetic)


# --- helpers --------------------------------------------------------------------------------------------------------

def _entry(eid: str, estimand: str, iv, *, exposure: str, n: Mapping[str, int], **coords: Any) -> dict[str, Any]:
    from cxr_audit.stageio.evaluation import _estimate

    return _estimate(eid, estimand, iv, exposure=exposure, n=n, pointer=f"/estimates/{eid}", **coords)


def _fixed(eid: str, estimand: str, value: float | None, reason: str, *, exposure: str, n: Mapping[str, int],
           **coords: Any) -> dict[str, Any]:
    """An estimate without an interval (the five-seed summaries), OK with a value or NE with a reason."""

    ok = value is not None and bool(np.isfinite(value))
    return {**_entry(eid, estimand, None, exposure=exposure, n=n, **coords), "value": float(value) if ok else None,
            "status": "OK" if ok else "NE", "reason": "" if ok else (reason or "missing")}


def _point_draws(draws: PatientDraws) -> PatientDraws:
    """The full sample as the only replicate: ``linear_contrast``'s point estimate and estimability rule."""

    return PatientDraws(draws.patients, np.ones((1, draws.n_patients), dtype=np.int32), draws.seed)


def _rho(errors: Mapping[str, TargetErrors], draws: PatientDraws):
    """rho of one cell (``primary_rho``) on ``draws``."""

    return linear_contrast({"cell": errors}, {"cell": 1.0}, draws)


def _finite(x: Any) -> float | None:
    return float(x) if x is not None and np.isfinite(x) else None


def _missing(eid: str, estimand: str, reason: str, *, exposure: str, n: Mapping[str, int],
             **coords: Any) -> dict[str, Any]:
    return {**_entry(eid, estimand, None, exposure=exposure, n=n, **coords), "reason": reason}


def _contrast(eid: str, weights: Mapping[str, float], errors_by_cell: Mapping[str, Mapping[str, TargetErrors]],
              draws: PatientDraws, *, estimand: str, cell: str, n: Mapping[str, int], exposure: str,
              family: str | None = None) -> dict[str, Any]:
    """``sum_c w_c rho_c`` on the shared draw; a family member gets the bootstrap p-value against 0 when OK."""

    coords = {"cell": cell, "seed": PRIMARY_SEED, "partition": "test", "family": family}
    missing = [c for c in weights if c not in errors_by_cell]
    if missing:
        return _missing(eid, estimand, "missing_cell:" + ",".join(missing), exposure=exposure, n=n, **coords)
    res = linear_contrast({c: errors_by_cell[c] for c in weights}, weights, draws)
    entry = _entry(eid, estimand, res.interval, exposure=exposure, n=n, **coords)
    if family is not None and entry["status"] == "OK":
        p = _finite(bootstrap_p_value(res.replicates, 0.0))
        if p is not None:
            entry.update(p_value=p, p_value_status="PROPOSED")
    return entry


def _summary(values: Mapping[int, float]) -> tuple[dict[str, float] | None, str]:
    missing = [s for s in SEEDS if s not in values]
    if missing:
        return None, "missing_seed:" + ",".join(map(str, missing))
    bad = [s for s in SEEDS if not np.isfinite(values[s])]
    if bad:
        return None, "not_estimable_at_seed:" + ",".join(map(str, bad))
    x = np.array([values[s] for s in SEEDS], dtype=np.float64)
    return {"mean": float(x.mean()), "sd": float(x.std(ddof=1)), "range": float(x.max() - x.min())}, ""


# --- pieces ---------------------------------------------------------------------------------------------------------

def _rho_rmse(errors_by_cell, draws, *, split: str, n) -> dict[str, Any]:
    out = {}
    for cell in sorted(errors_by_cell):
        res = linear_contrast({cell: errors_by_cell[cell]}, {cell: 1.0}, draws, loss="rmse")
        eid = f"rho_rmse.{cell}.s{PRIMARY_SEED}.all.{split}"
        out[eid] = _entry(eid, "rho_rmse", res.interval, exposure="secondary", n=n, cell=cell, seed=PRIMARY_SEED,
                          partition=split)
    return out


def _f6(errors_by_cell, draws, *, n) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    spec = FAMILY_SCOPE["F6"]
    estimates = {eid: _contrast(eid, w, errors_by_cell, draws, estimand=spec[eid]["estimand"], cell=spec[eid]["cell"],
                                n=n, exposure="key_secondary", family="F6") for eid, w in F6_WEIGHTS.items()}
    annotations: dict[str, Any] = {}
    e9: dict[str, Any] = {"id": ESTIMAND9_ID, "status": "NE", "reason": "missing_cell:cnxt_grid", "estimate": None,
                          "lower": None, "upper": None, "direction": None, "interval_excludes_zero": None}
    if "cnxt_grid" in errors_by_cell:
        rho = _rho(errors_by_cell["cnxt_grid"], draws)
        ok = rho.interval.status == "ok"
        p = _finite(bootstrap_p_value(rho.replicates, ESTIMAND9_MARGIN)) if ok else None
        annotations[ESTIMAND9_ID] = {"family": "F6", "p_value": p, "p_value_status": "PROPOSED" if p is not None
                                     else None}
        if ok:
            est, lo = float(rho.interval.estimate), float(rho.interval.lower)
            e9.update(status="OK", reason="", estimate=est, lower=lo, upper=float(rho.interval.upper),
                      direction="positive" if est > ESTIMAND9_MARGIN else "negative" if est < ESTIMAND9_MARGIN
                      else "zero", interval_excludes_zero=bool(lo > ESTIMAND9_MARGIN))
        else:
            e9["reason"] = rho.interval.reason or "not_estimable"
    members = sorted(spec)
    p_values = [(estimates.get(m) or annotations.get(m) or {}).get("p_value") for m in members]
    bh = benjamini_hochberg([np.nan if p is None else p for p in p_values], Q, members)
    tests = {m: {"p": _finite(t["p"]), "p_bh": _finite(t["p_bh"]), "rejected": t["rejected"],
                 "present": m in estimates or m in annotations} for m, t in bh.to_dict().items()}
    n_ok = sum(p is not None for p in p_values)
    view = {"status": "OK" if n_ok else "NE", "reason": "" if n_ok else "no_member_with_a_p_value", "n_ok": n_ok,
            "q": Q, "members": members, "ne_rule": NE_RULE, "p_value_status": "PROPOSED", "tests": tests,
            "estimand9": e9,
            "note": "S17 view only; S19 recomputes every family (eval.results_record). The F6 test of estimand 9 is "
                    "two-sided; SPEC §3.3 estimand 9 is the 95% lower bound above 0 "
                    "(estimand9.interval_excludes_zero, as co_primary.estimand9) and states superiority only with "
                    "the F6 rejection, so a rejection with direction 'negative' is never superiority"}
    return estimates, annotations, view


def _pretraining(errors_by_cell, draws, *, n) -> dict[str, Any]:
    return {PRETRAINING_ID: _contrast(PRETRAINING_ID, {"rn50_gap": 1.0, V3REF: -1.0}, errors_by_cell, draws,
                                      estimand="delta_rho", cell=f"rn50_gap-{V3REF}", n=n, exposure="descriptive")}


def _crossfit(errors_by_cell, errors_ens_by_cell, draws, *, n) -> dict[str, Any]:
    out = {}
    for cell in FACTORIAL:
        eid = f"crossfit_optimism.{cell}.s{PRIMARY_SEED}.all.test"
        estimand = FAMILY_SCOPE["F7"][eid]["estimand"]
        if cell not in errors_by_cell or cell not in errors_ens_by_cell:
            reason = f"missing_cell:{cell}" if cell not in errors_by_cell else "missing_ensemble_reconstruction"
            out[eid] = _missing(eid, estimand, reason, exposure="key_secondary", n=n, cell=cell, seed=PRIMARY_SEED,
                                partition="test", family="F7")
            continue
        pair = {"full": errors_by_cell[cell], "ens": errors_ens_by_cell[cell]}
        out[eid] = _contrast(eid, {"full": 1.0, "ens": -1.0}, pair, draws, estimand=estimand, cell=cell, n=n,
                             exposure="key_secondary", family="F7")
    return out


def _seeds(errors_by_cell, errors_by_seed, draws, *, n) -> tuple[dict[str, Any], dict[str, Any]]:
    if PRIMARY_SEED in errors_by_seed or set(errors_by_seed) - set(STABILITY_SEEDS):
        raise ValueError(f"errors_by_seed holds the seeds {STABILITY_SEEDS} only; seed {PRIMARY_SEED} is "
                         "errors_by_cell")
    by_seed = {PRIMARY_SEED: errors_by_cell, **{s: errors_by_seed.get(s) or {} for s in STABILITY_SEEDS}}
    pd = _point_draws(draws)
    estimates: dict[str, Any] = {}
    for cell in [c for c in FACTORIAL if c in errors_by_cell]:
        for s in STABILITY_SEEDS:                         # seed 17's rho is S17's own rho.<cell>.s17.all.test
            eid = f"rho.{cell}.s{s}.all.test"
            coords = {"cell": cell, "seed": s, "partition": "test"}
            estimates[eid] = (_entry(eid, "rho", _rho(by_seed[s][cell], draws).interval, exposure="descriptive", n=n,
                                     **coords) if cell in by_seed[s] else
                              _missing(eid, "rho", f"missing_seed:{s}", exposure="descriptive", n=n, **coords))
        res = {s: _rho(by_seed[s][cell], pd) for s in SEEDS if cell in by_seed[s]}
        quantities = [("rho", None, {s: r.interval.estimate for s, r in res.items()})]
        quantities += [("rho_family", fam, {s: r.per_family.get(fam, np.nan) for s, r in res.items()})
                       for fam in PRIMARY_FAMILIES]
        for quantity, fam, values in quantities:
            summary, reason = _summary(values)
            for stat in SEED_STATS:
                eid = f"{quantity}_seed_{stat}.{cell}.sall.all.test" + ("" if fam is None else f".{fam}")
                estimates[eid] = _fixed(eid, f"{quantity}_seed_{stat}", None if summary is None else summary[stat],
                                        reason, exposure="descriptive", n=n, cell=cell, partition="test",
                                        feature=fam)
    paired: dict[str, Any] = {}
    for eid, weights in F6_WEIGHTS.items():
        values = {s: linear_contrast({c: by_seed[s][c] for c in weights}, weights, pd).interval.estimate
                  for s in SEEDS if all(c in by_seed[s] for c in weights)}
        summary, reason = _summary(values)
        paired[eid.replace(f".s{PRIMARY_SEED}.", ".sall.")] = {
            "status": "OK" if summary else "NE", "reason": reason, "per_seed": {str(s): _finite(v) for s, v in
                                                                                values.items()}, **(summary or {})}
    return estimates, paired


def permuted_b_rho_fn(inp: PermutedBInputs, draws: PatientDraws) -> Callable[[Any], float]:
    """``rho_fn(T)``: point rho of a refitted transition on test against the true reference, with the observed
    training mean and SD of each primary target as the baseline (as ``evaluate_stage``)."""

    pd = _point_draws(draws)
    names = list(inp.targets)
    B_tr, M_tr = np.asarray(inp.B_train, dtype=np.float64), np.asarray(inp.M_train, dtype=bool)
    B_te, M_te = np.asarray(inp.B_test, dtype=np.float64), np.asarray(inp.M_test, dtype=bool)
    stats = {}
    for t in (t for ts in PRIMARY_FAMILIES.values() for t in ts if t in names):
        obs = B_tr[M_tr[:, names.index(t)], names.index(t)]
        stats[t] = (float(obs.mean()) if obs.size else float("nan"), float(obs.std(ddof=1)) if obs.size > 1
                    else float("nan"))

    def rho_fn(transition) -> float:
        pred = transition.predict_scores(np.asarray(inp.A_test, dtype=np.float64))
        errs = {}
        for t, (ybar, sd) in stats.items():
            j = names.index(t)
            seen = M_te[:, j] & np.isfinite(B_te[:, j])
            if not np.isfinite(pred[seen, j]).all():
                continue                                  # unfitted in this refit: not estimable (reading 4)
            errs[t] = target_errors(t, B_te[:, j], pred[:, j], M_te[:, j], ybar, sd, inp.patients_test, pd)
        return float(_rho(errs, pd).interval.estimate)

    return rho_fn


def _number(x: Any, what: str) -> float:
    if isinstance(x, bool) or not isinstance(x, (int, float, np.integer, np.floating)):
        raise ContractError(f"EncoderInputs.rho_fn: {what} must be a number, not {x!r}")
    return float(x)


def _encoder_result(res: Any) -> dict[str, Any]:
    """``rho_fn``'s ``{"rho": number, "per_family": {family: number}}`` with exactly the families of
    ``PRIMARY_FAMILIES`` (SPEC §13.5.5: rho and the per-family reductions); anything else is refused
    (``ContractError``). NaN stays a number (not estimable, reported as null)."""

    if not isinstance(res, Mapping) or set(res) != {"rho", "per_family"} or not isinstance(res["per_family"], Mapping):
        raise ContractError("EncoderInputs.rho_fn must return {'rho': number, 'per_family': {family: number}} "
                            "(SPEC §13.5.5: rho and the per-family reductions)")
    fams = res["per_family"]
    unknown, absent = sorted(set(fams) - set(PRIMARY_FAMILIES), key=str), sorted(set(PRIMARY_FAMILIES) - set(fams))
    if unknown or absent:
        raise ContractError(f"EncoderInputs.rho_fn per_family: unknown families {unknown}, missing families {absent}; "
                            f"expected {sorted(PRIMARY_FAMILIES)}")
    return {"rho": _number(res["rho"], "rho"),
            "per_family": {f: _number(fams[f], f"per_family[{f!r}]") for f in PRIMARY_FAMILIES}}


def _controls(errors_by_cell, draws, inputs: Mapping[str, ControlInputs], settings, run: set[str]) -> dict[str, Any]:
    pd = _point_draws(draws)
    missing = {"status": "NOT_RUN", "holds": [PENDING_S17_INPUTS]}
    out: dict[str, Any] = {}
    for cell in [c for c in FACTORIAL if c in errors_by_cell]:
        inp = inputs.get(cell) or ControlInputs()
        trained = _rho(errors_by_cell[cell], pd)
        observed = _finite(trained.interval.estimate)
        rec: dict[str, Any] = {}
        if SC + "randomly_initialized_encoder" in run:
            if inp.encoder is None:
                rec["randomly_initialized_encoder"] = dict(missing)
            else:
                seen: dict[str, Any] = {}

                def scalar(model, fn=inp.encoder.rho_fn, seen=seen):
                    seen.update(_encoder_result(fn(model)))
                    return seen["rho"]

                r = controls.random_encoder_control(cell, inp.encoder.n_heads, rho_fn=scalar, seed=settings["seed"])
                rho = _finite(r["rho"])
                rec["randomly_initialized_encoder"] = {
                    "status": "OK" if rho is not None else "NE", "reason": "" if rho is not None else "rho_withdrawn",
                    "seed": r["seed"], "rho": rho,
                    "per_family": {f: _finite(seen["per_family"][f]) for f in PRIMARY_FAMILIES},
                    "observed": observed,
                    "observed_per_family": {f: _finite(trained.per_family.get(f)) for f in PRIMARY_FAMILIES}}
        if SC + "permuted_b_transition" in run:
            b = inp.permuted_b
            if b is None:
                rec["permuted_b_transition"] = dict(missing)
            else:
                null = controls.permuted_b_control(b.A_train, b.B_train, b.M_train, b.groups, b.kinds,
                                                   rho_fn=permuted_b_rho_fn(b, draws), observed=observed,
                                                   n_permutations=settings["permuted_b"], seed=settings["seed"],
                                                   fit_kwargs=b.fit_kwargs).to_dict()
                rec["permuted_b_transition"] = {"status": "OK" if null["n_valid"] else "NE",
                                                "reason": "" if null["n_valid"] else "no_valid_permutation",
                                                "seed": settings["seed"], "n_permutations": settings["permuted_b"],
                                                "null": null}
        if SC + "permuted_label_rules" in run:
            lab = inp.labels
            if lab is None:
                rec["permuted_label_rules"] = dict(missing)
            else:
                nulls = controls.permuted_label_control(lab.decisions, chain_fn=lab.chain_fn, observed=lab.observed,
                                                        n_permutations=settings["permuted_labels"],
                                                        seed=settings["seed"])
                stats = {k: v.to_dict() for k, v in nulls.items()}
                ok = any(s["n_valid"] for s in stats.values())
                rec["permuted_label_rules"] = {"status": "OK" if ok else "NE",
                                               "reason": "" if ok else "no_valid_permutation", "seed": settings["seed"],
                                               "n_permutations": settings["permuted_labels"], "null": stats}
        out[cell] = rec
    return out


# --- stage ----------------------------------------------------------------------------------------------------------

def secondary_stage(*, split: str, errors_by_cell: Mapping[str, Mapping[str, TargetErrors]], draws: PatientDraws,
                    n: Mapping[str, int], synthetic: bool, controls_cfg: Mapping[str, Any] | None = None,
                    errors_ens_by_cell: Mapping[str, Mapping[str, TargetErrors]] | None = None,
                    errors_by_seed: Mapping[int, Mapping[str, Mapping[str, TargetErrors]]] | None = None,
                    control_inputs: Mapping[str, ControlInputs] | None = None) -> dict[str, Any]:
    """The S17 secondary pieces of one split (see the module docstring for the gate and the readings).

    ``errors_by_cell`` are the seed-17 errors ``evaluate_stage`` builds, all on ``draws``; ``errors_ens_by_cell`` the
    same rows with the B-hat^ens reconstruction; ``errors_by_seed`` maps seeds 23, 42, 101 and 202 to their cells'
    errors on the same draws; ``control_inputs`` maps a factorial cell to its control inputs. ``controls_cfg`` is
    read only when a control piece would be computed (:func:`checked_control_settings`).
    """

    ctrl = dict(control_inputs or {})
    settings = checked_control_settings(controls_cfg, split=split, synthetic=synthetic, control_inputs=ctrl)
    provided = {SE + "crossfit_optimism": errors_ens_by_cell is not None,
                SE + "seed_variance": errors_by_seed is not None, **_controls_provided(ctrl)}
    pieces: dict[str, Any] = {}
    for p in PIECES:
        status, holds = gate(p, split=split, synthetic=synthetic, provided=provided.get(p.name, True))
        pieces[p.name] = {"status": status, "holds": holds, "family": p.family, "family_dependent": p.family_dependent,
                          "source": p.source, "detail": p.detail, "ids": list(p.ids), "note": p.note}
    run = {name for name, rec in pieces.items() if rec["status"] == "OK"}
    estimates: dict[str, Any] = {}
    annotations: dict[str, Any] = {}
    out: dict[str, Any] = {"synthetic": bool(synthetic), "split": split, "f6": None, "seed_paired_contrasts": None,
                           "controls": None}
    if SE + "rho_rmse" in run:
        estimates.update(_rho_rmse(errors_by_cell, draws, split=split, n=n))
    if SE + "f6_key_secondary_tests" in run:
        f6, annotations, out["f6"] = _f6(errors_by_cell, draws, n=n)
        estimates.update(f6)
    if SE + "pretraining_contrast" in run:
        estimates.update(_pretraining(errors_by_cell, draws, n=n))
    if SE + "crossfit_optimism" in run:
        estimates.update(_crossfit(errors_by_cell, errors_ens_by_cell or {}, draws, n=n))
    if SE + "seed_variance" in run:
        seed_estimates, out["seed_paired_contrasts"] = _seeds(errors_by_cell, errors_by_seed or {}, draws, n=n)
        estimates.update(seed_estimates)
    if run & {p.name for p in PIECES if p.name.startswith(SC)}:
        out["controls"] = _controls(errors_by_cell, draws, ctrl, settings, run)
    out.update(estimates=estimates, annotations=annotations, pieces=pieces,
               not_run=[name for name, rec in pieces.items() if rec["status"] == "NOT_RUN"],
               control_settings=settings)
    return out
