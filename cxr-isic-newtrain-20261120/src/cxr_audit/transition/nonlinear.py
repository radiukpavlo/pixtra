"""The nonlinear comparator and the frozen linearity criterion (SPECIFICATION.md §9.4 "Required comparators and the
frozen linearity criterion", comparator (d); RQ2; H4; §13.3 family F2; registry rows
``nonlinear_mapper_hyperparameters``: fitted on train outer folds, selected on train inner folds, evaluated on train
outer held-out folds; and ``nonlinear_full_train_mapper_frozen_test_v4``: the frozen full-train mapper of PI decision
Q17, evaluated on test).

For every outer fold ``k`` of one cell and seed, a mapper ``r -> 128 -> 64 -> l`` (GELU, dropout 0.1) is fitted on
exactly the rows, coordinates, target scaling and masks of the cross-fitted ridge ``T_k`` (§9.3: ``E_k``'s latents of
train minus fold k, ``Z = apply_coordinates(T_k.coords, A_k)``, the E3 targets of ``T_k.scaling`` and the targets
``T_k`` fitted), with the learning rate and weight decay chosen on the same patient-grouped inner folds as ``T_k``'s
lambda (:func:`cxr_audit.transition.ridge.inner_fold_labels`, salt ``cf<k>|inner``) and early stopping on those inner
folds, five seeds per outer fold. Both comparators then predict fold k, and the paired held-out masked errors on
identical rows feed the frozen criterion (:func:`evaluate_criterion`) and the per-feature train out-of-fold
comparisons, which are descriptive only and never an F2 member (PI decision Q17). The comparison reads only train
rows; F2 itself is evaluated on the internal test rows through the frozen full-train mapper (below). The executed
audit pipeline stays affine whatever the outcome. Pure NumPy, Float64, CPU, deterministic (seeded
``numpy.random.Generator``); no torch.

**PI decisions Q17 and Q18** (coordination record 20261023-1343):

* Scope (Q18): the comparator runs for exactly the units ``eval.results_record.NONLINEAR_COMPARATOR_UNITS``, the four
  factorial cells at fine-tuning seed 17, which the overlay records in its strictly validated ``scope`` block
  (:data:`SCOPE_BLOCK`); :func:`require_unit` refuses every other cell or seed (seeds 23, 42, 101 and 202, the v3
  reference cell) before any input is read.
* Full-train mapper (Q17; :func:`fit_full_train_mapper`): per mapper seed, one network is refitted on all train rows,
  on exactly the rows, coordinates, target scaling and fitted targets of S12's full-train ridge ``T`` (refitted with
  S12's call, ``fit_transition`` on ``A_full`` with salt ``full|inner``, and required identical to the stored ``T``):
  five network fits per unit and no new inner cross-validation. Q17 fixes the epoch source: each seed's refit epochs
  come from that seed's inner best epochs at the selected grid point. Only how the grid point is chosen and how the
  five outer folds are pooled are left to the implementation, and that part of :data:`FULL_TRAIN_RULE` (recorded in
  the overlay's ``full_train`` block) is Stream 3's implementation choice, to confirm: the grid point is the one
  :func:`select_grid_point` picks from each outer fold's mean inner selection score (``grid_selection_metric``, the
  seeds combined exactly as in the per-fold selection) averaged over the five outer folds; it is selectable only when
  finite in every inner fold of every outer fold, and exact ties go to the earlier grid point
  (:data:`FULL_TRAIN_GRID_RULE`). Each seed's refit epochs are the ``refit_epochs`` statistic of that seed's best
  inner epochs at that grid point, pooled over all 5 x 4 outer-by-inner fits, rounded half up and at least 1
  (:data:`FULL_TRAIN_EPOCH_RULE`). No selectable point, or a seed without a best epoch in one of those fits, makes the
  mapper ``NE`` (no network is fitted), and F2 of that unit is then ``NE``.
* F2 on test (Q17; :func:`evaluate_f2_test`): on F1's internal test rows (the rows of the frozen full-train
  reconstruction; :mod:`cxr_audit.stageio.nonlinear` checks the identities and that the recomputed ridge scores equal
  that frozen B-hat) and F1's eligible targets, at the observed reference cells of the targets ``T`` fitted, the
  per-cell errors of the observed-training-mean baseline (comparator (a)), of ridge ``T`` (the S12 transition) and of
  the frozen mapper, its five seeds combined by ``seed_combination`` (``mean_error`` as decided), under the same
  :func:`cell_errors` definitions and units as the comparison. The statistic is the reviewed family-level one: the
  §13.1 patient-cluster percentile bootstrap of the patient-weighted mean paired difference ``e_nonlinear - e_ridge``
  (nonlinear minus ridge, null 0) and the §13.3 two-sided bootstrap p-value
  (:func:`cxr_audit.eval.bootstrap.bootstrap_p_value`). A selected target that cannot be estimated is a typed
  ``NE``, never dropped. ``PENDING_F2_DEFINITION`` is a technical hold on real runs until this implementation is
  reviewed and its prerequisites exist, not an open scientific choice (:mod:`cxr_audit.stageio.nonlinear`).

Fixed by the SPEC and ``configs/transition.yaml`` (read here, never duplicated): the architecture, the activation, the
dropout, the loss family, the learning-rate and weight-decay grids, five seeds per outer fold, early stopping on the
inner folds, the 5 x 4 patient-grouped nested folds, the 2 % threshold, "4 of 5" folds and the core subset.

**Training settings** left open by the SPEC (each a required field of :class:`NonlinearSettings`): the optimizer (and
its constants, the weight-decay coupling and whether biases decay), the batch size, the maximum epochs, the
early-stopping patience and monitored inner metric, the weight initialisation, the GELU form, the five seed values, how
the seeds combine, the inner grid-selection metric, the refit epoch rule, the loss count scope, the target
standardisation, the numeric precision and device, the definition of the pooled masked MAE, the Boolean error term
(``bool_error``: ``absolute`` ``|score - y|`` or ``brier`` ``(score - y)^2``), the ridge comparator
(``ridge_comparator``) and the paired-CI method and scope of the core-subset degradation test. The PI decided them on 23
October 2026 (coordination record 20261023-1243, section 2); they live in the v4 overlay
``configs/v4/nonlinear_comparator.yaml`` ``comparators.nonlinear`` (:data:`SETTINGS_OVERLAY`), never in the 3.0.0 base
``configs/transition.yaml`` (a training setting found there is refused). A missing one holds at
``PENDING_NONLINEAR_SETTINGS`` naming every one; a real run
stays at that hold until the dated K43 amendment row exists and reviewed code lifts it
(:mod:`cxr_audit.stageio.nonlinear`).

Refused by construction:

* A ``pooled_mae`` in original units: a mean across targets in their original units is a mixed-unit mean, which §9.6
  makes descriptive only, so it never decides the criterion; only the ``*_standardized_*`` definitions are accepted.
* A ``ridge_comparator`` other than ``crossfit_t_k``: the alternative reading, the encoder-conditional mapper ``t_f``
  on ``A_full`` (``encoder_conditional_t_f``; RQ2 "identical targets, rows, frozen A and masks", D37), is not
  implemented pending the PI's decision and refuses with ``PENDING_RIDGE_COMPARATOR_DECISION``; any other value is a
  plain error listing the valid values.
* A ``paired_ci`` scope ``per_fold``: counting any of the five per-fold intervals excluding zero as degradation is an
  undecided choice without multiplicity control, so only ``pooled_oof`` is accepted until it is decided.
* A setting of the wrong type or range (strict: real Booleans, non-Boolean integers, numbers never strings; betas in
  [0, 1), ``eps`` > 0, momentum >= 0, batch size and maximum epochs >= 1, patience >= 0, non-negative integer
  seeds).

Implementation readings (to confirm; listed in the coordination request):

* With ``ridge_comparator = crossfit_t_k`` the outer-fold comparator is the cross-fitted ``T_k`` (D37): the mapper
  trains on ``E_k``'s latents of train minus fold k and predicts fold k, paired with ``T_k``'s out-of-fold
  reconstruction. The comparison refits ridge with the S12 call and, given the S12 transitions, refuses unless they are
  identical (:func:`_same_transition`: exact identity with the NaN and infinite cells compared as masks, no
  tolerance).
* Inner folds are not in the contract: they are ``T_k``'s own (``inner_fold_labels`` on the patients of train minus
  fold k, salt ``cf<k>|inner``, ``nested_folds.inner`` folds). Selection is fold-local like ridge's: coordinates and
  target scaling are refitted on each inner-train set; a target enters an inner fit only if ``T_k`` fitted it, it has
  at least 10 observed inner-train rows and is not constant there.
* The loss is the mean over the fitted targets of each target's mean over its observed rows (``loss_normalization``
  sets whether the count is the batch's or the fitting rows'), squared error of the standardised value for continuous
  targets and of ``sigmoid(output)`` for Booleans; an unobserved cell contributes nothing. Under
  ``batch_observed_count`` a target with no observed cell in a batch is left out of that batch's mean, so each batch
  averages over the targets observed in it. Dropout (inverted: kept units scaled by ``1 / (1 - p)``) follows each hidden
  GELU and is off at evaluation.
* Seeds: every network trained with seed ``s`` starts from ``default_rng(s)`` (initialisation, then one permutation per
  epoch and the dropout masks per batch), so the same seed value is reused for every inner fold, every grid point and
  the outer refit of that seed.
* Durable per-fit resume (integrator review of 3213f74, K43 reading 6): :func:`compare_nonlinear` and
  :func:`fit_full_train_mapper` pass every network fit through their optional ``fit`` hook with its key
  (:func:`fit_key`) and the arrays it trains on and its early stopping reads; :mod:`cxr_audit.stageio.nonlinear`'s
  ``FitStore`` records each completed fit and returns a verified record of it on a rerun. Without a hook every fit
  runs directly; the hook changes no value, order or seed. ``train_network`` returns the state of the generator it
  starts from (``TrainedNet.rng_state``), which the store checks against the fit's recorded identity. With a hook,
  ``runtime_seconds`` (per fold and of the full-train mapper) is the wall clock of the loop as this call runs it, the
  hook's identity hashing, record encoding, fsyncs and read-back included even on an unresumed unit (overhead
  unmeasured). A fit the hook returns from its record adds almost nothing, so for a resumed unit it is not
  the unit's RQ2 runtime: the stage records it only as ``diagnostic_final_call_seconds`` and that unit's RQ2 runtime
  as NE (``cxr_audit.stageio.nonlinear.rq2_runtime``).
* Early stopping keeps the epoch of the lowest monitored inner-validation value (ties keep the earlier epoch) and stops
  after ``patience`` epochs without improvement or at ``max_epochs``. A network whose monitored value never became
  finite is a failed fit: its predictions are NaN (``NE``), never the last epoch's parameters.
* Grid selection: a grid point is selectable only when its score is finite in every inner fold (an NE inner fold is
  never dropped from the mean). The selectable point with the lowest mean inner score wins; exact ties go to the earlier
  grid point in configuration order (learning rate outer, weight decay inner). When no point is selectable the fold's
  mapper is not refitted and every prediction of that fold is NaN (``NE``).
* Refit: the final mapper of fold k is refitted, per seed, on all of train minus fold k for the ``refit_epochs``
  statistic (mean or median) of that seed's own best inner epochs at the selected grid point over the inner folds,
  rounded half up and at least 1.
* ``seed_combination = mean_prediction`` averages the seed predictions in B-space (original units, as ``B_hat^ens``)
  before errors are taken (in the model space -- standardised values, Boolean probabilities -- for the inner loss);
  ``mean_error`` averages the per-seed errors.
* The 5-network ensemble (record 2.2): whatever ``seed_combination`` decides, the mean of the five seeds' B-space
  predictions of the same outer refits is scored under the same errors, pooled masked MAE and core paired CIs, and the
  criterion is re-evaluated on it (:attr:`Comparison.ensemble`). It is descriptive: it never feeds the verdict, H4 or
  any family, and carries no p-value. Under ``mean_prediction`` it equals the deciding comparator.
* Cap hits (record 2.3): every inner fit whose best epoch equals ``max_epochs`` is listed per fold
  (``FoldResult.cap_hits``) and counted.
* Errors are taken in original units on the evaluated mask (the observed reference cells of the targets ``T_k``
  fitted, on fold k's held-out rows): absolute error for continuous targets and the ``bool_error`` term for Booleans
  (ridge: raw score; mapper: probability). The same per-cell error enters the pooled masked MAE, the inner
  ``inner_pooled_mae``, the core-subset paired CI and the per-feature entries. Standardised errors divide by
  ``T_k.scaling.s`` (the training SD of ``g_j(B)``; 1 for Booleans).
* A failed prediction is ``NE`` and never dropped: a non-finite nonlinear or ridge error anywhere on fold k's evaluated
  mask makes fold k's pooled value ``NE``; on target j's evaluated mask in any outer fold it makes target j's core
  interval and its per-feature entry ``NE``, with a reason naming the fold(s).
* The paired CI is the frozen patient-cluster percentile bootstrap of :mod:`cxr_audit.eval.bootstrap` (2,000
  replicates, seed 20260906) of the patient-weighted mean paired difference ``e_nonlinear - e_ridge`` on the
  held-out rows, pooled over every train row's out-of-fold pair (scope ``pooled_oof``): a core target degrades when
  that interval is ``ok`` and its lower bound is above zero. This is a reading proposed for the synthetic path only
  (``paired_ci``). The per-feature train out-of-fold comparison is the same statistic on every train row's
  out-of-fold pair, reported descriptively with its interval and never a p-value or an F2 membership (PI decision
  Q17: F2 is tested on the internal test set).
* A core target gets a paired CI only when ``T_k`` fitted it in all five outer folds; a core target that is not a
  transition target, is unfitted in any fold, has a failed prediction in any fold or has an ``NE`` interval is ``NE``,
  and an ``NE`` core target makes the criterion ``NE`` (unless it is ``False``).
* The criterion: the fold part is ``True`` once at least 4 of 5 folds reach a relative pooled reduction of at least
  2 % (an ``NE`` fold never counts as meeting, and once 4 meet the fifth's status does not matter, so "4 folds meet +
  1 ``NE`` fold" passes the fold part), ``False`` when the meeting folds plus the ``NE`` folds cannot reach 4, else
  ``NE``. The core part is ``False`` when a core target degrades, ``NE`` when none degrades but one is ``NE``, else
  ``True``. ``False`` dominates, then ``NE``. H4 is ``accepted`` when the criterion is ``False``, ``not_accepted`` when
  ``True``, else ``NE``.
* The disclosure rule (record 2.7): when the fold part is ``True`` and exactly one core target degrades, H4 is accepted
  only through that target's guard; ``verdict_rests_on_single_target_guard`` is then true and ``single_guard_target``
  names it, so the paper can say so.
"""

from __future__ import annotations

import hashlib
import re
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, fields
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
from scipy.special import expit, ndtr

from cxr_audit.eval.bootstrap import (
    Interval,
    bootstrap_p_value,
    make_draws,
    patient_cluster_bootstrap,
    patient_means,
    weighted_patient_mean,
)
from cxr_audit.eval.results_record import NONLINEAR_COMPARATOR_UNITS
from cxr_audit.transition.preprocess import (
    Coordinates,
    apply_coordinates,
    fit_coordinates,
)
from cxr_audit.transition.ridge import (
    MIN_OBSERVED,
    TargetScaling,
    Transition,
    fit_target_scaling,
    fit_transition,
    inner_fold_labels,
)

HOLD = "PENDING_NONLINEAR_SETTINGS"
RIDGE_HOLD = "PENDING_RIDGE_COMPARATOR_DECISION"
KNOWN_LOSS = "masked_mse_standardized_plus_brier_for_bool_normalized_by_observed_count"
F2_ESTIMAND = "per_feature.ridge_vs_nonlinear"
CI_METHOD = "patient_cluster_percentile_bootstrap"
RIDGE_COMPARATORS = ("crossfit_t_k", "encoder_conditional_t_f")
RIDGE_IMPLEMENTED = "crossfit_t_k"
BOOL_ERRORS = ("absolute", "brier")
OPTIMIZERS = {"adamw": ("beta1", "beta2", "eps", "decay_biases"), "adam_l2": ("beta1", "beta2", "eps", "decay_biases"),
              "sgd": ("momentum", "decay_biases")}
CHOICES = {
    "monitor": ("inner_loss", "inner_pooled_mae"),
    "init": ("he_normal", "xavier_uniform", "xavier_normal", "torch_linear_default"),
    "gelu": ("exact", "tanh"),
    "seed_combination": ("mean_prediction", "mean_error"),
    "grid_selection_metric": ("inner_loss", "inner_pooled_mae"),
    "refit_epochs": ("mean_inner_best_epoch", "median_inner_best_epoch"),
    "loss_normalization": ("batch_observed_count", "fitting_observed_count"),
    "target_standardization": ("ridge_e3_fold_local",),
    "precision_device": ("float64_cpu",),
}
POOLED_RE = re.compile(r"^(cells|targets)_(original|standardized)_(study|patient)$")
PAIRED_CI_KEYS = ("method", "scope")
PAIRED_CI_SCOPES = ("pooled_oof",)
PAIRED_CI_UNDECIDED = ("per_fold",)           # refused until decided (module docstring)
PER_TARGET_KEYS = ("fitted", "n_observed", "error", "mean_error_ridge", "mean_error_nonlinear", "status", "reason")
SETTINGS_OVERLAY = "configs/v4/nonlinear_comparator.yaml"   # the training settings (PI decision, 23 October 2026)
SETTINGS_SECTION = "comparators.nonlinear"
ENSEMBLE_DEFINITION = ("mean of the five seed networks' B-space predictions from the same outer refits, scored under "
                       "the same bool_error, pooled_mae and paired CI (record 2.2); descriptive, never deciding")
# PI decisions Q17 and Q18 (coordination record 20261023-1343; module docstring)
SCOPE_BLOCK = "scope"                                       # Q18: the comparator's (cell, fine-tuning seed) units
FULL_TRAIN_BLOCK = "full_train"                             # Q17: the full-train refit rule
OVERLAY_BLOCKS = ("comparators", SCOPE_BLOCK, FULL_TRAIN_BLOCK)
SCOPE_DOC = {"fine_tuning_seed": NONLINEAR_COMPARATOR_UNITS[0][1],
             "cells": [cell for cell, _ in NONLINEAR_COMPARATOR_UNITS]}
# Q17 fixes the epoch source (each seed's inner best epochs at the selected grid point); the grid-point choice and the
# pooling over the outer folds are Stream 3's implementation choice (to confirm)
FULL_TRAIN_GRID_RULE = "outer_mean_of_fold_mean_inner_score_finite_in_every_inner_fold_of_every_outer_fold"
FULL_TRAIN_EPOCH_RULE = "refit_epochs_statistic_over_every_outer_by_inner_best_epoch_of_the_seed"
FULL_TRAIN_RULE = {"grid_selection": FULL_TRAIN_GRID_RULE, "refit_epochs": FULL_TRAIN_EPOCH_RULE}
F2_STATISTIC = "patient_weighted_mean_error_nonlinear_minus_ridge"
F2_NULL = 0.0


# ---------------------------------------------------------------------------------------------- frozen configuration
@dataclass(frozen=True)
class NonlinearConfig:
    """The frozen values of ``configs/transition.yaml`` that the comparator and the criterion use, plus the raw
    training-settings block of :data:`SETTINGS_OVERLAY` (validated by :func:`settings_from_mapping`, not here)."""

    hidden: tuple[int, ...]
    activation: str
    dropout: float
    loss: str
    learning_rates: tuple[float, ...]
    weight_decays: tuple[float, ...]
    seeds_per_outer_fold: int
    early_stopping: str
    n_outer: int
    n_inner: int
    relative_min: float
    folds_required: int
    core_subset: tuple[str, ...]
    executed_pipeline_stays_affine: bool
    selection_metric: Mapping[str, str]
    raw_nonlinear: Mapping[str, Any] = field(repr=False)
    sections: Mapping[str, Any] = field(repr=False)
    raw_settings: Mapping[str, Any] = field(repr=False)            # the overlay's comparators.nonlinear block
    overlay: Mapping[str, str] = field(repr=False)                 # its path, section and section SHA-256
    scope: tuple[tuple[str, int], ...] | None = None               # the overlay's scope units (Q18); None: absent
    full_train: Mapping[str, str] | None = field(default=None, repr=False)   # its full_train rule (Q17); None: absent

    @property
    def grid(self) -> list[tuple[float, float]]:
        """The (learning rate, weight decay) grid in configuration order (learning rate outer)."""

        return [(lr, wd) for lr in self.learning_rates for wd in self.weight_decays]


def load_config(path: str | Path | None = None, overlay: str | Path | None = None) -> NonlinearConfig:
    """``comparators.nonlinear``, ``linearity_criterion``, ``nested_folds`` and ``estimator.selection_metric`` of
    ``configs/transition.yaml``, and the training-settings block ``comparators.nonlinear`` of ``overlay`` (default
    :data:`SETTINGS_OVERLAY`; an absent file holds no settings, so every one is then pending; any other key is refused)
    with its ``scope`` and ``full_train`` blocks (PI decisions Q18 and Q17; each section-hashed when present); a value
    this implementation cannot honour is refused, never reinterpreted. The overlay's recorded path is repo-relative
    inside the repository."""

    from cxr_audit.config import load_yaml, repo_root
    from cxr_audit.provenance.hashing import sha256_json

    cfg = load_yaml(path if path is not None else repo_root() / "configs" / "transition.yaml")
    nl, crit, nested = cfg["comparators"]["nonlinear"], cfg["linearity_criterion"], cfg["nested_folds"]
    if nl["activation"] != "gelu" or nl["early_stopping"] != "inner_folds" or nl["loss"] != KNOWN_LOSS:
        raise ValueError("comparators.nonlinear names an activation, early stopping or loss this module does not know")
    stray = sorted(set(nl) & set(SETTINGS_KEYS))
    if stray:
        raise ValueError(f"configs/transition.yaml comparators.nonlinear holds the training setting(s) {stray}; they "
                         f"live only in {SETTINGS_OVERLAY} (the 3.0.0 base is not edited)")
    opath_rel, block, blocks = _settings_block(overlay, repo_root(), load_yaml)
    m = re.fullmatch(r"(\d+)_of_(\d+)", str(crit["folds_required"]))
    if not m or int(m.group(2)) != int(nested["outer"]):
        raise ValueError(f"linearity_criterion.folds_required {crit['folds_required']!r} is not '<k>_of_<outer>'")
    if nested.get("grouping") != "patient":
        raise ValueError("nested_folds.grouping must be 'patient'")
    sel = dict(cfg["estimator"]["selection_metric"])
    if sel != {"continuous": "mae_original_units", "bool": "brier_raw_score"}:
        raise ValueError(f"estimator.selection_metric {sel!r} is not the metric this module implements")
    return NonlinearConfig(
        hidden=tuple(int(h) for h in nl["architecture"]), activation=nl["activation"], dropout=float(nl["dropout"]),
        loss=nl["loss"], learning_rates=tuple(float(x) for x in nl["learning_rates"]),
        weight_decays=tuple(float(x) for x in nl["weight_decays"]),
        seeds_per_outer_fold=int(nl["seeds_per_outer_fold"]), early_stopping=nl["early_stopping"],
        n_outer=int(nested["outer"]), n_inner=int(nested["inner"]), relative_min=float(
            crit["relative_pooled_masked_mae_improvement_min"]), folds_required=int(m.group(1)),
        core_subset=tuple(crit["core_subset"]), executed_pipeline_stays_affine=bool(
            crit["executed_pipeline_stays_affine"]), selection_metric=sel, raw_nonlinear=dict(nl),
        sections={"comparators.nonlinear": dict(nl), "linearity_criterion": dict(crit),
                  "nested_folds": dict(nested), "estimator.selection_metric": sel,
                  f"{opath_rel} {SETTINGS_SECTION}": block, **{f"{opath_rel} {k}": v for k, v in blocks.items()}},
        raw_settings=block, overlay={"path": opath_rel, "section": SETTINGS_SECTION, "sha256": sha256_json(block)},
        scope=tuple((cell, blocks[SCOPE_BLOCK]["fine_tuning_seed"]) for cell in blocks[SCOPE_BLOCK]["cells"])
        if SCOPE_BLOCK in blocks else None, full_train=blocks.get(FULL_TRAIN_BLOCK))


class SettingsOverlayError(ValueError):
    """The settings overlay is not exactly ``{comparators: {nonlinear: <mapping>}}`` with, optionally, the ``scope`` and
    ``full_train`` blocks of PI decisions Q18 and Q17."""


def _settings_block(overlay: str | Path | None, root: Path, load_yaml: Callable[[Path], dict[str, Any]]
                    ) -> tuple[str, dict[str, Any], dict[str, dict[str, Any]]]:
    """The overlay's path as recorded (repo-relative inside the repository, else absolute), its
    ``comparators.nonlinear`` block and its ``scope`` and ``full_train`` blocks when present; an absent file holds no
    settings (every one pending) and no blocks, and any other top-level or ``comparators`` key, a block that is not a
    mapping, a scope other than exactly the PI's four units (:data:`SCOPE_DOC`) or a rule other than exactly
    :data:`FULL_TRAIN_RULE` is refused (:class:`SettingsOverlayError`)."""

    opath = Path(overlay) if overlay is not None else root / SETTINGS_OVERLAY
    try:
        rel = opath.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        rel = opath.resolve().as_posix()
    if not opath.is_file():
        return rel, {}, {}
    doc = load_yaml(opath)
    comparators = doc.get("comparators")
    keys = sorted(comparators) if isinstance(comparators, Mapping) else comparators
    if "comparators" not in doc or not set(doc) <= set(OVERLAY_BLOCKS) or not isinstance(comparators, Mapping) \
            or set(comparators) != {"nonlinear"}:
        raise SettingsOverlayError(f"{rel} must hold exactly comparators.nonlinear (and optionally {SCOPE_BLOCK} and "
                                   f"{FULL_TRAIN_BLOCK}), not top-level keys {sorted(doc)} with comparators {keys!r}")
    block = comparators["nonlinear"] if comparators["nonlinear"] is not None else {}
    if not isinstance(block, Mapping):
        raise SettingsOverlayError(f"{rel} {SETTINGS_SECTION} must be a mapping")
    blocks = {}
    if SCOPE_BLOCK in doc:
        scope = doc[SCOPE_BLOCK]
        if not isinstance(scope, Mapping) or dict(scope) != SCOPE_DOC or type(scope["fine_tuning_seed"]) is not int \
                or not all(type(c) is str for c in scope["cells"]):
            raise SettingsOverlayError(f"{rel} {SCOPE_BLOCK} must be exactly {SCOPE_DOC} (PI decision Q18, record "
                                       f"20261023-1343), not {scope!r}")
        blocks[SCOPE_BLOCK] = {"fine_tuning_seed": scope["fine_tuning_seed"], "cells": list(scope["cells"])}
    if FULL_TRAIN_BLOCK in doc:
        rule = doc[FULL_TRAIN_BLOCK]
        if not isinstance(rule, Mapping) or dict(rule) != FULL_TRAIN_RULE:
            raise SettingsOverlayError(f"{rel} {FULL_TRAIN_BLOCK} must be exactly {FULL_TRAIN_RULE} (the full-train "
                                       f"rule this module implements; PI decision Q17), not {rule!r}")
        blocks[FULL_TRAIN_BLOCK] = dict(rule)
    return rel, dict(block), blocks


class OutOfComparatorScope(ValueError):
    """PI decision Q18: the comparator, the H4 criterion and F2 run only for the overlay's recorded units."""


def require_unit(cell: Any, seed: Any, cfg: NonlinearConfig) -> None:
    """Refuse (:class:`OutOfComparatorScope`) a cell and fine-tuning seed outside the overlay's ``scope`` block (the
    four factorial cells at seed 17), and every unit while that block is absent."""

    units = ", ".join(f"{c} seed {s}" for c, s in NONLINEAR_COMPARATOR_UNITS)
    if cfg.scope is None:
        raise OutOfComparatorScope(f"{cfg.overlay['path']} records no comparator {SCOPE_BLOCK} (PI decision Q18), so "
                                   "no unit may run")
    if type(seed) is not int or (cell, seed) not in cfg.scope:
        raise OutOfComparatorScope(f"{cell!r} at fine-tuning seed {seed!r} has no nonlinear comparator: PI decision "
                                   f"Q18 (record 20261023-1343) limits it to {units}; seeds 23, 42, 101 and 202 and "
                                   "the v3 reference cell have none")


# --------------------------------------------------------------------------------------- unfixed training settings
class SettingsPending(ValueError):
    """``PENDING_NONLINEAR_SETTINGS``: the SPEC and the configuration leave these training settings open."""

    def __init__(self, missing: Sequence[str], source: str):
        self.missing = tuple(missing)
        super().__init__(f"{HOLD}: {source} lacks the nonlinear-comparator setting(s) {', '.join(self.missing)} "
                         "(SPEC §9.4 leaves them open; a dated amendment must fix them)")


class RidgeComparatorPending(ValueError):
    """``PENDING_RIDGE_COMPARATOR_DECISION``: only the cross-fitted ``T_k`` comparator is implemented; the
    encoder-conditional reading (``t_f`` on ``A_full``) waits for the PI's decision."""

    def __init__(self, value: Any, source: str):
        self.value = value
        super().__init__(f"{RIDGE_HOLD}: {source} sets ridge_comparator {value!r}; only {RIDGE_IMPLEMENTED!r} is "
                         f"implemented (the alternative reading {RIDGE_COMPARATORS[1]!r}, the encoder-conditional t_f "
                         "on A_full, is not implemented pending the decision; RQ2, D37)")


@dataclass(frozen=True)
class NonlinearSettings:
    """Every training and evaluation choice §9.4 and ``configs/transition.yaml`` leave open. No field has a default."""

    optimizer: Mapping[str, Any]          # {"name": adamw | adam_l2 | sgd, constants of OPTIMIZERS[name]}
    batch_size: int                       # rows per step; a value >= the fitting rows is full batch
    max_epochs: int
    patience: int                         # epochs without improvement before early stopping
    monitor: str                          # the inner-validation value early stopping monitors
    init: str                             # weight initialisation
    gelu: str                             # exact (erf) or tanh approximation
    seeds: tuple[int, ...]                # the five seed values of every outer fold
    seed_combination: str
    grid_selection_metric: str
    refit_epochs: str                     # the epoch count of the outer refit from the inner best epochs
    loss_normalization: str               # observed count of the batch or of the fitting rows
    target_standardization: str
    precision_device: str
    pooled_mae: str                       # <cells|targets>_standardized_<study|patient> (original units refused)
    bool_error: str                       # Boolean error term: absolute |score - y| or brier (score - y)^2
    ridge_comparator: str                 # crossfit_t_k (implemented) | encoder_conditional_t_f (held)
    paired_ci: Mapping[str, Any]          # {"method", "scope"}

    def to_dict(self) -> dict[str, Any]:
        return {f.name: (list(getattr(self, f.name)) if f.name == "seeds" else
                         dict(getattr(self, f.name)) if isinstance(getattr(self, f.name), Mapping) else
                         getattr(self, f.name)) for f in fields(self)}


SETTINGS_KEYS = tuple(f.name for f in fields(NonlinearSettings))


def settings_from_mapping(raw: Mapping[str, Any] | None, cfg: NonlinearConfig, *,
                          source: str = "the settings") -> NonlinearSettings:
    """Validated settings; missing keys raise :class:`SettingsPending` naming every one, the known but unimplemented
    ridge comparator :class:`RidgeComparatorPending`, and any value of the wrong type or range ``ValueError`` (types are
    strict: a Boolean is a real ``bool``, an integer is never a ``bool`` or a float, and numbers are never strings;
    a wrong container or string type is a ``TypeError``), so a bad setting never reaches NumPy. The learning rates and weight decays are not settings (configuration grid)."""

    raw = dict(raw or {})
    missing = [k for k in SETTINGS_KEYS if raw.get(k) is None]
    if missing:
        raise SettingsPending(missing, source)
    require_ridge_comparator(raw["ridge_comparator"], source)
    for key in ("bool_error", "pooled_mae", *CHOICES):
        if not isinstance(raw[key], str):
            raise TypeError(f"{key} must be a string, not {type(raw[key]).__name__}")
    if raw["bool_error"] not in BOOL_ERRORS:
        raise ValueError(f"bool_error must be one of {BOOL_ERRORS}, not {raw['bool_error']!r}")
    opt = _optimizer(raw["optimizer"])
    for key, allowed in CHOICES.items():
        if raw[key] not in allowed:
            raise ValueError(f"{key} must be one of {allowed}, not {raw[key]!r}")
    for key, low in (("batch_size", 1), ("max_epochs", 1), ("patience", 0)):
        if not _is_int(raw[key]) or raw[key] < low:
            raise ValueError(f"{key} must be an integer >= {low}, not {raw[key]!r}")
    if not isinstance(raw["seeds"], (list, tuple)) or not all(_is_int(s) and s >= 0 for s in raw["seeds"]):
        raise ValueError("seeds must be a list of non-negative whole numbers (integers, never floats or booleans)")
    seeds = tuple(raw["seeds"])
    if len(seeds) != cfg.seeds_per_outer_fold or len(set(seeds)) != len(seeds):
        raise ValueError(f"seeds must hold {cfg.seeds_per_outer_fold} distinct values "
                         "(comparators.nonlinear.seeds_per_outer_fold)")
    m = POOLED_RE.match(raw["pooled_mae"])
    if not m:
        raise ValueError(f"pooled_mae must match {POOLED_RE.pattern}")
    if m.group(2) != "standardized":
        raise ValueError(f"pooled_mae {raw['pooled_mae']!r} averages targets in their original units: a mixed-unit "
                         "mean across targets is descriptive only (SPEC §9.6), so the criterion takes only the "
                         "standardized definitions")
    if not isinstance(raw["paired_ci"], Mapping):
        raise TypeError("paired_ci must be a mapping")
    ci = dict(raw["paired_ci"])
    if sorted(ci) != sorted(PAIRED_CI_KEYS) or ci["method"] != CI_METHOD:
        raise ValueError(f"paired_ci needs exactly method {CI_METHOD!r} and a scope (its error is bool_error's, as in "
                         "the pooled MAE)")
    if ci["scope"] in PAIRED_CI_UNDECIDED:
        raise ValueError(f"paired_ci scope {ci['scope']!r} is undecided: any of the five per-fold intervals excluding "
                         f"zero would count as degradation without multiplicity control; only {PAIRED_CI_SCOPES} is "
                         "accepted until it is decided")
    if ci["scope"] not in PAIRED_CI_SCOPES:
        raise ValueError(f"paired_ci scope must be one of {PAIRED_CI_SCOPES}, not {ci['scope']!r}")
    return NonlinearSettings(**{k: raw[k] for k in SETTINGS_KEYS} | {"optimizer": opt, "seeds": seeds,
                                                                     "paired_ci": ci})


def _is_int(x: Any) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def _is_real(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and bool(np.isfinite(x))


def _optimizer(value: Any) -> dict[str, Any]:
    """The optimizer mapping with exactly its constants: betas in [0, 1), ``eps`` > 0, momentum >= 0, a Boolean
    ``decay_biases``."""

    if not isinstance(value, Mapping):
        raise TypeError("optimizer must be a mapping")
    opt = dict(value)
    name = opt.get("name")
    if not isinstance(name, str) or name not in OPTIMIZERS or sorted(opt) != sorted(("name", *OPTIMIZERS[name])):
        raise ValueError(f"optimizer must name one of {sorted(OPTIMIZERS)} with exactly its constants: {OPTIMIZERS}")
    for key in ("beta1", "beta2"):
        if key in opt and not (_is_real(opt[key]) and 0.0 <= opt[key] < 1.0):
            raise ValueError(f"optimizer.{key} must be a number in [0, 1), not {opt[key]!r}")
    if "eps" in opt and not (_is_real(opt["eps"]) and opt["eps"] > 0):
        raise ValueError(f"optimizer.eps must be a number > 0, not {opt['eps']!r}")
    if "momentum" in opt and not (_is_real(opt["momentum"]) and opt["momentum"] >= 0):
        raise ValueError(f"optimizer.momentum must be a number >= 0, not {opt['momentum']!r}")
    if not isinstance(opt["decay_biases"], bool):
        raise TypeError(f"optimizer.decay_biases must be true or false, not {opt['decay_biases']!r}")
    return opt


def require_ridge_comparator(value: Any, source: str) -> None:
    """``crossfit_t_k`` passes; the known alternative ``encoder_conditional_t_f`` holds
    (:class:`RidgeComparatorPending`); any other value is a ``ValueError`` listing the valid values."""

    if isinstance(value, str) and value == RIDGE_IMPLEMENTED:
        return
    if isinstance(value, str) and value in RIDGE_COMPARATORS:
        raise RidgeComparatorPending(value, source)
    raise ValueError(f"ridge_comparator must be one of {RIDGE_COMPARATORS} (only {RIDGE_IMPLEMENTED!r} is "
                     f"implemented), not {value!r}")


# ------------------------------------------------------------------------------------------------ network maths
Params = list[tuple[np.ndarray, np.ndarray]]


def gelu(x: np.ndarray, form: str) -> np.ndarray:
    if form == "exact":
        return x * ndtr(x)
    c = np.sqrt(2.0 / np.pi)
    return 0.5 * x * (1.0 + np.tanh(c * (x + 0.044715 * x ** 3)))


def gelu_grad(x: np.ndarray, form: str) -> np.ndarray:
    if form == "exact":
        return ndtr(x) + x * np.exp(-0.5 * x * x) / np.sqrt(2.0 * np.pi)
    c = np.sqrt(2.0 / np.pi)
    t = np.tanh(c * (x + 0.044715 * x ** 3))
    return 0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * c * (1.0 + 3.0 * 0.044715 * x * x)


def init_params(sizes: Sequence[int], init: str, rng: np.random.Generator) -> Params:
    """Weights and biases of every layer, drawn layer by layer (weights, then biases)."""

    params = []
    for fan_in, fan_out in pairwise(sizes):
        if init == "he_normal":
            W, b = rng.normal(0.0, np.sqrt(2.0 / fan_in), (fan_in, fan_out)), np.zeros(fan_out)
        elif init == "xavier_uniform":
            a = np.sqrt(6.0 / (fan_in + fan_out))
            W, b = rng.uniform(-a, a, (fan_in, fan_out)), np.zeros(fan_out)
        elif init == "xavier_normal":
            W, b = rng.normal(0.0, np.sqrt(2.0 / (fan_in + fan_out)), (fan_in, fan_out)), np.zeros(fan_out)
        elif init == "torch_linear_default":
            a = 1.0 / np.sqrt(fan_in)
            W, b = rng.uniform(-a, a, (fan_in, fan_out)), rng.uniform(-a, a, fan_out)
        else:
            raise ValueError(f"unknown initialisation {init!r}")
        params.append((W, b))
    return params


def n_parameters(params: Params) -> int:
    return int(sum(W.size + b.size for W, b in params))


def forward(params: Params, X: np.ndarray, *, form: str,
            masks: Sequence[np.ndarray] | None = None) -> tuple[np.ndarray, list]:
    """Output layer pre-activations and the cache; ``masks`` are the inverted-dropout multipliers of each hidden layer
    (``None`` at evaluation)."""

    h, cache = np.asarray(X, dtype=np.float64), []
    for i, (W, b) in enumerate(params[:-1]):
        pre = h @ W + b
        m = None if masks is None else masks[i]
        out = gelu(pre, form) if m is None else gelu(pre, form) * m
        cache.append((h, pre, m))
        h = out
    W, b = params[-1]
    cache.append((h, None, None))
    return h @ W + b, cache


def backward(params: Params, cache: list, d_out: np.ndarray, *, form: str) -> Params:
    """Gradients of every weight and bias given the gradient of the output pre-activations."""

    grads: Params = [None] * len(params)  # type: ignore[list-item]
    h, _, _ = cache[-1]
    grads[-1] = (h.T @ d_out, d_out.sum(axis=0))
    dh = d_out @ params[-1][0].T
    for i in range(len(params) - 2, -1, -1):
        h_in, pre, m = cache[i]
        if m is not None:
            dh = dh * m
        dpre = dh * gelu_grad(pre, form)
        grads[i] = (h_in.T @ dpre, dpre.sum(axis=0))
        dh = dpre @ params[i][0].T
    return grads


def model_space(out: np.ndarray, is_bool: np.ndarray) -> np.ndarray:
    """Standardised values for continuous targets, ``sigmoid`` probabilities for Booleans."""

    return np.where(is_bool, expit(out), out)


def loss_weights(O: np.ndarray, mode: str, fit_counts: np.ndarray | None = None,
                 n_fit: int | None = None) -> np.ndarray:
    """Per-cell weights: each target's observed cells share weight one, and the targets are averaged.

    ``batch_observed_count`` normalises by the batch's observed count of each target; ``fitting_observed_count`` by
    the fitting rows' count, scaled by ``n_fit / batch rows`` so a full batch gives the same loss in both modes.
    """

    O = np.asarray(O, dtype=bool)
    if mode == "batch_observed_count":
        counts = O.sum(axis=0).astype(np.float64)
        scale = 1.0
    elif mode == "fitting_observed_count":
        counts = np.asarray(fit_counts, dtype=np.float64)
        scale = float(n_fit) / O.shape[0]
    else:
        raise ValueError(f"unknown loss normalisation {mode!r}")
    active = counts > 0
    n_targets = int(active.sum())
    if n_targets == 0:
        return np.zeros(O.shape)
    w = np.divide(1.0, counts, out=np.zeros_like(counts), where=active) * scale / n_targets
    return O * w


def masked_loss(out: np.ndarray, Y: np.ndarray, O: np.ndarray, is_bool: np.ndarray,
                weights: np.ndarray) -> tuple[float, np.ndarray]:
    """Weighted masked loss (squared error of standardised values, Brier of ``sigmoid`` for Booleans) and its gradient
    with respect to the output pre-activations; unobserved cells (whatever ``Y`` holds there) contribute nothing."""

    O = np.asarray(O, dtype=bool)
    S = model_space(out, is_bool)
    r = np.where(O, S - np.where(O, Y, 0.0), 0.0)
    loss = float(np.sum(weights * r * r))
    dS = 2.0 * weights * r
    return loss, np.where(is_bool, dS * S * (1.0 - S), dS)


class _Optimizer:
    """AdamW (decoupled decay), Adam with L2 decay or SGD with momentum and L2 decay, in place on the parameters."""

    def __init__(self, spec: Mapping[str, Any], lr: float, wd: float, params: Params):
        self.spec, self.lr, self.wd, self.t = dict(spec), float(lr), float(wd), 0
        self.state = [(np.zeros_like(W), np.zeros_like(b), np.zeros_like(W), np.zeros_like(b)) for W, b in params]

    def step(self, params: Params, grads: Params) -> None:
        name, lr, wd, self.t = self.spec["name"], self.lr, self.wd, self.t + 1
        for i, ((W, b), (gW, gb)) in enumerate(zip(params, grads, strict=True)):
            mW, mb, vW, vb = self.state[i]
            for p, g, m, v, is_bias in ((W, gW, mW, vW, False), (b, gb, mb, vb, True)):
                decay = wd if (not is_bias or self.spec["decay_biases"]) else 0.0
                if name == "sgd":
                    g = g + decay * p
                    m *= self.spec["momentum"]
                    m += g
                    p -= lr * m
                    continue
                if name == "adamw":
                    p *= 1.0 - lr * decay
                else:
                    g = g + decay * p
                b1, b2, eps = self.spec["beta1"], self.spec["beta2"], self.spec["eps"]
                m *= b1
                m += (1.0 - b1) * g
                v *= b2
                v += (1.0 - b2) * g * g
                m_hat = m / (1.0 - b1 ** self.t)
                v_hat = v / (1.0 - b2 ** self.t)
                p -= lr * m_hat / (np.sqrt(v_hat) + eps)


def dropout_masks(rng: np.random.Generator, rows: int, hidden: Sequence[int], p: float) -> list[np.ndarray] | None:
    """Inverted-dropout multipliers of each hidden layer: a unit is kept with probability ``1 - p`` and scaled by
    ``1 / (1 - p)`` (zero otherwise), so the expected activation is unchanged; ``None`` when ``p`` is 0."""

    if p <= 0:
        return None
    return [(rng.random((rows, h)) >= p) / (1.0 - p) for h in hidden]


def params_sha256(params: Params) -> str:
    """SHA-256 of every weight and bias in layer order (Float64 bytes): the identity of a trained mapper."""

    h = hashlib.sha256()
    for W, b in params:
        for arr in (W, b):
            h.update(f"{arr.shape}|".encode())
            h.update(np.ascontiguousarray(arr, dtype=np.float64).tobytes())
    return h.hexdigest()


@dataclass
class TrainedNet:
    params: Params
    epochs_run: int
    best_epoch: int
    best_value: float
    history: list[float]
    failed: bool = False                        # the monitored value never became finite: a failed fit (NE)
    rng_state: dict[str, Any] | None = field(default=None, repr=False)   # the generator's state before any draw


def train_network(Z: np.ndarray, Y: np.ndarray, O: np.ndarray, is_bool: np.ndarray, *, lr: float, wd: float,
                  seed: int, settings: NonlinearSettings, cfg: NonlinearConfig, epochs: int,
                  monitor: Callable[[Params], float] | None = None) -> TrainedNet:
    """One network from ``default_rng(seed)``; with ``monitor`` the best epoch's parameters are kept (early stopping;
    ``failed`` when the monitored value never became finite), without it exactly ``epochs`` epochs run. The result
    carries that generator's state before its first draw (``rng_state``)."""

    rng = np.random.default_rng(seed)
    Z = np.asarray(Z, dtype=np.float64)
    O = np.asarray(O, dtype=bool)
    rng_state = rng.bit_generator.state         # exposed: durable per-fit records check it against their identity
    params = init_params((Z.shape[1], *cfg.hidden, Y.shape[1]), settings.init, rng)
    opt = _Optimizer(settings.optimizer, lr, wd, params)
    n = Z.shape[0]
    bs = min(settings.batch_size, n)
    fit_counts = O.sum(axis=0)
    p = cfg.dropout
    best_value, best_epoch, best_params, since, history = np.inf, 0, None, 0, []
    epoch = 0
    for epoch in range(1, epochs + 1):
        order = rng.permutation(n)
        for start in range(0, n, bs):
            idx = order[start:start + bs]
            masks = dropout_masks(rng, idx.size, cfg.hidden, p)
            out, cache = forward(params, Z[idx], form=settings.gelu, masks=masks)
            w = loss_weights(O[idx], settings.loss_normalization, fit_counts, n)
            _, d_out = masked_loss(out, Y[idx], O[idx], is_bool, w)
            opt.step(params, backward(params, cache, d_out, form=settings.gelu))
        if monitor is None:
            continue
        value = float(monitor(params))
        history.append(value)
        if np.isfinite(value) and value < best_value:
            best_value, best_epoch, since = value, epoch, 0
            best_params = [(W.copy(), b.copy()) for W, b in params]
        else:
            since += 1
            if since >= settings.patience:
                break
    if monitor is None:
        return TrainedNet(params, epoch, epoch, float("nan"), history, rng_state=rng_state)
    if best_params is None:                     # never scored on the last epoch's parameters
        return TrainedNet(params, epoch, 0, float("nan"), history, failed=True, rng_state=rng_state)
    return TrainedNet(best_params, epoch, best_epoch, best_value, history, rng_state=rng_state)


FIT_ROLES = ("inner", "refit", "full")          # inner selection fit, outer-fold refit, full-train refit
FIT_KEY_FIELDS = ("role", "fold", "inner_fold", "grid_index", "learning_rate", "weight_decay", "seed", "epochs",
                  "early_stopping")
FitHook = Callable[[Mapping[str, Any], Mapping[str, Any], Callable[[], TrainedNet]], TrainedNet]


def fit_key(role: str, fold: int | None, inner_fold: int | None, grid_index: int, learning_rate: float,
            weight_decay: float, seed: int, epochs: int, early_stopping: bool) -> dict[str, Any]:
    """The identity of one network fit of a unit (:data:`FIT_KEY_FIELDS`; ``None`` where a field does not apply)."""

    return dict(zip(FIT_KEY_FIELDS, (role, fold, inner_fold, grid_index, learning_rate, weight_decay, seed, epochs,
                                     early_stopping), strict=True))


def _fit(hook: FitHook | None, key: Mapping[str, Any], arrays: Mapping[str, Any], *args: Any,
         **kwargs: Any) -> TrainedNet:
    """One network fit, :func:`train_network` ``(*args, **kwargs)``: run directly, or through ``hook`` (module
    docstring, durable per-fit resume), which returns either what that call produced or a verified record of the same
    fit."""

    def train() -> TrainedNet:
        return train_network(*args, **kwargs)

    return train() if hook is None else hook(key, arrays, train)


# ------------------------------------------------------------------------------------------------ errors and pooling
def to_original(S: np.ndarray, scaling: TargetScaling, is_bool: np.ndarray) -> np.ndarray:
    """B-space predictions: the inverse E3 transform for continuous targets, probabilities for Booleans."""

    out = scaling.inverse(np.where(is_bool, 0.0, S))
    return np.where(is_bool, S, out)


def _codes(groups: np.ndarray) -> tuple[np.ndarray, int]:
    keys, codes = np.unique(np.asarray(groups), return_inverse=True)
    return codes.astype(np.int64), int(keys.size)


def pooled_masked_mae(abs_err: np.ndarray, s: np.ndarray, groups: np.ndarray, definition: str) -> float:
    """Pooled masked MAE of one fold (``abs_err`` NaN outside the evaluated mask), per ``pooled_mae``."""

    m = POOLED_RE.match(definition)
    if not m:
        raise ValueError(f"unknown pooled_mae {definition!r}")
    average, scale, weighting = m.groups()
    E = np.asarray(abs_err, dtype=np.float64)
    if scale == "standardized":
        E = E / np.asarray(s, dtype=np.float64)
    ok = np.isfinite(E)
    if not ok.any():
        return float("nan")
    codes, n_pat = _codes(groups)
    if average == "cells":
        if weighting == "study":
            return float(E[ok].mean())
        rows = np.repeat(codes[:, None], E.shape[1], axis=1)
        pm, has = patient_means(E[ok], rows[ok], n_pat)
        return weighted_patient_mean(pm, has)
    per = []
    for j in range(E.shape[1]):
        if ok[:, j].any():
            per.append(float(E[ok[:, j], j].mean()) if weighting == "study" else
                       weighted_patient_mean(*patient_means(E[:, j], codes, n_pat)))
    return float(np.mean(per))


def cell_errors(pred: np.ndarray, B: np.ndarray, mask: np.ndarray, is_bool: np.ndarray,
                bool_error: str) -> np.ndarray:
    """Per-cell errors in original units on ``mask`` (NaN elsewhere; a non-finite prediction stays non-finite):
    absolute error for continuous targets and, for Booleans, ``|score - y|`` (``absolute``) or ``(score - y)^2``
    (``brier``). The one error of the pooled MAE, the inner pooled MAE, the core paired CI and the per-feature
    entries."""

    e = np.abs(np.asarray(pred, dtype=np.float64) - np.asarray(B, dtype=np.float64))
    if bool_error == "brier":
        e = np.where(is_bool, e * e, e)
    elif bool_error != "absolute":
        raise ValueError(f"unknown bool_error {bool_error!r}")
    return np.where(mask, e, np.nan)


def failed_folds(err_a: np.ndarray, err_b: np.ndarray, evaluated: np.ndarray, folds: np.ndarray) -> list[list[int]]:
    """Per target, the outer folds holding a non-finite error of either comparator on its evaluated mask."""

    bad = np.asarray(evaluated, dtype=bool) & ~(np.isfinite(err_a) & np.isfinite(err_b))
    return [sorted({int(k) for k in np.asarray(folds)[bad[:, j]]}) for j in range(bad.shape[1])]


def paired_interval(d: np.ndarray, groups: np.ndarray) -> tuple[Interval, np.ndarray]:
    """Patient-cluster percentile bootstrap of the patient-weighted mean of the paired differences ``d`` (NaN rows
    ignored), on the frozen draws of these rows' patients (:mod:`cxr_audit.eval.bootstrap`)."""

    draws = make_draws(groups)
    codes = draws.codes(groups)
    pm, has = patient_means(d, codes, draws.n_patients)

    def stat(counts):
        return weighted_patient_mean(pm, has, counts)

    return patient_cluster_bootstrap(stat, draws)


def _ne_interval(reason: str) -> dict[str, Any]:
    return {"estimate": None, "lower": None, "upper": None, "status": "NE", "reason": reason}


# ------------------------------------------------------------------------------------------------ the criterion
def evaluate_criterion(pooled_ridge: Sequence[float], pooled_nonlinear: Sequence[float],
                       core: Mapping[str, Mapping[str, Any]], cfg: NonlinearConfig) -> dict[str, Any]:
    """The frozen §9.4 criterion from each outer fold's pooled masked MAE of both comparators and the core-subset
    paired intervals (``status`` ``ok`` with ``lower``, or ``NE`` with a ``reason``).

    Documented readings (module docstring): an ``NE`` fold never meets, and ``folds_required`` meeting folds pass the
    fold part whatever the remaining folds are; a missing or ``NE`` core interval makes the core part ``NE``; ``False``
    dominates ``NE``."""

    if len(pooled_ridge) != cfg.n_outer or len(pooled_nonlinear) != cfg.n_outer:
        raise ValueError(f"the criterion needs one pooled value per outer fold ({cfg.n_outer})")
    folds, reasons = [], []
    for k, (r, n) in enumerate(zip(pooled_ridge, pooled_nonlinear, strict=True)):
        r = float("nan") if r is None else float(r)
        n = float("nan") if n is None else float(n)
        rel = (r - n) / r if np.isfinite(r) and np.isfinite(n) and r > 0 else float("nan")
        meets = None if not np.isfinite(rel) else bool(rel >= cfg.relative_min)
        folds.append({"fold": k, "pooled_ridge": r, "pooled_nonlinear": n, "relative_reduction": rel, "meets": meets})
    n_meet = sum(f["meets"] is True for f in folds)
    n_ne = sum(f["meets"] is None for f in folds)
    if n_meet >= cfg.folds_required:
        fold_part: bool | str = True
    elif n_meet + n_ne < cfg.folds_required:
        fold_part = False
        reasons.append(f"only {n_meet} of {cfg.n_outer} outer folds reach a {cfg.relative_min:.0%} relative reduction "
                       f"({cfg.folds_required} required)")
    else:
        fold_part = "NE"
        reasons.append(f"{n_meet} folds meet and {n_ne} are NE; {cfg.folds_required} are required")
    core_out: dict[str, dict[str, Any]] = {}
    for name in cfg.core_subset:
        iv = dict(core.get(name) or _ne_interval("core_target_not_evaluated"))
        if iv.get("status") == "ok" and iv.get("lower") is not None:
            iv["degrades"] = bool(iv["lower"] > 0.0)
        else:
            iv["degrades"] = None
        core_out[name] = iv
    degraded = [n for n, iv in core_out.items() if iv["degrades"] is True]
    core_ne = [n for n, iv in core_out.items() if iv["degrades"] is None]
    if degraded:
        core_part: bool | str = False
        reasons.append(f"core target(s) degrade with a paired CI excluding zero: {', '.join(degraded)}")
    elif core_ne:
        core_part = "NE"
        reasons.append(f"core target(s) NE: {', '.join(core_ne)}")
    else:
        core_part = True
    if fold_part is False or core_part is False:
        better: bool | str = False
    elif fold_part == "NE" or core_part == "NE":
        better = "NE"
    else:
        better = True
    h4 = "NE" if better == "NE" else ("not_accepted" if better is True else "accepted")
    # the disclosure rule (record 2.7): with the fold part passing, one degrading core target alone keeps H4 accepted
    single = degraded[0] if fold_part is True and len(degraded) == 1 else None
    return {"folds": folds, "n_folds_meeting": n_meet, "n_folds_ne": n_ne, "folds_required": cfg.folds_required,
            "relative_min": cfg.relative_min, "folds_part": fold_part, "core": core_out, "core_part": core_part,
            "better": better, "reasons": reasons, "h4_decision": h4,
            "verdict_rests_on_single_target_guard": single is not None, "single_guard_target": single,
            "executed_pipeline_stays_affine": cfg.executed_pipeline_stays_affine}


# ------------------------------------------------------------------------------------------------ the comparison
def coordinates_sha256(coords: Coordinates) -> str:
    h = hashlib.sha256()
    h.update(f"{coords.k_raw}|{coords.rank}|".encode())
    for arr in (coords.keep.astype(np.int64), coords.mu, coords.sd, coords.V):
        h.update(np.ascontiguousarray(arr).tobytes())
    return h.hexdigest()


def _same_array(x: Any, y: Any) -> bool:
    """Exact identity of two Float64 arrays: the same shape, NaN, +inf and -inf in exactly the same cells, then the
    same finite values (IEEE ``==``, so ``-0.0`` equals ``0.0``; no tolerance). Missingness never becomes a number."""

    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if x.shape != y.shape:
        return False
    for mask in (np.isnan, np.isposinf, np.isneginf):
        if not np.array_equal(mask(x), mask(y)):
            return False
    finite = np.isfinite(x)                                 # the same cells in y, as every non-finite mask agrees
    return bool(np.array_equal(x[finite], y[finite]))


def scaling_differences(a: TargetScaling, b: TargetScaling) -> list[str]:
    """The fields in which the target scaling ``a`` differs from ``b``, in the order ``kinds``, ``transforms``,
    ``mu``, ``s``, ``constant``: exact identity (:func:`_same_array` for ``mu`` and ``s``; no tolerance), so a kind,
    transform or standardisation that changes how a prediction is inverted or scored is never accepted silently."""

    out = []
    if tuple(a.kinds) != tuple(b.kinds):
        out.append("kinds")
    if tuple(a.transforms) != tuple(b.transforms):
        out.append("transforms")
    for name in ("mu", "s"):
        if not _same_array(getattr(a, name), getattr(b, name)):
            out.append(name)
    ca, cb = np.asarray(a.constant), np.asarray(b.constant)
    if ca.dtype != bool or cb.dtype != bool or not np.array_equal(ca, cb):
        out.append("constant")
    return out


def _same_transition(a: Transition, b: Transition) -> bool:
    """Whether the S12 transition ``a`` is the refit ``b``: the same coordinates, target scaling, weights, intercepts
    and lambdas (:func:`_same_array`), kept columns, kinds, transforms, constant flags and excluded targets.

    "Same" is exact identity, not closeness within a tolerance: the refit is S12's own deterministic Float64 CPU call
    on the same rows, ``T_k`` is stored losslessly (``.npz``), and no tolerance for this check is fixed anywhere (an
    absolute one would not be scale-free across coordinates, weights and lambdas). A refit that differs in any value
    (for instance under another NumPy or BLAS build) is therefore refused, never accepted silently."""

    ca, cb, sa, sb = a.coords, b.coords, a.scaling, b.scaling
    same = _same_array
    return (ca.k_raw == cb.k_raw and np.array_equal(ca.keep, cb.keep) and same(ca.mu, cb.mu) and same(ca.sd, cb.sd)
            and same(ca.V, cb.V) and sa.kinds == sb.kinds and sa.transforms == sb.transforms and same(sa.mu, sb.mu)
            and same(sa.s, sb.s) and np.array_equal(sa.constant, sb.constant) and same(a.W, b.W)
            and same(a.c, b.c) and same(a.lam, b.lam) and a.excluded_targets == b.excluded_targets)


@dataclass
class FoldResult:
    fold: int
    fit_rows: np.ndarray
    heldout_rows: np.ndarray
    inner_labels: np.ndarray
    inner_salt: str
    coordinates_sha256: str
    coordinates: dict[str, Any]
    fitted: np.ndarray
    inner_scores: np.ndarray                    # n_grid x n_inner
    best_epochs: np.ndarray                     # n_grid x n_inner x n_seeds
    selected: int                               # -1: no grid point finite in every inner fold (fold NE)
    refit_epochs: list[int | None]
    refit_sha256: list[str | None]              # per seed, the trained outer mapper's parameters
    pooled_ridge: float
    pooled_nonlinear: float
    per_target: dict[str, dict[str, Any]]
    parameters: dict[str, int]
    runtime_seconds: dict[str, float]           # wall clock of the ridge fit and the fit loop (with a fit hook, of
                                                # this call only: a resumed unit's RQ2 runtime is NE, not this)
    pooled_ensemble: float                     # the descriptive 5-network ensemble (never deciding)
    cap_hits: dict[str, Any]                    # inner fits whose best epoch equals max_epochs


@dataclass
class Comparison:
    names: tuple[str, ...]
    kinds: tuple[str, ...]
    grid: list[tuple[float, float]]
    folds: dict[int, FoldResult]
    evaluated: np.ndarray                       # n x l evaluated mask (observed and fitted by the row's T_k)
    err_ridge: np.ndarray                       # n x l cell errors (original units, bool_error) on the mask, else NaN
    err_nonlinear: np.ndarray                   # the deciding errors (seed_combination)
    pred_nonlinear: np.ndarray                  # n x l seed-mean B-space prediction (NaN outside fitted targets)
    failed_folds: dict[str, list[int]]          # per target, the folds with a non-finite error on its mask
    criterion: dict[str, Any]
    per_feature: dict[str, dict[str, Any]]
    settings: NonlinearSettings
    pred_seeds: np.ndarray                      # n_seeds x n x l per-seed B-space predictions of the outer refits
    err_ensemble: np.ndarray                    # n x l errors of pred_nonlinear, the ensemble (descriptive)
    ensemble: dict[str, Any]                    # its fold and core quantities beside the verdict (descriptive)


def _inner_score(S_seeds: list[np.ndarray], B_va: np.ndarray, Y_va: np.ndarray, O_va: np.ndarray,
                 scaling: TargetScaling, groups_va: np.ndarray, is_bool: np.ndarray, metric: str,
                 settings: NonlinearSettings) -> float:
    """One inner fold's score of one grid point over the seeds (``grid_selection_metric`` / ``monitor``)."""

    combine_first = settings.seed_combination == "mean_prediction"
    if metric == "inner_loss":
        w = loss_weights(O_va, "batch_observed_count")

        def loss(S):
            r = np.where(O_va, S - np.where(O_va, Y_va, 0.0), 0.0)
            return float(np.sum(w * r * r))

        if combine_first:
            return loss(np.mean(S_seeds, axis=0))
        return float(np.mean([loss(S) for S in S_seeds]))
    preds = [to_original(S, scaling, is_bool) for S in S_seeds]
    if combine_first:
        E = cell_errors(np.mean(preds, axis=0), B_va, O_va, is_bool, settings.bool_error)
    else:
        E = np.mean([cell_errors(P, B_va, O_va, is_bool, settings.bool_error) for P in preds], axis=0)
    if (O_va & ~np.isfinite(E)).any():
        return float("nan")
    return pooled_masked_mae(E, scaling.s, groups_va, settings.pooled_mae)


def select_grid_point(scores: np.ndarray) -> tuple[int, np.ndarray]:
    """The selected grid index (``-1`` if none) and the mean inner score of every grid point. A grid point with a
    non-finite score in any inner fold is not selectable (its mean is NaN; an NE inner fold is never dropped); exact
    ties go to the earlier grid point."""

    scores = np.asarray(scores, dtype=np.float64)
    selectable = np.isfinite(scores).all(axis=1)
    mean = np.full(scores.shape[0], np.nan)
    mean[selectable] = scores[selectable].mean(axis=1)
    return (int(np.nanargmin(mean)) if selectable.any() else -1), mean


def _refit_epochs(best: np.ndarray, rule: str) -> int | None:
    """The refit epoch count of one seed from its best inner epochs (rounded half up, at least 1); ``None`` when any
    inner fold has no best epoch (a failed fit is never dropped)."""

    best = np.asarray(best, dtype=np.float64)
    if best.size == 0 or not (np.isfinite(best) & (best > 0)).all():
        return None
    x = float(np.mean(best) if rule == "mean_inner_best_epoch" else np.median(best))
    return max(1, int(np.floor(x + 0.5)))


def compare_nonlinear(A_cf: Mapping[int, np.ndarray], B: np.ndarray, M: np.ndarray, groups: np.ndarray,
                      folds: np.ndarray, kinds: Sequence[str], *, settings: NonlinearSettings,
                      cfg: NonlinearConfig | None = None, transforms: Sequence[str] | None = None,
                      names: Sequence[str] | None = None, ridge_crossfit: Mapping[int, Transition] | None = None,
                      min_observed: int = MIN_OBSERVED, fit: FitHook | None = None) -> Comparison:
    """The §9.4 comparison on the train rows of one cell and seed (inputs as :func:`ridge.fit_transitions`).

    Ridge ``T_k`` is refitted with S12's call; ``ridge_crossfit`` (the S12 transitions) must equal it, so the mapper is
    paired with the executed ridge on identical rows, coordinates, scaling and masks (``ridge_comparator`` must be
    ``crossfit_t_k``). A failed prediction is ``NE`` wherever it lands (module docstring), never dropped. Every network
    fit goes through ``fit`` when given (durable per-fit resume, module docstring).
    """

    cfg = cfg or load_config()
    if settings.precision_device != "float64_cpu" or settings.target_standardization != "ridge_e3_fold_local":
        raise ValueError("this implementation runs Float64 on the CPU with ridge's fold-local E3 scaling only")
    require_ridge_comparator(settings.ridge_comparator, "the settings")
    if settings.paired_ci.get("scope") not in PAIRED_CI_SCOPES:
        raise ValueError(f"paired_ci scope must be one of {PAIRED_CI_SCOPES} (per_fold is undecided)")
    B = np.asarray(B, dtype=np.float64)
    obs = np.asarray(M, dtype=bool) & np.isfinite(B)
    groups, folds, kinds = np.asarray(groups), np.asarray(folds), tuple(kinds)
    n, l = B.shape
    names = tuple(names) if names is not None else tuple(f"target_{j}" for j in range(l))
    is_bool = np.array([k == "bool" for k in kinds])
    fold_ids = sorted(np.unique(folds).tolist())
    if fold_ids != list(range(cfg.n_outer)) or sorted(A_cf) != fold_ids:
        raise ValueError(f"outer folds {fold_ids} and latents {sorted(A_cf)} must be 0..{cfg.n_outer - 1}")
    for g in np.unique(groups):
        if np.unique(folds[groups == g]).size != 1:
            raise ValueError(f"patient {g!r} spans outer folds; the fold manifest must be patient-grouped")
    grid = cfg.grid
    bool_error = settings.bool_error
    err_r, err_n, pred_n = np.full((n, l), np.nan), np.full((n, l), np.nan), np.full((n, l), np.nan)
    err_e, pred_s = np.full((n, l), np.nan), np.full((len(settings.seeds), n, l), np.nan)
    evaluated = np.zeros((n, l), dtype=bool)
    results: dict[int, FoldResult] = {}
    for k in fold_ids:
        A_k = np.asarray(A_cf[k], dtype=np.float64)
        rows, held = np.flatnonzero(folds != k), np.flatnonzero(folds == k)
        salt = f"cf{k}|inner"
        t0 = time.perf_counter()
        t_k = fit_transition(A_k[rows], B[rows], M[rows], groups[rows], kinds, transforms=transforms, salt=salt,
                             n_inner=cfg.n_inner, min_observed=min_observed)
        ridge_seconds = time.perf_counter() - t0
        if ridge_crossfit is not None and not _same_transition(ridge_crossfit[k], t_k):
            raise ValueError(f"the S12 transition T_{k} was not fitted on fold {k}'s training rows and masks")
        fitted = t_k.fitted
        inner = inner_fold_labels(groups[rows], cfg.n_inner, salt)
        n_g, n_s = len(grid), len(settings.seeds)
        scores = np.full((n_g, cfg.n_inner), np.nan)
        best = np.full((n_g, cfg.n_inner, n_s), np.nan)
        t0 = time.perf_counter()
        for q in range(cfg.n_inner):
            tr, va = rows[inner != q], rows[inner == q]
            c_q = fit_coordinates(A_k[tr])
            s_q = fit_target_scaling(B[tr], obs[tr], kinds, transforms)
            use = fitted & (obs[tr].sum(axis=0) >= min_observed) & ~s_q.constant
            Z_tr, Z_va = apply_coordinates(c_q, A_k[tr]), apply_coordinates(c_q, A_k[va])
            Y_tr, Y_va = s_q.forward(B[tr]), s_q.forward(B[va])
            O_tr, O_va = obs[tr] & use, obs[va] & use
            if not O_va.any():
                continue

            def monitor(params, Z_va=Z_va, B_va=B[va], Y_va=Y_va, O_va=O_va, s_q=s_q, g_va=groups[va]):
                S = model_space(forward(params, Z_va, form=settings.gelu)[0], is_bool)
                return _inner_score([S], B_va, Y_va, O_va, s_q, g_va, is_bool, settings.monitor, settings)

            # what an inner fit trains on and what its early stopping reads (the identity of a durable fit record)
            inner_arrays = {"Z": Z_tr, "Y": Y_tr, "O": O_tr, "is_bool": is_bool, "Z_va": Z_va, "Y_va": Y_va,
                            "O_va": O_va, "B_va": B[va], "groups_va": groups[va], "scaling_mu": s_q.mu,
                            "scaling_s": s_q.s}
            for gi, (lr, wd) in enumerate(grid):
                S_seeds = []
                for si, sd in enumerate(settings.seeds):
                    net = _fit(fit, fit_key("inner", k, q, gi, lr, wd, sd, settings.max_epochs, True), inner_arrays,
                               Z_tr, Y_tr, O_tr, is_bool, lr=lr, wd=wd, seed=sd, settings=settings, cfg=cfg,
                               epochs=settings.max_epochs, monitor=monitor)
                    if net.failed:                          # a failed fit predicts NaN (NE), never last-epoch values
                        S_seeds.append(np.full((va.size, l), np.nan))
                        continue
                    best[gi, q, si] = net.best_epoch
                    S_seeds.append(model_space(forward(net.params, Z_va, form=settings.gelu)[0], is_bool))
                scores[gi, q] = _inner_score(S_seeds, B[va], Y_va, O_va, s_q, groups[va], is_bool,
                                             settings.grid_selection_metric, settings)
        selected, _ = select_grid_point(scores)
        # outer refit on exactly T_k's rows, coordinates, scaling and fitted targets
        Z = apply_coordinates(t_k.coords, A_k[rows])
        Y = t_k.scaling.forward(B[rows])
        O = obs[rows] & fitted
        Z_ho = apply_coordinates(t_k.coords, A_k[held])
        mask = obs[held] & fitted
        preds, refit, refit_sha = [], [], []
        for si, sd in enumerate(settings.seeds):
            e = _refit_epochs(best[selected, :, si], settings.refit_epochs) if selected >= 0 else None
            refit.append(e)
            if e is None:
                preds.append(np.full((held.size, l), np.nan))
                refit_sha.append(None)
                continue
            lr, wd = grid[selected]
            net = _fit(fit, fit_key("refit", k, None, selected, lr, wd, sd, e, False),
                       {"Z": Z, "Y": Y, "O": O, "is_bool": is_bool},
                       Z, Y, O, is_bool, lr=lr, wd=wd, seed=sd, settings=settings, cfg=cfg, epochs=e)
            refit_sha.append(params_sha256(net.params))
            P = to_original(model_space(forward(net.params, Z_ho, form=settings.gelu)[0], is_bool), t_k.scaling,
                            is_bool)
            preds.append(np.where(fitted, P, np.nan))
        nl_seconds = time.perf_counter() - t0
        ridge_pred = t_k.predict_scores(A_k[held])
        P_mean = ensemble_prediction(preds)
        e_ens = cell_errors(P_mean, B[held], mask, is_bool, bool_error)       # the ensemble, scored always
        if settings.seed_combination == "mean_prediction":
            e_n = e_ens
        else:
            e_n = np.mean([cell_errors(P, B[held], mask, is_bool, bool_error) for P in preds], axis=0)
        e_r = cell_errors(ridge_pred, B[held], mask, is_bool, bool_error)
        err_r[held], err_n[held], pred_n[held], evaluated[held] = e_r, e_n, P_mean, mask
        err_e[held], pred_s[:, held] = e_ens, np.asarray(preds)

        def pooled(a, s=t_k.scaling.s, g=groups[held], mask=mask):
            if (mask & ~np.isfinite(a)).any():
                return float("nan")                       # a failed prediction is NE, never dropped
            return pooled_masked_mae(a, s, g, settings.pooled_mae)

        per_target = {}
        for j, name in enumerate(names):
            o = mask[:, j]
            ok = bool(o.any()) and bool(np.isfinite(e_r[o, j]).all() and np.isfinite(e_n[o, j]).all())
            per_target[name] = {"fitted": bool(fitted[j]), "n_observed": int(o.sum()), "error": bool_error,
                                "mean_error_ridge": float(e_r[o, j].mean()) if ok else None,
                                "mean_error_nonlinear": float(e_n[o, j].mean()) if ok else None,
                                "status": "OK" if ok else "NE",
                                "reason": "" if ok else ("no_evaluated_cells" if not o.any() else
                                                         "non_finite_prediction_on_the_evaluated_mask")}
        r_params = int(np.isfinite(t_k.W).sum() + np.isfinite(t_k.c).sum())
        nl_params = n_parameters(init_params((t_k.coords.rank, *cfg.hidden, l), "he_normal",
                                             np.random.default_rng(0)))
        results[k] = FoldResult(
            fold=k, fit_rows=rows, heldout_rows=held, inner_labels=inner, inner_salt=salt,
            coordinates_sha256=coordinates_sha256(t_k.coords), coordinates=t_k.coords.to_dict(), fitted=fitted,
            inner_scores=scores, best_epochs=best, selected=selected, refit_epochs=refit, refit_sha256=refit_sha,
            pooled_ridge=pooled(e_r), pooled_nonlinear=pooled(e_n), per_target=per_target,
            parameters={"ridge": r_params, "nonlinear": nl_params},
            runtime_seconds={"ridge": ridge_seconds, "nonlinear": nl_seconds}, pooled_ensemble=pooled(e_ens),
            cap_hits=cap_hits(best, refit, settings.max_epochs))
    fitted_all = np.all([results[k].fitted for k in fold_ids], axis=0)
    failed = dict(zip(names, failed_folds(err_r, err_n, evaluated, folds), strict=True))
    pooled_r = [results[k].pooled_ridge for k in fold_ids]
    criterion = evaluate_criterion(pooled_r, [results[k].pooled_nonlinear for k in fold_ids],
                                   _core_intervals(err_n, err_r, failed, fitted_all, names, groups, cfg), cfg)
    failed_e = dict(zip(names, failed_folds(err_r, err_e, evaluated, folds), strict=True))
    ensemble = ensemble_summary(evaluate_criterion(
        pooled_r, [results[k].pooled_ensemble for k in fold_ids],
        _core_intervals(err_e, err_r, failed_e, fitted_all, names, groups, cfg), cfg))
    per_feature = {}
    for j, name in enumerate(names):
        per_feature[name] = _per_feature(err_r[:, j], err_n[:, j], evaluated[:, j], groups, bool(fitted_all[j]),
                                         failed[name], bool_error)
    return Comparison(names=names, kinds=kinds, grid=grid, folds=results, evaluated=evaluated, err_ridge=err_r,
                      err_nonlinear=err_n, pred_nonlinear=pred_n, failed_folds=failed, criterion=criterion,
                      per_feature=per_feature, settings=settings, pred_seeds=pred_s, err_ensemble=err_e,
                      ensemble=ensemble)


def ensemble_prediction(preds: Sequence[np.ndarray]) -> np.ndarray:
    """The five seed networks' mean B-space prediction (``B_hat^ens``); a failed seed's NaN propagates, never
    dropped."""

    return np.mean(np.asarray(preds, dtype=np.float64), axis=0)


def cap_hits(best: np.ndarray, refit: Sequence[int | None], max_epochs: int) -> dict[str, Any]:
    """The inner fits of one outer fold whose best epoch equals ``max_epochs`` (record 2.3), as ``[grid, inner, seed]``
    indices, with their count over the fits that have a best epoch, and the seeds whose refit ran ``max_epochs``."""

    best = np.asarray(best, dtype=np.float64)
    hit = np.isfinite(best) & (best == max_epochs)
    return {"max_epochs": int(max_epochs), "n_fits": int(np.isfinite(best).sum()), "n_hits": int(hit.sum()),
            "fits": [[int(g), int(q), int(s)] for g, q, s in np.argwhere(hit)],
            "refit_seeds_at_cap": [si for si, e in enumerate(refit) if e == max_epochs]}


def ensemble_summary(crit: Mapping[str, Any]) -> dict[str, Any]:
    """The ensemble's fold and core quantities from :func:`evaluate_criterion` on its pooled values and core intervals,
    labelled descriptive: no family, no p-value, and the verdict it would give only under ``verdict_if_it_decided``."""

    folds = [{"fold": f["fold"], "pooled_ridge": f["pooled_ridge"], "pooled_ensemble": f["pooled_nonlinear"],
              "relative_reduction": f["relative_reduction"], "meets": f["meets"]} for f in crit["folds"]]
    return {"exposure": "descriptive", "decides": False, "family": None, "p_value": None,
            "definition": ENSEMBLE_DEFINITION, "folds": folds, "n_folds_meeting": crit["n_folds_meeting"],
            "n_folds_ne": crit["n_folds_ne"], "folds_part": crit["folds_part"], "core": crit["core"],
            "core_part": crit["core_part"], "reasons": crit["reasons"],
            "verdict_if_it_decided": {"better": crit["better"], "h4_decision": crit["h4_decision"]}}


def _core_intervals(err_n: np.ndarray, err_r: np.ndarray, failed: Mapping[str, Sequence[int]], fitted_all: np.ndarray,
                    names: Sequence[str], groups: np.ndarray, cfg: NonlinearConfig) -> dict[str, dict[str, Any]]:
    """The core-subset paired intervals of ``err_n`` against ``err_r`` under the core NE rules (module docstring)."""

    core: dict[str, dict[str, Any]] = {}
    for name in cfg.core_subset:
        if name not in names:
            core[name] = _ne_interval("core_target_not_a_transition_target")
            continue
        j = list(names).index(name)
        if not fitted_all[j]:
            core[name] = _ne_interval("core_target_not_fitted_in_every_outer_fold")
        elif failed[name]:
            core[name] = _ne_interval(_failed_reason(failed[name]))
        else:
            core[name] = _core_interval(err_n[:, j] - err_r[:, j], groups)
    return core


def _failed_reason(folds_: Sequence[int]) -> str:
    return ("non_finite_prediction_in_outer_fold(s) " + ", ".join(str(k) for k in folds_) +
            " on the evaluated mask (a failed prediction is NE, never dropped)")


def _core_interval(d: np.ndarray, groups: np.ndarray) -> dict[str, Any]:
    """The ``pooled_oof`` paired interval of one core target over every train row's out-of-fold pair (the only
    accepted scope; ``per_fold`` is undecided)."""

    iv, _ = paired_interval(d, groups)
    return {**iv.to_dict(), "scope": "pooled_oof"}


def _per_feature(e_r: np.ndarray, e_n: np.ndarray, evaluated: np.ndarray, groups: np.ndarray, fitted: bool,
                 failed: Sequence[int], bool_error: str) -> dict[str, Any]:
    """One per-feature comparison (candidate F2, descriptive): patient-weighted mean error of both comparators on
    every train row's out-of-fold pair and the paired difference (nonlinear minus ridge) with its interval; no
    p-value. ``NE`` when the target is unfitted in any fold or has a failed prediction in any fold (named)."""

    o = np.asarray(evaluated, dtype=bool)
    out: dict[str, Any] = {"error": bool_error, "statistic": "patient_weighted_mean_error_nonlinear_minus_ridge",
                           "rows": int(o.sum()), "patients": int(np.unique(groups[o]).size)}
    none = {"value": None, "ridge": None, "nonlinear": None, "interval": None}
    if not fitted:
        return {**out, **none, "status": "NE", "reason": "target_not_fitted_in_every_outer_fold"}
    if failed:
        return {**out, **none, "status": "NE", "reason": _failed_reason(failed)}
    if not o.any():
        return {**out, **none, "status": "NE", "reason": "no_observed_out_of_fold_rows"}
    codes, n_pat = _codes(groups)
    ridge = weighted_patient_mean(*patient_means(np.where(o, e_r, np.nan), codes, n_pat))
    nonlin = weighted_patient_mean(*patient_means(np.where(o, e_n, np.nan), codes, n_pat))
    iv, _ = paired_interval(np.where(o, e_n - e_r, np.nan), groups)
    ok = iv.status == "ok"
    return {**out, "status": "OK" if ok else "NE", "reason": "" if ok else iv.reason,
            "value": iv.estimate if ok else None, "ridge": ridge, "nonlinear": nonlin, "interval": iv.to_dict()}


# ------------------------------------------------------------------- the full-train mapper (PI decision Q17)
class FullTrainRuleMissing(ValueError):
    """The overlay records no ``full_train`` rule, so the full-train mapper cannot be fitted."""


@dataclass
class FullTrainMapper:
    """The frozen full-train mapper of one unit (module docstring, PI decision Q17)."""

    status: str                                 # OK, or NE (no network fitted)
    reason: str
    names: tuple[str, ...]
    kinds: tuple[str, ...]
    grid: list[tuple[float, float]]
    fold_scores: np.ndarray                     # n_grid x n_outer: each outer fold's mean inner selection score (NaN
                                                # unless finite in every inner fold)
    outer_scores: np.ndarray                    # n_grid: their mean over the outer folds (NaN unless selectable)
    selected: int                               # -1: no grid point is selectable (NE)
    best_epochs: np.ndarray                     # n_outer x n_inner x n_seeds best inner epochs at the selected point
    refit_epochs: list[int | None]              # per seed
    params: list[Params]                        # one network per seed when OK, none when NE
    coords: Coordinates                         # S12's full-train T: coordinates, scaling and fitted targets
    scaling: TargetScaling
    fitted: np.ndarray
    train_mean: np.ndarray                      # each target's observed training mean (the mean baseline, (a))
    n_train_rows: int
    settings: NonlinearSettings
    hidden: tuple[int, ...]
    runtime_seconds: float = 0.0                # wall clock of the five fits (not reproducible byte for byte; with a
                                                # fit hook, of this call only: a resumed unit's RQ2 runtime is NE)

    @property
    def network_sha256(self) -> list[str]:
        return [params_sha256(p) for p in self.params]


def full_train_selection(inner_scores: Sequence[np.ndarray], best_epochs: Sequence[np.ndarray], refit_rule: str
                         ) -> tuple[int, np.ndarray, np.ndarray, np.ndarray, list[int | None]]:
    """The full-train grid point and refit epochs from the outer folds' own inner fits (:data:`FULL_TRAIN_RULE`):
    ``(selected, fold_scores, outer_scores, best_epochs at the selected point, refit_epochs per seed)``.

    ``inner_scores[k]`` (n_grid x n_inner) and ``best_epochs[k]`` (n_grid x n_inner x n_seeds) are outer fold k's, as
    the per-fold selection stores them (the seeds already combined in each score). Each fold's mean inner score is
    NaN unless finite in every inner fold (:func:`select_grid_point`); :func:`select_grid_point` then picks the point
    with the lowest mean of those over the outer folds, selectable only when finite in every outer fold, exact ties
    to the earlier grid point. Each seed's refit epochs are the ``refit_rule`` statistic of its best inner epochs at
    that point over every outer-by-inner fit (:func:`_refit_epochs`: ``None`` when one is missing)."""

    fold_scores = np.column_stack([select_grid_point(s)[1] for s in inner_scores])
    selected, outer = select_grid_point(fold_scores)
    shape = np.asarray(best_epochs[0]).shape
    if selected < 0:
        return selected, fold_scores, outer, np.full((len(best_epochs), *shape[1:]), np.nan), [None] * shape[2]
    best = np.stack([np.asarray(b, dtype=np.float64)[selected] for b in best_epochs])
    return selected, fold_scores, outer, best, [_refit_epochs(best[:, :, s].ravel(), refit_rule)
                                                for s in range(shape[2])]


def fit_full_train_mapper(comp: Comparison, A_full: np.ndarray, B: np.ndarray, M: np.ndarray, groups: np.ndarray,
                          kinds: Sequence[str], *, cfg: NonlinearConfig, transforms: Sequence[str] | None = None,
                          ridge_full: Transition | None = None, min_observed: int = MIN_OBSERVED,
                          fit: FitHook | None = None) -> FullTrainMapper:
    """The full-train mapper of one unit on all of its train rows (the comparison's rows; ``A_full`` the full-train
    encoder's latents): S12's full-train ``T`` is refitted with S12's call and, given the stored ``ridge_full``,
    refused unless identical (:func:`_same_transition`); the grid point and refit epochs come from ``comp``'s inner
    fits (:func:`full_train_selection`) and exactly one network per seed is trained, with no new inner
    cross-validation, each through ``fit`` when given (module docstring). An ``NE`` mapper trains nothing."""

    if cfg.full_train != FULL_TRAIN_RULE:
        raise FullTrainRuleMissing(f"{cfg.overlay['path']} records no {FULL_TRAIN_BLOCK} rule {FULL_TRAIN_RULE} (PI "
                                   f"decision Q17), so no full-train mapper is fitted")
    settings, kinds = comp.settings, tuple(kinds)
    B = np.asarray(B, dtype=np.float64)
    obs = np.asarray(M, dtype=bool) & np.isfinite(B)
    A_full = np.asarray(A_full, dtype=np.float64)
    if kinds != comp.kinds or B.shape != comp.err_ridge.shape or A_full.shape[0] != B.shape[0]:
        raise ValueError("the full-train mapper needs the comparison's own train rows and targets")
    t = fit_transition(A_full, B, M, np.asarray(groups), kinds, transforms=transforms, salt="full|inner",
                       n_inner=cfg.n_inner, min_observed=min_observed)
    if ridge_full is not None and not _same_transition(ridge_full, t):
        raise ValueError("the S12 full-train transition T was not fitted on these train rows and masks")
    folds = [comp.folds[k] for k in sorted(comp.folds)]
    selected, fold_scores, outer, best, refit = full_train_selection(
        [f.inner_scores for f in folds], [f.best_epochs for f in folds], settings.refit_epochs)
    train_mean = np.array([B[obs[:, j], j].mean() if obs[:, j].any() else np.nan for j in range(B.shape[1])])
    reason, params = "", []
    if selected < 0:
        reason = "no_grid_point_finite_in_every_inner_fold_of_every_outer_fold"
    elif any(e is None for e in refit):
        missing = [s for s, e in zip(settings.seeds, refit, strict=True) if e is None]
        reason = f"seed(s) {missing} lack a best inner epoch at the selected grid point in an outer-by-inner fit"
    t0 = time.perf_counter()
    if not reason:
        lr, wd = comp.grid[selected]
        is_bool = np.array([k == "bool" for k in kinds])
        Z, Y, O = apply_coordinates(t.coords, A_full), t.scaling.forward(B), obs & t.fitted
        for sd, e in zip(settings.seeds, refit, strict=True):
            params.append(_fit(fit, fit_key("full", None, None, selected, lr, wd, sd, e, False),
                               {"Z": Z, "Y": Y, "O": O, "is_bool": is_bool},
                               Z, Y, O, is_bool, lr=lr, wd=wd, seed=sd, settings=settings, cfg=cfg, epochs=e).params)
    return FullTrainMapper(status="NE" if reason else "OK", reason=reason, names=comp.names, kinds=kinds,
                           grid=list(comp.grid), fold_scores=fold_scores, outer_scores=outer, selected=selected,
                           best_epochs=best, refit_epochs=refit, params=params, coords=t.coords, scaling=t.scaling,
                           fitted=t.fitted, train_mean=train_mean, n_train_rows=int(B.shape[0]), settings=settings,
                           hidden=tuple(cfg.hidden), runtime_seconds=time.perf_counter() - t0)


def mapper_predictions(mapper: FullTrainMapper, A: np.ndarray) -> np.ndarray:
    """Each seed network's B-space prediction of the rows ``A`` (n_seeds x n x l; NaN outside the fitted targets)."""

    is_bool = np.array([k == "bool" for k in mapper.kinds])
    Z = apply_coordinates(mapper.coords, np.asarray(A, dtype=np.float64))
    preds = [np.where(mapper.fitted, to_original(model_space(forward(p, Z, form=mapper.settings.gelu)[0], is_bool),
                                                 mapper.scaling, is_bool), np.nan) for p in mapper.params]
    return np.asarray(preds, dtype=np.float64).reshape(len(preds), Z.shape[0], len(mapper.names))


# ---------------------------------------------------------------------------- F2 on test (PI decision Q17)
@dataclass
class F2Test:
    names: tuple[str, ...]                      # the selected F2 targets (F1's eligible targets), in order
    columns: tuple[str, ...]                    # the mapper's targets: the columns of every array below
    evaluated: np.ndarray                       # n x l: observed test reference cells of the targets T fitted
    err_mean: np.ndarray                        # n x l cell errors on the mask (NaN elsewhere)
    err_ridge: np.ndarray
    err_nonlinear: np.ndarray                   # the five seeds combined by seed_combination
    pred_seeds: np.ndarray                      # n_seeds x n x l
    per_feature: dict[str, dict[str, Any]]      # one comparison per selected target, NE ones included
    mapper_status: str
    seed_combination: str
    bool_error: str


def evaluate_f2_test(mapper: FullTrainMapper, ridge_full: Transition, A_test: np.ndarray, B_test: np.ndarray,
                     M_test: np.ndarray, groups_test: np.ndarray, *, frozen_bhat: np.ndarray | None = None,
                     targets: Sequence[str] | None = None) -> F2Test:
    """F2 on the internal test rows (module docstring): the mean baseline, ridge ``T`` and the frozen mapper on the
    observed reference cells of the targets ``T`` fitted, and per selected target the patient-weighted mean errors of
    all three with the paired statistic, interval and two-sided bootstrap p-value. ``A_test`` holds the full-train
    encoder's test latents of F1's rows, ``B_test`` and ``M_test`` the test reference of the mapper's targets on those
    rows; ``ridge_full`` must be the transition the mapper was fitted with: the same coordinates and fitted targets,
    the same complete target scaling (:func:`scaling_differences`: kinds, transforms, ``mu``, ``s`` and constant flags)
    and mapper kinds equal to those scaling kinds, since :func:`mapper_predictions` and :func:`cell_errors` read the
    mapper's kinds (a Boolean relabelled continuous would change the inverse and the error term while the ridge scores
    stay the same). ``frozen_bhat`` (F1's frozen full-train reconstruction of the same rows and targets) must equal the
    recomputed ridge scores exactly, NaN where they are NaN, or nothing is evaluated. ``targets`` (default: the
    mapper's targets) are the selected F2 targets: each gets one comparison, a typed ``NE`` when it cannot be
    estimated (one the mapper does not reconstruct included), and none is dropped."""

    t, same = ridge_full, _same_array
    differ = [*(["coordinates"] if coordinates_sha256(t.coords) != coordinates_sha256(mapper.coords) else []),
              *(["fitted"] if not np.array_equal(t.fitted, mapper.fitted) else []),
              *(f"scaling {name}" for name in scaling_differences(mapper.scaling, t.scaling)),
              *(["mapper kinds"] if tuple(mapper.kinds) != tuple(t.scaling.kinds) else []),
              *(["targets"] if len(mapper.names) != len(t.scaling.kinds) else [])]
    if differ:
        raise ValueError(f"the frozen mapper was not fitted with this full-train transition's coordinates, scaling and "
                         f"targets ({', '.join(differ)} differ)")
    B = np.asarray(B_test, dtype=np.float64)
    groups = np.asarray(groups_test)
    scores = t.predict_scores(np.asarray(A_test, dtype=np.float64))
    if frozen_bhat is not None:
        frozen = np.asarray(frozen_bhat, dtype=np.float64)
        differ = [n for j, n in enumerate(mapper.names)
                  if frozen.shape != scores.shape or not same(frozen[:, j], scores[:, j])]
        if differ:
            raise ValueError(f"the recomputed ridge scores differ from F1's frozen full-train reconstruction for "
                             f"{differ}: F2 is not on F1's rows and transition")
    mask = np.asarray(M_test, dtype=bool) & np.isfinite(B) & mapper.fitted
    is_bool = np.array([k == "bool" for k in mapper.kinds])
    settings = mapper.settings
    e_m = cell_errors(np.broadcast_to(mapper.train_mean, B.shape), B, mask, is_bool, settings.bool_error)
    e_r = cell_errors(scores, B, mask, is_bool, settings.bool_error)
    preds = mapper_predictions(mapper, A_test)
    if mapper.status != "OK":
        e_n = np.full(B.shape, np.nan)
    elif settings.seed_combination == "mean_prediction":
        e_n = cell_errors(ensemble_prediction(preds), B, mask, is_bool, settings.bool_error)
    else:
        e_n = np.mean([cell_errors(P, B, mask, is_bool, settings.bool_error) for P in preds], axis=0)
    selected = tuple(mapper.names if targets is None else targets)
    if len(set(selected)) != len(selected):
        raise ValueError(f"the selected F2 targets {list(selected)} repeat a target")
    col = {name: j for j, name in enumerate(mapper.names)}
    per_feature = {name: _f2_feature(e_m[:, j], e_r[:, j], e_n[:, j], mask[:, j], groups, bool(mapper.fitted[j]),
                                     mapper, settings.bool_error) if (j := col.get(name)) is not None
                   else _f2_unreconstructed(settings.bool_error) for name in selected}
    return F2Test(names=selected, columns=mapper.names, evaluated=mask, err_mean=e_m, err_ridge=e_r, err_nonlinear=e_n,
                  pred_seeds=preds, per_feature=per_feature, mapper_status=mapper.status,
                  seed_combination=settings.seed_combination, bool_error=settings.bool_error)


def _f2_unreconstructed(bool_error: str) -> dict[str, Any]:
    """The typed ``NE`` of a selected F2 target that is not one of the mapper's (transition) targets."""

    return {"error": bool_error, "statistic": F2_STATISTIC, "null": F2_NULL, "rows": 0, "patients": 0, "value": None,
            "mean": None, "ridge": None, "nonlinear": None, "interval": None, "p_value": None, "status": "NE",
            "reason": "selected_target_not_reconstructed_by_the_full_train_mapper"}


def _f2_feature(e_m: np.ndarray, e_r: np.ndarray, e_n: np.ndarray, evaluated: np.ndarray, groups: np.ndarray,
                fitted: bool, mapper: FullTrainMapper, bool_error: str) -> dict[str, Any]:
    """One F2 comparison on test: the patient-weighted mean errors of the three comparators and the paired difference
    (nonlinear minus ridge, null :data:`F2_NULL`) with its §13.1 patient-cluster percentile interval and §13.3
    two-sided bootstrap p-value. ``NE`` when the
    mapper is ``NE``, the target is unfitted, it has no observed test row, a prediction on its mask is non-finite, or
    the interval or p-value is not estimable."""

    o = np.asarray(evaluated, dtype=bool)
    out: dict[str, Any] = {"error": bool_error, "statistic": F2_STATISTIC, "null": F2_NULL, "rows": int(o.sum()),
                           "patients": int(np.unique(groups[o]).size)}
    none = {"value": None, "mean": None, "ridge": None, "nonlinear": None, "interval": None, "p_value": None}
    if mapper.status != "OK":
        return {**out, **none, "status": "NE", "reason": f"full_train_mapper_NE: {mapper.reason}"}
    if not fitted:
        return {**out, **none, "status": "NE", "reason": "target_not_fitted_by_the_full_train_transition"}
    if not o.any():
        return {**out, **none, "status": "NE", "reason": "no_observed_test_rows"}
    if not all(np.isfinite(e[o]).all() for e in (e_m, e_r, e_n)):
        return {**out, **none, "status": "NE",
                "reason": "non_finite_prediction_on_the_evaluated_mask (a failed prediction is NE, never dropped)"}
    codes, n_pat = _codes(groups)
    means = {key: float(weighted_patient_mean(*patient_means(np.where(o, e, np.nan), codes, n_pat)))
             for key, e in (("mean", e_m), ("ridge", e_r), ("nonlinear", e_n))}
    iv, reps = paired_interval(np.where(o, e_n - e_r, np.nan), groups)
    p = bootstrap_p_value(reps, F2_NULL) if iv.status == "ok" else float("nan")
    ok = iv.status == "ok" and bool(np.isfinite(p))
    return {**out, **means, "status": "OK" if ok else "NE",
            "reason": "" if ok else (iv.reason or "bootstrap_p_value_not_estimable"),
            "value": iv.estimate if ok else None, "interval": iv.to_dict(), "p_value": float(p) if ok else None}
