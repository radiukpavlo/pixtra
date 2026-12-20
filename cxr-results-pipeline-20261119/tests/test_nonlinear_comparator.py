"""The §9.4 nonlinear comparator and the frozen linearity criterion (SPECIFICATION.md §9.4 (d); RQ2; H4; §13.3 F2
candidate): synthetic algorithm controls. Every value here is a fixture draw, never a result."""
from __future__ import annotations

import dataclasses
import json
import math
import os
import re
import sys
from types import SimpleNamespace

import pytest
from conftest import SEED_SYNTHETIC, register_owned_root, require_module

np = pytest.importorskip("numpy", reason="numpy required for the nonlinear comparator controls")
# the RQ2 runtime accounting reads the fit-record folder only through held, no-follow descriptors (Linux, the container
# this suite is qualified in); elsewhere every unit the stage publishes withholds its runtime, so a control that
# asserts a derived accounting, MEASURED or the ingress itself runs only there (integrator review round 1, MINOR-2)
LINUX_INGRESS = pytest.mark.skipif(not sys.platform.startswith("linux"), reason=(
    "needs the held, no-follow evidence ingress of Linux; elsewhere the stage withholds every unit's RQ2 runtime "
    "(RUNTIME_EVIDENCE_WITHHELD): the comparator suite is container-qualified"))

NAMES = ("box_union_fraction", "core_left", "box_n")
KINDS = ("fraction", "bool", "count")
SETTINGS = {
    "optimizer": {"name": "adamw", "beta1": 0.9, "beta2": 0.999, "eps": 1e-8, "decay_biases": False},
    "batch_size": 32, "max_epochs": 4, "patience": 2, "monitor": "inner_loss", "init": "he_normal", "gelu": "exact",
    "seeds": [0, 1, 2, 3, 4], "seed_combination": "mean_prediction", "grid_selection_metric": "inner_pooled_mae",
    "refit_epochs": "mean_inner_best_epoch", "loss_normalization": "batch_observed_count",
    "target_standardization": "ridge_e3_fold_local", "precision_device": "float64_cpu",
    "pooled_mae": "cells_standardized_patient", "bool_error": "absolute", "ridge_comparator": "crossfit_t_k",
    "paired_ci": {"method": "patient_cluster_percentile_bootstrap", "scope": "pooled_oof"},
}
CELL, SEED = "cnxt_grid", 17


@pytest.fixture(scope="module")
def nl():
    return require_module("cxr_audit.transition.nonlinear")


@pytest.fixture(scope="module")
def ridge():
    return require_module("cxr_audit.transition.ridge")


@pytest.fixture(scope="module")
def stage():
    return require_module("cxr_audit.stageio.nonlinear")


@pytest.fixture(scope="module")
def cfg(nl):
    return nl.load_config()


@pytest.fixture(scope="module")
def narrow_cfg(cfg):
    """A one-point grid (a fixture choice that keeps the runs small; the frozen grid is used by ``base``)."""

    return dataclasses.replace(cfg, learning_rates=(1e-3,), weight_decays=(1e-5,))


@pytest.fixture(scope="module")
def settings(nl, cfg):
    return nl.settings_from_mapping(SETTINGS, cfg)


def _fixture(seed, n_pat=60, k=8, with_full=False, T=None):
    rng = np.random.default_rng(seed)
    per = rng.integers(1, 3, size=n_pat)                     # one or two studies per patient
    groups = np.repeat(np.arange(n_pat), per)
    n = groups.size
    folds = (np.arange(n_pat) % 5)[groups]                   # patient-grouped outer folds
    A_full = rng.normal(size=(n, k))
    A_cf = {f: A_full + 0.01 * rng.normal(size=(n, k)) for f in range(5)}
    T = rng.normal(size=(k, 3)) if T is None else T          # a test draw takes the train draw's generating map
    lin = A_full @ T
    B = np.column_stack([1.0 / (1.0 + np.exp(-lin[:, 0])), (lin[:, 1] + 0.3 * rng.normal(size=n) > 0).astype(float),
                         np.round(np.exp(0.3 * lin[:, 2]))])
    M = rng.random((n, 3)) > 0.2
    return (A_cf, B, M, groups, folds, A_full, T) if with_full else (A_cf, B, M, groups, folds)


@pytest.fixture(scope="module")
def data():
    return _fixture(SEED_SYNTHETIC)


@pytest.fixture(scope="module")
def a_full():
    """The full-train encoder's train latents behind ``data`` (the same draws)."""

    return _fixture(SEED_SYNTHETIC, with_full=True)[-2]


@pytest.fixture(scope="module")
def mapper(nl, narrow_cfg, data, a_full, mean_error_base):
    """The full-train mapper of the one-point grid under ``mean_error`` (PI decision Q17), from that comparison."""

    _, B, M, groups, _ = data
    return nl.fit_full_train_mapper(mean_error_base, a_full, B, M, groups, KINDS, cfg=narrow_cfg)


@pytest.fixture(scope="module")
def base_mapper(nl, cfg, data, a_full, base):
    _, B, M, groups, _ = data
    return nl.fit_full_train_mapper(base, a_full, B, M, groups, KINDS, cfg=cfg)


@pytest.fixture(scope="module")
def internal_test():
    """Synthetic internal-test rows: other patients' full-train latents, B and masks (fixture draws, never data)."""

    T = _fixture(SEED_SYNTHETIC, with_full=True)[-1]
    _, B, M, groups, _, A, _ = _fixture(SEED_SYNTHETIC + 7, n_pat=30, with_full=True, T=T)
    return A, B, M, groups + 1000


@pytest.fixture(scope="module")
def t_full(ridge, data, a_full):
    """S12's full-train transition ``T`` of ``data``: the transition both full-train mappers are fitted with."""

    A_cf, B, M, groups, folds = data
    return ridge.fit_transitions(a_full, A_cf, B, M, groups, folds, KINDS).full


@pytest.fixture(scope="module")
def base(nl, cfg, settings, data):
    A_cf, B, M, groups, folds = data
    return nl.compare_nonlinear(A_cf, B, M, groups, folds, KINDS, settings=settings, cfg=cfg, names=NAMES)


@pytest.fixture(scope="module")
def narrow_base(nl, narrow_cfg, settings, data):
    A_cf, B, M, groups, folds = data
    return nl.compare_nonlinear(A_cf, B, M, groups, folds, KINDS, settings=settings, cfg=narrow_cfg, names=NAMES)


@pytest.fixture(scope="module")
def mean_error_base(nl, narrow_cfg, data):
    """The one-point grid under ``seed_combination: mean_error`` (the PI's choice), where the ensemble differs."""

    A_cf, B, M, groups, folds = data
    settings = nl.settings_from_mapping({**SETTINGS, "seed_combination": "mean_error"}, narrow_cfg)
    return nl.compare_nonlinear(A_cf, B, M, groups, folds, KINDS, settings=settings, cfg=narrow_cfg, names=NAMES)


def _params_equal(a, b):
    return all(np.array_equal(x, y) for p, q in zip(a, b, strict=True) for x, y in zip(p, q, strict=True))


# --------------------------------------------------------------------------------------------- configuration values
def test_the_frozen_values_come_from_transition_yaml(nl, cfg, repo_root, base):
    import yaml

    raw = yaml.safe_load((repo_root / "configs" / "transition.yaml").read_text(encoding="utf-8"))
    nlc, crit = raw["comparators"]["nonlinear"], raw["linearity_criterion"]
    assert cfg.hidden == tuple(nlc["architecture"]) and cfg.dropout == nlc["dropout"]
    assert cfg.learning_rates == tuple(nlc["learning_rates"]) and cfg.weight_decays == tuple(nlc["weight_decays"])
    assert cfg.seeds_per_outer_fold == nlc["seeds_per_outer_fold"]
    assert (cfg.n_outer, cfg.n_inner) == (raw["nested_folds"]["outer"], raw["nested_folds"]["inner"])
    assert cfg.relative_min == crit["relative_pooled_masked_mae_improvement_min"]
    assert cfg.folds_required == 4 and cfg.core_subset == tuple(crit["core_subset"])
    # the comparison used exactly that grid, those seeds, folds and architecture
    assert base.grid == [(lr, wd) for lr in nlc["learning_rates"] for wd in nlc["weight_decays"]]
    for fr in base.folds.values():
        assert fr.inner_scores.shape == (len(base.grid), cfg.n_inner)
        assert fr.best_epochs.shape == (len(base.grid), cfg.n_inner, cfg.seeds_per_outer_fold)
        r, (h1, h2), l = fr.coordinates["rank"], cfg.hidden, len(NAMES)
        assert fr.parameters["nonlinear"] == r * h1 + h1 + h1 * h2 + h2 + h2 * l + l
    assert sorted(base.folds) == list(range(cfg.n_outer))


def test_a_changed_grid_changes_what_is_searched(narrow_cfg, narrow_base, cfg):
    assert narrow_cfg.grid == [(1e-3, 1e-5)] and len(cfg.grid) == 4 and narrow_base.grid == narrow_cfg.grid
    for fr in narrow_base.folds.values():                    # only the one point was trained, scored and refitted
        assert fr.inner_scores.shape == (1, cfg.n_inner) and fr.best_epochs.shape == (1, cfg.n_inner, 5)
        assert fr.selected == 0 and np.isfinite(fr.inner_scores).all()
        assert all(e is not None for e in fr.refit_epochs) and all(h is not None for h in fr.refit_sha256)


# ---------------------------------------------------------------------------------------------------- network maths
@pytest.mark.parametrize("form", ["exact", "tanh"])
def test_backward_matches_finite_differences(nl, form):
    rng = np.random.default_rng(SEED_SYNTHETIC)
    X, is_bool = rng.normal(size=(6, 3)), np.array([False, True, False])
    Y = np.column_stack([rng.normal(size=6), (rng.random(6) > 0.5).astype(float), rng.normal(size=6)])
    O = rng.random((6, 3)) > 0.3
    O[0] = True
    params = nl.init_params((3, 5, 4, 3), "xavier_normal", rng)
    masks = [(rng.random((6, h)) >= 0.1) / 0.9 for h in (5, 4)]
    w = nl.loss_weights(O, "batch_observed_count")

    def loss():
        out, _ = nl.forward(params, X, form=form, masks=masks)
        return nl.masked_loss(out, Y, O, is_bool, w)[0]

    out, cache = nl.forward(params, X, form=form, masks=masks)
    grads = nl.backward(params, cache, nl.masked_loss(out, Y, O, is_bool, w)[1], form=form)
    eps = 1e-6
    for (W, b), (gW, gb) in zip(params, grads, strict=True):
        for arr, g in ((W, gW), (b, gb)):
            num = np.zeros_like(arr)
            for idx in np.ndindex(arr.shape):
                keep = arr[idx]
                arr[idx] = keep + eps
                up = loss()
                arr[idx] = keep - eps
                down = loss()
                arr[idx] = keep
                num[idx] = (up - down) / (2 * eps)
            assert np.allclose(g, num, rtol=1e-5, atol=1e-8)


def test_masked_loss_ignores_unobserved_cells(nl):
    rng = np.random.default_rng(SEED_SYNTHETIC + 1)
    out, is_bool = rng.normal(size=(8, 2)), np.array([False, True])
    Y = np.column_stack([rng.normal(size=8), (rng.random(8) > 0.5).astype(float)])
    O = rng.random((8, 2)) > 0.4
    O[0] = True
    w = nl.loss_weights(O, "batch_observed_count")
    junk = Y.copy()
    junk[~O] = np.nan
    junk[~O & (np.arange(8)[:, None] % 2 == 0)] = 1e6
    a, ga = nl.masked_loss(out, Y, O, is_bool, w)
    b, gb = nl.masked_loss(out, junk, O, is_bool, w)
    assert a == b and np.array_equal(ga, gb) and (ga[~O] == 0).all()


def test_each_target_is_normalised_by_its_observed_count(nl):
    rng = np.random.default_rng(SEED_SYNTHETIC + 2)
    out, Y = rng.normal(size=(10, 2)), rng.normal(size=(10, 2))
    O = np.zeros((10, 2), dtype=bool)
    O[:2, 0] = True                                          # target 0: 2 observed rows; target 1: 8
    O[:8, 1] = True
    is_bool = np.array([False, False])
    loss, _ = nl.masked_loss(out, Y, O, is_bool, nl.loss_weights(O, "batch_observed_count"))
    by_hand = 0.5 * (np.mean((out[:2, 0] - Y[:2, 0]) ** 2) + np.mean((out[:8, 1] - Y[:8, 1]) ** 2))
    assert np.isclose(loss, by_hand)
    full = nl.loss_weights(O, "fitting_observed_count", O.sum(axis=0), 10)
    assert np.allclose(full, nl.loss_weights(O, "batch_observed_count"))     # one full batch: the same loss
    # a Boolean target's term is the Brier score of the sigmoid output
    Yb = (rng.random((10, 1)) > 0.5).astype(float)
    Ob = np.ones((10, 1), dtype=bool)
    lb, _ = nl.masked_loss(out[:, :1], Yb, Ob, np.array([True]), nl.loss_weights(Ob, "batch_observed_count"))
    assert np.isclose(lb, np.mean((1 / (1 + np.exp(-out[:, 0])) - Yb[:, 0]) ** 2))


EPS = 1e-8
OPT_SPECS = {"adamw": {"name": "adamw", "beta1": 0.9, "beta2": 0.999, "eps": EPS, "decay_biases": False},
             "adam_l2": {"name": "adam_l2", "beta1": 0.9, "beta2": 0.999, "eps": EPS, "decay_biases": False},
             "sgd": {"name": "sgd", "momentum": 0.9, "decay_biases": False}}
# hand-computed with lr 0.1, weight decay 0.5 (lr * wd = 0.05) from W = [[1, -2]], b = [0.5, -0.25],
# step-1 gradients gW = [[0.2, -0.4]], gb = [0.1, 0.3] and step-2 gradients gW = [[-0.1, 0.05]], gb = [0.2, -0.2]
_ADAM_B1 = [0.5 - 0.1 * 0.1 / (0.1 + EPS), -0.25 - 0.1 * 0.3 / (0.3 + EPS)]          # biases never decay here
_ADAM_B2_0 = _ADAM_B1[0] - 0.1 * (0.029 / 0.19) / (np.sqrt(0.00004999 / 0.001999) + EPS)
_ADAMW_W1 = [0.95 - 0.1 * 0.2 / (0.2 + EPS), -1.9 + 0.1 * 0.4 / (0.4 + EPS)]        # decoupled decay first
_L2_W1 = [1.0 - 0.1 * 0.7 / (0.7 + EPS), -2.0 + 0.1 * 1.4 / (1.4 + EPS)]            # g + wd * p = 0.7, -1.4
_L2_G2 = -0.1 + 0.5 * _L2_W1[0]
_L2_M2, _L2_V2 = 0.9 * 0.07 + 0.1 * _L2_G2, 0.999 * 0.00049 + 0.001 * _L2_G2 ** 2
REFERENCE = {
    "adamw": (_ADAMW_W1, _ADAM_B1,
              _ADAMW_W1[0] * 0.95 - 0.1 * (0.008 / 0.19) / (np.sqrt(0.00004996 / 0.001999) + EPS), _ADAM_B2_0),
    "adam_l2": (_L2_W1, _ADAM_B1, _L2_W1[0] - 0.1 * (_L2_M2 / 0.19) / (np.sqrt(_L2_V2 / 0.001999) + EPS),
                _ADAM_B2_0),
    "sgd": ([0.93, -1.86], [0.49, -0.28], 0.93 - 0.1 * (0.9 * 0.7 + (-0.1 + 0.5 * 0.93)), 0.49 - 0.1 * 0.29),
}


@pytest.mark.parametrize("name", sorted(OPT_SPECS))
def test_optimizer_steps_match_hand_computed_references(nl, name):
    params = [(np.array([[1.0, -2.0]]), np.array([0.5, -0.25]))]
    opt = nl._Optimizer(OPT_SPECS[name], 0.1, 0.5, params)
    opt.step(params, [(np.array([[0.2, -0.4]]), np.array([0.1, 0.3]))])
    W1, b1, W2_00, b2_0 = REFERENCE[name]
    assert np.allclose(params[0][0], [W1], rtol=0, atol=1e-12) and np.allclose(params[0][1], b1, rtol=0, atol=1e-12)
    opt.step(params, [(np.array([[-0.1, 0.05]]), np.array([0.2, -0.2]))])
    assert np.isclose(params[0][0][0, 0], W2_00, rtol=0, atol=1e-12)
    assert np.isclose(params[0][1][0], b2_0, rtol=0, atol=1e-12)
    # decay_biases = True decays the biases too (AdamW: multiplicatively before the Adam step)
    decayed = [(np.array([[1.0, -2.0]]), np.array([0.5, -0.25]))]
    spec = {**OPT_SPECS[name], "decay_biases": True}
    nl._Optimizer(spec, 0.1, 0.5, decayed).step(decayed, [(np.array([[0.2, -0.4]]), np.array([0.1, 0.3]))])
    want = {"adamw": 0.5 * 0.95 - 0.1 * 0.1 / (0.1 + EPS), "adam_l2": 0.5 - 0.1 * 0.35 / (0.35 + EPS),
            "sgd": 0.5 - 0.1 * 0.35}[name]
    assert np.isclose(decayed[0][1][0], want, rtol=0, atol=1e-12)


def test_dropout_keeps_one_minus_p_and_rescales(nl, cfg, settings, monkeypatch):
    p = cfg.dropout
    rng = np.random.default_rng(SEED_SYNTHETIC + 4)
    masks = nl.dropout_masks(rng, 4000, cfg.hidden, p)
    assert [m.shape for m in masks] == [(4000, h) for h in cfg.hidden]
    for m in masks:
        assert set(np.unique(m).tolist()) <= {0.0, 1.0 / (1.0 - p)}
        assert abs((m > 0).mean() - (1.0 - p)) < 0.005 and abs(m.mean() - 1.0) < 0.006
    assert nl.dropout_masks(rng, 3, (2,), 0.0) is None
    # the multiplier scales the GELU output of each hidden layer; evaluation (no masks) is the undropped network
    params = nl.init_params((3, 4, 2), "xavier_normal", rng)
    X = rng.normal(size=(5, 3))
    h = nl.gelu(X @ params[0][0] + params[0][1], "exact")
    kept = nl.forward(params, X, form="exact", masks=[np.full((5, 4), 1.0 / (1.0 - p))])[0]
    assert np.allclose(kept, (h / (1.0 - p)) @ params[1][0] + params[1][1])
    assert np.allclose(nl.forward(params, X, form="exact")[0], h @ params[1][0] + params[1][1])
    # training draws one mask per batch with the frozen dropout
    calls, real = [], nl.dropout_masks
    monkeypatch.setattr(nl, "dropout_masks", lambda g, rows, hidden, q: calls.append((rows, tuple(hidden), q))
                        or real(g, rows, hidden, q))
    Z, Y = rng.normal(size=(40, 4)), rng.normal(size=(40, 2))
    nl.train_network(Z, Y, np.ones((40, 2), dtype=bool), np.array([False, False]), lr=1e-3, wd=1e-5, seed=3,
                     settings=settings, cfg=cfg, epochs=1)
    assert calls == [(32, cfg.hidden, p), (8, cfg.hidden, p)]


def _small(seed):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(40, 4)), rng.normal(size=(40, 2)), rng.random((40, 2)) > 0.2, np.array([False, False])


def test_training_is_deterministic_for_a_fixed_seed(nl, cfg, settings):
    Z, Y, O, is_bool = _small(SEED_SYNTHETIC + 3)
    kw = {"lr": 1e-3, "wd": 1e-5, "settings": settings, "cfg": cfg, "epochs": 3}
    a = nl.train_network(Z, Y, O, is_bool, seed=7, **kw)
    b = nl.train_network(Z, Y, O, is_bool, seed=7, **kw)
    c = nl.train_network(Z, Y, O, is_bool, seed=8, **kw)
    assert _params_equal(a.params, b.params) and nl.params_sha256(a.params) == nl.params_sha256(b.params)
    assert not np.array_equal(a.params[0][0], c.params[0][0]) and nl.params_sha256(a.params) != nl.params_sha256(
        c.params)


def test_early_stopping_keeps_the_best_epoch_and_honours_patience(nl, cfg, settings):
    Z, Y, O, is_bool = _small(SEED_SYNTHETIC + 5)
    s = dataclasses.replace(settings, patience=2)
    kw = {"lr": 1e-3, "wd": 1e-5, "seed": 7, "settings": s, "cfg": cfg}
    values = iter([5.0, 4.0, 3.0, 3.5, 3.0, 2.0, 1.0])       # a tie never improves: stop after epoch 5
    net = nl.train_network(Z, Y, O, is_bool, epochs=10, monitor=lambda _p: next(values), **kw)
    assert (net.best_epoch, net.epochs_run, net.best_value, net.failed) == (3, 5, 3.0, False)
    assert net.history == [5.0, 4.0, 3.0, 3.5, 3.0]
    ref = nl.train_network(Z, Y, O, is_bool, epochs=3, **kw)  # the kept parameters are exactly epoch 3's
    assert _params_equal(net.params, ref.params)
    steady = iter([4.0, 3.0, 2.0, 1.0, 0.5])
    capped = nl.train_network(Z, Y, O, is_bool, epochs=4, monitor=lambda _p: next(steady), **kw)
    assert (capped.best_epoch, capped.epochs_run) == (4, 4)  # max_epochs bounds an improving run


def test_a_never_finite_monitor_is_a_failed_fit(nl, cfg, settings):
    Z, Y, O, is_bool = _small(SEED_SYNTHETIC + 6)
    net = nl.train_network(Z, Y, O, is_bool, lr=1e-3, wd=1e-5, seed=7, settings=settings, cfg=cfg, epochs=10,
                           monitor=lambda _p: float("nan"))
    assert net.failed and net.best_epoch == 0 and net.epochs_run == settings.patience


def test_an_ne_inner_fold_is_never_dropped_from_selection(nl):
    nan = float("nan")
    scores = np.array([[1.0, nan, 0.1, 0.1], [2.0, 2.0, 2.0, 2.0], [2.0, 2.0, 2.0, 2.0]])
    selected, mean = nl.select_grid_point(scores)
    assert selected == 1 and np.isnan(mean[0]) and mean[1] == 2.0   # the NE fold blocks point 0; ties: earlier
    assert nl.select_grid_point(np.full((2, 4), nan))[0] == -1
    assert nl._refit_epochs(np.array([3.0, nan, 5.0, 4.0]), "mean_inner_best_epoch") is None
    assert nl._refit_epochs(np.array([3.0, 4.0, 4.0, 4.0]), "mean_inner_best_epoch") == 4
    assert nl._refit_epochs(np.array([2.0, 3.0, 2.0, 3.0]), "mean_inner_best_epoch") == 3   # 2.5 rounds half up
    assert nl._refit_epochs(np.array([1.0, 2.0, 2.0, 9.0]), "median_inner_best_epoch") == 2


def test_failed_inner_fits_leave_every_fold_unselected_and_ne(nl, narrow_cfg, settings, data, monkeypatch):
    A_cf, B, M, groups, folds = data
    real = nl.train_network

    def failing(*args, monitor=None, **kw):
        if monitor is not None:                             # every early-stopped inner fit fails
            return nl.TrainedNet(None, 2, 0, float("nan"), [float("nan")] * 2, failed=True)
        return real(*args, monitor=monitor, **kw)

    monkeypatch.setattr(nl, "train_network", failing)
    out = nl.compare_nonlinear(A_cf, B, M, groups, folds, KINDS, settings=settings, cfg=narrow_cfg, names=NAMES)
    for fr in out.folds.values():
        assert fr.selected == -1 and fr.refit_epochs == [None] * 5 and np.isnan(fr.inner_scores).all()
        assert np.isnan(fr.pooled_nonlinear) and np.isfinite(fr.pooled_ridge)
    assert out.criterion["n_folds_ne"] == 5 and out.criterion["better"] == "NE"
    assert all(out.failed_folds[n] == [0, 1, 2, 3, 4] for n in NAMES)
    assert all(pf["status"] == "NE" and "0, 1, 2, 3, 4" in pf["reason"] for pf in out.per_feature.values())


def test_an_empty_inner_validation_fold_leaves_its_outer_fold_ne(nl, ridge, narrow_cfg, settings, data):
    A_cf, B, M, groups, folds = data
    rows0 = np.flatnonzero(folds != 0)
    empty = rows0[ridge.inner_fold_labels(groups[rows0], narrow_cfg.n_inner, "cf0|inner") == 0]
    M_empty = M.copy()
    M_empty[empty] = False                                  # fold 0's inner fold 0 has no observed cell at all
    out = nl.compare_nonlinear(A_cf, B, M_empty, groups, folds, KINDS, settings=settings, cfg=narrow_cfg,
                               names=NAMES)
    fr = out.folds[0]
    assert np.isnan(fr.inner_scores[:, 0]).all() and np.isnan(fr.best_epochs[:, 0]).all()   # skipped, untrained
    assert np.isfinite(fr.inner_scores[:, 1:]).all()
    assert fr.selected == -1 and fr.refit_epochs == [None] * 5 and np.isnan(fr.pooled_nonlinear)
    assert out.criterion["folds"][0]["meets"] is None and all(0 in out.failed_folds[n] for n in NAMES)
    assert all(out.folds[k].selected == 0 for k in (1, 2, 3, 4))


def test_the_comparison_is_deterministic(nl, cfg, settings, data, base):
    A_cf, B, M, groups, folds = data
    again = nl.compare_nonlinear(A_cf, B, M, groups, folds, KINDS, settings=settings, cfg=cfg, names=NAMES)
    for attr in ("evaluated", "err_ridge", "err_nonlinear", "pred_nonlinear"):
        assert np.array_equal(getattr(base, attr), getattr(again, attr), equal_nan=True)
    for k in base.folds:
        assert base.folds[k].selected == again.folds[k].selected
        assert base.folds[k].refit_sha256 == again.folds[k].refit_sha256
        assert np.array_equal(base.folds[k].inner_scores, again.folds[k].inner_scores, equal_nan=True)
    assert base.criterion == again.criterion


# ------------------------------------------------------------------------------------ identity with ridge's T_k
def test_the_network_consumes_t_k_rows_coordinates_scaling_and_masks(nl, ridge, narrow_cfg, settings, data,
                                                                      monkeypatch):
    from cxr_audit.transition.preprocess import apply_coordinates, fit_coordinates

    A_cf, B, M, groups, folds = data
    ts = ridge.fit_transitions(A_cf[0], A_cf, B, M, groups, folds, KINDS)
    seen, real = [], nl.train_network

    def spy(Z, Y, O, is_bool, *, monitor=None, **kw):
        seen.append((monitor is None, Z.copy(), Y.copy(), O.copy()))
        return real(Z, Y, O, is_bool, monitor=monitor, **kw)

    monkeypatch.setattr(nl, "train_network", spy)
    out = nl.compare_nonlinear(A_cf, B, M, groups, folds, KINDS, settings=settings, cfg=narrow_cfg, names=NAMES)
    obs = M & np.isfinite(B)
    refits = [s for s in seen if s[0]]
    assert len(refits) == 5 * len(settings.seeds) and len(seen) == 5 * (4 * 5 + 5)
    for k, fr in out.folds.items():
        rows, t = np.flatnonzero(folds != k), ts.crossfit[k]
        assert np.array_equal(fr.fit_rows, rows) and np.array_equal(fr.heldout_rows, np.flatnonzero(folds == k))
        assert np.array_equal(fr.inner_labels, ridge.inner_fold_labels(groups[rows], 4, f"cf{k}|inner"))
        assert np.array_equal(fr.fitted, t.fitted)
        for _, Z, Y, O in refits[5 * k:5 * k + 5]:          # the outer mapper consumed exactly T_k's inputs
            assert np.array_equal(Z, apply_coordinates(t.coords, A_cf[k][rows]))
            assert np.array_equal(Y, t.scaling.forward(B[rows]), equal_nan=True)
            assert np.array_equal(O, obs[rows] & t.fitted)
    # inner fits are fold-local: fold 0, inner fold 0 refits the coordinates on its inner-train rows only
    rows0 = np.flatnonzero(folds != 0)
    tr = rows0[out.folds[0].inner_labels != 0]
    _, Z_in, _, O_in = seen[0]
    assert np.array_equal(Z_in, apply_coordinates(fit_coordinates(A_cf[0][tr]), A_cf[0][tr]))
    assert O_in.shape[0] == tr.size
    # both comparators are scored on exactly the same cells; ridge's errors are the S12 out-of-fold ones
    assert np.allclose(out.err_ridge, np.where(out.evaluated, np.abs(ts.bhat_cf - B), np.nan), equal_nan=True)
    assert np.array_equal(np.isfinite(out.err_ridge), out.evaluated)
    assert np.array_equal(np.isfinite(out.err_nonlinear), out.evaluated)


def test_s12_transitions_from_other_rows_are_refused(nl, cfg, settings, data, ridge):
    A_cf, B, M, groups, folds = data
    ts = ridge.fit_transitions(A_cf[0], A_cf, B, M, groups, folds, KINDS)
    refit = ridge.fit_transition(A_cf[0][folds != 0], B[folds != 0], M[folds != 0], groups[folds != 0], KINDS,
                                 salt="cf0|inner")
    assert nl._same_transition(ts.crossfit[0], refit)
    swapped = {**ts.crossfit, 0: ts.crossfit[1], 1: ts.crossfit[0]}
    with pytest.raises(ValueError, match="T_0 was not fitted"):
        nl.compare_nonlinear(A_cf, B, M, groups, folds, KINDS, settings=settings, cfg=cfg, names=NAMES,
                             ridge_crossfit=swapped)


def _owner(t, path):
    owner_name, _, leaf = path.rpartition(".")
    return (getattr(t, owner_name) if owner_name else t), owner_name, leaf


def _with_cell(t, path, value):
    """A copy of transition ``t`` whose array at ``path`` (``W``, ``coords.V``, ``scaling.mu``, ...) has its first
    cell set to ``value``."""

    owner, owner_name, leaf = _owner(t, path)
    arr = np.array(getattr(owner, leaf), dtype=np.float64)
    arr.flat[0] = value
    changed = dataclasses.replace(owner, **{leaf: arr})
    return dataclasses.replace(t, **{owner_name: changed}) if owner_name else changed


def test_the_same_transition_check_compares_non_finite_masks_then_exact_finite_values(nl, data, ridge):
    A_cf, B, M, groups, folds = data
    rows = folds != 0
    t = ridge.fit_transition(A_cf[0][rows], B[rows], M[rows], groups[rows], KINDS, salt="cf0|inner")
    same = nl._same_transition
    assert same(t, dataclasses.replace(t, W=t.W.copy(), c=t.c.copy(), lam=t.lam.copy()))    # unchanged: accepted
    biggest = np.finfo(np.float64).max                     # what nan_to_num would have turned +inf into
    for path in ("W", "c", "lam", "coords.mu", "coords.sd", "coords.V", "scaling.mu", "scaling.s"):
        owner, _, leaf = _owner(t, path)
        first = float(np.asarray(getattr(owner, leaf)).flat[0])
        assert np.isfinite(first), path
        assert same(_with_cell(t, path, np.nan), _with_cell(t, path, np.nan)), path        # the same missing cell
        assert not same(_with_cell(t, path, np.nan), _with_cell(t, path, 7.7)), path       # NaN never equals 7.7
        assert not same(_with_cell(t, path, np.inf), _with_cell(t, path, biggest)), path   # +inf versus finite
        assert not same(_with_cell(t, path, -np.inf), _with_cell(t, path, np.inf)), path   # -inf versus +inf
        assert not same(t, _with_cell(t, path, np.nextafter(first, np.inf))), path         # exact: no tolerance
    for changed in (dataclasses.replace(t, c=np.append(t.c, t.c[0])), dataclasses.replace(t, W=t.W[:-1]),
                    dataclasses.replace(t, lam=t.lam[:, None])):                            # shapes differ
        assert not same(t, changed) and not same(changed, t)
    assert nl._same_array(np.array([0.0, np.nan]), np.array([-0.0, np.nan]))                # IEEE ==, NaN as a mask
    # the excluded targets stay a separate, unchanged comparison
    assert not same(t, dataclasses.replace(t, excluded_targets={**t.excluded_targets, len(NAMES): "fixture"}))


def test_selection_and_refit_never_read_the_heldout_fold(nl, narrow_cfg, settings, data, narrow_base):
    A_cf, B, M, groups, folds = data
    held = folds == 2
    poisoned_B, poisoned_M = B.copy(), M.copy()
    poisoned_B[held] = 1.0e3                                # sentinel references, flipped masks and latents of
    poisoned_M[held] = ~poisoned_M[held]                    # fold 2's held-out rows (its A_k is A_cf[2])
    poisoned_A = {k: v.copy() for k, v in A_cf.items()}
    poisoned_A[2][held] = 1.0e3
    out = nl.compare_nonlinear(poisoned_A, poisoned_B, poisoned_M, groups, folds, KINDS, settings=settings,
                               cfg=narrow_cfg, names=NAMES)
    a, b = narrow_base.folds[2], out.folds[2]
    assert a.selected == b.selected and a.refit_epochs == b.refit_epochs and a.coordinates_sha256 == b.coordinates_sha256
    assert a.refit_sha256 == b.refit_sha256 and all(h is not None for h in a.refit_sha256)   # identical mappers
    assert np.array_equal(a.inner_scores, b.inner_scores, equal_nan=True)
    assert np.array_equal(a.best_epochs, b.best_epochs, equal_nan=True)
    assert np.array_equal(a.fitted, b.fitted)
    # the poison did reach fold 2's evaluation, so the identity above is not vacuous
    assert not np.array_equal(narrow_base.pred_nonlinear[held], out.pred_nonlinear[held], equal_nan=True)


# ------------------------------------------------------------------------------------------------- error terms
def test_bool_error_is_one_error_everywhere(nl, ridge, narrow_cfg, data, narrow_base):
    from cxr_audit.eval.bootstrap import patient_means, weighted_patient_mean

    A_cf, B, M, groups, folds = data
    brier = nl.settings_from_mapping({**SETTINGS, "bool_error": "brier"}, narrow_cfg)
    out = nl.compare_nonlinear(A_cf, B, M, groups, folds, KINDS, settings=brier, cfg=narrow_cfg, names=NAMES)
    j, cont = KINDS.index("bool"), [i for i, k in enumerate(KINDS) if k != "bool"]
    # the inner_loss monitor and the one grid point give the same mappers, so only the Boolean error changes
    assert np.array_equal(out.pred_nonlinear, narrow_base.pred_nonlinear, equal_nan=True)
    assert np.array_equal(out.evaluated, narrow_base.evaluated)
    for new, old in ((out.err_ridge, narrow_base.err_ridge), (out.err_nonlinear, narrow_base.err_nonlinear)):
        assert np.allclose(new[:, j], old[:, j] ** 2, equal_nan=True)
        assert np.array_equal(new[:, cont], old[:, cont], equal_nan=True)
    assert np.allclose(out.err_nonlinear[:, j], np.where(out.evaluated[:, j], (out.pred_nonlinear[:, j] - B[:, j]) ** 2,
                                                         np.nan), equal_nan=True)
    # ... in the pooled masked MAE of every fold
    ts = ridge.fit_transitions(A_cf[0], A_cf, B, M, groups, folds, KINDS)
    for k, fr in out.folds.items():
        sel = folds == k
        for comp_err, pooled in ((out.err_ridge, fr.pooled_ridge), (out.err_nonlinear, fr.pooled_nonlinear)):
            assert np.isclose(pooled, nl.pooled_masked_mae(comp_err[sel], ts.crossfit[k].scaling.s, groups[sel],
                                                           SETTINGS["pooled_mae"]))
    assert out.folds[0].pooled_ridge != narrow_base.folds[0].pooled_ridge
    # ... in the core paired CI and the per-feature entry of the Boolean core target
    codes = np.unique(groups, return_inverse=True)[1]
    d = out.err_nonlinear[:, j] - out.err_ridge[:, j]
    want = weighted_patient_mean(*patient_means(d, codes, int(codes.max()) + 1))
    pf = out.per_feature["core_left"]
    assert pf["status"] == "OK" and pf["error"] == "brier" and np.isclose(pf["value"], want)
    assert np.isclose(out.criterion["core"]["core_left"]["estimate"], want)
    assert narrow_base.per_feature["core_left"]["error"] == "absolute"
    assert out.folds[0].per_target["core_left"]["error"] == "brier"


# ------------------------------------------------------------------------- the descriptive ensemble and cap hits
def test_the_ensemble_is_the_mean_of_the_seed_predictions_and_descriptive(nl, ridge, narrow_cfg, data,
                                                                          mean_error_base, narrow_base):
    A_cf, B, M, groups, folds = data
    out, ev = mean_error_base, mean_error_base.evaluated
    is_bool = np.array([k == "bool" for k in KINDS])
    assert out.pred_seeds.shape == (5, *B.shape)
    assert np.array_equal(out.pred_nonlinear, out.pred_seeds.mean(axis=0), equal_nan=True)
    assert np.array_equal(out.err_ensemble, nl.cell_errors(out.pred_nonlinear, B, ev, is_bool, "absolute"),
                          equal_nan=True)
    per_seed = [nl.cell_errors(P, B, ev, is_bool, "absolute") for P in out.pred_seeds]
    assert np.array_equal(out.err_nonlinear, np.mean(per_seed, axis=0), equal_nan=True)     # mean_error decides
    assert (out.err_ensemble[ev] <= out.err_nonlinear[ev] + 1e-12).all()                   # |mean p - y| <= mean|p - y|
    assert not np.allclose(out.err_ensemble[ev], out.err_nonlinear[ev])                    # and here they differ
    ens = out.ensemble
    assert (ens["exposure"], ens["decides"], ens["family"], ens["p_value"]) == ("descriptive", False, None, None)
    ts = ridge.fit_transitions(A_cf[0], A_cf, B, M, groups, folds, KINDS)
    for k, fr in out.folds.items():                         # the same pooled masked MAE ...
        sel = folds == k
        assert np.isclose(fr.pooled_ensemble, nl.pooled_masked_mae(out.err_ensemble[sel], ts.crossfit[k].scaling.s,
                                                                   groups[sel], SETTINGS["pooled_mae"]))
        assert ens["folds"][k]["pooled_ensemble"] == fr.pooled_ensemble and ens["folds"][k]["pooled_ridge"] == \
            fr.pooled_ridge
    for name in (n for n in narrow_cfg.core_subset if n in NAMES):     # ... and the same core paired CI
        j = NAMES.index(name)
        iv, _ = nl.paired_interval(out.err_ensemble[:, j] - out.err_ridge[:, j], groups)
        assert np.isclose(ens["core"][name]["estimate"], iv.estimate) and ens["core"][name]["scope"] == "pooled_oof"
    # under mean_prediction the ensemble is the deciding comparator itself
    assert np.array_equal(narrow_base.err_ensemble, narrow_base.err_nonlinear, equal_nan=True)
    assert narrow_base.ensemble["verdict_if_it_decided"]["better"] == narrow_base.criterion["better"]


def test_the_verdict_never_reads_the_ensemble(nl, narrow_cfg, data, mean_error_base, monkeypatch):
    A_cf, B, M, groups, folds = data
    monkeypatch.setattr(nl, "ensemble_prediction", lambda preds: np.mean(preds, axis=0) + 1.0e3)  # a far worse one
    out = nl.compare_nonlinear(A_cf, B, M, groups, folds, KINDS, settings=mean_error_base.settings, cfg=narrow_cfg,
                               names=NAMES)
    ens, before = out.ensemble, mean_error_base.ensemble
    assert all(f["pooled_ensemble"] > 10 * g["pooled_ensemble"] for f, g in zip(ens["folds"], before["folds"],
                                                                               strict=True))
    assert ens["folds_part"] is False and ens["verdict_if_it_decided"] == {"better": False, "h4_decision": "accepted"}
    # the deciding errors, the criterion and the per-feature entries are exactly those of the unchanged ensemble
    assert np.array_equal(out.err_nonlinear, mean_error_base.err_nonlinear, equal_nan=True)
    for a, b in ((out.criterion, mean_error_base.criterion), (out.per_feature, mean_error_base.per_feature)):
        assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def test_the_runtime_probe_extrapolates_and_reproduces_an_interrupted_unit(nl, stage, cfg, repo_root, monkeypatch):
    import importlib.util

    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS"):
        monkeypatch.delenv(var, raising=False)              # the probe pins them at import; restored afterwards
    spec = importlib.util.spec_from_file_location("nonlinear_probe", repo_root / "scripts/stress/nonlinear_probe.py")
    probe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(probe)
    settings = stage.overlay_settings(cfg)
    assert probe.runtime_env_threads() == {v: "8" for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                                            "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")}
    fits = [{"grid": g, "seconds": float(g + 1)} for g in range(len(cfg.grid))]
    ext = probe.extrapolate(cfg, settings, fits, [{"seconds": 1.0}, {"seconds": 3.0}, {"seconds": None}])
    per_point = cfg.n_outer * cfg.n_inner * len(settings.seeds)            # 5 x 4 x 5 = 100 fits per grid point
    assert ext["inner_seconds_per_unit"] == per_point * sum(f["seconds"] for f in fits)
    assert ext["refit_seconds_per_unit"] == {"min": 25.0, "mean": 50.0, "max": 75.0}
    assert ext["unit_seconds"]["mean"] == per_point * 10.0 + 50.0
    out = probe.resume_check(nl, cfg, settings, {"resume_rows": 60, "resume_rank": 2, "resume_max_epochs": 3},
                             KINDS, 0.8, SEED_SYNTHETIC)
    assert out["interrupted"] and out["rerun_equals_uninterrupted_without_runtime_seconds"]
    assert (out["small_unit"]["grid_points"], out["small_unit"]["max_epochs"]) == (1, 3)


def test_cap_hits_are_listed_per_fit_and_counted(nl, stage, narrow_cfg, narrow_base):
    best = np.full((1, 2, 2), np.nan)
    best[0, 0, 0], best[0, 0, 1], best[0, 1, 1] = 4, 4, 2
    assert nl.cap_hits(best, [4, 3], 4) == {"max_epochs": 4, "n_fits": 3, "n_hits": 2, "fits": [[0, 0, 0], [0, 0, 1]],
                                            "refit_seeds_at_cap": [0]}
    cap = SETTINGS["max_epochs"]
    for fr in narrow_base.folds.values():
        assert fr.cap_hits["fits"] == np.argwhere(fr.best_epochs == cap).tolist()
        assert fr.cap_hits["n_hits"] == len(fr.cap_hits["fits"])
        assert fr.cap_hits["n_fits"] == int(np.isfinite(fr.best_epochs).sum())
    hits = sum(fr.cap_hits["n_hits"] for fr in narrow_base.folds.values())
    fits = sum(fr.cap_hits["n_fits"] for fr in narrow_base.folds.values())
    assert hits > 0                                         # max_epochs 4 binds in this fixture
    report = stage.build_report(narrow_base, narrow_cfg, cell=CELL, seed=SEED, synthetic=True, inputs={})
    assert report["cap_hits"] == {"max_epochs": cap, "n_fits": fits, "n_hits": hits, "rate": hits / fits}
    assert [f["cap_hits"] for f in report["folds"]] == [fr.cap_hits for _, fr in sorted(narrow_base.folds.items())]


# -------------------------------------------------------------------------------------------------- the criterion
def _core(cfg, lower=-0.01, overrides=None):
    core = {n: {"status": "ok", "estimate": lower + 0.005, "lower": lower, "upper": lower + 0.01} for n in
            cfg.core_subset}
    core.update(overrides or {})
    return core


def test_exactly_four_of_five_folds_at_two_percent_pass(nl, cfg):
    ridge_mae = [100.0] * 5
    out = nl.evaluate_criterion(ridge_mae, [98.0, 97.0, 97.5, 96.0, 99.5], _core(cfg), cfg)
    assert out["n_folds_meeting"] == 4 and out["better"] is True and out["h4_decision"] == "not_accepted"
    assert out["folds"][0]["meets"] is True                 # exactly 2 % meets (>=)


def test_three_of_five_folds_fail(nl, cfg):
    out = nl.evaluate_criterion([100.0] * 5, [97.0, 97.0, 97.0, 99.0, 101.0], _core(cfg), cfg)
    assert out["n_folds_meeting"] == 3 and out["better"] is False and out["h4_decision"] == "accepted"


def test_four_meeting_folds_and_one_ne_fold_follow_the_documented_rule(nl, cfg):
    nan = float("nan")
    out = nl.evaluate_criterion([100.0] * 5, [97.0, 97.0, 97.0, 97.0, nan], _core(cfg), cfg)
    assert (out["n_folds_meeting"], out["n_folds_ne"], out["folds_part"]) == (4, 1, True)
    assert out["folds"][4]["meets"] is None and out["better"] is True and out["h4_decision"] == "not_accepted"
    assert nl.evaluate_criterion([100.0] * 5, [97.0, 97.0, 97.0, 101.0, nan], _core(cfg), cfg)["better"] == "NE"
    assert nl.evaluate_criterion([100.0] * 5, [97.0, 97.0, 101.0, 101.0, nan], _core(cfg), cfg)["better"] is False


def test_the_disclosure_flag_marks_a_verdict_resting_on_one_core_guard(nl, cfg):
    up = {"status": "ok", "estimate": 0.02, "lower": 0.001, "upper": 0.04}
    one = nl.evaluate_criterion([100.0] * 5, [90.0] * 5, _core(cfg, overrides={"core_right": up}), cfg)
    assert (one["folds_part"], one["h4_decision"]) == (True, "accepted")
    assert one["verdict_rests_on_single_target_guard"] is True and one["single_guard_target"] == "core_right"
    ne = {"status": "NE", "reason": "fixture"}              # without the guard H4 would be NE: it still rests on it
    with_ne = nl.evaluate_criterion([100.0] * 5, [90.0] * 5,
                                    _core(cfg, overrides={"core_right": up, "opacity_core": ne}), cfg)
    assert with_ne["h4_decision"] == "accepted" and with_ne["single_guard_target"] == "core_right"
    for core, pooled in ((_core(cfg, overrides={"core_right": up, "core_left": up}), [90.0] * 5),   # two guards
                         (_core(cfg, overrides={"core_right": up}), [100.0] * 5),                   # the folds fail
                         (_core(cfg), [90.0] * 5)):                                                # none degrades
        out = nl.evaluate_criterion([100.0] * 5, pooled, core, cfg)
        assert out["verdict_rests_on_single_target_guard"] is False and out["single_guard_target"] is None


def test_a_core_target_with_a_ci_above_zero_blocks(nl, cfg):
    core = _core(cfg, overrides={"core_right": {"status": "ok", "estimate": 0.02, "lower": 0.001, "upper": 0.04}})
    out = nl.evaluate_criterion([100.0] * 5, [90.0] * 5, core, cfg)
    assert out["core"]["core_right"]["degrades"] is True and out["better"] is False
    assert any("core_right" in r for r in out["reasons"])


def test_ne_propagates_and_false_dominates(nl, cfg):
    nan = float("nan")
    assert nl.evaluate_criterion([100.0] * 5, [97.0, 97.0, 97.0, nan, 101.0], _core(cfg), cfg)["better"] == "NE"
    ne_core = _core(cfg, overrides={"opacity_core": {"status": "NE", "reason": "fewer_than_95_percent_valid"}})
    out = nl.evaluate_criterion([100.0] * 5, [90.0] * 5, ne_core, cfg)
    assert out["better"] == "NE" and out["h4_decision"] == "NE" and out["core"]["opacity_core"]["degrades"] is None
    assert nl.evaluate_criterion([100.0] * 5, [97.0, 97.0, nan, 101.0, 101.0], ne_core, cfg)["better"] is False
    missing = {n: v for n, v in _core(cfg).items() if n != "core_left"}
    assert nl.evaluate_criterion([100.0] * 5, [90.0] * 5, missing, cfg)["better"] == "NE"
    assert nl.evaluate_criterion([0.0] + [100.0] * 4, [90.0] * 5, _core(cfg), cfg)["folds"][0]["meets"] is None


def test_core_targets_absent_from_the_targets_are_ne_in_a_run(base, cfg):
    crit = base.criterion
    core = crit["core"]
    absent = [n for n in cfg.core_subset if n not in NAMES]
    present = [n for n in cfg.core_subset if n in NAMES]
    assert absent and present
    for n in absent:
        assert core[n]["status"] == "NE" and core[n]["degrades"] is None
        assert core[n]["reason"] == "core_target_not_a_transition_target"
    assert all(core[n]["status"] == "ok" and isinstance(core[n]["degrades"], bool) for n in present)
    degraded = any(core[n]["degrades"] for n in present)
    assert crit["core_part"] == (False if degraded else "NE")
    # an NE core target never yields True: False only when a part is False, else NE
    assert crit["better"] == (False if degraded or crit["folds_part"] is False else "NE")


def test_a_failed_prediction_fold_makes_core_and_per_feature_ne(nl, cfg, narrow_cfg, settings, data, narrow_base,
                                                                 monkeypatch):
    A_cf, B, M, groups, folds = data
    real, refits = nl.train_network, []

    def broken_fold_2(*args, monitor=None, **kw):
        net = real(*args, monitor=monitor, **kw)
        if monitor is None:                                 # outer refits run five per fold, folds 0..4 in order
            refits.append(len(refits))
            if len(refits) == 11:                           # the first seed of fold 2 predicts NaN
                W, b = net.params[0]
                net.params[0] = (np.full_like(W, np.nan), b)
        return net

    monkeypatch.setattr(nl, "train_network", broken_fold_2)
    out = nl.compare_nonlinear(A_cf, B, M, groups, folds, KINDS, settings=settings, cfg=narrow_cfg, names=NAMES)
    assert len(refits) == 25
    assert np.isnan(out.folds[2].pooled_nonlinear) and out.criterion["folds"][2]["meets"] is None
    assert all(np.isfinite(out.folds[k].pooled_nonlinear) for k in (0, 1, 3, 4))
    assert out.failed_folds == {n: [2] for n in NAMES}       # never dropped: the fold is named for every target
    for name in ("box_union_fraction", "core_left"):
        assert narrow_base.criterion["core"][name]["status"] == "ok"
        iv = out.criterion["core"][name]
        assert iv["status"] == "NE" and iv["degrades"] is None and "fold(s) 2" in iv["reason"]
    for pf in out.per_feature.values():
        assert pf["status"] == "NE" and pf["value"] is None and pf["interval"] is None and "fold(s) 2" in pf["reason"]
    assert out.folds[2].per_target["core_left"]["status"] == "NE"
    assert out.criterion["better"] == (False if out.criterion["folds_part"] is False else "NE")
    # with only these two core targets and four meeting folds, the NaN fold leaves the criterion NE, never True
    two = dataclasses.replace(cfg, core_subset=("box_union_fraction", "core_left"))

    def strip(core):
        return {n: {k: v for k, v in iv.items() if k != "degrades"} for n, iv in core.items()}

    meeting = [100.0, 100.0, float("nan"), 100.0, 100.0]
    verdict = nl.evaluate_criterion([110.0] * 5, meeting, strip(out.criterion["core"]), two)
    assert verdict["core_part"] == "NE" and verdict["better"] == "NE" and verdict["h4_decision"] == "NE"
    assert nl.evaluate_criterion([110.0] * 5, meeting, strip(narrow_base.criterion["core"]), two)["core_part"] != "NE"


# ------------------------------------------------------------------------------------------------- settings hold
def test_missing_settings_raise_the_named_hold(nl, cfg):
    with pytest.raises(nl.SettingsPending) as exc:
        nl.settings_from_mapping({}, cfg)
    assert exc.value.missing == nl.SETTINGS_KEYS and nl.HOLD in str(exc.value)
    assert "bool_error" in nl.SETTINGS_KEYS and "ridge_comparator" in nl.SETTINGS_KEYS
    partial = {k: v for k, v in SETTINGS.items() if k not in ("optimizer", "paired_ci", "bool_error")}
    with pytest.raises(nl.SettingsPending) as exc:
        nl.settings_from_mapping(partial, cfg)
    assert exc.value.missing == ("optimizer", "bool_error", "paired_ci")
    with pytest.raises(ValueError, match="seeds"):
        nl.settings_from_mapping({**SETTINGS, "seeds": [1, 2, 3]}, cfg)
    with pytest.raises(ValueError, match="optimizer"):
        nl.settings_from_mapping({**SETTINGS, "optimizer": {"name": "adamw"}}, cfg)


def test_the_criterion_refuses_mixed_unit_means_and_unknown_error_terms(nl, cfg):
    for definition in ("cells_original_patient", "targets_original_study"):
        with pytest.raises(ValueError, match="§9.6"):
            nl.settings_from_mapping({**SETTINGS, "pooled_mae": definition}, cfg)
    with pytest.raises(ValueError, match="bool_error"):
        nl.settings_from_mapping({**SETTINGS, "bool_error": "squared"}, cfg)
    with pytest.raises(ValueError, match="paired_ci"):                  # its error is bool_error's
        nl.settings_from_mapping({**SETTINGS, "paired_ci": {**SETTINGS["paired_ci"], "metric": "absolute_error"}},
                                 cfg)
    assert nl.settings_from_mapping({**SETTINGS, "pooled_mae": "targets_standardized_study"}, cfg)
    with pytest.raises(ValueError, match="'per_fold' is undecided"):    # no multiplicity control: not accepted
        nl.settings_from_mapping({**SETTINGS, "paired_ci": {**SETTINGS["paired_ci"], "scope": "per_fold"}}, cfg)


def _opt(**over):
    return {"optimizer": {**SETTINGS["optimizer"], **over}}


@pytest.mark.parametrize("over, says", [
    (_opt(decay_biases="false"), "decay_biases must be true or false"),
    (_opt(decay_biases=0), "decay_biases must be true or false"),
    (_opt(beta1=1.0), "beta1 must be a number in"),
    (_opt(beta1="0.9"), "beta1 must be a number in"),
    (_opt(beta2=-0.1), "beta2 must be a number in"),
    (_opt(beta1=True), "beta1 must be a number in"),
    (_opt(eps=0.0), "eps must be a number > 0"),
    (_opt(eps=float("nan")), "eps must be a number > 0"),
    (_opt(lr=0.1), "exactly its constants"),
    ({"optimizer": {"name": "sgd", "momentum": -0.5, "decay_biases": False}}, "momentum must be a number >= 0"),
    ({"optimizer": {"name": "sgd", "momentum": "0.9", "decay_biases": False}}, "momentum must be a number >= 0"),
    ({"optimizer": ["adamw"]}, "optimizer must be a mapping"),
    ({"batch_size": True}, "batch_size must be an integer >= 1"),
    ({"batch_size": 32.0}, "batch_size must be an integer >= 1"),
    ({"batch_size": 0}, "batch_size must be an integer >= 1"),
    ({"max_epochs": "4"}, "max_epochs must be an integer >= 1"),
    ({"patience": -1}, "patience must be an integer >= 0"),
    ({"seeds": [0, 1, 2, 3, 4.0]}, "whole numbers"),
    ({"seeds": [0, 1, 2, 3, True]}, "whole numbers"),
    ({"seeds": [0, 1, 2, 3, -4]}, "whole numbers"),
    ({"seeds": "01234"}, "whole numbers"),
    ({"gelu": ["exact"]}, "gelu must be a string"),
    ({"pooled_mae": 7}, "pooled_mae must be a string"),
    ({"paired_ci": ["pooled_oof"]}, "paired_ci must be a mapping"),
])
def test_settings_types_and_ranges_are_strict(nl, stage, cfg, over, says):
    from cxr_audit.stageio.contract import ContractError

    with pytest.raises((TypeError, ValueError), match=says):
        nl.settings_from_mapping({**SETTINGS, **over}, cfg)
    with pytest.raises(ContractError, match=says):              # the stage refuses it before any NumPy work
        stage.resolve_settings({"nonlinear_settings": {**SETTINGS, **over}}, True, cfg)
    assert nl.settings_from_mapping({**SETTINGS, "patience": 0}, cfg).patience == 0


def test_only_the_crossfit_ridge_comparator_is_implemented(nl, stage, cfg, settings, data):
    with pytest.raises(nl.RidgeComparatorPending) as exc:
        nl.settings_from_mapping({**SETTINGS, "ridge_comparator": "encoder_conditional_t_f"}, cfg)
    assert nl.RIDGE_HOLD in str(exc.value) and "not implemented" in str(exc.value)
    for value in ("crossfit_tk", "anything_else", 3):        # not a known reading: a plain error, never the hold
        with pytest.raises(ValueError, match="must be one of") as exc:
            nl.settings_from_mapping({**SETTINGS, "ridge_comparator": value}, cfg)
        assert not isinstance(exc.value, nl.RidgeComparatorPending)
        assert all(v in str(exc.value) for v in nl.RIDGE_COMPARATORS)
    A_cf, B, M, groups, folds = data
    with pytest.raises(nl.RidgeComparatorPending):
        nl.compare_nonlinear(A_cf, B, M, groups, folds, KINDS, cfg=cfg, names=NAMES,
                             settings=dataclasses.replace(settings, ridge_comparator="encoder_conditional_t_f"))
    with pytest.raises(stage.PendingRidgeComparator, match=nl.RIDGE_HOLD):
        stage.resolve_settings({"nonlinear_settings": {**SETTINGS, "ridge_comparator": "encoder_conditional_t_f"}},
                               True, cfg)


def test_a_real_run_refuses_before_reading_data(stage, cfg, tmp_path, monkeypatch):
    from cxr_audit.stageio.contract import ContractError
    from cxr_audit.transition.nonlinear import HOLD

    monkeypatch.delenv("CXR_AUDIT_ALLOW_SYNTHETIC", raising=False)
    run = {"run_root": str(tmp_path), "cell": CELL, "seed": SEED}
    with pytest.raises(stage.AmendmentPending) as exc:      # the overlay is complete; the K43 amendment is pending
        stage.nonlinear_comparator_stage(**run)
    assert isinstance(exc.value, stage.PendingNonlinearSettings) and exc.value.missing == ()
    assert str(exc.value).startswith(f"{HOLD} (amendment K43 pending)") and "protocol/amendments.md" in str(exc.value)
    with pytest.raises(ContractError, match="only from configs/v4/nonlinear_comparator.yaml"):
        stage.nonlinear_comparator_stage(**run, nonlinear_settings=SETTINGS)
    # an incomplete overlay names every missing key, and an unknown key or a malformed value is refused, all before
    # the amendment hold
    for raw, missing, says in (
            ({k: v for k, v in cfg.raw_settings.items() if k not in ("patience", "bool_error")},
             ("patience", "bool_error"), "patience, bool_error"),
            ({**cfg.raw_settings, "momentum": 0.9}, None, r"unknown key\(s\) \['momentum'\]"),
            ({**cfg.raw_settings, "batch_size": "256"}, None, "batch_size must be an integer")):
        monkeypatch.setattr(stage, "load_config", lambda raw=raw: dataclasses.replace(cfg, raw_settings=raw))
        with pytest.raises(ContractError, match=says) as exc:
            stage.nonlinear_comparator_stage(**run)
        assert not isinstance(exc.value, stage.AmendmentPending)
        assert getattr(exc.value, "missing", None) == missing
    assert not any(tmp_path.iterdir())                      # nothing written


def test_settings_come_from_the_v4_overlay_never_from_the_base(nl, stage, cfg, tmp_path, repo_root):
    import yaml

    from cxr_audit.provenance.hashing import sha256_json

    decided = stage.overlay_settings(cfg)
    assert stage.resolve_settings({}, True, cfg) == decided                 # a synthetic run without its own settings
    assert (decided.batch_size, decided.max_epochs, decided.patience, decided.seed_combination) == (256, 1000, 20,
                                                                                                    "mean_error")
    assert cfg.overlay == {"path": "configs/v4/nonlinear_comparator.yaml", "section": "comparators.nonlinear",
                           "sha256": sha256_json(dict(cfg.raw_settings))}
    assert cfg.sections[stage.CONFIG_SOURCE] == cfg.raw_settings            # so config_sha256 binds it too
    assert stage.settings_source(json.loads(json.dumps(decided.to_dict())), cfg) == stage.CONFIG_SOURCE
    assert stage.settings_source(nl.settings_from_mapping(SETTINGS, cfg).to_dict(), cfg) == stage.SYNTHETIC_SOURCE
    base = yaml.safe_load((repo_root / "configs" / "transition.yaml").read_text(encoding="utf-8"))
    base["comparators"]["nonlinear"]["patience"] = 20                        # a training setting in the 3.0.0 base
    (tmp_path / "transition.yaml").write_text(yaml.safe_dump(base), encoding="utf-8")
    with pytest.raises(ValueError, match="live only in configs/v4/nonlinear_comparator.yaml"):
        nl.load_config(tmp_path / "transition.yaml")
    for doc, says in (({"comparators": {"nonlinear": dict(cfg.raw_settings)}, "extra": 1}, "exactly comparators"),
                      ({"comparators": {"nonlinear": dict(cfg.raw_settings), "ridge": {}}}, "exactly comparators"),
                      ({"comparators": ["nonlinear"]}, "exactly comparators"),
                      ({"comparators": {"nonlinear": ["adamw"]}}, "must be a mapping")):
        (tmp_path / "bad.yaml").write_text(yaml.safe_dump(doc), encoding="utf-8")
        with pytest.raises(nl.SettingsOverlayError, match=says):
            nl.load_config(overlay=tmp_path / "bad.yaml")
    # the recorded path is the overlay actually read: repo-relative inside the repository, else absolute
    (tmp_path / "good.yaml").write_text(yaml.safe_dump({"comparators": {"nonlinear": dict(cfg.raw_settings)}}),
                                        encoding="utf-8")
    other = nl.load_config(overlay=tmp_path / "good.yaml")
    assert other.overlay["path"] == (tmp_path / "good.yaml").resolve().as_posix()
    assert other.raw_settings == cfg.raw_settings and stage.config_source(other) in other.sections
    assert nl.load_config(overlay=repo_root / "configs" / "v4" / "nonlinear_comparator.yaml").overlay == cfg.overlay
    absent = nl.load_config(overlay=tmp_path / "absent.yaml")               # no overlay: every setting pending
    assert absent.raw_settings == {}
    with pytest.raises(stage.PendingNonlinearSettings) as exc:
        stage.overlay_settings(absent)
    assert exc.value.missing == nl.SETTINGS_KEYS


def test_flag_misuse_and_bad_settings_files_are_refused_not_raised(stage, tmp_path, monkeypatch, capsys):
    cli = require_module("cxr_audit.cli")
    from cxr_audit.stageio.common import Context
    from cxr_audit.stageio.layout import Layout

    args = ["S12", "--cell", CELL, "--seed", str(SEED), "--run-root", str(tmp_path)]
    assert cli.main([*args, "--nonlinear-settings", "s.json"]) == 4
    assert "refused: --nonlinear-settings needs --nonlinear-comparator" in capsys.readouterr().err
    monkeypatch.setattr(stage, "context", lambda options: Context(Layout(tmp_path), True, None))
    (tmp_path / "bad.json").write_text("{not json", encoding="utf-8")
    (tmp_path / "list.json").write_text("[1, 2]", encoding="utf-8")
    (tmp_path / "held.json").write_text(json.dumps({**SETTINGS, "ridge_comparator": "encoder_conditional_t_f"}),
                                        encoding="utf-8")
    for name, says in (("missing.json", "cannot be read as JSON"), ("bad.json", "cannot be read as JSON"),
                       ("list.json", "must be a JSON object"), ("held.json", "PENDING_RIDGE_COMPARATOR_DECISION")):
        assert cli.main([*args, "--nonlinear-comparator", "--nonlinear-settings", str(tmp_path / name)]) == 4
        err = capsys.readouterr().err
        assert "refused" in err and says in err and "Traceback" not in err
    assert not (tmp_path / "crossfit").exists()


# ------------------------------------------------------------------------------------------ receipt and F2 entries
@pytest.fixture
def authority(stage, monkeypatch):
    """The fixture's three targets as the registry's transition targets (names, kinds and primary transforms in this
    order): the authority the freeze checks bind the comparator files to (integrator finding R5)."""

    from cxr_audit.transition.transforms import primary_for

    targets = [SimpleNamespace(name=nm, kind=k, target_transform=primary_for(k)) for nm, k in zip(NAMES, KINDS,
                                                                                                  strict=True)]
    monkeypatch.setattr(stage, "load_registry", lambda: "the fixture registry")
    monkeypatch.setattr(stage, "transition_targets", lambda registry: targets)
    return targets


def _fake_inputs(stage, root):
    from cxr_audit.provenance.hashing import sha256_file
    from cxr_audit.stageio.layout import Layout

    out = {}
    for key, rel in stage.expected_inputs(Layout(root), CELL, SEED).items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(f"fixture bytes of {key}".encode())
        out[key] = {"path": rel, "sha256": sha256_file(path)}
    return out


def _write_unit(stage, ridge, cfg, comp, mapper, data, a_full, root, *, synthetic=True, relabel=None):
    """A complete comparator unit in ``root``: fixture bytes for every input except the S12 receipt (its targets and
    train row count) and ``T`` (the real full-train transition of ``data``), then the mapper artifact, its receipt and
    the comparator receipt, published as the stage publishes them. Returns the inputs and the comparator report."""

    from cxr_audit.provenance.hashing import sha256_file
    from cxr_audit.stageio.common import save_transition
    from cxr_audit.stageio.layout import Layout, write_json

    layout, (A_cf, B, M, groups, folds) = Layout(root), data
    inputs = _fake_inputs(stage, root)
    s12 = write_json(stage.receipt_path(layout, CELL, SEED), {"stage": "S12", "n_train_rows": int(B.shape[0]),
                                                              "targets": list(NAMES)})
    inputs["transition_fit"] = {"path": s12.relative_to(root).as_posix(), "sha256": sha256_file(s12)}
    t_path = save_transition(layout.transition(CELL, SEED, "full"),
                             ridge.fit_transitions(a_full, A_cf, B, M, groups, folds, KINDS).full)
    inputs["transition_full"] = {"path": t_path.relative_to(root).as_posix(), "sha256": sha256_file(t_path)}
    artifact, receipt, block = stage.mapper_documents(mapper, cfg, layout, cell=CELL, seed=SEED, synthetic=synthetic,
                                                      inputs=inputs)
    assert stage.publish(stage.mapper_path(layout, CELL, SEED), artifact)
    assert stage.publish(stage.mapper_receipt_path(layout, CELL, SEED), receipt)
    report = stage.build_report(relabel or comp, cfg, cell=CELL, seed=SEED, synthetic=synthetic, inputs=inputs,
                                full_train=block)
    assert stage.publish(stage.comparator_path(layout, CELL, SEED), report)
    return inputs, report


def _without_runtime_contract(stage, raw):
    """A comparator receipt's canonical bytes without what only the /6 runtime contract makes attempt-specific: its
    ``rq2_runtime`` accounting (attempt, evidence hashes) and the ordinary ``runtime_seconds`` (null unless
    ``MEASURED``). Every other byte, the diagnostic final-call seconds included, stays compared."""

    doc = json.loads(raw)
    measured = doc.pop(stage.RQ2_KEY)["status"] == "MEASURED"
    for f in [*doc["folds"], *([doc["full_train_mapper"]] if doc["full_train_mapper"] is not None else [])]:
        assert f.pop("runtime_seconds") == (f[stage.DIAGNOSTIC] if measured else None)    # dropped only once checked
    return stage.receipt_bytes(doc)


def _assert_outputs(stage, outputs, want):
    """The mapper and its receipt byte for byte ``want``'s; the comparator receipt too, but for its runtime contract."""

    got = {p.name: p.read_bytes() for p in outputs}
    assert sorted(got) == sorted(want)
    for name, raw in got.items():
        assert (_without_runtime_contract(stage, raw) == _without_runtime_contract(stage, want[name])
                if name == stage.NAME else raw == want[name]), name


def _attempt_outputs(stage, attempt, outputs, want):
    """The attempt receipt names the mapper files as ``want`` holds them and the comparator receipt as published."""

    from cxr_audit.provenance.hashing import sha256_bytes

    on_disk = {p.name: sha256_bytes(p.read_bytes()) for p in outputs}
    assert attempt["outputs"] == {**{n: sha256_bytes(b) for n, b in want.items() if n != stage.NAME},
                                  stage.NAME: on_disk[stage.NAME]}


def _admit(stage, root, cfg):
    """The RQ2 runtime through every enforcing reader, on a run root the stage wrote: check_report passes, the freeze
    closure (``freeze.nonlinear_comparator_items`` and ``resolve``, the unit listed as synthetic) binds the receipt,
    and :func:`rq2_runtime` returns what it admits."""

    freeze = require_module("cxr_audit.stageio.freeze")
    from cxr_audit.provenance.hashing import sha256_file
    from cxr_audit.stageio.common import Context
    from cxr_audit.stageio.layout import Layout, write_json
    from cxr_audit.stageio.synthetic import MARKER

    layout = Layout(root)
    path = stage.comparator_path(layout, CELL, SEED)
    check = {"synthetic": True, "run_root": root, "cfg": cfg}
    stage.check_report(path, CELL, SEED, **check)
    write_json(root / MARKER, {stage.SYNTHETIC_UNITS_KEY: [[CELL, SEED]]})
    ctx = Context(layout, True, None)
    bound = freeze.resolve(ctx, freeze.nonlinear_comparator_items(ctx, SimpleNamespace(seeds={CELL: (SEED,)})),
                           "FROZEN.json", ["other"])[0]["other"]
    assert bound[path.relative_to(root).as_posix()] == sha256_file(path)
    return stage.rq2_runtime(path, CELL, SEED, **check)


def _withheld(stage, root, cfg, says, typed=None):
    """Every enforcing reader withholds the runtime for the named reason ``says``: check_report and the freeze closure
    refuse, and :func:`rq2_runtime` raises ``typed`` (by default :class:`RuntimeAdmissionRefused`)."""

    freeze = require_module("cxr_audit.stageio.freeze")
    from cxr_audit.stageio.common import Context
    from cxr_audit.stageio.layout import Layout, write_json
    from cxr_audit.stageio.synthetic import MARKER

    layout = Layout(root)
    path = stage.comparator_path(layout, CELL, SEED)
    check = {"synthetic": True, "run_root": root, "cfg": cfg}
    with pytest.raises(stage.ContractError, match=says):
        stage.check_report(path, CELL, SEED, **check)
    write_json(root / MARKER, {stage.SYNTHETIC_UNITS_KEY: [[CELL, SEED]]})
    ctx = Context(layout, True, None)
    with pytest.raises(freeze.FreezeError, match=says):
        freeze.resolve(ctx, freeze.nonlinear_comparator_items(ctx, SimpleNamespace(seeds={CELL: (SEED,)})),
                       "FROZEN.json", ["other"])
    with pytest.raises(typed or stage.RuntimeAdmissionRefused, match=says) as exc:
        stage.rq2_runtime(path, CELL, SEED, **check)
    assert type(exc.value) is (typed or stage.RuntimeAdmissionRefused)


def _ne(got, reasons):
    """An NE runtime with exactly ``reasons``: no value, the first reason named, the diagnostic kept."""

    assert (got["status"], got["value"], got["reason"], got["reasons"]) == ("NE", None, reasons[0], reasons), got
    assert got["diagnostic"]["diagnostic_final_call_seconds"]["full_train_mapper"] == 0.0     # the frozen clock



def test_report_binds_inputs_mode_criterion_and_descriptive_train_entries(nl, ridge, stage, cfg, base, base_mapper,
                                                                         data, a_full, authority, tmp_path):
    rr = require_module("cxr_audit.eval.results_record")
    from cxr_audit.stageio.contract import ContractError
    from cxr_audit.stageio.layout import Layout

    inputs, report = _write_unit(stage, ridge, cfg, base, base_mapper, data, a_full, tmp_path)
    path = stage.comparator_path(Layout(tmp_path), CELL, SEED)
    check = {"synthetic": True, "run_root": tmp_path, "cfg": cfg}
    stage.check_report(path, CELL, SEED, **check)
    assert report["settings_source"] == stage.SYNTHETIC_SOURCE and report["inputs"] == inputs
    with pytest.raises(ContractError, match="synthetic is True, not False"):
        stage.check_report(path, CELL, SEED, **{**check, "synthetic": False})
    f2 = report[stage.TRAIN_OOF]
    assert "f2_per_feature" not in report and sorted(e["feature"] for e in f2.values()) == sorted(NAMES)
    for eid, est in f2.items():            # PI decision Q17 and the a332837 finding: descriptive, never an F2 member
        assert est["estimand"] == nl.F2_ESTIMAND and est["family"] is None and "candidate_family" not in est
        assert "hold" not in est and est["source"]["pointer"] == f"/{stage.TRAIN_OOF}/{eid}"
        assert est["p_value"] is None and est["p_value_status"] is None and est["exposure"] == "descriptive"
        assert est["partition"] == "train" and eid.endswith(".train") and est["status"] in ("OK", "NE")
        assert not rr.in_family_scope({"eligible_targets": {"by_cell": {CELL: list(NAMES)}}}, "F2", est)
        if est["status"] == "OK":
            assert est["ci"]["replicates"] == 2000 and est["ci"]["lower"] <= est["value"] <= est["ci"]["upper"]
    bad = []
    rr._check_p_values({"estimates": f2, "tests": {}}, bad)
    assert bad == []
    assert report["executed_pipeline_stays_affine"] is True and report["partition"] == "train"
    assert report["bootstrap"] == {"replicates": 2000, "seed": 20260906, "confidence": 0.95}     # §13.1 (record 2.1)
    assert report["settings_overlay"] == dict(cfg.overlay) and report["config_sha256"][stage.CONFIG_SOURCE] == \
        cfg.overlay["sha256"]
    # the ensemble is descriptive and outside every family: no estimate entry, no family, no p-value
    ens = report["ensemble"]
    assert (ens["exposure"], ens["decides"], ens["family"], ens["p_value"]) == ("descriptive", False, None, None)
    assert "estimand" not in ens and all(e["feature"] in NAMES for e in f2.values()) and len(f2) == len(NAMES)
    assert report["verdict_rests_on_single_target_guard"] is report["criterion"]["verdict_rests_on_single_target_guard"]
    original = path.read_text(encoding="utf-8")
    # an input file changed after the run: a transition, a latent table, its sidecar and logits, train B, the
    # allocations
    for key in ("transition_fold1", "latent_fold3", "latent_fold3_sidecar", "latent_full_logits", "b_train",
                "allocations"):
        changed = tmp_path / inputs[key]["path"]
        keep = changed.read_bytes()
        changed.write_bytes(keep + b"!")
        with pytest.raises(ContractError, match=f"{key}.*no longer matches"):
            stage.check_report(path, CELL, SEED, **check)
        changed.write_bytes(keep)
    stage.check_report(path, CELL, SEED, **check)
    first = next(iter(f2))
    oof = stage.TRAIN_OOF
    for mutate, says in ((lambda r: r.update(settings_source=stage.CONFIG_SOURCE), "settings_source"),
                         # the train out-of-fold entries stay descriptive (PI decision Q17)
                         (lambda r: r[oof][first].update(family="F2"), "must stay descriptive"),
                         (lambda r: r[oof][first].update(candidate_family="F2"), "must stay descriptive"),
                         (lambda r: r[oof][first].update(p_value=0.01, p_value_status="PROPOSED"),
                          "must stay descriptive"),
                         (lambda r: r[oof][first].update(partition="test"), "must stay descriptive"),
                         (lambda r: r[oof][first].update(exposure="secondary"), "must stay descriptive"),
                         (lambda r: r[oof].update({first.replace(".train", ".test"): r[oof].pop(first)}),
                          "one entry per target"),
                         (lambda r: r.update(f2_per_feature=r[oof]), "f2_per_feature is retired"),
                         # the unit's full-train mapper block (PI decision Q17)
                         (lambda r: r.update(full_train_mapper=None), "must bind the unit's frozen full-train mapper"),
                         (lambda r: r["full_train_mapper"]["artifact"].update(sha256="0" * 64),
                          r"full_train_mapper.artifact: .* no longer matches"),
                         (lambda r: r["full_train_mapper"]["receipt"].update(path="elsewhere.json"),
                          "full_train_mapper.receipt must name"),
                         (lambda r: r.pop("inputs"), "inputs must bind"),
                         (lambda r: r["criterion"].update(better=r["better"] is not True) or
                          r.update(better=r["better"] is not True), "criterion better"),
                         # completeness: removal and emptying
                         (lambda r: r[oof].pop(first), "one entry per target"),
                         (lambda r: r.update({oof: {}}), "one entry per target"),
                         (lambda r: r["failed_folds"].pop(NAMES[0]), "failed_folds must map every target"),
                         (lambda r: r.update(failed_folds={}), "failed_folds must map every target"),
                         (lambda r: r["folds"][0]["per_target"].pop(NAMES[1]), r"folds\[0\].per_target"),
                         (lambda r: r["folds"][2].update(per_target={}), r"folds\[2\].per_target"),
                         (lambda r: r["folds"][1]["per_target"][NAMES[2]].pop("status"), r"folds\[1\].per_target"),
                         (lambda r: r["folds"].pop(), "one record per outer fold"),
                         (lambda r: r["criterion"]["core"].pop("core_left"), "one interval per core-subset target"),
                         (lambda r: r.update(targets=[]), "targets must list"),
                         # the overlay record, the disclosure flag, the ensemble and the cap hits
                         (lambda r: r["settings_overlay"].update(sha256="0" * 64), "settings_overlay is"),
                         (lambda r: r["criterion"].update(verdict_rests_on_single_target_guard=True),
                          "criterion verdict_rests_on_single_target_guard recomputes"),
                         (lambda r: r.update(single_guard_target="core_left"), "top-level single_guard_target"),
                         (lambda r: r["ensemble"].update(family="F2"), "ensemble must stay descriptive"),
                         (lambda r: r["ensemble"].update(decides=True), "ensemble must stay descriptive"),
                         (lambda r: r["ensemble"]["verdict_if_it_decided"].update(better="tampered"),
                          "ensemble verdict_if_it_decided recomputes"),
                         (lambda r: r["folds"][0]["cap_hits"].update(n_hits=r["folds"][0]["cap_hits"]["n_hits"] + 1),
                          r"folds\[0\].cap_hits recompute"),
                         (lambda r: r["folds"][1]["cap_hits"]["fits"].append([9, 9, 9]),
                          r"folds\[1\].cap_hits recompute"),
                         (lambda r: r["folds"][2]["cap_hits"]["refit_seeds_at_cap"].append(9),
                          r"folds\[2\].cap_hits recompute"),
                         (lambda r: r["cap_hits"].update(rate=-1.0), "cap_hits recomputes to"),
                         (lambda r: r["cap_hits"].update(n_fits=r["cap_hits"]["n_fits"] + 1), "cap_hits recomputes to"),
                         (lambda r: r["cap_hits"].update(max_epochs=999), "cap_hits recomputes to"),
                         # an absent target's interval dropped: its NE is unchanged, so only the target set shows it
                         (lambda r: r["ensemble"]["core"].pop("opacity_core"),
                          "ensemble.core must hold one interval per core-subset target"),
                         (lambda r: r["ensemble"]["folds"][0].update(pooled_ensemble=12345.0),
                          r"ensemble.folds\[0\] pooled_ridge/pooled_ensemble differ from folds\[0\]"),
                         (lambda r: r["folds"][3].update(pooled_ridge=12345.0),
                          r"ensemble.folds\[3\] pooled_ridge/pooled_ensemble differ from folds\[3\]")):
        tampered = json.loads(original)
        mutate(tampered)
        path.write_text(json.dumps(tampered), encoding="utf-8")
        with pytest.raises(ContractError, match=says):
            stage.check_report(path, CELL, SEED, **check)
    with pytest.raises(ContractError, match="has no nonlinear comparator: PI decision Q18"):
        stage.check_report(path, CELL, 23, **check)


def test_a_real_receipt_needs_the_overlay_settings_and_waits_for_the_amendment(nl, ridge, stage, cfg, base,
                                                                               base_mapper, data, a_full, authority,
                                                                               tmp_path):
    from cxr_audit.stageio.contract import ContractError
    from cxr_audit.stageio.layout import Layout, write_json
    from cxr_audit.transition.nonlinear import HOLD

    decided = stage.overlay_settings(cfg)
    # the fixture comparison and its full-train mapper relabelled with the overlay's settings (the comparison's cap
    # hits recounted at their max_epochs), so both receipts form one consistent real chain
    relabelled = dataclasses.replace(base, settings=decided, folds={
        k: dataclasses.replace(fr, cap_hits=nl.cap_hits(fr.best_epochs, fr.refit_epochs, decided.max_epochs))
        for k, fr in base.folds.items()})
    inputs, report = _write_unit(stage, ridge, cfg, base, dataclasses.replace(base_mapper, settings=decided), data,
                                 a_full, tmp_path, synthetic=False, relabel=relabelled)
    assert report["synthetic"] is False and report["settings_source"] == stage.CONFIG_SOURCE
    assert report["settings_overlay"] == dict(cfg.overlay)
    path = stage.comparator_path(Layout(tmp_path), CELL, SEED)
    check = {"synthetic": False, "run_root": tmp_path}
    with pytest.raises(ContractError) as exc:               # the overlay's settings, refused for the amendment alone
        stage.check_report(path, CELL, SEED, cfg=cfg, **check)
    assert str(exc.value) == f"{path.name}: {stage.AmendmentPending()}"
    rec = stage.mapper_receipt_path(Layout(tmp_path), CELL, SEED)
    with pytest.raises(ContractError) as exc:               # the real mapper receipt too, for the amendment alone
        stage.check_mapper(rec, CELL, SEED, cfg=cfg, **check)
    assert str(exc.value) == f"{rec.name}: {stage.AmendmentPending()}"
    other = dataclasses.replace(cfg, raw_settings={**cfg.raw_settings, "max_epochs": 999})
    with pytest.raises(ContractError, match="recorded settings differ from configs/v4/nonlinear_comparator.yaml"):
        stage.check_report(path, CELL, SEED, cfg=other, **check)
    incomplete = dataclasses.replace(cfg, raw_settings={k: v for k, v in cfg.raw_settings.items() if k != "gelu"})
    with pytest.raises(ContractError, match=f"a real receipt needs the settings of .*{HOLD}.*gelu"):
        stage.check_report(path, CELL, SEED, cfg=incomplete, **check)
    synthetic_settings = stage.build_report(base, cfg, cell=CELL, seed=SEED, synthetic=False, inputs=inputs,
                                            full_train=report["full_train_mapper"])
    write_json(path, synthetic_settings)
    with pytest.raises(ContractError, match="settings_source is 'synthetic nonlinear_settings'.*differ.*K43 pending"):
        stage.check_report(path, CELL, SEED, cfg=cfg, **check)


def test_the_receipt_is_created_exclusively_and_never_replaced(stage, cfg, base, tmp_path, monkeypatch):
    journal = require_module("cxr_audit.cloud.wave_journal")
    from cxr_audit.stageio.layout import Layout, write_json

    report = stage.build_report(base, cfg, cell=CELL, seed=SEED, synthetic=True, inputs=_fake_inputs(stage, tmp_path))
    canonical = write_json(tmp_path / "canonical.json", report).read_bytes()     # the receipt's established bytes
    path = stage.comparator_path(Layout(tmp_path), CELL, SEED)
    assert stage.publish(path, report) is True and path.read_bytes() == canonical   # absent: created
    links, real_create = [], journal.create_exclusive
    monkeypatch.setattr(journal, "create_exclusive", lambda p, doc: links.append(p) or real_create(p, doc))
    stamp = path.stat().st_mtime_ns
    assert stage.publish(path, report) is False                                     # identical: kept, not rewritten
    assert links == [path] and path.read_bytes() == canonical and path.stat().st_mtime_ns == stamp
    with pytest.raises(stage.ReceiptDiffers, match="preserved, never replaced"):
        stage.publish(path, {**report, "seed": SEED + 1})                           # different: refused, kept
    assert path.read_bytes() == canonical and path.stat().st_mtime_ns == stamp
    assert not [p.name for p in path.parent.iterdir() if p.name.startswith(".")]   # no temporary file left behind


@LINUX_INGRESS
def test_the_stage_end_to_end_on_a_synthetic_run_root(nl, ridge, stage, cfg, narrow_cfg, data, tmp_path,
                                                      monkeypatch):
    fitting = require_module("cxr_audit.stageio.fitting")
    from cxr_audit.provenance.hashing import sha256_file
    from cxr_audit.stageio.common import Context, save_transition
    from cxr_audit.stageio.contract import ContractError
    from cxr_audit.stageio.layout import Layout, write_json
    from cxr_audit.transition.transforms import primary_for

    A_cf, B, M, groups, folds = data
    n = B.shape[0]
    ids = [f"s{i:04d}" for i in range(n)]                   # sorted: the common ids keep the fixture's row order
    layout = Layout(tmp_path)
    targets = [SimpleNamespace(name=nm, kind=k, target_transform=primary_for(k)) for nm, k in zip(NAMES, KINDS,
                                                                                                  strict=True)]
    tables = {fit: SimpleNamespace(sample_ids=ids, A=A, fit_id=fit, logits=None)
              for fit, A in (("full", A_cf[0]), *((f"fold{k}", A_cf[k]) for k in range(5)))}
    alloc = {"now": SimpleNamespace(split=np.array(["validation_select"] + ["train"] * (n - 1)), patient_ids=groups,
                                    outer_fold=folds)}
    btab = SimpleNamespace(values=B, M=M, kinds=KINDS)
    order, real_sha256_file = [], stage.sha256_file         # the real-input hold, input hashes and reads, in order

    def latents(ctx, cell, seed, part):
        order.append("latents")
        return tables if part == "train" else pytest.fail("only train latents may be read")

    def allocations(lay, allow_synthetic):
        order.append("allocations")
        return SimpleNamespace(rows=lambda r: alloc["now"] if list(r) == ids else pytest.fail("unexpected rows"))

    monkeypatch.setattr(stage, "context", lambda options: Context(layout, True, None))
    monkeypatch.setattr(stage, "load_config", lambda: narrow_cfg)
    monkeypatch.setattr(stage, "transition_targets", lambda registry: targets)
    monkeypatch.setattr(stage, "read_manifest", lambda lay, ds, allow_synthetic, registry: order.append("hold"))
    monkeypatch.setattr(stage, "sha256_file", lambda p: order.append("hash") or real_sha256_file(p))
    monkeypatch.setattr(fitting, "_latents", latents)
    monkeypatch.setattr(stage, "read_allocations", allocations)
    # the files behind the (stubbed) latent, B and allocation readers, which the receipt binds by SHA-256
    evaluation = [k for k in stage.expected_inputs(layout, CELL, SEED) if not k.startswith("transition")]
    fits = ("full", "fold0", "fold1", "fold2", "fold3", "fold4")          # each A table, its logits and sidecar
    assert sorted(evaluation) == sorted(["allocations", "allocations_manifest", "b_manifest", "b_train",
                                         *(f"latent_{f}{s}" for f in fits for s in ("", "_logits", "_sidecar"))])
    for key in evaluation:
        p = stage.input_paths(layout, CELL, SEED)[key]
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(f"stub bytes of {key}".encode())
    monkeypatch.setattr(stage, "read_b_table", lambda lay, ds, parts, allow_synthetic, registry: order.append("B") or
                        SimpleNamespace(select=lambda names: SimpleNamespace(rows=lambda r: btab)
                                        if list(names) == list(NAMES) and parts == ["train"]
                                        else pytest.fail("unexpected B read")))
    writes, published, real_publish = [], [], stage.publish

    def publishing(p, r):
        writes.append(p)
        published.append(real_publish(p, r))
        return published[-1]

    monkeypatch.setattr(stage, "publish", publishing)
    ts = ridge.fit_transitions(A_cf[0], A_cf, B, M, groups, folds, KINDS,
                               transforms=[t.target_transform for t in targets])
    for k in range(5):
        save_transition(layout.transition(CELL, SEED, f"fold{k}"), ts.crossfit[k])
    save_transition(layout.transition(CELL, SEED, "full"), ts.full)        # S12's T (on the "full" table)
    fast = {**SETTINGS, "max_epochs": 2}
    run = {"run_root": str(tmp_path), "cell": CELL, "seed": SEED, "nonlinear_settings": fast}
    out_path = stage.comparator_path(layout, CELL, SEED)
    unit = [stage.mapper_path(layout, CELL, SEED), stage.mapper_receipt_path(layout, CELL, SEED), out_path]
    with pytest.raises(ContractError, match="transition_fit.json is missing: run S12 first"):
        stage.nonlinear_comparator_stage(**run)
    assert order == ["hold"]                                # refused after the hold, before any input is read
    receipt = stage.receipt_path(layout, CELL, SEED)
    write_json(receipt, {"n_train_rows": n - 1, "targets": list(NAMES)})
    with pytest.raises(ContractError, match="fits and evaluates on train rows only"):
        stage.nonlinear_comparator_stage(**run)
    alloc["now"] = SimpleNamespace(split=np.array(["train"] * n), patient_ids=groups, outer_fold=folds)
    with pytest.raises(ContractError, match="other train rows or targets"):
        stage.nonlinear_comparator_stage(**run)
    write_json(receipt, {"n_train_rows": n, "targets": list(NAMES)})
    f0, f1 = layout.transition(CELL, SEED, "fold0"), layout.transition(CELL, SEED, "fold1")
    b0, b1 = f0.read_bytes(), f1.read_bytes()
    f0.write_bytes(b1)
    f1.write_bytes(b0)                                      # stored T_0 and T_1 swapped
    with pytest.raises(ContractError, match="T_0 was not fitted on fold 0"):
        stage.nonlinear_comparator_stage(**run)
    assert writes == [] and not out_path.exists()           # a refusal writes nothing
    f0.write_bytes(b0)
    f1.write_bytes(b1)
    # an input changed while it is read (a logits companion after the latent reader returned, the allocation manifest
    # before its reader runs, train B after its reader returned) or after the fit and before the receipt is written
    # (the S12 receipt) refuses the run; nothing is written
    paths = stage.input_paths(layout, CELL, SEED)
    kept = {}

    def rewrite(key):
        kept[key] = paths[key].read_bytes()
        paths[key].write_bytes(kept[key] + b" rewritten")

    read_b, compare = stage.read_b_table, stage.compare_nonlinear
    for key, owner, name, mutating, when in (
            ("latent_fold1_logits", fitting, "_latents", lambda *a: (latents(*a), rewrite("latent_fold1_logits"))[0],
             "while the comparator read them"),
            ("allocations_manifest", stage, "read_allocations",
             lambda lay, allow_synthetic: rewrite("allocations_manifest") or allocations(lay, allow_synthetic),
             "while the comparator read them"),
            ("b_train", stage, "read_b_table", lambda *a, **kw: (read_b(*a, **kw), rewrite("b_train"))[0],
             "while the comparator read them"),
            ("transition_fit", stage, "compare_nonlinear",
             lambda *a, **kw: (compare(*a, **kw), rewrite("transition_fit"))[0], "before the receipt was written")):
        before = getattr(owner, name)
        monkeypatch.setattr(owner, name, mutating)
        said = ("no mapper, receipt or attempt receipt was written; the completed fit records, their started markers "
                "and timing sidecars stay" if key == "transition_fit"
                else "nothing was written")                 # the fits ran on the bound bytes
        with pytest.raises(stage.InputsChanged, match=f"changed {when}; {said}") as exc:
            stage.nonlinear_comparator_stage(**run)
        assert exc.value.keys == (key,) and writes == [] and not out_path.exists()
        monkeypatch.setattr(owner, name, before)
        paths[key].write_bytes(kept.pop(key))
    order.clear()
    report = stage.nonlinear_comparator_stage(**run)
    assert writes == unit and published == [True] * 3       # the mapper and its receipt, then the comparator receipt
    mapper_bytes = [p.read_bytes() for p in unit[:2]]
    # the hold first; every input other than the receipt hashed before any reader, all rehashed after the reads and
    # again before the write
    assert order == ["hold", *["hash"] * (len(paths) - 1), "latents", "allocations", "B", *["hash"] * (2 * len(paths))]
    assert report["synthetic"] is True and report["settings_source"] == stage.SYNTHETIC_SOURCE
    assert report["inputs"]["transition_fit"] == {"path": receipt.relative_to(tmp_path).as_posix(),
                                                  "sha256": sha256_file(receipt)}
    assert sorted(report["inputs"]) == sorted(paths)
    for key, p in paths.items():
        assert report["inputs"][key] == {"path": p.relative_to(tmp_path).as_posix(), "sha256": sha256_file(p)}
    assert [f["selected"]["index"] for f in report["folds"]] == [0] * 5
    block = report["full_train_mapper"]
    assert block["status"] == "OK" and block["n_extra_fits"] == 5 and block["selected"]["index"] == 0
    check = {"synthetic": True, "run_root": tmp_path, "cfg": narrow_cfg}
    stage.check_report(out_path, CELL, SEED, **check)
    stage.check_mapper(unit[1], CELL, SEED, **check)
    mreceipt = json.loads(unit[1].read_text(encoding="utf-8"))
    assert mreceipt["inputs"] == report["inputs"] and mreceipt["inputs"]["transition_full"]["path"] == \
        layout.transition(CELL, SEED, "full").relative_to(tmp_path).as_posix()
    with pytest.raises(ContractError, match="searched grid differs"):
        stage.check_report(out_path, CELL, SEED, **{**check, "cfg": cfg})
    latent = paths["latent_fold2"]
    keep = latent.read_bytes()
    latent.write_bytes(b"a rewritten latent table")         # a latent table rewritten after the run
    with pytest.raises(ContractError, match="latent_fold2.*no longer matches"):
        stage.check_report(out_path, CELL, SEED, **check)
    latent.write_bytes(keep)
    f0.write_bytes(b0 + b"\0")                              # a T_k changed after the run
    with pytest.raises(ContractError, match="transition_fold0.*no longer matches"):
        stage.check_report(out_path, CELL, SEED, **check)
    f0.write_bytes(b0)
    # a published unit is final: a rerun refuses at once, after the holds and before any input is read or recomputed
    first = out_path.read_bytes()
    order.clear()
    with pytest.raises(stage.ReceiptExists, match="published and final; nothing recomputed"):
        stage.nonlinear_comparator_stage(**run)
    assert order == ["hold"] and out_path.read_bytes() == first and writes == unit and published == [True] * 3
    # an unpublished (interrupted) unit reruns, reusing every verified fit record: the already published mapper and
    # receipt are reproduced byte for byte (no wall-clock value) and kept, and under a frozen clock the comparator
    # receipt is too
    monkeypatch.setattr(nl, "time", SimpleNamespace(perf_counter=lambda: 0.0))
    out_path.unlink()
    stage.nonlinear_comparator_stage(**run)
    made = out_path.read_bytes()
    out_path.unlink()
    stage.nonlinear_comparator_stage(**run)
    # every byte but the /7 runtime contract's (each rerun binds its own attempt and the earlier attempts' receipts)
    assert published == [True] * 3 + [False, False, True] * 2 and _without_runtime_contract(
        stage, out_path.read_bytes()) == _without_runtime_contract(stage, made)
    assert [json.loads(raw)["rq2_runtime"]["reasons"] for raw in (first, made, out_path.read_bytes())] == [
        ["RESUMED_FIT_REUSED", "EARLIER_ATTEMPT_STARTED"],
        *[["RESUMED_FIT_REUSED", "EARLIER_ATTEMPT_EVIDENCE", "EARLIER_ATTEMPT_STARTED"]] * 2]   # all NE: the first
    # published run reused the fits of the attempt refused above after its fits (InputsChanged), each rerun all of them;
    # the attempts refused inside the comparator (the swapped T_0, InputsChanged) left their start witnesses
    assert [p.read_bytes() for p in unit[:2]] == mapper_bytes
    stage.check_report(out_path, CELL, SEED, **check)
    stage.check_mapper(unit[1], CELL, SEED, **check)


def test_s12_dispatches_the_comparator_only_on_its_own_flag(ridge, stage, monkeypatch):
    fitting = require_module("cxr_audit.stageio.fitting")
    from cxr_audit.stageio.contract import ContractError

    calls = []
    monkeypatch.setattr(stage, "nonlinear_comparator_stage", lambda **o: calls.append(("nl", o)) or {"nl": True})
    monkeypatch.setattr(fitting, "transition_stage", lambda **o: calls.append(("s12", o)) or {"s12": True})
    assert ridge.transition_fit(cell=CELL, seed=SEED, nonlinear_comparator=True, nonlinear_settings="s.json") \
        == {"nl": True}
    assert ridge.transition_fit(cell=CELL, seed=SEED, nonlinear_comparator=False, nonlinear_settings=None) \
        == {"s12": True}
    assert calls == [("nl", {"cell": CELL, "seed": SEED, "nonlinear_settings": "s.json"}),
                     ("s12", {"cell": CELL, "seed": SEED})]
    with pytest.raises(ContractError, match="needs --nonlinear-comparator"):
        ridge.transition_fit(cell=CELL, seed=SEED, nonlinear_settings="s.json")


# -------------------------------------------------- PI decisions Q17 and Q18 (coordination record 20261023-1343)
OUT_OF_SCOPE = (("cnxt_grid", 23), ("cnxt_grid", 42), ("rn50_gap", 101), ("cnxt_gap", 202), ("rn50_gap_v3ref", 17))


def _no_reads(stage, monkeypatch):
    """Every setting resolver, reader, input hash and gate of both stages fails the test when it is touched."""

    fitting = require_module("cxr_audit.stageio.fitting")
    for owner, name in ((stage, "resolve_settings"), (stage, "read_manifest"), (stage, "transition_targets"),
                        (stage, "read_allocations"), (stage, "read_b_table"), (stage, "sha256_file"),
                        (stage, "_test_gate"), (stage, "_frozen_sha"), (stage, "read_frame"),
                        (stage, "f2_eligible_targets"), (fitting, "_latents")):
        monkeypatch.setattr(owner, name, lambda *a, _n=name, **kw: pytest.fail(f"{_n} was called"))


@pytest.mark.parametrize("synthetic", [True, False])
def test_q18_refuses_other_seeds_and_the_v3_cell_before_any_read(nl, stage, cfg, synthetic, tmp_path, monkeypatch):
    rr = require_module("cxr_audit.eval.results_record")
    from cxr_audit.stageio.common import Context
    from cxr_audit.stageio.layout import Layout

    assert cfg.scope == rr.NONLINEAR_COMPARATOR_UNITS == tuple((cell, 17) for cell in rr.FACTORIAL)
    for cell, seed in cfg.scope:                            # the four PI units pass
        nl.require_unit(cell, seed, cfg)
    monkeypatch.setattr(stage, "context", lambda options: Context(Layout(tmp_path), synthetic, None))
    _no_reads(stage, monkeypatch)
    for cell, seed in OUT_OF_SCOPE:                         # the comparator, its mapper and F2 alike
        for produce in (stage.nonlinear_comparator_stage, stage.f2_test_stage):
            with pytest.raises(stage.OutOfScope, match=f"'{cell}' at fine-tuning seed {seed} has no nonlinear "
                                                       "comparator: PI decision Q18"):
                produce(run_root=str(tmp_path), cell=cell, seed=seed)
    for seed in ("17", 17.0, True):                         # only the integer seed 17 is a unit
        with pytest.raises(nl.OutOfComparatorScope):
            nl.require_unit(CELL, seed, cfg)
    unscoped = dataclasses.replace(cfg, scope=None)         # no scope block: no unit runs
    monkeypatch.setattr(stage, "load_config", lambda: unscoped)
    for produce in (stage.nonlinear_comparator_stage, stage.f2_test_stage):
        with pytest.raises(stage.OutOfScope, match="records no comparator scope"):
            produce(run_root=str(tmp_path), cell=CELL, seed=SEED)
    assert not any(tmp_path.iterdir())                      # nothing written


def test_the_overlay_records_the_scope_and_the_full_train_rule_strictly(nl, stage, cfg, tmp_path):
    import yaml

    from cxr_audit.stageio.contract import ContractError

    assert nl.SCOPE_DOC == {"fine_tuning_seed": 17, "cells": ["cnxt_grid", "cnxt_gap", "rn50_grid", "rn50_gap"]}
    assert cfg.full_train == nl.FULL_TRAIN_RULE
    good = {"comparators": {"nonlinear": dict(cfg.raw_settings)}, "scope": dict(nl.SCOPE_DOC),
            "full_train": dict(nl.FULL_TRAIN_RULE)}
    scope, rule = good["scope"], good["full_train"]
    for key, value, says in (
            ("scope", {**scope, "fine_tuning_seed": 23}, "scope must be exactly"),
            ("scope", {**scope, "fine_tuning_seed": 17.0}, "scope must be exactly"),
            ("scope", {**scope, "cells": scope["cells"][:3]}, "scope must be exactly"),
            ("scope", {**scope, "cells": [*scope["cells"], "rn50_gap_v3ref"]}, "scope must be exactly"),
            ("scope", {**scope, "seeds": [17, 23]}, "scope must be exactly"),
            ("full_train", {**rule, "refit_epochs": "per_outer_fold_refit_epochs"}, "full_train must be exactly"),
            ("full_train", {"grid_selection": rule["grid_selection"]}, "full_train must be exactly"),
            ("refit", {}, "exactly comparators")):
        (tmp_path / "bad.yaml").write_text(yaml.safe_dump({**good, key: value}), encoding="utf-8")
        with pytest.raises(nl.SettingsOverlayError, match=says):
            nl.load_config(overlay=tmp_path / "bad.yaml")
    (tmp_path / "good.yaml").write_text(yaml.safe_dump(good), encoding="utf-8")
    loaded = nl.load_config(overlay=tmp_path / "good.yaml")
    path = (tmp_path / "good.yaml").resolve().as_posix()
    assert loaded.scope == cfg.scope and loaded.full_train == cfg.full_train
    assert loaded.sections[f"{path} scope"] == scope and loaded.sections[f"{path} full_train"] == rule  # hashed too
    (tmp_path / "bare.yaml").write_text(yaml.safe_dump({"comparators": good["comparators"]}), encoding="utf-8")
    bare = nl.load_config(overlay=tmp_path / "bare.yaml")   # neither block: no unit runs and no mapper is fitted
    assert bare.scope is None and bare.full_train is None
    with pytest.raises(nl.OutOfComparatorScope, match="records no comparator scope"):
        nl.require_unit(CELL, SEED, bare)
    with pytest.raises(ContractError, match="records no full_train rule"):
        stage._require_full_train_rule(bare)


def test_the_full_train_mapper_adds_exactly_five_fits_and_reproduces_its_bytes(nl, ridge, stage, narrow_cfg, data,
                                                                               a_full, t_full, mean_error_base,
                                                                               mapper, tmp_path, monkeypatch):
    from cxr_audit.stageio.layout import Layout

    A_cf, B, M, groups, folds = data
    assert mapper.status == "OK" and mapper.selected == 0 and len(mapper.params) == 5
    obs = M & np.isfinite(B)
    assert np.array_equal(mapper.train_mean, [B[obs[:, j], j].mean() for j in range(3)])   # the mean baseline
    assert mapper.n_train_rows == B.shape[0]
    calls, real_train = [], nl.train_network

    def counting(Z, Y, O, is_bool, **kw):
        calls.append((Z.shape, kw["lr"], kw["wd"], kw["seed"], kw["epochs"], kw.get("monitor")))
        return real_train(Z, Y, O, is_bool, **kw)

    monkeypatch.setattr(nl, "train_network", counting)
    again = nl.fit_full_train_mapper(mean_error_base, a_full, B, M, groups, KINDS, cfg=narrow_cfg, ridge_full=t_full)
    # exactly one fixed-epoch fit per mapper seed on every train row in T's coordinates; no inner fit, no monitor
    lr, wd = narrow_cfg.grid[0]
    assert calls == [((B.shape[0], t_full.coords.rank), lr, wd, sd, e, None)
                     for sd, e in zip(mean_error_base.settings.seeds, mapper.refit_epochs, strict=True)]
    assert all(_params_equal(p, q) for p, q in zip(again.params, mapper.params, strict=True))
    assert again.network_sha256 == mapper.network_sha256
    layout, inputs = Layout(tmp_path), {"transition_full": {"path": "t.json", "sha256": "0" * 64}}
    docs = [stage.mapper_documents(m, narrow_cfg, layout, cell=CELL, seed=SEED, synthetic=True, inputs=inputs)
            for m in (mapper, dataclasses.replace(again, runtime_seconds=again.runtime_seconds + 99.0))]
    for k in (0, 1):                                        # the artifact and its receipt: equal bytes, no wall clock
        assert stage.receipt_bytes(docs[0][k]) == stage.receipt_bytes(docs[1][k])
    assert docs[0][2]["n_extra_fits"] == 5 and docs[0][2]["receipt"] == docs[1][2]["receipt"]
    calls.clear()
    other = ridge.fit_transitions(a_full + 1.0, A_cf, B, M, groups, folds, KINDS).full
    with pytest.raises(ValueError, match="was not fitted on these train rows and masks"):
        nl.fit_full_train_mapper(mean_error_base, a_full, B, M, groups, KINDS, cfg=narrow_cfg, ridge_full=other)
    with pytest.raises(nl.FullTrainRuleMissing, match="records no full_train rule"):
        nl.fit_full_train_mapper(mean_error_base, a_full, B, M, groups, KINDS,
                                 cfg=dataclasses.replace(narrow_cfg, full_train=None))
    assert calls == []                                      # refused before any network is trained


def test_the_full_train_fits_never_train_on_a_target_t_left_unfitted(nl, ridge, narrow_cfg, data, a_full,
                                                                     mean_error_base, internal_test, monkeypatch):
    """A target the full-train ``T`` leaves unfitted (observed on fewer than ``MIN_OBSERVED`` train rows) is no
    training target of the full-train fits: its observed cells stay out of every fit (review mutation M7)."""

    A_cf, B, M, groups, folds = data
    sparse = M.copy()
    sparse[ridge.MIN_OBSERVED - 1:, 2] = False              # box_n observed on at most MIN_OBSERVED - 1 rows
    obs = sparse & np.isfinite(B)
    assert 0 < obs[:, 2].sum() < ridge.MIN_OBSERVED
    seen, real_train = [], nl.train_network

    def spying(Z, Y, O, is_bool, **kw):
        seen.append(O.copy())
        return real_train(Z, Y, O, is_bool, **kw)

    monkeypatch.setattr(nl, "train_network", spying)
    m = nl.fit_full_train_mapper(mean_error_base, a_full, B, sparse, groups, KINDS, cfg=narrow_cfg)
    assert m.status == "OK" and list(m.fitted) == [True, True, False] and len(seen) == 5
    for O in seen:                                          # exactly T's fitted observed cells, never box_n's
        assert not O[:, 2].any() and np.array_equal(O, obs & m.fitted)
    A, Bt, Mt, gt = internal_test
    t = ridge.fit_transitions(a_full, A_cf, B, sparse, groups, folds, KINDS).full
    res = nl.evaluate_f2_test(m, t, A, Bt, Mt, gt)
    assert np.isnan(res.pred_seeds[:, :, 2]).all() and not res.evaluated[:, 2].any()
    pf = res.per_feature[NAMES[2]]
    assert (pf["status"], pf["reason"]) == ("NE", "target_not_fitted_by_the_full_train_transition")


def test_the_full_train_rule_pools_every_outer_fold_where_per_fold_selections_differ(nl):
    n_grid, n_inner = 3, 4
    fold_means = [[1.0, 3.125, 3.0]] * 4 + [[1.0, 2.0, 5.0]]
    inner = [np.tile(np.array(m)[:, None], (1, n_inner)) for m in fold_means]
    inner[4][0, 2] = np.nan                                 # point 0 failed one inner fold of outer fold 4
    assert [nl.select_grid_point(s)[0] for s in inner] == [0, 0, 0, 0, 1]   # the per-fold selections
    best = [np.full((n_grid, n_inner, 2), 999.0) for _ in range(5)]          # 999: the unselected points
    for k in range(5):
        best[k][1, :, 0] = 10 + k                           # seed 0: mean = median = 12
        best[k][1, :, 1] = 100 if k == 0 else 2             # seed 1: mean 21.6, median 2
    selected, fold_scores, outer, at, refit = nl.full_train_selection(inner, best, "mean_inner_best_epoch")
    # point 0 is not finite in every inner fold of every outer fold; point 1 has the lowest mean over the outer folds
    assert selected == 1 and fold_scores.shape == (3, 5) and np.isnan(fold_scores[0, 4]) and np.isnan(outer[0])
    assert (fold_scores[0, :4] == 1.0).all() and outer[1] == pytest.approx(2.9) and outer[2] == pytest.approx(3.4)
    assert at.shape == (5, n_inner, 2) and np.array_equal(at, np.stack([b[1] for b in best]))
    assert refit == [12, 22]                                # over all 20 outer-by-inner fits, rounded half up
    assert nl.full_train_selection(inner, best, "median_inner_best_epoch")[4] == [12, 2]
    assert nl._refit_epochs(best[0][1, :, 1], "mean_inner_best_epoch") == 100     # outer fold 0 alone would differ
    half = [b.copy() for b in best]
    for b in half:
        b[1, :, 0] = [2, 3, 2, 3]                           # mean 2.5 rounds half up to 3
    assert nl.full_train_selection(inner, half, "mean_inner_best_epoch")[4][0] == 3
    tie = [s.copy() for s in inner]
    for s in tie:
        s[1:] = 2.0                                         # points 1 and 2 tie exactly: the earlier point
    assert nl.full_train_selection(tie, best, "mean_inner_best_epoch")[0] == 1
    best[3][1, 2, 1] = np.nan                               # a missing best epoch of seed 1 at the selected point
    best[2][2, 0, 0] = np.nan                               # one at an unselected point is never read
    assert nl.full_train_selection(inner, best, "mean_inner_best_epoch")[4] == [12, None]
    none = [s.copy() for s in inner]
    none[0][1, 0] = none[1][2, 3] = np.nan                  # every point fails an inner fold of some outer fold
    sel, _, outer_none, at_none, refit_none = nl.full_train_selection(none, best, "mean_inner_best_epoch")
    assert sel == -1 and np.isnan(outer_none).all() and np.isnan(at_none).all() and refit_none == [None, None]


def test_an_ne_full_train_mapper_trains_nothing_and_every_f2_comparison_is_ne(nl, stage, narrow_cfg, data, a_full,
                                                                              t_full, mean_error_base, internal_test,
                                                                              tmp_path, monkeypatch):
    from cxr_audit.stageio.layout import Layout

    _, B, M, groups, _ = data
    monkeypatch.setattr(nl, "train_network", lambda *a, **kw: pytest.fail("an NE mapper trains no network"))

    def changed(fold, name, index):
        fr = mean_error_base.folds[fold]
        arr = getattr(fr, name).copy()
        arr[index] = np.nan
        return dataclasses.replace(mean_error_base, folds={**mean_error_base.folds,
                                                           fold: dataclasses.replace(fr, **{name: arr})})

    no_point = nl.fit_full_train_mapper(changed(2, "inner_scores", (0, 1)), a_full, B, M, groups, KINDS,
                                        cfg=narrow_cfg)
    assert (no_point.status, no_point.selected, no_point.params, no_point.refit_epochs) == ("NE", -1, [], [None] * 5)
    assert no_point.reason == "no_grid_point_finite_in_every_inner_fold_of_every_outer_fold"
    no_epoch = nl.fit_full_train_mapper(changed(3, "best_epochs", (0, 1, 2)), a_full, B, M, groups, KINDS,
                                        cfg=narrow_cfg)
    assert (no_epoch.status, no_epoch.selected, no_epoch.params, no_epoch.refit_epochs[2]) == ("NE", 0, [], None)
    assert no_epoch.reason.startswith("seed(s) [2] lack a best inner epoch")
    for m, sel in ((no_point, None), (no_epoch, 0)):
        artifact, receipt, block = stage.mapper_documents(m, narrow_cfg, Layout(tmp_path), cell=CELL, seed=SEED,
                                                          synthetic=True, inputs={})
        assert artifact["networks"] == [] and receipt["networks_sha256"] == [] and block["n_extra_fits"] == 0
        assert (artifact["selected"] or {}).get("index") == sel and (block["status"], block["reason"]) == ("NE",
                                                                                                         m.reason)
    A, Bt, Mt, gt = internal_test
    res = nl.evaluate_f2_test(no_point, t_full, A, Bt, Mt, gt)
    assert res.mapper_status == "NE" and res.pred_seeds.shape == (0, Bt.shape[0], 3)
    assert np.isnan(res.err_nonlinear).all() and np.isfinite(res.err_ridge[res.evaluated]).all()
    assert np.isfinite(res.err_mean[res.evaluated]).all()
    for pf in res.per_feature.values():
        assert pf["status"] == "NE" and pf["reason"] == f"full_train_mapper_NE: {no_point.reason}"
        assert pf["value"] is None and pf["p_value"] is None and pf["interval"] is None
    for est in stage.f2_test_entries(res, cell=CELL, seed=SEED).values():
        assert (est["status"], est["value"], est["ci"], est["p_value"], est["p_value_status"]) == ("NE", None, None,
                                                                                                    None, None)
        assert est["family"] == "F2" and est["holds"] == list(stage.F2_HOLDS)


def test_f2_on_test_compares_three_comparators_and_combines_the_seeds_by_mean_error(nl, ridge, stage, data, a_full,
                                                                                    mapper, t_full, internal_test,
                                                                                    monkeypatch):
    rr = require_module("cxr_audit.eval.results_record")
    from cxr_audit.eval.expected_scope import PENDING_D_F12

    A, B, M, groups = internal_test
    res = nl.evaluate_f2_test(mapper, t_full, A, B, M, groups)
    is_bool, err = np.array([k == "bool" for k in KINDS]), mapper.settings.bool_error
    mask = M & np.isfinite(B) & mapper.fitted
    assert np.array_equal(res.evaluated, mask) and res.seed_combination == "mean_error"
    preds = nl.mapper_predictions(mapper, A)
    assert preds.shape == (5, B.shape[0], 3) and np.array_equal(res.pred_seeds, preds)
    per_seed = [nl.cell_errors(P, B, mask, is_bool, err) for P in preds]
    assert np.array_equal(res.err_nonlinear, np.mean(per_seed, axis=0), equal_nan=True)
    ensemble = nl.cell_errors(nl.ensemble_prediction(preds), B, mask, is_bool, err)
    assert not np.allclose(res.err_nonlinear[mask], ensemble[mask])   # the seeds' mean error, not the ensemble's
    assert np.array_equal(res.err_mean, nl.cell_errors(np.broadcast_to(mapper.train_mean, B.shape), B, mask, is_bool,
                                                       err), equal_nan=True)
    assert np.array_equal(res.err_ridge, nl.cell_errors(t_full.predict_scores(A), B, mask, is_bool, err),
                          equal_nan=True)
    codes, n_pat = nl._codes(groups)
    for j, name in enumerate(NAMES):
        pf, o = res.per_feature[name], mask[:, j]
        iv, reps = nl.paired_interval(np.where(o, res.err_nonlinear[:, j] - res.err_ridge[:, j], np.nan), groups)
        assert pf["status"] == "OK" and pf["value"] == iv.estimate and pf["interval"] == iv.to_dict()
        assert pf["p_value"] == nl.bootstrap_p_value(reps, 0.0) and pf["null"] == 0.0
        for key, e in (("mean", res.err_mean), ("ridge", res.err_ridge), ("nonlinear", res.err_nonlinear)):
            assert pf[key] == float(nl.weighted_patient_mean(*nl.patient_means(np.where(o, e[:, j], np.nan), codes,
                                                                                  n_pat)))
        assert pf["value"] == pytest.approx(pf["nonlinear"] - pf["ridge"])     # nonlinear minus ridge
        assert (pf["rows"], pf["patients"], pf["statistic"], pf["error"]) == (int(o.sum()), np.unique(groups[o]).size,
                                                                              nl.F2_STATISTIC, err)
    entries = stage.f2_test_entries(res, cell=CELL, seed=SEED)
    assert sorted(entries) == sorted(f"{nl.F2_ESTIMAND}.{CELL}.s{SEED}.all.test.{nm}" for nm in NAMES)
    record, bad = {"eligible_targets": {"by_cell": {CELL: list(NAMES)}}}, []
    for eid, est in entries.items():
        rr._check_estimate(eid, est, {stage.F2_COMPONENT: {}}, rr.frozen_bootstrap(), bad)
        assert (est["family"], est["partition"], est["exposure"], est["p_value_status"]) == ("F2", "test",
                                                                                             "secondary", "PROPOSED")
        assert est["holds"] == [stage.F2_HOLD, PENDING_D_F12] == ["PENDING_F2_DEFINITION", "PENDING_D_F12"]
        assert est["value"] == res.per_feature[est["feature"]]["value"]
        assert rr.in_family_scope(record, "F2", est)        # a planned F2 member of a Q18 unit
        assert not rr.in_family_scope(record, "F2", {**est, "seed": 23})
        assert not rr.in_family_scope(record, "F2", {**est, "cell": "rn50_gap_v3ref"})
    assert bad == []
    # F2's units are exactly NONLINEAR_COMPARATOR_UNITS (PI decision Q18), not the F1 coordinates: narrowed to one
    # unit, the other factorial cells' F2 estimates leave the family while their F1 coordinates stay
    est = next(iter(entries.values()))
    other_cell = {**est, "cell": "cnxt_gap"}
    wide = {"eligible_targets": {"by_cell": {CELL: list(NAMES), "cnxt_gap": list(NAMES)}}}
    assert rr.in_family_scope(wide, "F2", other_cell)
    monkeypatch.setattr(rr, "NONLINEAR_COMPARATOR_UNITS", ((CELL, SEED),))
    assert rr.in_family_scope(wide, "F2", est) and not rr.in_family_scope(wide, "F2", other_cell)
    f1 = {**other_cell, "estimand": rr.DERIVED_FAMILIES["F1"], "partition": rr.DERIVED_PARTITIONS["F1"][0]}
    assert rr.in_family_scope(wide, "F1", f1)
    monkeypatch.undo()
    unobserved = M.copy()
    unobserved[:, 2] = False
    pf = nl.evaluate_f2_test(mapper, t_full, A, B, unobserved, groups).per_feature[NAMES[2]]
    assert (pf["status"], pf["reason"], pf["rows"], pf["value"]) == ("NE", "no_observed_test_rows", 0, None)
    A_cf, Btr, Mtr, gtr, folds = data
    other = ridge.fit_transitions(a_full + 1.0, A_cf, Btr, Mtr, gtr, folds, KINDS).full
    with pytest.raises(ValueError, match="was not fitted with this full-train transition"):
        nl.evaluate_f2_test(mapper, other, A, B, M, groups)
    # integrator finding R5: the complete target scaling, and the kinds the predictions and errors read, must be T's.
    # A Boolean relabelled continuous keeps the coordinates, fitted targets, mu, s and every ridge score, yet changes
    # the mapper's predictions; a changed transform or constant flag is refused alike
    relabel = (KINDS[0], "fraction", KINDS[2])
    continuous = dataclasses.replace(mapper, kinds=relabel, scaling=dataclasses.replace(mapper.scaling, kinds=relabel))
    assert not np.array_equal(nl.mapper_predictions(continuous, A)[:, :, 1], preds[:, :, 1])
    assert nl.scaling_differences(continuous.scaling, t_full.scaling) == ["kinds"]
    assert nl.scaling_differences(mapper.scaling, t_full.scaling) == []
    for forged, says in ((continuous, "scaling kinds, mapper kinds"),
                         (dataclasses.replace(mapper, kinds=relabel), "mapper kinds"),
                         (dataclasses.replace(mapper, scaling=dataclasses.replace(
                             mapper.scaling, transforms=("logit_clipped", *mapper.scaling.transforms[1:]))),
                          "scaling transforms"),
                         (dataclasses.replace(mapper, scaling=dataclasses.replace(
                             mapper.scaling, constant=~mapper.scaling.constant)), "scaling constant")):
        with pytest.raises(ValueError, match=rf"coordinates, scaling and targets \({says} differ\)"):
            nl.evaluate_f2_test(forged, t_full, A, B, M, groups)
    # F1's frozen B-hat must equal the recomputed ridge scores exactly; the selected targets are F1's eligible ones,
    # each with one comparison (a target the mapper does not reconstruct is a typed NE, never dropped)
    bhat = t_full.predict_scores(A)
    same = nl.evaluate_f2_test(mapper, t_full, A, B, M, groups, frozen_bhat=bhat.copy())
    assert same.per_feature == res.per_feature
    changed = bhat.copy()
    changed[3, 1] += 1e-12
    with pytest.raises(ValueError, match=r"differ from F1's frozen full-train reconstruction for \['core_left'\]"):
        nl.evaluate_f2_test(mapper, t_full, A, B, M, groups, frozen_bhat=changed)
    with pytest.raises(ValueError, match="differ from F1's frozen"):
        nl.evaluate_f2_test(mapper, t_full, A, B, M, groups, frozen_bhat=bhat[:-1])
    picked = nl.evaluate_f2_test(mapper, t_full, A, B, M, groups, targets=[NAMES[2], "box_area_fraction", NAMES[0]])
    assert picked.names == (NAMES[2], "box_area_fraction", NAMES[0]) and picked.columns == NAMES
    assert picked.per_feature[NAMES[2]] == res.per_feature[NAMES[2]] and NAMES[1] not in picked.per_feature
    absent = picked.per_feature["box_area_fraction"]
    assert (absent["status"], absent["reason"], absent["value"], absent["p_value"]) == (
        "NE", "selected_target_not_reconstructed_by_the_full_train_mapper", None, None)
    assert [e["feature"] for e in stage.f2_test_entries(picked, cell=CELL, seed=SEED).values()] == list(picked.names)
    with pytest.raises(ValueError, match="repeat a target"):
        nl.evaluate_f2_test(mapper, t_full, A, B, M, groups, targets=[NAMES[0], NAMES[0]])


def test_f2_refuses_a_sealed_test_set_and_holds_a_real_run_before_any_test_row(stage, tmp_path, monkeypatch):
    from cxr_audit.eval.expected_scope import PENDING_D_F12
    from cxr_audit.stageio.common import Context
    from cxr_audit.stageio.layout import Layout

    real_gate = stage._test_gate
    _no_reads(stage, monkeypatch)
    monkeypatch.setattr(stage, "_test_gate", real_gate)
    run = {"run_root": str(tmp_path), "cell": CELL, "seed": SEED}
    for synthetic in (False, True):                         # no FROZEN.json: sealed in either mode
        monkeypatch.setattr(stage, "context", lambda options, s=synthetic: Context(Layout(tmp_path), s, None))
        with pytest.raises(stage.SealedPartition, match="internal test set is sealed"):
            stage.f2_test_stage(**run)
    monkeypatch.setattr(stage, "_test_gate", lambda ctx: None)          # as if FROZEN.json had opened the test set
    monkeypatch.setattr(stage, "context", lambda options: Context(Layout(tmp_path), False, None))
    with pytest.raises(stage.F2DefinitionPending) as exc:
        stage.f2_test_stage(**run)
    assert exc.value.holds == ("PENDING_F2_DEFINITION", PENDING_D_F12) and "no test row was read" in str(exc.value)
    assert not any(tmp_path.iterdir())


def _frame_reader(read_frame):
    """``read_frame``, or, only where this environment's pyarrow cannot convert to pandas (ModuleNotFoundError), the
    same parquet columns put into a DataFrame by pandas itself."""

    def read(path):
        try:
            return read_frame(path)
        except ModuleNotFoundError:
            import pandas as pd
            import pyarrow.parquet as pq

            table = pq.read_table(path)
            return pd.DataFrame({c: table.column(c).to_numpy() for c in table.column_names})

    return read


def test_the_f2_stage_uses_f1_rows_and_eligibility_end_to_end(nl, ridge, stage, narrow_cfg, data, a_full, t_full,
                                                              mean_error_base, mapper, internal_test, authority,
                                                              tmp_path, monkeypatch):
    fitting = require_module("cxr_audit.stageio.fitting")
    from cxr_audit.provenance.gating import FROZEN, FROZEN_RULES
    from cxr_audit.provenance.hashing import sha256_file
    from cxr_audit.stageio.common import Context, write_frame
    from cxr_audit.stageio.contract import ContractError
    from cxr_audit.stageio.layout import Layout, write_json

    layout = Layout(tmp_path)
    _write_unit(stage, ridge, narrow_cfg, mean_error_base, mapper, data, a_full, tmp_path)
    A, B, M, groups = internal_test
    n = B.shape[0]
    ids = [f"t{i:04d}" for i in range(n)]                   # F1's rows, in the order S12 writes them (sorted)
    frame = layout.reconstructed(CELL, SEED, "test")        # F1's frozen full-train reconstruction: ridge T's scores
    write_frame(frame, ids, dict(zip(NAMES, t_full.predict_scores(A).T, strict=True)), {"cell": CELL, "seed": SEED})
    frame_bytes = frame.read_bytes()
    gates = []
    for cell in ("cnxt_grid", "cnxt_gap", "rn50_grid", "rn50_gap"):       # S13: data support passes 0 and 2, the
        gates.append(write_json(layout.crossfit(cell, SEED) / "semantic_gate.json", {   # reconstruction gate keeps 2
            "stage": "S13", "cell": cell, "seed": SEED, "eligible_ranked": [NAMES[2]],
            "support": [{"target": t, "passed": t != NAMES[1]} for t in NAMES]}))
    for key, p in stage.f2_input_paths(layout, CELL, SEED).items():
        if not p.exists():
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(f"stub bytes of {key}".encode())
    perm = np.random.default_rng(SEED_SYNTHETIC).permutation(n)          # the latent table in another row order
    table = {"ids": [ids[i] for i in perm]}
    split, order, frozen = {"now": np.array(["validation_select"] + ["test"] * (n - 1))}, [], []

    def latents(ctx, cell, seed, part, fits):
        order.append("latents")
        assert (cell, seed, part, tuple(fits)) == (CELL, SEED, "test", ("full",))
        return {"full": SimpleNamespace(sample_ids=table["ids"], A=A[perm], fit_id="full", logits=None)}

    def read_b(lay, ds, parts, allow_synthetic, registry):
        order.append("B")
        assert parts == ["test"]
        rows = SimpleNamespace(rows=lambda r: SimpleNamespace(values=B, M=M) if list(r) == ids
                               else pytest.fail("unexpected B rows"))
        return SimpleNamespace(select=lambda names: rows if list(names) == list(NAMES)
                               else pytest.fail("unexpected B targets"))

    monkeypatch.setattr(stage, "context", lambda options: Context(layout, True, None))
    monkeypatch.setattr(stage, "load_config", lambda: narrow_cfg)
    monkeypatch.setattr(stage, "_test_gate", lambda ctx: order.append("gate"))
    monkeypatch.setattr(stage, "_frozen_sha", lambda ctx, p, marker: frozen.append(
        (p.relative_to(tmp_path).as_posix(), marker)) or sha256_file(p))
    monkeypatch.setattr(fitting, "_latents", latents)
    monkeypatch.setattr(stage, "read_allocations", lambda lay, allow_synthetic: order.append("allocations") or
                        SimpleNamespace(rows=lambda r: SimpleNamespace(split=split["now"], patient_ids=groups)
                                        if list(r) == ids else pytest.fail("unexpected rows")))
    monkeypatch.setattr(stage, "read_b_table", read_b)
    monkeypatch.setattr(stage, "read_frame", _frame_reader(stage.read_frame))
    run = {"run_root": str(tmp_path), "cell": CELL, "seed": SEED, "eligibility_source": "data_support"}
    out = stage.f2_path(layout, CELL, SEED)
    with pytest.raises(ContractError, match="names its eligibility_source"):
        stage.f2_test_stage(**{**run, "eligibility_source": None})
    with pytest.raises(ContractError, match="reads internal test rows only"):
        stage.f2_test_stage(**run)
    split["now"] = np.array(["test"] * n)
    table["ids"] = [*table["ids"][:-1], "t9999"]            # a re-extracted latent table with other ids
    with pytest.raises(ContractError, match=r"\(1 missing, 1 extra, 0 repeated\): a re-extracted table is refused"):
        stage.f2_test_stage(**run)
    table["ids"] = [ids[i] for i in perm]
    scores = t_full.predict_scores(A)
    scores[5, 0] += 1e-9                                    # F1's frozen B-hat no longer the ridge scores
    write_frame(frame, ids, dict(zip(NAMES, scores.T, strict=True)), {"cell": CELL, "seed": SEED})
    with pytest.raises(ContractError, match=r"recomputed ridge scores differ .* for \['box_union_fraction'\]"):
        stage.f2_test_stage(**run)
    frame.write_bytes(frame_bytes)
    b_test = stage.f2_input_paths(layout, CELL, SEED)["b_test"]
    monkeypatch.setattr(stage, "read_b_table", lambda *a, **kw: b_test.write_bytes(b"rewritten") and read_b(*a, **kw))
    with pytest.raises(stage.InputsChanged, match="changed while F2 read them; nothing was written") as exc:
        stage.f2_test_stage(**run)
    assert exc.value.keys == ("b_test",) and not out.exists()
    b_test.write_bytes(b"stub bytes of b_test")
    monkeypatch.setattr(stage, "read_b_table", read_b)
    # the remaining refusals (integrator review of 3213f74, K43 reading 2), each one a control that fails without it:
    # a superset of F1's rows is refused, never trimmed to them
    table["ids"] = [*(ids[i] for i in perm), "t9999"]
    order.clear()
    with pytest.raises(ContractError, match=r"\(0 missing, 1 extra, 0 repeated\): a re-extracted table is refused"):
        stage.f2_test_stage(**run)
    assert "allocations" not in order and not out.exists()
    table["ids"] = [ids[i] for i in perm]
    # an S13 gate report read with other bytes than FROZEN_RULES.json binds (same content; restored before the final
    # frozen-file recheck, so only the gate-hash guard can refuse it), before any test row is read
    real_eligible, real_evaluate = stage.f2_eligible_targets, stage.evaluate_f2_test
    real_env = stage.environment_identity
    gate_bytes = gates[1].read_bytes()

    def gate_read_changed(ctx, cell, source):
        gates[1].write_bytes(gate_bytes + b"\n")
        try:
            return real_eligible(ctx, cell, source)
        finally:
            gates[1].write_bytes(gate_bytes)

    monkeypatch.setattr(stage, "f2_eligible_targets", gate_read_changed)
    order.clear()
    with pytest.raises(ContractError, match="an S13 gate report changed after FROZEN_RULES.json bound it"):
        stage.f2_test_stage(**run)
    assert order == ["gate"] and not out.exists()
    monkeypatch.setattr(stage, "f2_eligible_targets", real_eligible)
    # a frozen file (the mapper receipt) changed after it was checked and read: the final frozen-file recheck
    rec_file = stage.mapper_receipt_path(layout, CELL, SEED)
    rec_bytes = rec_file.read_bytes()
    monkeypatch.setattr(stage, "evaluate_f2_test", lambda *a, **kw: rec_file.write_bytes(rec_bytes + b" ") and
                        real_evaluate(*a, **kw))
    with pytest.raises(stage.InputsChanged, match=r"frozen input\(s\) .* changed while F2 read them; nothing was "
                                                  "written") as exc:
        stage.f2_test_stage(**run)
    assert exc.value.keys == (rec_file.relative_to(tmp_path).as_posix(),) and not out.exists()
    rec_file.write_bytes(rec_bytes)
    # an input changed after the first input recheck: the second input recheck (no frozen marker binds test B)
    monkeypatch.setattr(stage, "evaluate_f2_test", lambda *a, **kw: b_test.write_bytes(b"rewritten later") and
                        real_evaluate(*a, **kw))
    with pytest.raises(stage.InputsChanged, match="changed before the F2 record was written; nothing was written") \
            as exc:
        stage.f2_test_stage(**run)
    assert exc.value.keys == ("b_test",) and not out.exists()
    b_test.write_bytes(b"stub bytes of b_test")
    monkeypatch.setattr(stage, "evaluate_f2_test", real_evaluate)
    # another numerical environment than the mapper receipt records: refused, never absorbed by a tolerance
    monkeypatch.setattr(stage, "environment_identity", lambda: {**real_env(), "numpy": "0.0.0"})
    order.clear()
    drift = r"numpy: '.+' recorded, '0.0.0' now\); exact equality is required and no tolerance applies; no test row"
    with pytest.raises(stage.EnvironmentDrift, match=drift) as exc:
        stage.f2_test_stage(**run)
    assert exc.value.keys == ("numpy",) and order == ["gate"] and not out.exists()
    monkeypatch.setattr(stage, "environment_identity", real_env)
    threads = "OPENBLAS_NUM_THREADS"                        # a BLAS thread setting other than the recorded one
    was = os.environ.get(threads)
    monkeypatch.setenv(threads, "7" if was != "7" else "6")
    with pytest.raises(stage.EnvironmentDrift, match=rf"{threads}: .+ recorded, '[67]' now\); exact equality") as exc:
        stage.f2_test_stage(**run)
    assert exc.value.keys == (threads,) and not out.exists()
    if was is None:
        monkeypatch.delenv(threads)
    else:
        monkeypatch.setenv(threads, was)
    order.clear()
    frozen.clear()
    report = stage.f2_test_stage(**run)
    assert order == ["gate", "latents", "allocations", "B"]
    marked = [(stage.comparator_path(layout, CELL, SEED), FROZEN), (stage.mapper_path(layout, CELL, SEED), FROZEN),
              (stage.mapper_receipt_path(layout, CELL, SEED), FROZEN), (layout.transition(CELL, SEED, "full"),
                                                                       FROZEN_RULES), (frame, FROZEN_RULES),
              *((g, FROZEN_RULES) for g in gates)]
    assert frozen == [(p.relative_to(tmp_path).as_posix(), marker) for p, marker in marked]
    targets = [NAMES[0], NAMES[2]]                          # F1's data-support eligibility; NAMES[1] is no member
    rel = {p: p.relative_to(tmp_path).as_posix() for p, _ in marked}
    want = stage.build_f2_report(
        nl.evaluate_f2_test(mapper, t_full, A, B, M, groups, targets=targets), cell=CELL, seed=SEED, synthetic=True,
        frozen={rel[p]: sha256_file(p) for p, _ in marked},
        inputs={k: {"path": p.relative_to(tmp_path).as_posix(), "sha256": sha256_file(p)}
                for k, p in stage.f2_input_paths(layout, CELL, SEED).items()},
        eligibility={"source": "data_support", "function": "cxr_audit.eval.expected_scope._eligibility",
                     "targets": targets, "gate_reports": {
                         g.parent.parent.name: {"root": "run", "path": rel[g], "sha256": sha256_file(g)}
                         for g in sorted(gates, key=lambda g: g.parent.parent.name)}},
        sample_ids=ids, environment=stage.environment_identity())
    assert out.read_bytes() == stage.receipt_bytes(want) == stage.receipt_bytes(report)
    assert report["environment"] == json.loads(rec_bytes)["environment"] == stage.environment_identity()
    assert out.relative_to(tmp_path).as_posix() == f"metrics/test/nonlinear_f2.{CELL}.s{SEED}.json"
    assert report["partition"] == "test" and report["holds"]["codes"] == list(stage.F2_HOLDS)
    assert report["wiring"].startswith("not wired") and report["stage"] == "S17"
    assert [e["feature"] for e in report["f2"].values()] == targets
    assert all(e["status"] == "OK" for e in report["f2"].values())
    assert sorted(report["inputs"]) == sorted(["latent_full_test", "latent_full_test_logits",
                                               "latent_full_test_sidecar", "b_test", "b_manifest", "allocations",
                                               "allocations_manifest"])
    ctx = Context(layout, True, None)
    assert stage.f2_eligible_targets(ctx, CELL, "reconstruction_gate")[0] == [NAMES[2]]
    order.clear()
    with pytest.raises(stage.ReceiptExists, match="is published"):
        stage.f2_test_stage(**run)
    assert order == ["gate"]


def test_the_freeze_closure_binds_the_comparator_units_and_refuses_every_mismatch(ridge, stage, cfg, base, base_mapper,
                                                                                  data, a_full, authority, tmp_path,
                                                                                  monkeypatch):
    freeze = require_module("cxr_audit.stageio.freeze")
    from cxr_audit.provenance.hashing import sha256_file
    from cxr_audit.stageio.common import Context
    from cxr_audit.stageio.layout import Layout, write_json
    from cxr_audit.stageio.synthetic import MARKER

    layout = Layout(tmp_path)
    inputs, _ = _write_unit(stage, ridge, cfg, base, base_mapper, data, a_full, tmp_path)
    comp, art, rec = unit = [stage.comparator_path(layout, CELL, SEED), stage.mapper_path(layout, CELL, SEED),
                             stage.mapper_receipt_path(layout, CELL, SEED)]
    write_json(tmp_path / MARKER, {stage.SYNTHETIC_UNITS_KEY: [[CELL, SEED]]})
    ctx, scope = Context(layout, True, None), SimpleNamespace(seeds={CELL: (SEED, 23)})

    def bind(c=ctx):
        items = freeze.nonlinear_comparator_items(c, scope)
        assert {it.group for it in items} == {"other"}
        return freeze.resolve(c, items, "FROZEN.json", ["other"])[0]["other"]

    def refused(says, c=ctx):
        with pytest.raises(freeze.FreezeError, match=says):
            bind(c)

    bound = bind()
    assert bound == {p.relative_to(tmp_path).as_posix(): sha256_file(p) for p in unit}
    # a report built without a fit store binds no evidence: bound for its other values, its runtime NE and unrecorded
    got = stage.rq2_runtime(comp, CELL, SEED, synthetic=True, run_root=tmp_path, cfg=cfg)
    assert (got["status"], got["value"], got["reasons"]) == ("NE", None, ["FIT_EVIDENCE_UNAVAILABLE"])
    assert got["diagnostic"]["diagnostic_final_call_seconds"] == {"folds": [None] * 5, "full_train_mapper": None}
    keep = {p: p.read_bytes() for p in (*unit, tmp_path / inputs["b_train"]["path"])}

    def restore():
        for p, raw in keep.items():
            p.write_bytes(raw)

    def tamper(path, mutate):
        doc = json.loads(path.read_bytes())
        mutate(doc)
        path.write_text(json.dumps(doc), encoding="utf-8")

    art.unlink()                                            # missing
    refused("nonlinear_mapper_full.json: the .* comparator of cnxt_grid seed 17 has not been run")
    restore()
    extra = stage.comparator_path(layout, CELL, 23)         # an out-of-scope comparator file
    extra.parent.mkdir(parents=True)
    extra.write_bytes(keep[comp])
    refused("seed23/nonlinear_comparator.json: .* outside the planned comparator units")
    extra.unlink()
    for path, mutate, says in (                             # extra, stale or mismatched content
            (rec, lambda d: d.update(note="extra"), "must hold exactly the fields"),
            (rec, lambda d: d.update(code_sha256={"x": "y"}), "code_sha256 must bind exactly"),
            (rec, lambda d: d["selection"].update(outer_scores=[0.0] * 4), "selection outer_scores recomputes"),
            (rec, lambda d: d.update(unit={"cell": CELL, "seed": 23}), "unit is"),
            (art, lambda d: d.update(n_train_rows=d["n_train_rows"] + 1),
             "nonlinear_mapper_full.json no longer matches the artifact its receipt binds"),
            (comp, lambda d: d["full_train_mapper"]["receipt"].update(sha256="0" * 64),
             "does not name this mapper artifact")):
        tamper(path, mutate)
        refused(says)
        restore()

    def forged(d):                                          # a network changed under a recomputed array hash
        layer = d["networks"][0]["layers"][0]
        layer["b"] = stage.encode_array(stage.decode_array(layer["b"], "b") + 1.0)

    tamper(art, forged)
    tamper(rec, lambda d: d["artifact"].update(sha256=sha256_file(art)))
    refused(r"networks\[0\] does not match its recorded SHA-256")
    restore()
    (tmp_path / inputs["b_train"]["path"]).write_bytes(b"changed train B")      # a bound input changed
    refused("b_train.*no longer matches")
    restore()
    real_load = stage.load_config
    monkeypatch.setattr(stage, "load_config", lambda: dataclasses.replace(
        cfg, sections={**cfg.sections, "configs/other.yaml section": {"k": 1}}))
    refused("config_sha256 is stale")
    monkeypatch.setattr(stage, "load_config", real_load)
    for listed, says in (([[CELL, 23]], r"not a PI unit \(Q18\) inside the synthetic scope"),
                         ([["rn50_gap", SEED]], "inside the synthetic scope"),
                         ([[CELL, SEED], [CELL, SEED]], "repeats a unit"),
                         ([CELL, SEED], r"list of \[cell, seed\] pairs"),
                         ([], "outside the planned comparator units")):
        write_json(tmp_path / MARKER, {stage.SYNTHETIC_UNITS_KEY: listed})
        refused(says)
    write_json(tmp_path / MARKER, {stage.SYNTHETIC_UNITS_KEY: [[CELL, SEED]]})
    real = Context(layout, False, None)                     # a real freeze needs all four PI units
    assert len(freeze.nonlinear_comparator_items(real, scope)) == 12
    refused("rn50_gap seed 17 has not been run", real)
    assert bind() == bound


def test_the_target_authority_is_the_registrys_transition_targets(stage):
    from cxr_audit.stageio.common import transition_targets
    from cxr_audit.stageio.contract import load_registry

    registry = load_registry()
    targets = transition_targets(registry)
    want = ([f.name for f in targets], [f.kind for f in targets], [f.target_transform for f in targets])
    assert want[0] and stage.target_authority() == stage.target_authority(registry) == want


# signs of a file-integrity refusal: none may appear when only the semantic binding should refuse
INTEGRITY = ("no longer matches", "does not match its recorded SHA-256", "does not name this mapper artifact",
             "binds other input bytes", "cannot be decoded", "must hold exactly the fields",
             "settings hash does not match", "cannot be verified against the bound S12 receipt")


def _canonical(stage, path, mutate=None):
    """Rewrite ``path`` in the stage's canonical bytes, after ``mutate`` edited its document in place."""

    doc = json.loads(path.read_bytes())
    if mutate is not None:
        mutate(doc)
    path.write_bytes(stage.receipt_bytes(doc))


def _rehash(stage, root):
    """Recompute every enclosing hash after an edit, as a byte-consistent forger would (integrator finding R5): the
    networks' hashes and the artifact's SHA-256 into the mapper receipt, then the artifact reference and the receipt's
    SHA-256 into the comparator receipt's ``full_train_mapper`` block. File integrity then holds throughout."""

    from cxr_audit.provenance.hashing import sha256_file
    from cxr_audit.stageio.layout import Layout

    layout = Layout(root)
    art, rec = stage.mapper_path(layout, CELL, SEED), stage.mapper_receipt_path(layout, CELL, SEED)
    networks = [n["sha256"] for n in json.loads(art.read_bytes())["networks"]]

    def receipt(r):
        r["networks_sha256"] = networks
        r["artifact"]["sha256"] = sha256_file(art)

    def comparator(c):
        c["full_train_mapper"]["artifact"] = json.loads(rec.read_bytes())["artifact"]
        c["full_train_mapper"]["receipt"]["sha256"] = sha256_file(rec)

    _canonical(stage, rec, receipt)
    _canonical(stage, stage.comparator_path(layout, CELL, SEED), comparator)


def test_the_freeze_binds_target_semantics_under_recomputed_enclosing_hashes(nl, ridge, stage, cfg, base, base_mapper,
                                                                             data, a_full, t_full, internal_test,
                                                                             authority, tmp_path, monkeypatch):
    """Integrator finding R5 (review of 3213f74): a byte-consistent chain whose enclosing hashes are recomputed after a
    change of target order, kind, transform, scaling or a duplicated tag is refused by the binding to the registry's
    transition targets, the bound S12 receipt and the bound full-train ``T``. The positive control (the same
    recomputation without an edit) reproduces every byte and passes, and no refusal below names an integrity check."""

    freeze = require_module("cxr_audit.stageio.freeze")
    from cxr_audit.provenance.hashing import sha256_file, sha256_json
    from cxr_audit.stageio.common import Context
    from cxr_audit.stageio.contract import ContractError
    from cxr_audit.stageio.layout import Layout, write_json
    from cxr_audit.stageio.synthetic import MARKER

    layout = Layout(tmp_path)
    _write_unit(stage, ridge, cfg, base, base_mapper, data, a_full, tmp_path)
    comp, art, rec = (stage.comparator_path(layout, CELL, SEED), stage.mapper_path(layout, CELL, SEED),
                      stage.mapper_receipt_path(layout, CELL, SEED))
    s12 = stage.receipt_path(layout, CELL, SEED)
    keep = {p: p.read_bytes() for p in (comp, art, rec, s12)}
    check = {"synthetic": True, "run_root": tmp_path, "cfg": cfg}

    def restore():
        for p, raw in keep.items():
            p.write_bytes(raw)

    def refused(fn, path, *says):
        with pytest.raises(ContractError) as exc:
            fn(path, CELL, SEED, **check)
        msg = str(exc.value)
        assert all(re.search(s, msg) for s in says) and not [m for m in INTEGRITY if m in msg], msg

    _rehash(stage, tmp_path)                                # positive control: recomputed but unedited
    assert {p: p.read_bytes() for p in keep} == keep
    stage.check_report(comp, CELL, SEED, **check)
    stage.check_mapper(rec, CELL, SEED, **check)

    def boolean_to_continuous(a):                           # the R5 counterexample, its scaling kind changed too
        a["kinds"][1] = a["scaling"]["kinds"][1] = "fraction"

    def reordered(a, order=(2, 1, 0)):                      # every per-target field and output unit permuted alike
        o = list(order)
        for key in ("targets", "kinds", "fitted"):
            a[key] = [a[key][j] for j in o]
        for key in ("kinds", "transforms", "constant"):
            a["scaling"][key] = [a["scaling"][key][j] for j in o]
        for key in ("mu", "s"):
            a["scaling"][key] = stage.encode_array(stage.decode_array(a["scaling"][key], key)[o])
        a["train_mean"] = stage.encode_array(stage.decode_array(a["train_mean"], "train_mean")[o])
        for net in a["networks"]:
            last = net["layers"][-1]
            last["W"] = stage.encode_array(stage.decode_array(last["W"], "W")[:, o])
            last["b"] = stage.encode_array(stage.decode_array(last["b"], "b")[o])
            net["sha256"] = nl.params_sha256([(stage.decode_array(x["W"], "W"), stage.decode_array(x["b"], "b"))
                                              for x in net["layers"]])

    def scaled(key, j, f):
        def mutate(a):
            arr = stage.decode_array(a["scaling"][key], key)
            arr[j] = f(arr[j])
            a["scaling"][key] = stage.encode_array(arr)
        return mutate

    def flip_constant(a):
        a["scaling"]["constant"][0] = not a["scaling"]["constant"][0]

    for mutate, says in (
            (boolean_to_continuous, ((r"json kinds \['fraction', 'fraction', 'count'\] are not the registry's target "
                                      r"kinds \['fraction', 'bool', 'count'\]"),
                                     r"kinds differ from the bound full-train transition's",
                                     r"target scaling differs .* in kinds \(")),
            (lambda a: a["kinds"].__setitem__(1, "fraction"), (r"are not the registry's target kinds",
                                                               r"scaling.kinds .* contradict its kinds")),
            (reordered, (r"targets \['box_n', 'core_left', 'box_union_fraction'\] are not the registry's",
                         r"targets differ from the bound S12 receipt's", r"target scaling differs")),
            (lambda a: a["scaling"]["transforms"].__setitem__(0, "logit_clipped"),
             (r"target transforms \['logit_clipped', .*\] are not the registry's", r"in transforms \(")),
            (scaled("mu", 0, lambda v: v + 0.25), (r"in mu \(compared exactly",)),
            (scaled("s", 2, lambda v: 2.0 * v), (r"in s \(compared exactly",)),
            (flip_constant, (r"in constant \(compared exactly",)),
            (lambda a: a["scaling"].update(constant=[0] * len(NAMES)), (r"constant and fitted must list one Boolean",)),
            (lambda a: a.update(fitted=[int(x) for x in a["fitted"]]), (r"constant and fitted must list one Boolean",)),
            (lambda a: a["coordinates"].update(explained=0.5 * a["coordinates"]["explained"]),
             (r"was not fitted with the bound full-train transition's coordinates and targets",)),
            (lambda a: a["coordinates"].update(cap_binds=not a["coordinates"]["cap_binds"]),
             (r"was not fitted with the bound full-train transition's coordinates and targets",)),
            (lambda a: a.update(bool_error="brier"), (r"bool_error is 'brier', not its receipt's 'absolute'",)),
            (lambda a: a.update(seed_combination="mean_error"),
             (r"seed_combination is 'mean_error', not its receipt's 'mean_prediction'",)),
            (lambda a: a["architecture"].update(gelu="tanh"), (r"architecture is .*'tanh'.*, not its receipt's",)),
            (lambda a: a["architecture"].update(activation="relu"), (r"architecture is .*'relu'",)),
            (lambda a: a.update(n_train_rows=a["n_train_rows"] + 1),
             (r"n_train_rows is \d+, not its receipt's \d+", r"differ from the bound S12 receipt's \d+"))):
        _canonical(stage, art, mutate)
        _rehash(stage, tmp_path)
        refused(stage.check_mapper, rec, *says)
        restore()
    # the counterexample through the freeze, and why F2 must never read it: the forged mapper loads, predicts the
    # Boolean otherwise while every ridge score stays the same, and evaluate_f2_test refuses it
    _canonical(stage, art, boolean_to_continuous)
    _rehash(stage, tmp_path)
    write_json(tmp_path / MARKER, {stage.SYNTHETIC_UNITS_KEY: [[CELL, SEED]]})
    ctx = Context(layout, True, None)
    with pytest.raises(freeze.FreezeError, match="are not the registry's target kinds"):
        freeze.resolve(ctx, freeze.nonlinear_comparator_items(ctx, SimpleNamespace(seeds={CELL: (SEED,)})),
                       "FROZEN.json", ["other"])
    forged = stage.load_mapper(json.loads(art.read_bytes()), json.loads(rec.read_bytes()), cfg)
    A, Bt, Mt, gt = internal_test
    assert not np.array_equal(nl.mapper_predictions(forged, A)[:, :, 1], nl.mapper_predictions(base_mapper, A)[:, :, 1])
    with pytest.raises(ValueError, match=r"\(scaling kinds, mapper kinds differ\)"):
        nl.evaluate_f2_test(forged, t_full, A, Bt, Mt, gt)
    restore()
    # the mapper receipt's recorded environment malformed (a key missing; a value neither a string nor null), under
    # recomputed hashes
    for mutate in (lambda r: r["environment"].pop("blas"), lambda r: r["environment"].update(numpy=2)):
        _canonical(stage, rec, mutate)
        _rehash(stage, tmp_path)
        refused(stage.check_mapper, rec, r"environment must record exactly")
        restore()
    # the bound S12 receipt's targets reordered, its hash recomputed into both receipts' inputs
    _canonical(stage, s12, lambda d: d.update(targets=d["targets"][::-1]))
    for p in (rec, comp):
        _canonical(stage, p, lambda d: d["inputs"]["transition_fit"].update(sha256=sha256_file(s12)))
    _rehash(stage, tmp_path)
    refused(stage.check_mapper, rec, r"json targets differ from the bound S12 receipt's \['box_n', 'core_left', "
                                     r"'box_union_fraction'\]")
    refused(stage.check_report, comp, r"nonlinear_comparator.json targets differ from the bound S12 receipt's")
    restore()

    # the comparator receipt contradicting the mapper receipt it names (the outermost file: no hash to recompute)
    def other_settings(c):
        c["settings"]["bool_error"] = "brier"
        c["settings_sha256"] = sha256_json(c["settings"])

    for mutate, says in ((lambda c: c["full_train_mapper"].update(status="NE"),
                          r"full_train_mapper.status is 'NE', not the mapper receipt's 'OK'"),
                         (lambda c: c["full_train_mapper"].update(reason="tampered"),
                          r"full_train_mapper.reason is 'tampered', not the mapper receipt's ''"),
                         (lambda c: c["full_train_mapper"].update(selected=None),
                          r"full_train_mapper.selected is None, not the mapper receipt's \{"),
                         (lambda c: c["full_train_mapper"].update(refit_epochs=[1] * 5),
                          r"full_train_mapper.refit_epochs is \[1, 1, 1, 1, 1\], not the mapper receipt's"),
                         (lambda c: c["full_train_mapper"].update(n_extra_fits=4), r"full_train_mapper.n_extra_fits"),
                         (other_settings, r"nonlinear_comparator.json settings contradict the mapper receipt's")):
        _canonical(stage, comp, mutate)
        refused(stage.check_mapper, rec, says)
        restore()
    for mutate, says in ((lambda c: c["kinds"].__setitem__(1, "fraction"),
                          (r"nonlinear_comparator.json kinds \['fraction', 'fraction', 'count'\] are not the registry",
                           r"kinds differ from the bound full-train transition's")),
                         (lambda c: c.update(targets=c["targets"][::-1]),
                          (r"nonlinear_comparator.json targets .* are not the registry's transition targets",
                           r"targets differ from the bound S12 receipt's"))):
        _canonical(stage, comp, mutate)
        refused(stage.check_report, comp, *says)
        restore()
    # every file unchanged, the registry's transition targets other than those fitted: a changed kind (T and the
    # artifact still agree), another order, another transform (which only the artifact records)
    stage.check_report(comp, CELL, SEED, **check)
    stage.check_mapper(rec, CELL, SEED, **check)
    for changed, says, report_too in (
            ({1: {"kind": "fraction"}}, r"are not the registry's target kinds \['fraction', 'fraction', 'count'\]",
             True),
            ({0: {"name": "box_n"}, 2: {"name": "box_union_fraction"}}, r"are not the registry's transition targets",
             True),
            ({2: {"target_transform": "log1p"}}, r"target transforms .* are not the registry's", False)):
        targets = [SimpleNamespace(**{**vars(t), **changed.get(j, {})}) for j, t in enumerate(authority)]
        monkeypatch.setattr(stage, "transition_targets", lambda registry, ts=targets: ts)
        refused(stage.check_mapper, rec, says)
        if report_too:
            refused(stage.check_report, comp, says)
        else:
            stage.check_report(comp, CELL, SEED, **check)


def test_a_malformed_registry_or_full_train_transition_is_a_typed_refusal(ridge, stage, cfg, base, base_mapper, data,
                                                                          a_full, authority, tmp_path, monkeypatch):
    """A registry that is not valid YAML and a full-train ``T`` that is not a valid ``.npz`` (a broken archive, an
    empty file) give the checks' typed refusal, a ``FreezeError`` through the freeze, never a raw exception."""

    freeze = require_module("cxr_audit.stageio.freeze")
    from cxr_audit.stageio import contract
    from cxr_audit.stageio.common import Context, transition_targets
    from cxr_audit.stageio.contract import ContractError
    from cxr_audit.stageio.layout import Layout, write_json
    from cxr_audit.stageio.synthetic import MARKER

    layout = Layout(tmp_path)
    _write_unit(stage, ridge, cfg, base, base_mapper, data, a_full, tmp_path)
    comp, rec = stage.comparator_path(layout, CELL, SEED), stage.mapper_receipt_path(layout, CELL, SEED)
    write_json(tmp_path / MARKER, {stage.SYNTHETIC_UNITS_KEY: [[CELL, SEED]]})
    ctx, check = Context(layout, True, None), {"synthetic": True, "run_root": tmp_path, "cfg": cfg}

    def refused(says):
        for fn, path in ((stage.check_report, comp), (stage.check_mapper, rec)):
            with pytest.raises(ContractError, match=says):
                fn(path, CELL, SEED, **check)
        with pytest.raises(freeze.FreezeError, match=says):
            freeze.resolve(ctx, freeze.nonlinear_comparator_items(ctx, SimpleNamespace(seeds={CELL: (SEED,)})),
                           "FROZEN.json", ["other"])

    bad = tmp_path / "semantic_registry.yaml"
    bad.write_text("features: [an unclosed flow sequence\n", encoding="utf-8")
    monkeypatch.setattr(stage, "transition_targets", transition_targets)
    monkeypatch.setattr(stage, "load_registry", lambda: contract.load_registry(bad))
    refused(r"the registry's transition targets cannot be read \(\w+Error")
    monkeypatch.setattr(stage, "transition_targets", lambda registry: authority)
    monkeypatch.setattr(stage, "load_registry", lambda: "the fixture registry")
    stage.check_report(comp, CELL, SEED, **check)
    stage.check_mapper(rec, CELL, SEED, **check)
    t_path = layout.transition(CELL, SEED, "full")
    for raw, error in ((b"PK\x03\x04 not a zip archive", "BadZipFile"), (b"", "EOFError")):
        t_path.write_bytes(raw)
        refused(rf"the full-train transition cannot be read \({error}")


# ------------------------------------ durable per-fit resume (integrator review of 3213f74, K43 reading 6)
FAST = {**SETTINGS, "max_epochs": 2}
CUT = 37                                                    # fits completed before the simulated interruption


class _Cut(Exception):
    """An interruption raised inside a fit (a real power cut kills the process before any handler runs)."""


def _run(root):
    return {"run_root": str(root), "cell": CELL, "seed": SEED, "nonlinear_settings": FAST}


def _resume_patch(mp, stage, nl, narrow_cfg, data):
    """The synthetic stage's readers stubbed as in the end-to-end test, for any run root, under a frozen clock."""

    from pathlib import Path

    from cxr_audit.stageio.common import Context
    from cxr_audit.stageio.layout import Layout
    from cxr_audit.transition.transforms import primary_for

    fitting = require_module("cxr_audit.stageio.fitting")
    A_cf, B, M, groups, folds = data
    ids = [f"s{i:04d}" for i in range(B.shape[0])]
    targets = [SimpleNamespace(name=nm, kind=k, target_transform=primary_for(k))
               for nm, k in zip(NAMES, KINDS, strict=True)]
    tables = {fit: SimpleNamespace(sample_ids=ids, A=A, fit_id=fit, logits=None)
              for fit, A in (("full", A_cf[0]), *((f"fold{k}", A_cf[k]) for k in range(5)))}
    alloc = SimpleNamespace(split=np.array(["train"] * B.shape[0]), patient_ids=groups, outer_fold=folds)
    btab = SimpleNamespace(values=B, M=M, kinds=KINDS)
    mp.setattr(stage, "context", lambda options: Context(Layout(Path(options["run_root"])), True, None))
    mp.setattr(stage, "load_config", lambda: narrow_cfg)
    mp.setattr(stage, "transition_targets", lambda registry: targets)
    mp.setattr(stage, "read_manifest", lambda *a, **kw: None)
    mp.setattr(fitting, "_latents", lambda ctx, cell, seed, part: tables)
    mp.setattr(stage, "read_allocations", lambda lay, allow_synthetic: SimpleNamespace(rows=lambda r: alloc))
    mp.setattr(stage, "read_b_table", lambda *a, **kw: SimpleNamespace(
        select=lambda names: SimpleNamespace(rows=lambda r: btab)))
    mp.setattr(nl, "time", SimpleNamespace(perf_counter=lambda: 0.0))
    return targets, ids


@pytest.fixture
def owned_root(request, tmp_path_factory):
    """``owned_root(name)``: a fresh directory directly below the session basetemp (``tmp_path_factory.mktemp``) that
    is exclusively this test's own. Its run roots hold hundreds of fit records, so it is registered for the
    conftest's pass-only release (``register_owned_root``): removed only after setup, call and teardown all pass, kept
    with its bytes otherwise. The module's shared ``resume_ref`` roots are never registered."""

    register_owned_root(request.node)                        # opt in at setup, before any root exists

    def make(name):
        path = tmp_path_factory.mktemp(name)
        register_owned_root(request.node, path, tmp_path_factory.getbasetemp())
        return path

    return make


def _copy_root(src, dst):
    import shutil

    shutil.copytree(src, dst, dirs_exist_ok=True)
    return dst


@pytest.fixture(scope="module")
def resume_ref(nl, ridge, stage, narrow_cfg, data, tmp_path_factory):
    """One uninterrupted synthetic unit, the reference: a template run root holding only its inputs, the reference
    root, the fits in the order they ran, every fit record's and every output's bytes and its attempt receipt."""

    from cxr_audit.stageio.common import save_transition
    from cxr_audit.stageio.layout import Layout, write_json

    A_cf, B, M, groups, folds = data
    template = tmp_path_factory.mktemp("tpl")
    layout = Layout(template)
    with pytest.MonkeyPatch.context() as mp:
        targets, ids = _resume_patch(mp, stage, nl, narrow_cfg, data)
        for key, p in stage.input_paths(layout, CELL, SEED).items():
            if not key.startswith("transition"):
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(f"stub bytes of {key}".encode())
        ts = ridge.fit_transitions(A_cf[0], A_cf, B, M, groups, folds, KINDS,
                                   transforms=[t.target_transform for t in targets])
        for k in range(5):
            save_transition(layout.transition(CELL, SEED, f"fold{k}"), ts.crossfit[k])
        save_transition(layout.transition(CELL, SEED, "full"), ts.full)
        write_json(stage.receipt_path(layout, CELL, SEED), {"n_train_rows": B.shape[0], "targets": list(NAMES)})
        root = _copy_root(template, tmp_path_factory.mktemp("ref"))
        order, real = [], nl._fit
        mp.setattr(nl, "_fit", lambda hook, key, arrays, *a, **kw:
                   order.append(stage.fit_name(key)) or real(hook, key, arrays, *a, **kw))
        stage.nonlinear_comparator_stage(**_run(root))
    L = Layout(root)
    outputs = {p.name: p.read_bytes() for p in (stage.mapper_path(L, CELL, SEED),
                                                stage.mapper_receipt_path(L, CELL, SEED),
                                                stage.comparator_path(L, CELL, SEED))}
    folder = stage.fits_dir(L, CELL, SEED)
    records = {fid: (folder / f"{fid}.json").read_bytes() for fid in order}
    attempt = json.loads((folder / "attempts" / "attempt-1.json").read_text(encoding="utf-8"))
    return SimpleNamespace(template=template, root=root, order=order, outputs=outputs, records=records, ids=ids,
                           targets=targets, attempt=attempt)


def _root_with(stage, ref, dst, fids=(), evidence=False):
    """A run root with the reference's inputs and the reference records ``fids`` (with ``evidence``, also their started
    markers and timing sidecars of the reference attempt), nothing published."""

    from cxr_audit.stageio.layout import Layout

    root = _copy_root(ref.template, dst)
    folder = stage.fits_dir(Layout(root), CELL, SEED)
    folder.mkdir(parents=True, exist_ok=True)
    source = stage.fits_dir(Layout(ref.root), CELL, SEED)
    for fid in fids:
        (folder / f"{fid}.json").write_bytes(ref.records[fid])
        for sub, name in (("started", f"{fid}.{ref.attempt['attempt_id']}.json"), ("timing", f"{fid}.json")):
            if evidence:
                (folder / sub).mkdir(exist_ok=True)
                (folder / sub / name).write_bytes((source / sub / name).read_bytes())
    return root, folder


def _count(mp, nl, real, cut=None):
    """Count the network fits actually trained; with ``cut``, raise :class:`_Cut` inside fit ``cut + 1``."""

    calls = []

    def counting(*a, **kw):
        if cut is not None and len(calls) == cut:
            raise _Cut("simulated interruption inside a fit")
        calls.append(1)
        return real(*a, **kw)

    mp.setattr(nl, "train_network", counting)
    return calls


def _snapshot(folder):
    return {p.relative_to(folder).as_posix(): (p.read_bytes(), p.stat().st_mtime_ns)
            for p in sorted(folder.rglob("*")) if p.is_file()}


def _evidence_kept(folder, before):
    """Every file ``before`` held is unchanged and the only addition, if any, is the refused attempt's start witness
    (written before its first timed work and kept as its evidence)."""

    after = _snapshot(folder)
    added = [k for k in after if k not in before]
    return all(after.get(k) == v for k, v in before.items()) and len(added) <= 1 and all(
        k.startswith("attempt_starts/") for k in added)


def _outputs(stage, root):
    from cxr_audit.stageio.layout import Layout

    L = Layout(root)
    return [stage.mapper_path(L, CELL, SEED), stage.mapper_receipt_path(L, CELL, SEED),
            stage.comparator_path(L, CELL, SEED)]


@LINUX_INGRESS
def test_the_reference_unit_records_every_fit_once(stage, narrow_cfg, resume_ref):
    from cxr_audit.provenance.hashing import sha256_bytes
    from cxr_audit.stageio.layout import Layout

    ref = resume_ref
    names = stage.unit_fit_names(narrow_cfg, stage.settings_from_mapping(FAST, narrow_cfg))
    assert len(ref.order) == len(set(ref.order)) == len(names) == 5 * 4 * 1 * 5 + 5 * 5 + 5    # inner, refit, full
    assert set(ref.order) == names and ref.attempt["n_fitted"] == len(ref.order) and ref.attempt["n_reused"] == 0
    doc = json.loads(ref.records[ref.order[0]])
    assert sorted(doc["identity"]) == sorted(stage.FIT_IDENTITY_KEYS) and doc["identity"]["fit"] == {
        "role": "inner", "fold": 0, "inner_fold": 0, "grid_index": 0, "learning_rate": 1e-3, "weight_decay": 1e-5,
        "seed": 0, "epochs": 2, "early_stopping": True}
    assert doc["identity"]["rng"]["bit_generator"] == "PCG64" and doc["identity"]["rng"]["seed"] == 0
    assert sorted(doc["identity"]["arrays"]) == sorted(["Z", "Y", "O", "is_bool", "Z_va", "Y_va", "O_va", "B_va",
                                                        "groups_va", "scaling_mu", "scaling_s"])
    assert doc["identity"]["environment"] == stage.environment_identity()
    assert doc["identity"]["code_sha256"] == stage.code_identity()
    assert doc["identity"]["code_closure"] == stage.code_closure() and doc["identity"]["libraries"] == {
        "numpy": np.__version__, "scipy": __import__("scipy").__version__}
    assert doc["identity"]["lock_sha256"] == stage.lock_sha256() is not None          # the work tree's uv.lock, read
    files = doc["identity"]["library_files"]
    assert files == stage.library_files() and all(files.values())                    # every loaded file was read
    assert {"numpy/__init__.py", "numpy/_core/fromnumeric.py", "scipy/__init__.py"} <= set(files)
    assert all(k.startswith(("numpy/", "scipy/", "numpy.libs/", "scipy.libs/")) for k in files)
    assert doc["identity"]["fit_config"]["learning_rates"] == [1e-3] and doc["identity"]["fit_config"]["hidden"] == [
        128, 64]
    assert sorted(doc["outputs"]) == sorted(stage.FIT_OUTPUT_KEYS)                    # no wall-clock value
    # runtime evidence outside the records: one started marker and one timing sidecar per fit, of this attempt
    folder, aid = stage.fits_dir(Layout(ref.root), CELL, SEED), ref.attempt["attempt_id"]
    assert sorted(p.name for p in (folder / "started").iterdir()) == sorted(f"{f}.{aid}.json" for f in ref.order)
    timing = {p.stem: json.loads(p.read_bytes()) for p in (folder / "timing").iterdir()}
    assert sorted(timing) == sorted(ref.order) and all(
        (t["attempt"], t["record_sha256"]) == (aid, sha256_bytes(ref.records[f])) and t["seconds"] > 0
        for f, t in timing.items())
    rt = ref.attempt["runtime"]
    assert all(v["class"] == "fitted" and v["measured_by"] == aid and v["seconds"] == timing[f]["seconds"]
               and v["earlier_starts"] == [] for f, v in ref.attempt["fits"].items())
    assert (rt["fitted"]["n"], rt["restarted"]["n"], rt["reused"]["n"], rt["resumed"], rt["rq2_runtime"]) == (
        len(ref.order), 0, 0, False, "COMPARATOR_RECEIPT_RUNTIME_SECONDS")
    assert rt["fitted"]["seconds"] == math.fsum(t["seconds"] for t in timing.values())
    assert rt["attempt_wall_clock_seconds"] >= rt["fitted"]["seconds"] and ref.attempt["published"] == {
        stage.MAPPER_NAME: True, stage.MAPPER_RECEIPT_NAME: True, stage.NAME: True}
    # the comparator receipt's own accounting, prepared before it was published: every fit fitted in this attempt,
    # bound by its record's, marker's and sidecar's SHA-256, nothing else in the folder: MEASURED
    acc = json.loads(ref.outputs[stage.NAME])["rq2_runtime"]
    sha = {p.relative_to(folder).as_posix(): sha256_bytes(p.read_bytes()) for p in folder.rglob("*.json")}
    assert (acc["status"], acc["reason"], acc["reasons"], acc["attempt"], acc["other"]) == ("MEASURED", None, [], aid,
                                                                                          {})
    assert acc["fits"] == {f: {"class": "fitted", "record_sha256": sha[f"{f}.json"],
                               "started": {aid: sha[f"started/{f}.{aid}.json"]},
                               "timing_sha256": sha[f"timing/{f}.json"]} for f in ref.order}
    assert acc["diagnostic"]["sidecar_seconds_by_attempt"] == {aid: rt["fitted"]["seconds"]} and (
        acc["diagnostic"]["n_fitted"], acc["diagnostic"]["lost_starts"]) == (len(ref.order), 0)
    # its start witness, written before the first timed work, and every performed fit the receipt establishes bound
    assert acc["attempt_starts"] == {aid: sha[f"attempt_starts/{aid}.json"]} and (
        acc["diagnostic"]["earlier_attempt_starts"], acc["diagnostic"]["earlier_attempt_seconds"]) == (0, None)
    assert acc["coverage"] == {"expected": len(ref.order), "bound": len(ref.order), "unestablished": []}
    witness = json.loads((folder / "attempt_starts" / f"{aid}.json").read_bytes())
    assert (witness["schema"], witness["attempt"], witness["unit_identity_sha256"]) == (
        stage.FIT_ATTEMPT_START_SCHEMA, aid, ref.attempt["identity_sha256"])
    # the refit and full-train keys carry the epochs actually run and the grid point selected
    report, mrec = (json.loads(ref.outputs[n]) for n in (stage.NAME, stage.MAPPER_RECEIPT_NAME))
    for k, fold in enumerate(report["folds"]):
        for si, sd in enumerate(FAST["seeds"]):
            key = json.loads(ref.records[f"refit-k{k}-s{sd}"])["identity"]["fit"]
            assert (key["epochs"], key["grid_index"], key["early_stopping"]) == (
                fold["refit_epochs"][si], fold["selected"]["index"], False)
    for si, sd in enumerate(FAST["seeds"]):
        key = json.loads(ref.records[f"full-s{sd}"])["identity"]["fit"]
        assert (key["epochs"], key["grid_index"]) == (mrec["selection"]["refit_epochs"][si],
                                                      mrec["selection"]["selected"]["index"])
    assert all(sorted(json.loads(ref.records[f])["identity"]["arrays"]) == ["O", "Y", "Z", "is_bool"]
               for f in ref.order if not f.startswith("inner"))


def test_the_reference_unit_keys_carry_the_refit_epochs_actually_run(nl, narrow_cfg, data, monkeypatch):
    """Under settings whose inner best epochs vary (so a refit or full-train key built from ``max_epochs`` would
    differ), every refit and full-train key carries the epochs that fit actually runs and the arrays it reads."""

    monkeypatch.setattr(nl, "time", SimpleNamespace(perf_counter=lambda: 0.0))
    A_cf, B, M, groups, folds = data
    cfg = dataclasses.replace(narrow_cfg, learning_rates=(0.1,))   # a step large enough to overshoot early
    settings = nl.settings_from_mapping(SETTINGS, cfg)
    seen = []

    def spy(key, arrays, train):
        net = train()
        seen.append((dict(key), sorted(arrays), net.epochs_run))
        return net

    comp = nl.compare_nonlinear(A_cf, B, M, groups, folds, KINDS, settings=settings, cfg=cfg, fit=spy)
    mapper = nl.fit_full_train_mapper(comp, A_cf[0], B, M, groups, KINDS, cfg=cfg, fit=spy)
    refit = [key["epochs"] for key, _, _ in seen if key["role"] == "refit"]
    assert set(refit) - {settings.max_epochs}, refit       # a key built from max_epochs would show
    assert refit == [e for k in sorted(comp.folds) for e in comp.folds[k].refit_epochs]
    assert [key["epochs"] for key, _, _ in seen if key["role"] == "full"] == list(mapper.refit_epochs)
    assert all(key["epochs"] == run and names == ["O", "Y", "Z", "is_bool"] and not key["early_stopping"]
               for key, names, run in seen if key["role"] != "inner")
    assert len(seen) == 5 * 4 * 5 + 5 * 5 + 5


def _sha(a):
    """An independent SHA-256 of an array as array_sha256 defines it: dtype, shape and C-order bytes."""

    import hashlib

    arr = np.ascontiguousarray(np.asarray(a))
    return hashlib.sha256(f"{arr.dtype.str}|{arr.shape}|".encode() + arr.tobytes()).hexdigest()


def test_the_reference_unit_hashes_the_very_arrays_each_fit_reads(ridge, stage, narrow_cfg, data, resume_ref):
    from cxr_audit.transition.preprocess import apply_coordinates, fit_coordinates

    ref = resume_ref
    A_cf, B, M, groups, folds = data
    obs = M & np.isfinite(B)
    transforms = [t.target_transform for t in ref.targets]
    rows = np.flatnonzero(folds != 0)
    inner = ridge.inner_fold_labels(groups[rows], narrow_cfg.n_inner, "cf0|inner")
    tr, va = rows[inner != 0], rows[inner == 0]
    c_q, s_q = fit_coordinates(A_cf[0][tr]), ridge.fit_target_scaling(B[tr], obs[tr], KINDS, transforms)
    got = json.loads(ref.records["inner-k0-q0-g0-s0"])["identity"]["arrays"]
    assert {k: got[k] for k in ("Z", "Z_va", "Y_va", "B_va", "groups_va", "scaling_mu")} == {
        "Z": _sha(apply_coordinates(c_q, A_cf[0][tr])), "Z_va": _sha(apply_coordinates(c_q, A_cf[0][va])),
        "Y_va": _sha(s_q.forward(B[va])), "B_va": _sha(B[va]), "groups_va": _sha(groups[va]),
        "scaling_mu": _sha(s_q.mu)}
    for name, (A, r, salt) in (("refit-k0-s0", (A_cf[0][rows], rows, "cf0|inner")),
                               ("full-s0", (A_cf[0], np.arange(B.shape[0]), "full|inner"))):
        t = ridge.fit_transition(A, B[r], M[r], groups[r], KINDS, transforms=transforms, salt=salt,
                                 n_inner=narrow_cfg.n_inner)
        assert json.loads(ref.records[name])["identity"]["arrays"] == {
            "Z": _sha(apply_coordinates(t.coords, A)), "Y": _sha(t.scaling.forward(B[r])),
            "O": _sha(obs[r] & t.fitted), "is_bool": _sha(np.array([k == "bool" for k in KINDS]))}


CLOSURE_PROBE = r'''
import dataclasses
import json
import sys
from pathlib import Path

import numpy as np

from cxr_audit.stageio import nonlinear as st
from cxr_audit.stageio.layout import Layout
from cxr_audit.transition import nonlinear as nl
from cxr_audit.transition.transforms import primary_for

kinds = ("fraction", "bool", "count")
cfg = dataclasses.replace(nl.load_config(), learning_rates=(1e-3,), weight_decays=(1e-5,))
settings = nl.settings_from_mapping(json.loads(sys.argv[1]), cfg)
rng = np.random.default_rng(3)
groups = np.repeat(np.arange(40), rng.integers(1, 3, size=40))
folds = (np.arange(40) % 5)[groups]
A = rng.normal(size=(groups.size, 6))
lin = A @ rng.normal(size=(6, 3))
B = np.column_stack([1 / (1 + np.exp(-lin[:, 0])), (lin[:, 1] > 0).astype(float), np.round(np.exp(lin[:, 2] / 3))])
M = rng.random(B.shape) > 0.2
A_cf = {k: A + 0.01 * rng.normal(size=A.shape) for k in range(5)}
ident = st.fit_unit_identity(cfg, settings, cell="c", seed=17, synthetic=True, inputs={}, targets=["a", "b", "c"],
                             kinds=kinds, transforms=[primary_for(k) for k in kinds])
store = st.FitStore(Layout(Path(sys.argv[2])), "c", 17, ident, st.unit_fit_names(cfg, settings))
store.verify_existing()
comp = nl.compare_nonlinear(A_cf, B, M, groups, folds, kinds, settings=settings, cfg=cfg, fit=store)
nl.fit_full_train_mapper(comp, A, B, M, groups, kinds, cfg=cfg, fit=store)
store._record_failure("x", store.identity, RuntimeError("probe"))
store.write_attempt({})
st.FitStore(Layout(Path(sys.argv[2])), "c", 17, ident, st.unit_fit_names(cfg, settings)).verify_existing()
loaded = {name: m.__file__ for name, m in list(sys.modules.items()) if getattr(m, "__file__", None)}
libs = sorted(Path(f).resolve().relative_to(Path(loaded[n.split(".")[0]]).resolve().parent.parent).as_posix()
              for n, f in loaded.items() if n.split(".")[0] in ("numpy", "scipy"))
print(json.dumps({"cxr_audit": sorted(f for n, f in loaded.items() if n.split(".")[0] == "cxr_audit"),
                  "libraries": libs, "hashed": sorted(ident["library_files"])}))
'''


def test_the_reference_unit_code_closure_covers_every_module_the_fit_path_loads(stage, tmp_path):
    """A fresh process runs the stage's fit path (store, comparison, full-train mapper, failure record, attempt
    receipt, a second attempt's verification) on a synthetic draw under ``tmp_path``: every cxr_audit module it loads
    must be a file of the hashed closure, which covers at least transition/, eval/bootstrap.py and stageio/nonlinear.py,
    and every NumPy and SciPy module file loaded by its end must already be hashed in the identity computed before
    the first fit (:func:`library_files`, once per process)."""

    import subprocess
    import sys
    from pathlib import Path

    import cxr_audit

    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "PYTHONPATH": os.pathsep.join(p for p in sys.path if p)}
    out = subprocess.run([sys.executable, "-B", "-c", CLOSURE_PROBE, json.dumps(FAST), str(tmp_path)],
                         capture_output=True, text=True, env=env, check=True)
    probe = json.loads(out.stdout.strip().splitlines()[-1])
    pkg = Path(cxr_audit.__file__).resolve().parent
    loaded = {f"src/cxr_audit/{Path(f).resolve().relative_to(pkg).as_posix()}" for f in probe["cxr_audit"]}
    hashed = stage.code_closure()
    assert {"src/cxr_audit/transition/nonlinear.py", "src/cxr_audit/stageio/nonlinear.py"} <= loaded
    assert loaded <= set(hashed), sorted(loaded - set(hashed))
    assert {"src/cxr_audit/eval/bootstrap.py", "src/cxr_audit/stageio/nonlinear.py",
            *(f"src/cxr_audit/transition/{p.name}" for p in (pkg / "transition").glob("*.py"))} <= set(hashed)
    assert all(hashed.values())                             # every closure file was read
    assert {"numpy/__init__.py", "scipy/__init__.py"} <= set(probe["libraries"])
    assert set(probe["libraries"]) <= set(probe["hashed"]), sorted(set(probe["libraries"]) - set(probe["hashed"]))


# the real identity computations, controlled in fresh processes (no identity function is patched)
IDENTITY_PROBE = r'''
import dataclasses
import json
import sys
from pathlib import Path

import numpy as np

from cxr_audit.stageio import nonlinear as st
from cxr_audit.stageio.layout import Layout
from cxr_audit.transition import nonlinear as nl
from cxr_audit.transition.transforms import primary_for


class Stop(Exception):
    pass


mode, root = sys.argv[1], Path(sys.argv[3])
kinds = ("fraction", "bool", "count")
cfg = dataclasses.replace(nl.load_config(), learning_rates=(1e-3,), weight_decays=(1e-5,))
settings = nl.settings_from_mapping(json.loads(sys.argv[2]), cfg)
rng = np.random.default_rng(3)
groups = np.repeat(np.arange(40), rng.integers(1, 3, size=40))
folds = (np.arange(40) % 5)[groups]
A = rng.normal(size=(groups.size, 6))
lin = A @ rng.normal(size=(6, 3))
B = np.column_stack([1 / (1 + np.exp(-lin[:, 0])), (lin[:, 1] > 0).astype(float), np.round(np.exp(lin[:, 2] / 3))])
M = rng.random(B.shape) > 0.2
A_cf = {k: A + 0.01 * rng.normal(size=A.shape) for k in range(5)}
ident = st.fit_unit_identity(cfg, settings, cell="c", seed=17, synthetic=True, inputs={}, targets=["a", "b", "c"],
                             kinds=kinds, transforms=[primary_for(k) for k in kinds])
store = st.FitStore(Layout(root), "c", 17, ident, st.unit_fit_names(cfg, settings))
try:
    store.verify_existing()
except st.FitRecordRefused as exc:
    print(json.dumps({"refused": list(exc.reasons), "numpy": np.__file__}))
    raise SystemExit(0)


def first(key, arrays, train):                              # seed: one completed fit record, then stop
    store(key, arrays, train)
    raise Stop


if mode == "seed":
    try:
        nl.compare_nonlinear(A_cf, B, M, groups, folds, kinds, settings=settings, cfg=cfg, fit=first)
    except Stop:
        pass
print(json.dumps({"refused": None, "numpy": np.__file__,
                  "records": sorted(p.name for p in st.fits_dir(Layout(root), "c", 17).glob("*.json"))}))
'''
SEEDED = ["inner-k0-q0-g0-s0.json"]


def _identity_probe(mode, root, first=(), **env):
    """:data:`IDENTITY_PROBE` in a fresh process (``first``: folders put before the test's import path; ``env``: extra
    environment variables): ``seed`` writes one fit record under ``root``, ``check`` only verifies the folder."""

    import subprocess
    import sys

    path = os.pathsep.join([*map(str, first), *(p for p in sys.path if p)])
    out = subprocess.run([sys.executable, "-B", "-c", IDENTITY_PROBE, mode, json.dumps(FAST), str(root)],
                         capture_output=True, text=True, check=True,
                         env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "PYTHONPATH": path, **env})
    return json.loads(out.stdout.strip().splitlines()[-1])


def _refusal(field):
    return [f"its identity differs from this run's in {field}"]


def test_the_real_identity_refuses_reuse_after_a_comment_only_edit_of_a_closure_source_file(tmp_path):
    """A record seeded from a byte copy of the cxr_audit package verifies unchanged from that copy; after a comment
    is appended to the copy's transition/ridge.py it is refused, naming the file (code_closure hashes bytes, not
    paths)."""

    import shutil
    from pathlib import Path

    import cxr_audit
    from cxr_audit.config import repo_root

    src, run = tmp_path / "src", tmp_path / "run"
    shutil.copytree(Path(cxr_audit.__file__).resolve().parent, src / "cxr_audit",
                    ignore=shutil.ignore_patterns("__pycache__"))
    repo = {"CXR_AUDIT_REPO": str(repo_root())}            # the configs and uv.lock of the checkout under test
    assert _identity_probe("seed", run, [src], **repo) == {"refused": None, "numpy": np.__file__, "records": SEEDED}
    assert _identity_probe("check", run, [src], **repo)["refused"] is None
    ridge = src / "cxr_audit" / "transition" / "ridge.py"
    ridge.write_bytes(ridge.read_bytes() + b"# a comment-only edit\n")
    assert _identity_probe("check", run, [src], **repo)["refused"] == _refusal(
        "code_closure.src/cxr_audit/transition/ridge.py")


def test_the_real_identity_refuses_reuse_under_another_uv_lock_at_the_same_root(tmp_path):
    """CXR_AUDIT_REPO names a repository root holding the checkout's configs and uv.lock; once a record is seeded, the
    lock's bytes at that same path change and the record is refused (lock_sha256 hashes bytes, not the path)."""

    import shutil

    from cxr_audit.config import repo_root

    repo, run = tmp_path / "repo", tmp_path / "run"
    shutil.copytree(repo_root() / "configs", repo / "configs")
    shutil.copyfile(repo_root() / "uv.lock", repo / "uv.lock")
    assert _identity_probe("seed", run, CXR_AUDIT_REPO=str(repo))["records"] == SEEDED
    assert _identity_probe("check", run, CXR_AUDIT_REPO=str(repo))["refused"] is None
    (repo / "uv.lock").write_bytes((repo / "uv.lock").read_bytes() + b"# another lock\n")
    assert _identity_probe("check", run, CXR_AUDIT_REPO=str(repo))["refused"] == _refusal("lock_sha256")


def test_the_real_identity_refuses_reuse_under_another_scipy_distribution_version(tmp_path):
    """A fake scipy-0.0.1.dist-info before the installed one on the import path changes what importlib.metadata
    reports (SciPy's code is unchanged), and the record seeded without it is refused."""

    fake, run = tmp_path / "fake", tmp_path / "run"
    (fake / "scipy-0.0.1.dist-info").mkdir(parents=True)
    (fake / "scipy-0.0.1.dist-info" / "METADATA").write_bytes(b"Metadata-Version: 2.1\nName: scipy\nVersion: 0.0.1\n")
    assert _identity_probe("seed", run)["records"] == SEEDED
    assert _identity_probe("check", run, [fake])["refused"] == _refusal("libraries.scipy")


@pytest.mark.parametrize("edit", ["numpy_module", "numpy.libs", "scipy.libs"])
def test_the_real_identity_refuses_reuse_after_an_edit_of_a_loaded_numpy_module_file(tmp_path, edit):
    """Pristine package copies key alike; a same-size source comment edit or a .libs file addition/edit refuses in
    fresh processes. NumPy and SciPy .libs are tested separately, without modifying an installed library."""

    import shutil
    from pathlib import Path

    import scipy

    shadow, run = tmp_path / "shadow", tmp_path / "run"
    for module in (np, scipy):
        site, top = Path(module.__file__).resolve().parent.parent, module.__name__
        shutil.copytree(site / top, shadow / top, ignore=shutil.ignore_patterns("__pycache__"))
        if (site / f"{top}.libs").is_dir():
            shutil.copytree(site / f"{top}.libs", shadow / f"{top}.libs")
    assert _identity_probe("seed", run)["records"] == SEEDED
    copy = _identity_probe("check", run, [shadow])
    assert Path(copy["numpy"]).resolve().is_relative_to(shadow.resolve()) and copy["refused"] is None
    if edit == "numpy_module":
        edited, key = shadow / "numpy" / "_core" / "fromnumeric.py", "numpy/_core/fromnumeric.py"
        original = edited.read_bytes()
        # Replace bytes within the first existing comment, leaving executable code and file length unchanged.
        start = original.index(b"#") + 1
        end = original.index(b"\n", start)
        assert end - start >= 2
        changed = original[:start] + b" x" + original[start + 2:]
        assert len(changed) == len(original) and changed != original
        edited.write_bytes(changed)
        assert _identity_probe("check", run, [shadow])["refused"] == _refusal(f"library_files.{key}")
    else:
        libs = shadow / edit
        libs.mkdir(exist_ok=True)
        edited, key = libs / "resume-control.txt", f"{edit}/resume-control.txt"
        edited.write_bytes(b"control a\n")
        assert _identity_probe("check", run, [shadow])["refused"] == _refusal(f"library_files.{key}")
        # Seed with this exact library file present; changing its bytes while keeping its size must also refuse.
        run = tmp_path / "seeded_with_libs"
        assert _identity_probe("seed", run, [shadow])["records"] == SEEDED
        assert _identity_probe("check", run, [shadow])["refused"] is None
        original = edited.read_bytes()
        edited.write_bytes(b"control b\n")
        assert edited.stat().st_size == len(original) and edited.read_bytes() != original
        assert _identity_probe("check", run, [shadow])["refused"] == _refusal(f"library_files.{key}")


@LINUX_INGRESS
def test_a_resumed_unit_reuses_its_completed_fits_and_reproduces_every_output(nl, stage, narrow_cfg, data, resume_ref,
                                                                             owned_root, monkeypatch):
    from cxr_audit.provenance.hashing import sha256_bytes

    ref, real = resume_ref, nl.train_network
    _resume_patch(monkeypatch, stage, nl, narrow_cfg, data)
    root, folder = _root_with(stage, ref, owned_root("r"))
    outputs = _outputs(stage, root)
    calls = _count(monkeypatch, nl, real, cut=CUT)
    with pytest.raises(_Cut):
        stage.nonlinear_comparator_stage(**_run(root))
    done = sorted(p.stem for p in folder.glob("*.json"))
    assert len(calls) == CUT and done == sorted(ref.order[:CUT])            # exactly the completed fits recorded
    assert all((folder / f"{fid}.json").read_bytes() == ref.records[fid] for fid in done)
    failures = folder / "failures"
    failure = json.loads((failures / f"{ref.order[CUT]}.failure-1.json").read_text(encoding="utf-8"))
    assert failure["fit_id"] == ref.order[CUT] and failure["error"] == {
        "type": "_Cut", "message": "simulated interruption inside a fit"}
    assert not any(p.exists() for p in outputs) and not (folder / "attempts").exists()
    first = (failures / f"{ref.order[CUT]}.failure-1.json").read_bytes()
    again = _count(monkeypatch, nl, real, cut=0)            # the same fit interrupted again: a second record
    with pytest.raises(_Cut):
        stage.nonlinear_comparator_stage(**_run(root))
    assert again == [] and (failures / f"{ref.order[CUT]}.failure-1.json").read_bytes() == first
    assert (failures / f"{ref.order[CUT]}.failure-2.json").is_file()
    partial = folder / f".{ref.order[CUT]}.json.4242.deadbeef.tmp"
    partial.write_bytes(ref.records[ref.order[CUT]][:100])  # what a power cut during that write leaves behind
    before = _snapshot(folder)
    calls = _count(monkeypatch, nl, real)
    stage.nonlinear_comparator_stage(**_run(root))
    assert len(calls) == len(ref.order) - CUT               # (a) no completed fit is recomputed
    _assert_outputs(stage, outputs, ref.outputs)                                     # (b) every output and record
    assert {p.stem: p.read_bytes() for p in folder.glob("*.json")} == ref.records  # byte for byte the reference's
    after = _snapshot(folder)
    assert all(after[name] == before[name] for name in before)  # (c) records, failures and the partial untouched
    N = len(ref.order)
    attempt = json.loads((folder / "attempts" / "attempt-1.json").read_text(encoding="utf-8"))
    assert (attempt["n_fits"], attempt["n_reused"], attempt["n_restarted"], attempt["n_fitted"]) == (
        N, CUT, 1, N - CUT - 1)
    assert sorted(f for f, v in attempt["fits"].items() if v["class"] == "reused") == sorted(ref.order[:CUT])
    cut = attempt["fits"][ref.order[CUT]]                   # started by both interrupted attempts, trained in this one
    assert cut["class"] == "restarted" and len(set(cut["earlier_starts"])) == 2 \
        and cut["measured_by"] == attempt["attempt_id"] not in cut["earlier_starts"]
    rt = attempt["runtime"]
    assert (rt["restarted"]["n"], rt["restarted"]["lost_starts"], rt["restarted"]["lost_seconds"]) == (
        1, 2, "UNMEASURED")
    assert (rt["reused"]["n_measured"], rt["reused"]["n_unmeasured"], len(rt["reused"]["seconds_by_attempt"])) == (
        CUT, 0, 1)                                          # the first attempt's sidecars, attributed to it
    assert rt["resumed"] and rt["rq2_runtime"] == "RESUMED_RUNTIME_PENDING_RULING"
    assert {f: v["sha256"] for f, v in attempt["fits"].items()} == {f: sha256_bytes(b) for f, b in ref.records.items()}
    assert [e["path"].rsplit("/", 1)[-1] for e in attempt["preserved"]["partials"]] == [partial.name]
    assert [e["path"].rsplit("/", 1)[-1] for e in attempt["preserved"]["failures"]] == [
        f"{ref.order[CUT]}.failure-{n}.json" for n in (1, 2)]
    _attempt_outputs(stage, attempt, outputs, ref.outputs)
    acc = json.loads(outputs[2].read_bytes())["rq2_runtime"]   # NE in the comparator receipt itself
    assert (acc["status"], acc["reasons"], acc["diagnostic"]["lost_starts"]) == (
        "NE", ["RESUMED_FIT_RESTARTED", "RESUMED_FIT_REUSED", "EARLIER_ATTEMPT_EVIDENCE", "EARLIER_ATTEMPT_STARTED"], 2)
    assert acc["diagnostic"]["earlier_attempt_starts"] == 2      # both interrupted attempts' start witnesses
    assert sorted(acc["other"]) == sorted([partial.name, *(f"failures/{ref.order[CUT]}.failure-{n}.json"
                                                           for n in (1, 2))])
    # a further complete attempt (the receipt retired by the test) reuses every fit; the first attempt's stays
    kept = (folder / "attempts" / "attempt-1.json").read_bytes()
    outputs[2].unlink()
    calls = _count(monkeypatch, nl, real)
    stage.nonlinear_comparator_stage(**_run(root))
    second = json.loads((folder / "attempts" / "attempt-2.json").read_text(encoding="utf-8"))
    assert calls == [] and (second["n_reused"], second["n_fitted"], second["n_restarted"]) == (N, 0, 0)
    assert (second["runtime"]["reused"]["n_measured"], len(second["runtime"]["reused"]["seconds_by_attempt"])) == (
        N, 2) and second["runtime"]["rq2_runtime"] == "RESUMED_RUNTIME_PENDING_RULING"
    assert second["published"] == {stage.MAPPER_NAME: False, stage.MAPPER_RECEIPT_NAME: False, stage.NAME: True}
    assert (folder / "attempts" / "attempt-1.json").read_bytes() == kept
    _assert_outputs(stage, outputs, ref.outputs)


def test_the_fit_store_changes_no_value(nl, stage, narrow_cfg, data, resume_ref, monkeypatch):
    from cxr_audit.stageio.layout import Layout

    ref = resume_ref
    monkeypatch.setattr(nl, "time", SimpleNamespace(perf_counter=lambda: 0.0))
    A_cf, B, M, groups, folds = data
    transforms = [t.target_transform for t in ref.targets]
    settings = nl.settings_from_mapping(FAST, narrow_cfg)
    comp = nl.compare_nonlinear(A_cf, B, M, groups, folds, KINDS, settings=settings, cfg=narrow_cfg, names=NAMES,
                                transforms=transforms)
    mapper = nl.fit_full_train_mapper(comp, A_cf[0], B, M, groups, KINDS, cfg=narrow_cfg, transforms=transforms)
    inputs = json.loads(ref.outputs[stage.NAME])["inputs"]
    artifact, mreceipt, block = stage.mapper_documents(mapper, narrow_cfg, Layout(ref.root), cell=CELL, seed=SEED,
                                                       synthetic=True, inputs=inputs, sample_ids=ref.ids)
    runtime = json.loads(ref.outputs[stage.NAME])["rq2_runtime"]      # the reference attempt's accounting (MEASURED)
    report = stage.build_report(comp, narrow_cfg, cell=CELL, seed=SEED, synthetic=True, inputs=inputs,
                                sample_ids=ref.ids, full_train=block, runtime=runtime)
    assert [stage.receipt_bytes(d) for d in (artifact, mreceipt, report)] == list(ref.outputs.values())


IDENTITY_TAMPERS = {
    "fit": lambda v: {**v, "epochs": v["epochs"] + 1},
    "rng": lambda v: {**v, "initial_state_sha256": "0" * 64},
    "arrays": lambda v: {**v, "Z": "0" * 64},
    "unit": lambda v: {**v, "cell": "cnxt_gap"},
    "synthetic": lambda v: not v,
    "settings": lambda v: {**v, "patience": v["patience"] + 1},
    "settings_sha256": lambda v: "0" * 64,
    "config_sha256": lambda v: {**v, "nested_folds": "0" * 64},
    "settings_overlay": lambda v: {**v, "sha256": "0" * 64},
    "code_sha256": lambda v: {**v, "src/cxr_audit/stageio/nonlinear.py": "0" * 64},
    "inputs": lambda v: {**v, "b_train": {**v["b_train"], "sha256": "0" * 64}},
    "targets": lambda v: v[::-1],
    "kinds": lambda v: v[::-1],
    "transforms": lambda v: [*v[:-1], v[-1] + "_changed"],
    "environment": lambda v: {**v, "OMP_NUM_THREADS": "a recorded thread setting"},
    "fit_config": lambda v: {**v, "dropout": 0.2},
    "code_closure": lambda v: {**v, "src/cxr_audit/transition/ridge.py": "0" * 64},
    "libraries": lambda v: {**v, "scipy": "0.0.0"},
    "library_files": lambda v: {**v, "numpy/__init__.py": "0" * 64},
    "lock_sha256": lambda v: "0" * 64,
}


@pytest.mark.parametrize("field", sorted(IDENTITY_TAMPERS))
def test_a_fit_record_is_reused_only_under_its_exact_identity(nl, stage, narrow_cfg, data, resume_ref, field,
                                                              owned_root, monkeypatch):
    ref = resume_ref
    assert sorted(IDENTITY_TAMPERS) == sorted(stage.FIT_IDENTITY_KEYS)
    _resume_patch(monkeypatch, stage, nl, narrow_cfg, data)
    root, folder = _root_with(stage, ref, owned_root("r"), ref.order)   # every fit, none published
    first = folder / f"{ref.order[0]}.json"
    doc = json.loads(first.read_bytes())
    doc["identity"][field] = IDENTITY_TAMPERS[field](doc["identity"][field])
    first.write_bytes(stage.receipt_bytes(doc))             # canonical, all hashes valid: only the binding refuses
    before = _snapshot(folder)
    calls = _count(monkeypatch, nl, nl.train_network)
    with pytest.raises(stage.FitRecordRefused, match=f"identity differs from this run's in {re.escape(field)}") \
            as exc:
        stage.nonlinear_comparator_stage(**_run(root))
    assert exc.value.name == first.name and calls == [] and _evidence_kept(folder, before)
    assert not any(p.exists() for p in _outputs(stage, root))


def _flip_weight(nl, doc, *, fix_array, fix_state):
    """One bit of the first weight matrix flipped, the outputs' SHA-256 recomputed and, as named, the array's own
    SHA-256 and the parameters' ``state_sha256``."""

    import base64

    from cxr_audit.provenance.hashing import sha256_bytes, sha256_json

    out = doc["outputs"]
    W = out["params"][0]["W"]
    raw = bytearray(base64.b64decode(W["base64"]))
    raw[0] ^= 1
    W["base64"] = base64.b64encode(bytes(raw)).decode("ascii")
    if fix_array:
        W["sha256"] = sha256_bytes(bytes(raw))
    if fix_state:
        out["state_sha256"] = nl.params_sha256([tuple(
            np.frombuffer(base64.b64decode(layer[x]["base64"]), dtype="<f8").reshape(layer[x]["shape"])
            for x in ("W", "b")) for layer in out["params"]])
    doc["outputs_sha256"] = sha256_json(out)


def _bump_epoch(doc, *, as_text=False, rehash=False):
    from cxr_audit.provenance.hashing import sha256_json

    e = doc["outputs"]["best_epoch"]
    doc["outputs"]["best_epoch"] = str(e) if as_text else e + 1
    if rehash:
        doc["outputs_sha256"] = sha256_json(doc["outputs"])


INTEGRITY = {   # each bypasses every other check, so only the named one can refuse
    "array_sha256": ("do not match the recorded SHA-256 and shape",
                     lambda nl, d: _flip_weight(nl, d, fix_array=False, fix_state=True)),
    "state_sha256": ("parameters do not match their state_sha256",
                     lambda nl, d: _flip_weight(nl, d, fix_array=True, fix_state=False)),
    "outputs_sha256": ("outputs do not match their recorded SHA-256", lambda nl, d: _bump_epoch(d)),
    "output_types": ("outputs are not exactly", lambda nl, d: _bump_epoch(d, as_text=True, rehash=True)),
    "fields": ("record with exactly the fields", lambda nl, d: d.update(note="an extra field")),
    "canonical": ("not the canonical encoding", None),
    "torn": ("not valid JSON", None),
    "directory": ("not a regular file", None),
}


@pytest.mark.parametrize("case", sorted(INTEGRITY))
def test_a_fit_record_whose_bytes_do_not_verify_is_refused_and_preserved(nl, stage, narrow_cfg, data, resume_ref,
                                                                         case, owned_root, monkeypatch):
    ref = resume_ref
    _resume_patch(monkeypatch, stage, nl, narrow_cfg, data)
    root, folder = _root_with(stage, ref, owned_root("r"), ref.order)
    first = folder / f"{ref.order[0]}.json"
    says, tamper = INTEGRITY[case]
    doc = json.loads(first.read_bytes())
    if tamper is not None:
        tamper(nl, doc)
        first.write_bytes(stage.receipt_bytes(doc))
    elif case == "canonical":
        first.write_bytes((json.dumps(doc, indent=1, sort_keys=True) + "\n").encode())
    elif case == "torn":
        first.write_bytes(ref.records[ref.order[0]][:-200])
    else:
        first.unlink()
        first.mkdir()
    before = _snapshot(folder)
    calls = _count(monkeypatch, nl, nl.train_network)
    with pytest.raises(stage.FitRecordRefused, match=says):
        stage.nonlinear_comparator_stage(**_run(root))
    assert calls == [] and _snapshot(folder) == before and not any(p.exists() for p in _outputs(stage, root))


@pytest.mark.parametrize("case", ["stale", "misplaced", "foreign_fit", "stray_file", "folder_is_a_file"])
def test_every_entry_of_the_fit_folder_is_verified_before_any_fit(nl, stage, narrow_cfg, data, resume_ref, case,
                                                                  owned_root, monkeypatch):
    ref, gap = resume_ref, CUT + 13                         # a record beyond the completed prefix
    _resume_patch(monkeypatch, stage, nl, narrow_cfg, data)
    root, folder = _root_with(stage, ref, owned_root("r"), ref.order[:CUT])
    target = folder / f"{ref.order[gap]}.json"
    if case == "stale":                                     # a later fit's record from a run with other code
        doc = json.loads(ref.records[ref.order[gap]])
        doc["identity"]["code_sha256"]["src/cxr_audit/transition/nonlinear.py"] = "0" * 64
        target.write_bytes(stage.receipt_bytes(doc))
    elif case == "misplaced":                               # another fit's record under this fit's name
        target.write_bytes(ref.records[ref.order[gap + 10]])
    elif case == "foreign_fit":                             # a self-consistent record of a fold the unit lacks
        doc = json.loads(ref.records[ref.order[gap]])
        doc["identity"]["fit"]["fold"] = 9
        doc["fit_id"] = stage.fit_name(doc["identity"]["fit"])
        (folder / f"{doc['fit_id']}.json").write_bytes(stage.receipt_bytes(doc))
    elif case == "stray_file":                              # a valid record without its .json name
        (folder / ref.order[gap]).write_bytes(ref.records[ref.order[gap]])
    else:
        for p in folder.iterdir():
            p.unlink()
        folder.rmdir()
        folder.write_bytes(b"not a folder\n")
    before = _snapshot(folder.parent)
    calls = _count(monkeypatch, nl, nl.train_network)
    with pytest.raises(stage.FitRecordRefused, match="is refused"):
        stage.nonlinear_comparator_stage(**_run(root))
    assert calls == [] and _snapshot(folder.parent) == before   # refused before any fit; nothing touched


@pytest.mark.parametrize("identical", [False, True])
def test_a_fit_record_is_created_once_and_never_overwritten(nl, stage, narrow_cfg, data, resume_ref, identical,
                                                            owned_root, monkeypatch):
    ref, real, calls = resume_ref, nl.train_network, []
    _resume_patch(monkeypatch, stage, nl, narrow_cfg, data)
    root, folder = _root_with(stage, ref, owned_root("r"))
    victim = folder / f"{ref.order[2]}.json"
    doc = json.loads(ref.records[ref.order[2]])
    doc["identity"]["environment"]["OMP_NUM_THREADS"] = "another writer's environment"
    other = ref.records[ref.order[2]] if identical else stage.receipt_bytes(doc)    # a valid record of another run

    def racing(*a, **kw):                                   # another writer creates the third record meanwhile
        calls.append(1)
        if len(calls) == 3:
            victim.write_bytes(other)
        return real(*a, **kw)

    monkeypatch.setattr(nl, "train_network", racing)
    if identical:                                           # byte for byte this record: kept, the run completes
        stage.nonlinear_comparator_stage(**_run(root))
        _assert_outputs(stage, _outputs(stage, root), ref.outputs)
    else:
        with pytest.raises(stage.FitRecordRefused, match="another record exists at this path"):
            stage.nonlinear_comparator_stage(**_run(root))
        assert len(calls) == 3 and not (folder / "failures").exists()
    assert victim.read_bytes() == other                     # never overwritten


RERUN_CHANGES = {   # change: the identity fields the refusal names, in order
    "settings": "settings.patience, settings_sha256",
    "config": "config_sha256.nested_folds",
    "grid": "fit_config.learning_rates",
    "dropout": "fit_config.dropout",
    "code": "code_sha256.src/cxr_audit/transition/nonlinear.py",
    "closure": "code_closure.src/cxr_audit/transition/ridge.py",
    "library": "libraries.scipy",
    "lock": "lock_sha256",
    "input": "inputs.b_manifest",
    "environment": "environment.OMP_NUM_THREADS",
    "coordinates": "arrays.Z, arrays.Z_va",
    "scaling": "arrays.Y, arrays.Y_va, arrays.scaling_mu",
}


@pytest.mark.parametrize("change", sorted(RERUN_CHANGES))
def test_a_rerun_under_another_setting_config_code_input_or_environment_is_refused(nl, stage, narrow_cfg, data,
                                                                                   resume_ref, change, owned_root,
                                                                                   monkeypatch):
    """Made in the run: other settings, an input file's bytes and the environment. Made in memory: the loaded
    configuration (a section, the grid, the dropout) and the arrays the first fit reads under unchanged input hashes
    (``apply_coordinates`` or ``fit_target_scaling`` patched). Simulated, by patching the stage's own identity
    function: the code hashes, the hashed import closure, a library version and the lock file read; the real
    computations (a source file, the lock, a library version and a NumPy module file changed on disk, in fresh
    processes) are the ``test_the_real_identity_*`` controls."""

    from cxr_audit.stageio.layout import Layout

    ref = resume_ref
    _resume_patch(monkeypatch, stage, nl, narrow_cfg, data)
    root, folder = _root_with(stage, ref, owned_root("r"), ref.order[:CUT])
    run = _run(root)
    if change == "settings":
        run["nonlinear_settings"] = {**FAST, "patience": 1}
    elif change in ("config", "grid", "dropout"):
        nested = {**narrow_cfg.sections["nested_folds"], "note": "another configuration"}
        changed = (dataclasses.replace(narrow_cfg, sections={**narrow_cfg.sections, "nested_folds": nested})
                   if change == "config" else dataclasses.replace(narrow_cfg, learning_rates=(1e-3, 3e-3))
                   if change == "grid" else dataclasses.replace(narrow_cfg, dropout=0.2))
        monkeypatch.setattr(stage, "load_config", lambda: changed)
    elif change == "code":
        code = stage.code_identity()
        monkeypatch.setattr(stage, "code_identity", lambda: {**code, "src/cxr_audit/transition/nonlinear.py": "0" * 64})
    elif change == "closure":
        closure = stage.code_closure()
        monkeypatch.setattr(stage, "code_closure", lambda: {**closure, "src/cxr_audit/transition/ridge.py": "0" * 64})
    elif change == "library":
        real = stage._distribution_version
        monkeypatch.setattr(stage, "_distribution_version", lambda name: "0.0.0" if name == "scipy" else real(name))
    elif change == "lock":
        other = owned_root("lock") / "uv.lock"
        other.write_bytes(stage._lock_path().read_bytes() + b"# another lock\n")
        monkeypatch.setattr(stage, "_lock_path", lambda: other)
    elif change == "input":
        stage.input_paths(Layout(root), CELL, SEED)["b_manifest"].write_bytes(b"another manifest")
    elif change == "environment":
        monkeypatch.setenv("OMP_NUM_THREADS", "78" if os.environ.get("OMP_NUM_THREADS") == "77" else "77")
    elif change == "coordinates":                           # the inputs' bytes and hashes stay as they were
        real = nl.apply_coordinates
        monkeypatch.setattr(nl, "apply_coordinates", lambda c, A: real(c, A) * 2.0)
    else:
        real = nl.fit_target_scaling
        monkeypatch.setattr(nl, "fit_target_scaling", lambda *a, **kw: dataclasses.replace(
            real(*a, **kw), mu=real(*a, **kw).mu + 0.5))
    before = _snapshot(folder)
    calls = _count(monkeypatch, nl, nl.train_network)
    with pytest.raises(stage.FitRecordRefused) as exc:
        stage.nonlinear_comparator_stage(**run)
    assert exc.value.reasons == (f"its identity differs from this run's in {RERUN_CHANGES[change]}",)
    assert calls == [] and _evidence_kept(folder, before) and not any(p.exists() for p in _outputs(stage, root))


EXACT_TAMPERS = {   # a value equal under == but not byte for byte in canonical JSON
    "fit.epochs": ("fit", lambda v: {**v, "epochs": float(v["epochs"])}),
    "synthetic": ("synthetic", lambda v: int(v)),
    "settings.patience": ("settings", lambda v: {**v, "patience": float(v["patience"])}),
}


@pytest.mark.parametrize("named", sorted(EXACT_TAMPERS))
def test_a_fit_record_is_reused_only_under_byte_identical_identity_values(nl, stage, narrow_cfg, data, resume_ref,
                                                                          named, owned_root, monkeypatch):
    ref = resume_ref
    _resume_patch(monkeypatch, stage, nl, narrow_cfg, data)
    root, folder = _root_with(stage, ref, owned_root("r"), ref.order)
    first = folder / f"{ref.order[0]}.json"
    doc = json.loads(first.read_bytes())
    field, tamper = EXACT_TAMPERS[named]
    doc["identity"][field] = tamper(doc["identity"][field])
    assert doc["identity"][field] == json.loads(first.read_bytes())["identity"][field]     # equal as values
    first.write_bytes(stage.receipt_bytes(doc))
    before = _snapshot(folder)
    calls = _count(monkeypatch, nl, nl.train_network)
    with pytest.raises(stage.FitRecordRefused) as exc:
        stage.nonlinear_comparator_stage(**_run(root))
    assert exc.value.reasons == (f"its identity differs from this run's in {named}",)
    assert exc.value.name == first.name and calls == [] and _evidence_kept(folder, before)


class _Power(BaseException):
    """A power cut: the run root is copied as it stands at that instant (what the disk keeps; no handler of the
    interrupted run has touched it), then the run stops."""


def _freeze(root, frozen):
    import shutil

    shutil.copytree(root, frozen)
    raise _Power("power cut")


POWER_CUTS = {  # cut: (what is interrupted, which create or call, before or after the real call)
    "attempt_start_before_link": ("link", ("attempt_start", None), "before"),
    "inner_fit": ("fit", "inner-k0-q0-g0-s3", "before"),
    "first_refit": ("fit", "refit-k0-s0", "before"),
    "first_full_train_fit": ("fit", "full-s0", "before"),
    "last_fit": ("fit", "full-s4", "before"),
    "first_marker_before_link": ("link", ("started", "inner-k0-q0-g0-s0"), "before"),
    "first_record_before_link": ("link", ("record", "inner-k0-q0-g0-s0"), "before"),
    "full_record_after_link": ("link", ("record", "full-s0"), "after"),
    "refit_timing_before_link": ("link", ("timing", "refit-k0-s0"), "before"),
    "before_the_first_output": ("publish", 1, "before"),
    "second_output_after_link": ("link", ("output", 2), "after"),
    "before_the_comparator_receipt": ("publish", 3, "before"),
    "comparator_receipt_after_link": ("link", ("output", 3), "after"),
    "attempt_receipt_before_link": ("link", ("attempt", 1), "before"),
}


@pytest.mark.parametrize("cut", sorted(POWER_CUTS))
@LINUX_INGRESS
def test_a_resumed_unit_after_a_power_cut_in_any_phase_reproduces_the_reference(nl, stage, narrow_cfg, data,
                                                                                resume_ref, cut, owned_root,
                                                                                monkeypatch):
    """A power cut in the inner fits, the outer refits, the full-train fits, a started marker's, record's or timing
    sidecar's write before or after its link, the publication or the attempt receipt's write: the disk as the cut left
    it resumes to every output and record byte for byte the reference's (under the test's fixed clock), training only
    the fits without a record and leaving every file the cut left untouched; the new attempt receipt classes each fit
    (reused; restarted after a started marker without a record; fitted), counts a reused fit without a timing sidecar
    as unmeasured, attributes the others' seconds to the cut attempt and lists the partials left in the fit folder.
    Once the comparator receipt exists the unit is final: the rerun refuses and the cut attempt's evidence stays. The
    attempt's start witness is its first create: every later cut leaves it (EARLIER_ATTEMPT_STARTED), a cut during its
    own link its partial (EARLIER_ATTEMPT_EVIDENCE)."""

    from cxr_audit.cloud import wave_journal
    from cxr_audit.stageio.layout import Layout

    ref, real = resume_ref, nl.train_network
    _resume_patch(monkeypatch, stage, nl, narrow_cfg, data)
    root, _ = _root_with(stage, ref, owned_root("r"))
    frozen = owned_root("cut") / "root"
    kind, at, when = POWER_CUTS[cut]
    N = len(ref.order)
    creates = [("attempt_start", None)]                     # before the first timed ridge or network work
    creates += [(sub, fid) for fid in ref.order for sub in ("started", "record", "timing")]
    creates += [("output", 1), ("output", 2), ("output", 3), ("attempt", 1)]    # a fresh run's exclusive creates
    if kind == "fit":                                       # inside the fit: its started marker exists
        n = ref.order.index(at) + 1
        done = 1 + 3 * (n - 1) + 1
    elif kind == "link":
        n = creates.index(at) + 1
        done = n - (when == "before")
    else:
        n, done = at, 1 + 3 * N + at - 1                    # the call cut; the creates completed
    seen = []

    def interrupt(call, *a, **kw):
        seen.append(1)
        if len(seen) == n and when == "before":
            _freeze(root, frozen)
        out = call(*a, **kw)
        if len(seen) == n:
            _freeze(root, frozen)
        return out

    class _Os:                                              # wave_journal's os, its link interrupted
        def __getattr__(self, name):
            return getattr(os, name)

        def link(self, *a, **kw):
            return interrupt(os.link, *a, **kw)

    with pytest.MonkeyPatch.context() as mp:
        if kind == "fit":
            mp.setattr(nl, "train_network", lambda *a, **kw: interrupt(real, *a, **kw))
        elif kind == "link":
            mp.setattr(wave_journal, "os", _Os())
        else:
            publish = stage.publish
            mp.setattr(stage, "publish", lambda *a, **kw: interrupt(publish, *a, **kw))
        with pytest.raises(_Power):
            stage.nonlinear_comparator_stage(**_run(root))
    folder, outputs = stage.fits_dir(Layout(frozen), CELL, SEED), _outputs(stage, frozen)
    made = creates[:done]
    records, started, timed = ([f for s, f in made if s == sub] for sub in ("record", "started", "timing"))
    n_out = sum(s == "output" for s, _ in made)
    # the disk the cut left: the creates completed and, from a cut at a link, that create's complete temporary file
    markers = sorted((folder / "started").glob("*.json"))
    assert {p.stem for p in folder.glob("*.json")} == set(records) and not (folder / "failures").exists()
    assert sorted(p.name.split(".")[0] for p in markers) == sorted(started)
    assert sorted(p.stem for p in (folder / "timing").glob("*.json")) == sorted(timed)
    assert not list((folder / "attempts").glob("*.json"))
    assert [p.name for p in outputs if p.exists()] == [p.name for p in outputs][:n_out]
    partials = sorted(p for p in frozen.rglob(".*") if p.is_file())
    assert len(partials) == (kind == "link")
    if kind == "link":
        sub, which = at
        home = {"started": folder / "started", "record": folder, "timing": folder / "timing",
                "output": outputs[0].parent, "attempt": folder / "attempts",
                "attempt_start": folder / "attempt_starts"}[sub]
        held = partials[0].read_bytes()
        assert partials[0].parent == home and (
            held == ref.records[which] if sub == "record" else (
                held == ref.outputs[outputs[which - 1].name] if which < 3 else _without_runtime_contract(
                    stage, held) == _without_runtime_contract(stage, ref.outputs[stage.NAME]))
            if sub == "output" else json.loads(held)["schema"] == {"started": stage.FIT_STARTED_SCHEMA,
                                                                  "timing": stage.FIT_TIMING_SCHEMA,
                                                                  "attempt": stage.FIT_ATTEMPT_SCHEMA,
                                                                  "attempt_start": stage.FIT_ATTEMPT_START_SCHEMA}[sub])
    before = _snapshot(frozen)
    calls = _count(monkeypatch, nl, real)
    if n_out == 3:                                          # the comparator receipt marks the unit final
        with pytest.raises(stage.ReceiptExists):
            stage.nonlinear_comparator_stage(**_run(frozen))
        assert calls == [] and _snapshot(frozen) == before and set(records) == set(ref.order)
        _assert_outputs(stage, outputs, ref.outputs)
        # the attempt receipt (or only its partial) is lost, but the comparator receipt carries the accounting: the
        # cut attempt trained every fit, so every reader admits its measured runtime, the frozen clock's 0.0 seconds
        assert not (folder / "attempts").exists() or [p.name for p in (folder / "attempts").iterdir()] == [
            partials[0].name]
        got = _admit(stage, frozen, narrow_cfg)
        assert (got["status"], got["reason"], got["reasons"]) == ("MEASURED", None, [])
        assert got["value"] == {"folds": [{"fold": k, "ridge": 0.0, "nonlinear": 0.0} for k in range(5)],
                                "full_train_mapper": 0.0}
        assert (got["diagnostic"]["n_fitted"], got["diagnostic"]["lost_starts"]) == (N, 0)
        return
    stage.nonlinear_comparator_stage(**_run(frozen))
    assert len(calls) == N - len(records)                   # only the fits without a record are trained
    _assert_outputs(stage, outputs, ref.outputs)
    assert {p.stem: p.read_bytes() for p in folder.glob("*.json")} == ref.records
    after = _snapshot(frozen)
    assert all(after[name] == before[name] for name in before)  # nothing the cut left is rewritten or removed
    attempt = json.loads((folder / "attempts" / "attempt-1.json").read_text(encoding="utf-8"))
    cut_by, restarted = sorted({p.name.split(".")[1] for p in markers}), set(started) - set(records)
    fits, timing = attempt["fits"], {f: json.loads((folder / "timing" / f"{f}.json").read_bytes()) for f in timed}
    assert {f: v["class"] for f, v in fits.items()} == {
        f: "reused" if f in records else "restarted" if f in restarted else "fitted" for f in ref.order}
    assert all(v["earlier_starts"] == (cut_by if f in started else []) for f, v in fits.items())
    for f, v in fits.items():
        if f in timed:                                      # the cut attempt's seconds, attributed to it
            assert (v["seconds"], v["measured_by"]) == (timing[f]["seconds"], *cut_by)
        elif f in records:                                  # its sidecar never written: unmeasured, never zero
            assert (v["seconds"], v["measured_by"]) == (None, None)
        else:
            assert v["measured_by"] == attempt["attempt_id"] and v["seconds"] > 0
    rt, unmeasured = attempt["runtime"], len(records) - len(timed)
    assert (rt["fitted"]["n"], rt["restarted"]["n"], rt["reused"]["n"]) == (
        N - len(records) - len(restarted), len(restarted), len(records))
    assert (rt["reused"]["n_measured"], rt["reused"]["n_unmeasured"], rt["reused"]["unmeasured_seconds"]) == (
        len(timed), unmeasured, "UNMEASURED" if unmeasured else None)
    assert rt["reused"]["seconds_by_attempt"] == (
        {cut_by[0]: math.fsum(t["seconds"] for t in timing.values())} if timed else {})
    assert (rt["restarted"]["lost_starts"], rt["restarted"]["lost_seconds"]) == (
        len(restarted), "UNMEASURED" if restarted else None)
    assert rt["rq2_runtime"] == ("RESUMED_RUNTIME_PENDING_RULING" if records or restarted
                                 else "COMPARATOR_RECEIPT_RUNTIME_SECONDS")
    assert [e["path"] for e in attempt["preserved"]["partials"]] == [p.relative_to(frozen).as_posix()
                                                                    for p in partials if p.is_relative_to(folder)]
    _attempt_outputs(stage, attempt, outputs, ref.outputs)
    assert attempt["published"] == {p.name: i >= n_out for i, p in enumerate(outputs)}
    # the resumed unit's runtime is NE through every reader, for exactly the reasons its evidence shows
    in_folder = [p for p in partials if p.is_relative_to(folder)]
    witnessed = ("attempt_start", None) in made             # the cut attempt's start witness was linked
    want = [code for code, present in (("RESUMED_FIT_RESTARTED", restarted), ("RESUMED_FIT_REUSED", records),
                                       ("TIMING_SIDECAR_ABSENT", unmeasured), ("EARLIER_ATTEMPT_EVIDENCE", in_folder),
                                       ("EARLIER_ATTEMPT_STARTED", witnessed))
            if present]
    got = _admit(stage, frozen, narrow_cfg)
    _ne(got, want)
    assert got["diagnostic"]["lost_starts"] == rt["restarted"]["lost_starts"]
    assert json.loads(outputs[2].read_bytes())["folds"][0]["runtime_seconds"] is None


def _cut_inside(real, root, frozen, at):
    """``train_network`` cut by a power cut inside call ``at`` of this attempt (the disk copied to ``frozen``)."""

    seen = []

    def interrupted(*a, **kw):
        seen.append(1)
        if len(seen) == at:
            _freeze(root, frozen)
        return real(*a, **kw)

    return interrupted


@pytest.mark.parametrize("cut_b", ["inside", "between", "before_sidecar"])
@LINUX_INGRESS
def test_power_cuts_across_attempts_class_every_fit_and_keep_each_attempts_seconds(nl, stage, narrow_cfg, data,
                                                                                   resume_ref, owned_root,
                                                                                   monkeypatch, cut_b):
    """A lost start remains counted when b completes that fit and c later reuses it, whether b is cut inside a later
    fit, between fits or between the restarted fit's record and sidecar. The last case has no measuring attempt:
    len(earlier_starts) - 1 is still lost. Every output and record is the reference's byte for byte."""

    from cxr_audit.cloud import wave_journal
    from cxr_audit.stageio.layout import Layout

    ref, real = resume_ref, nl.train_network
    a, b, c = "a" * 16, "b" * 16, "c" * 16
    _resume_patch(monkeypatch, stage, nl, narrow_cfg, data)
    ids = iter((a, b, c))
    monkeypatch.setattr(stage, "new_attempt_id", lambda: next(ids))
    disk = _root_with(stage, ref, owned_root("r"))[0]
    for attempt in ("a", "b"):
        frozen = owned_root("cut") / "root"
        links = []

        class _Os:
            def __getattr__(self, name):
                return getattr(os, name)

            def link(self, *x, links=links, disk=disk, frozen=frozen, **kw):
                out = os.link(*x, **kw)
                links.append(1)
                if len(links) == 1 + (3 * 39 if cut_b == "between" else 2):     # after b's start witness
                    _freeze(disk, frozen)
                return out

        with pytest.MonkeyPatch.context() as mp:
            if attempt == "a" or cut_b == "inside":
                mp.setattr(nl, "train_network", _cut_inside(real, disk, frozen, 5 if attempt == "a" else 40))
            else:
                mp.setattr(wave_journal, "os", _Os())
            with pytest.raises(_Power):
                stage.nonlinear_comparator_stage(**_run(disk))
        disk = frozen
    N, folder = len(ref.order), stage.fits_dir(Layout(disk), CELL, SEED)
    calls = _count(monkeypatch, nl, real)
    stage.nonlinear_comparator_stage(**_run(disk))
    completed = 5 if cut_b == "before_sidecar" else 43
    restarted = int(cut_b == "inside")
    assert len(calls) == N - completed
    _assert_outputs(stage, _outputs(stage, disk), ref.outputs)
    assert {p.stem: p.read_bytes() for p in folder.glob("*.json")} == ref.records
    attempt = json.loads((folder / "attempts" / "attempt-1.json").read_text(encoding="utf-8"))
    fits, rt = attempt["fits"], attempt["runtime"]

    def want(i):
        if i < completed:
            measured_by = None if cut_b == "before_sidecar" and i == 4 else a if i < 4 else b
            return "reused", [a] if i < 4 else [a, b] if i == 4 else [b], measured_by
        return ("restarted", [b], c) if restarted and i == completed else ("fitted", [], c)

    assert attempt["attempt_id"] == c and [(fits[f]["class"], fits[f]["earlier_starts"], fits[f]["measured_by"])
                                           for f in ref.order] == [want(i) for i in range(N)]
    seconds = {f: json.loads((folder / "timing" / f"{f}.json").read_bytes())["seconds"]
               for f in ref.order[:completed] if fits[f]["measured_by"] is not None}
    assert all(fits[f]["seconds"] == seconds.get(f) for f in ref.order[:completed])
    per_attempt = {a: math.fsum(seconds[f] for f in ref.order[:4])}
    if cut_b != "before_sidecar":
        per_attempt[b] = math.fsum(seconds[f] for f in ref.order[4:completed])
    assert rt["reused"]["seconds_by_attempt"] == per_attempt
    assert (rt["fitted"]["n"], rt["restarted"]["n"], rt["reused"]["n"], rt["reused"]["n_unmeasured"]) == (
        N - completed - restarted, restarted, completed, int(cut_b == "before_sidecar"))
    assert (rt["restarted"]["lost_starts"], rt["restarted"]["lost_seconds"], rt["rq2_runtime"]) == (
        1 + restarted, "UNMEASURED", "RESUMED_RUNTIME_PENDING_RULING")
    assert rt["fitted"]["seconds"] == math.fsum(fits[f]["seconds"] for f in ref.order[completed + restarted:])
    assert rt["restarted"]["seconds"] == (fits[ref.order[completed]]["seconds"] if restarted else 0)
    # three attempts: c restarts nothing unless b was cut inside a fit, yet earlier lost starts make the unit NE;
    # the comparator receipt itself carries the reasons, the lost start and each measuring attempt's seconds
    partial = [p for p in folder.rglob(".*") if p.is_file()]   # b's link cut leaves its synced temporary file
    got = _admit(stage, disk, narrow_cfg)
    _ne(got, [*["RESUMED_FIT_RESTARTED"] * restarted, "RESUMED_FIT_REUSED",
              *["TIMING_SIDECAR_ABSENT"] * (cut_b == "before_sidecar"), *["EARLIER_ATTEMPT_EVIDENCE"] * bool(partial),
              "EARLIER_ATTEMPT_STARTED"])
    assert bool(partial) == (cut_b != "inside")
    assert sorted(json.loads(_outputs(stage, disk)[2].read_bytes())["rq2_runtime"]["attempt_starts"]) == [a, b, c]
    assert (got["diagnostic"]["earlier_attempt_starts"], got["diagnostic"]["earlier_attempt_seconds"]) == (
        2, "UNMEASURED")
    assert (got["diagnostic"]["lost_starts"], got["diagnostic"]["lost_seconds"]) == (1 + restarted, "UNMEASURED")
    assert got["diagnostic"]["sidecar_seconds_by_attempt"] == {
        **per_attempt, c: math.fsum(fits[f]["seconds"] for f in ref.order[completed:])}


@LINUX_INGRESS
def test_runtime_evidence_never_changes_reuse_or_any_output(nl, stage, narrow_cfg, data, resume_ref, owned_root,
                                                            monkeypatch):
    """With the reference attempt's markers and sidecars beside the completed records -- one sidecar's seconds
    changed to another valid value, another sidecar absent (a cut between its record and its sidecar) -- the resumed
    unit trains only the other fits and reproduces every output and record byte for byte; its attempt receipt takes
    each sidecar's seconds as recorded, attributed to the reference attempt, and counts the fit without one as
    unmeasured."""

    ref, real = resume_ref, nl.train_network
    _resume_patch(monkeypatch, stage, nl, narrow_cfg, data)
    root, folder = _root_with(stage, ref, owned_root("r"), ref.order[:CUT], evidence=True)
    aid, changed, absent = ref.attempt["attempt_id"], ref.order[1], ref.order[2]
    sidecar = folder / "timing" / f"{changed}.json"
    sidecar.write_bytes(stage.receipt_bytes({**json.loads(sidecar.read_bytes()), "seconds": 12345.5}))
    (folder / "timing" / f"{absent}.json").unlink()
    calls = _count(monkeypatch, nl, real)
    stage.nonlinear_comparator_stage(**_run(root))
    assert len(calls) == len(ref.order) - CUT
    _assert_outputs(stage, _outputs(stage, root), ref.outputs)
    assert {p.stem: p.read_bytes() for p in folder.glob("*.json")} == ref.records
    attempt = json.loads((folder / "attempts" / "attempt-1.json").read_text(encoding="utf-8"))
    fits, rt = attempt["fits"], attempt["runtime"]
    assert all(fits[f]["class"] == "reused" and fits[f]["earlier_starts"] == [aid] for f in ref.order[:CUT])
    assert (fits[changed]["seconds"], fits[changed]["measured_by"]) == (12345.5, aid)
    assert (fits[absent]["seconds"], fits[absent]["measured_by"]) == (None, None)
    assert (rt["reused"]["n_measured"], rt["reused"]["n_unmeasured"], rt["reused"]["unmeasured_seconds"]) == (
        CUT - 1, 1, "UNMEASURED")
    assert rt["reused"]["seconds_by_attempt"] == {
        aid: math.fsum(fits[f]["seconds"] for f in ref.order[:CUT] if f != absent)}
    # the missing sidecar: NE through every reader, the fit's absent sidecar bound as null and its seconds UNMEASURED
    got = _admit(stage, root, narrow_cfg)
    _ne(got, ["RESUMED_FIT_REUSED", "TIMING_SIDECAR_ABSENT"])
    acc = json.loads(_outputs(stage, root)[2].read_bytes())["rq2_runtime"]
    assert acc["fits"][absent]["timing_sha256"] is None and acc["fits"][changed]["timing_sha256"] is not None
    assert (got["diagnostic"]["n_timing_absent"], got["diagnostic"]["unmeasured_seconds"]) == (1, "UNMEASURED")
    assert got["diagnostic"]["sidecar_seconds_by_attempt"][aid] == rt["reused"]["seconds_by_attempt"][aid]


def test_runtime_evidence_sidecar_is_rechecked_against_the_record_at_reuse(nl, stage, narrow_cfg, data, resume_ref,
                                                                        owned_root, monkeypatch):
    """A valid record changes after folder verification but before reuse; the cached sidecar must refuse those
    different bytes. No fit trains, the changed record is preserved, and no output or attempt receipt is published."""

    ref = resume_ref
    _resume_patch(monkeypatch, stage, nl, narrow_cfg, data)
    root, folder = _root_with(stage, ref, owned_root("r"), ref.order[:CUT], evidence=True)
    victim = folder / f"{ref.order[0]}.json"
    real, before = stage.FitStore.verify_existing, {}

    def changed_after_verification(store):
        real(store)
        doc = json.loads(victim.read_bytes())
        _flip_weight(nl, doc, fix_array=True, fix_state=True)
        victim.write_bytes(stage.receipt_bytes(doc))
        before.update(_snapshot(folder))

    monkeypatch.setattr(stage.FitStore, "verify_existing", changed_after_verification)
    calls = _count(monkeypatch, nl, nl.train_network)
    with pytest.raises(stage.FitEvidenceRefused, match="times other bytes than the record reused") as exc:
        stage.nonlinear_comparator_stage(**_run(root))
    assert exc.value.name == f"timing/{ref.order[0]}.json"
    after = _snapshot(folder)                               # only this attempt's start witness was added
    assert [k for k in after if k not in before] == [k for k in after if k.startswith("attempt_starts/")]
    assert len([k for k in after if k.startswith("attempt_starts/")]) == 1
    assert calls == [] and all(after[k] == v for k, v in before.items())
    assert not any(p.exists() for p in _outputs(stage, root))


EVIDENCE_TAMPERS = {   # case: (the refused entry's folder, what the refusal says); every other check passes
    "torn_marker": ("started", "not valid JSON"),
    "directory_marker": ("started", "not a regular file"),
    "foreign_marker": ("started", "another unit identity"),
    "foreign_fit_marker": ("started", "fit identity differs"),
    "invalid_marker_attempt": ("started", "not an attempt identifier"),
    "sidecar_clock": ("timing", "finite non-negative float of the clock"),
    "misnamed_marker": ("started", "not bound to its name"),
    "marker_of_this_attempt": ("started", "claims this attempt"),
    "noncanonical_timing": ("timing", "not the canonical encoding"),
    "orphan_timing": ("timing", "no fit record of its fit exists"),
    "foreign_timing": ("timing", "times other bytes than its fit's record"),
    "unstarted_timing": ("timing", "no started marker of the attempt it names"),
    "negative_seconds": ("timing", "finite non-negative float"),
}


@pytest.mark.parametrize("case", sorted(EVIDENCE_TAMPERS))
def test_a_malformed_foreign_or_duplicate_marker_or_sidecar_is_refused_and_preserved(nl, stage, narrow_cfg, data,
                                                                                     resume_ref, case,
                                                                                     owned_root, monkeypatch):
    from cxr_audit.stageio.layout import Layout

    ref = resume_ref
    _resume_patch(monkeypatch, stage, nl, narrow_cfg, data)
    root, folder = _root_with(stage, ref, owned_root("r"), ref.order[:CUT], evidence=True)
    aid, first = ref.attempt["attempt_id"], ref.order[0]
    marker, timing = folder / "started" / f"{first}.{aid}.json", folder / "timing" / f"{first}.json"
    sub, says = EVIDENCE_TAMPERS[case]
    doc = json.loads((marker if sub == "started" else timing).read_bytes())
    if case == "torn_marker":
        marker.write_bytes(marker.read_bytes()[:-20])
    elif case == "directory_marker":
        (folder / "started" / f"{first}.{'0' * 16}.json").mkdir()
    elif case == "foreign_marker":
        marker.write_bytes(stage.receipt_bytes({**doc, "unit_identity_sha256": "0" * 64}))
    elif case == "foreign_fit_marker":
        marker.write_bytes(stage.receipt_bytes({**doc, "fit_identity_sha256": "0" * 64}))
    elif case == "invalid_marker_attempt":
        bad = "g" * 16                                       # right length and name binding, wrong alphabet
        marker.rename(marker.with_name(f"{first}.{bad}.json"))
        marker = marker.with_name(f"{first}.{bad}.json")
        marker.write_bytes(stage.receipt_bytes({**doc, "attempt": bad}))
        timing.write_bytes(stage.receipt_bytes({**json.loads(timing.read_bytes()), "attempt": bad}))
    elif case == "sidecar_clock":
        timing.write_bytes(stage.receipt_bytes({**doc, "clock": "time.process_time"}))
    elif case == "misnamed_marker":                         # another fit's marker under this fit's name
        marker.write_bytes((folder / "started" / f"{ref.order[1]}.{aid}.json").read_bytes())
    elif case == "marker_of_this_attempt":                  # an identifier already in use for this attempt
        monkeypatch.setattr(stage, "new_attempt_id", lambda: aid)
    elif case == "noncanonical_timing":
        timing.write_bytes((json.dumps(doc, indent=1, sort_keys=True) + "\n").encode())
    elif case == "orphan_timing":                           # a later fit's marker and sidecar, but not its record
        source = stage.fits_dir(Layout(ref.root), CELL, SEED)
        for s, name in (("started", f"{ref.order[CUT + 3]}.{aid}.json"), ("timing", f"{ref.order[CUT + 3]}.json")):
            (folder / s / name).write_bytes((source / s / name).read_bytes())
    elif case == "foreign_timing":
        timing.write_bytes(stage.receipt_bytes({**doc, "record_sha256": "0" * 64}))
    elif case == "unstarted_timing":
        timing.write_bytes(stage.receipt_bytes({**doc, "attempt": "0" * 16}))
    else:
        timing.write_bytes(stage.receipt_bytes({**doc, "seconds": -1.0}))
    before = _snapshot(folder)
    calls = _count(monkeypatch, nl, nl.train_network)
    with pytest.raises(stage.FitEvidenceRefused, match=says) as exc:
        stage.nonlinear_comparator_stage(**_run(root))
    assert exc.value.name.startswith(f"{sub}/") and "preserved untouched" in str(exc.value)
    assert calls == [] and _evidence_kept(folder, before) and not any(p.exists() for p in _outputs(stage, root))


@pytest.mark.parametrize("sub", ["started", "timing"])
def test_a_marker_or_sidecar_another_writer_creates_at_the_store_path_is_refused_and_preserved(nl, stage, narrow_cfg,
                                                                                               data, resume_ref, sub,
                                                                                               owned_root,
                                                                                               monkeypatch):
    """Another writer creates, during the third fit, the fourth fit's started marker (refused before that fit trains)
    or the third fit's timing sidecar (refused once its record is written; the record stays, the reference's byte for
    byte); the foreign file is never overwritten and no failure record is written."""

    ref, real, calls = resume_ref, nl.train_network, []
    _resume_patch(monkeypatch, stage, nl, narrow_cfg, data)
    monkeypatch.setattr(stage, "new_attempt_id", lambda: "d" * 16)
    root, folder = _root_with(stage, ref, owned_root("r"))
    victim = folder / sub / (f"{ref.order[3]}.{'d' * 16}.json" if sub == "started" else f"{ref.order[2]}.json")
    foreign = b'{"written": "by another writer"}\n'

    def racing(*a, **kw):
        calls.append(1)
        if len(calls) == 3:
            victim.write_bytes(foreign)
        return real(*a, **kw)

    monkeypatch.setattr(nl, "train_network", racing)
    with pytest.raises(stage.FitEvidenceRefused, match="another writer created it") as exc:
        stage.nonlinear_comparator_stage(**_run(root))
    assert exc.value.name == f"{sub}/{victim.name}" and victim.read_bytes() == foreign
    assert len(calls) == 3 and not (folder / "failures").exists()
    assert {p.stem: p.read_bytes() for p in folder.glob("*.json")} == {f: ref.records[f] for f in ref.order[:3]}


def test_a_resumed_unit_after_a_keyboard_interrupt_keeps_its_failure_record(nl, stage, narrow_cfg, data, resume_ref,
                                                                            owned_root, monkeypatch):
    ref, real, calls = resume_ref, nl.train_network, []
    _resume_patch(monkeypatch, stage, nl, narrow_cfg, data)
    root, folder = _root_with(stage, ref, owned_root("r"))

    def interrupted(*a, **kw):
        if len(calls) == 3:
            raise KeyboardInterrupt
        calls.append(1)
        return real(*a, **kw)

    monkeypatch.setattr(nl, "train_network", interrupted)
    with pytest.raises(KeyboardInterrupt):
        stage.nonlinear_comparator_stage(**_run(root))
    failure = json.loads((folder / "failures" / f"{ref.order[3]}.failure-1.json").read_text(encoding="utf-8"))
    assert failure["error"] == {"type": "KeyboardInterrupt", "message": ""}
    assert failure["identity"] == json.loads(ref.records[ref.order[3]])["identity"]  # the full identity is kept
    assert sorted(p.stem for p in folder.glob("*.json")) == sorted(ref.order[:3])


@pytest.mark.parametrize("state", ["another_seed", "missing"])
def test_a_fit_record_is_created_once_only_from_the_generator_its_identity_records(nl, stage, narrow_cfg, data,
                                                                                    resume_ref, state,
                                                                                    owned_root, monkeypatch):
    ref, real = resume_ref, nl.train_network
    _resume_patch(monkeypatch, stage, nl, narrow_cfg, data)
    root, folder = _root_with(stage, ref, owned_root("r"))

    def other_generator(*a, **kw):                          # the state of a generator the fit did not start from
        net = real(*a, **kw)
        return dataclasses.replace(net, rng_state=None if state == "missing" else
                                   np.random.default_rng(kw["seed"] + 1).bit_generator.state)

    monkeypatch.setattr(nl, "train_network", other_generator)
    with pytest.raises(ValueError, match="did not start from the generator its identity records"):
        stage.nonlinear_comparator_stage(**_run(root))
    failure = json.loads((folder / "failures" / f"{ref.order[0]}.failure-1.json").read_text(encoding="utf-8"))
    assert failure["error"]["type"] == "ContractError" and not list(folder.glob("*.json"))


# ---------------------------- RQ2 runtime accounting (integrator ruling of 24 October 2026, option c; comparator /6)
@LINUX_INGRESS
def test_a_resumed_unit_cut_after_its_comparator_receipt_keeps_its_ne_runtime(nl, stage, narrow_cfg, data,
                                                                              resume_ref, owned_root, monkeypatch):
    """A resumed unit (CUT fits reused) is cut by a power cut after its comparator receipt and before its attempt
    receipt: no attempt receipt exists, yet the final receipt itself records NE with null ordinary runtimes, so no
    reader can take its final-call time as the unit's runtime."""

    from cxr_audit.stageio.layout import Layout

    ref, real = resume_ref, nl.train_network
    _resume_patch(monkeypatch, stage, nl, narrow_cfg, data)
    root, _ = _root_with(stage, ref, owned_root("r"), ref.order[:CUT], evidence=True)
    frozen = owned_root("cut") / "root"
    monkeypatch.setattr(stage.FitStore, "write_attempt", lambda store, *a, **kw: _freeze(root, frozen))
    calls = _count(monkeypatch, nl, real)
    with pytest.raises(_Power):
        stage.nonlinear_comparator_stage(**_run(root))
    outputs = _outputs(stage, frozen)
    assert len(calls) == len(ref.order) - CUT and all(p.is_file() for p in outputs)
    assert not (stage.fits_dir(Layout(frozen), CELL, SEED) / "attempts").exists()
    _assert_outputs(stage, outputs, ref.outputs)
    report = json.loads(outputs[2].read_bytes())
    assert all(f["runtime_seconds"] is None and f["diagnostic_final_call_seconds"] == {"ridge": 0.0, "nonlinear": 0.0}
               for f in report["folds"])
    assert (report["full_train_mapper"]["runtime_seconds"], report["full_train_mapper"][stage.DIAGNOSTIC]) == (None,
                                                                                                             0.0)
    with pytest.raises(stage.ReceiptExists):                # final: nothing reruns to replace the NE
        stage.nonlinear_comparator_stage(**_run(frozen))
    got = _admit(stage, frozen, narrow_cfg)
    _ne(got, ["RESUMED_FIT_REUSED"])
    assert (got["diagnostic"]["n_reused"], got["diagnostic"]["n_fitted"], got["diagnostic"]["lost_starts"]) == (
        CUT, len(ref.order) - CUT, 0)


def _reused_unit(stage, nl, narrow_cfg, data, ref, owned_root, monkeypatch):
    """Ordinary completed reuse: every reference record with its marker and sidecar, nothing published; the final
    attempt reuses all of them (no fit trained, no failure, no partial)."""

    _resume_patch(monkeypatch, stage, nl, narrow_cfg, data)
    root, folder = _root_with(stage, ref, owned_root("r"), ref.order, evidence=True)
    calls = _count(monkeypatch, nl, nl.train_network)
    stage.nonlinear_comparator_stage(**_run(root))
    assert calls == []
    return root, folder


@LINUX_INGRESS
def test_ordinary_completed_reuse_is_ne_and_every_tamper_is_withheld(nl, stage, narrow_cfg, data, resume_ref,
                                                                    owned_root, monkeypatch):
    """Ordinary completed reuse is NE through check_report, the freeze closure and rq2_runtime. A bound evidence file
    changed or removed, an unbound file in the fit-record folder, a second or foreign attempt receipt, a partial that
    is not this attempt's, a removed accounting, a forged MEASURED status, a forged class, a numeric ordinary runtime
    (per fold or of the full-train mapper) on an NE unit, a sidecar timing another attempt, evidence of another unit
    identity and records bound to other inputs than the receipt's are each withheld by all three readers for that very
    reason (the restored unit admits again); a torn partial of this attempt's receipt is admitted; an unreadable folder
    is refused by all three readers too (fail closed, review round 2, MINOR-2), typed by rq2_runtime."""

    from cxr_audit.provenance.hashing import sha256_bytes
    from cxr_audit.stageio.layout import Layout

    ref = resume_ref
    root, folder = _reused_unit(stage, nl, narrow_cfg, data, ref, owned_root, monkeypatch)
    aid, first = ref.attempt["attempt_id"], ref.order[0]
    got = _admit(stage, root, narrow_cfg)
    _ne(got, ["RESUMED_FIT_REUSED"])
    assert (got["diagnostic"]["n_reused"], got["diagnostic"]["lost_starts"]) == (len(ref.order), 0)
    assert got["diagnostic"]["sidecar_seconds_by_attempt"] == {aid: ref.attempt["runtime"]["fitted"]["seconds"]}
    comp = stage.comparator_path(Layout(root), CELL, SEED)
    keep = comp.read_bytes()
    this = json.loads(keep)["rq2_runtime"]["attempt"]
    sidecar, marker = folder / "timing" / f"{first}.json", folder / "started" / f"{first}.{aid}.json"
    stray = f"failures/{first}.failure-9.json"              # a failure record's shape, read within its bound
    for victim, change, says in (
            (sidecar, lambda b: stage.receipt_bytes({**json.loads(b), "seconds": 1.5}),
             f"bound evidence nonlinear_fits/timing/{first}.json changed"),
            (marker, None, f"bound evidence nonlinear_fits/started/{first}.{aid}.json is missing"),
            (folder / "attempt_starts" / f"{this}.json", None,
             f"bound evidence nonlinear_fits/attempt_starts/{this}.json is missing"),
            (folder / stray, b"{}\n", f"{stray} is not bound by rq2_runtime")):
        held = victim.read_bytes() if victim.exists() else None
        if change is None:
            victim.unlink()
        else:
            victim.parent.mkdir(exist_ok=True)
            victim.write_bytes(change if isinstance(change, bytes) else change(held))
        _withheld(stage, root, narrow_cfg, says)
        if held is None:
            victim.unlink()
        else:
            victim.write_bytes(held)
        assert _admit(stage, root, narrow_cfg)["status"] == "NE"
    # files that may follow the comparator receipt: only this attempt's own attempt receipt and one partial of it
    receipt = folder / "attempts" / "attempt-1.json"
    kept, mine = receipt.read_bytes(), json.loads(receipt.read_bytes())
    partial = folder / "attempts" / ".attempt-1.json.4242.deadbeef.tmp"
    for victim, raw, says in (
            (folder / "attempts" / "attempt-2.json", kept, "attempts/attempt-2.json is not bound"),    # a second one
            (partial, stage.receipt_bytes({**mine, "outputs": {**mine["outputs"], stage.NAME: "0" * 64}}),
             "deadbeef.tmp is not bound"),                  # complete, but naming another comparator receipt
            (partial, b'{\n  "attempt": 1,\n  "attempt_id": "' + b"f" * 16,
             "deadbeef.tmp is not bound"),                  # torn, but another attempt's opening
            (partial, kept[:300], None)):                   # torn while this attempt wrote it: admitted
        victim.write_bytes(raw)
        if says is None:
            assert _admit(stage, root, narrow_cfg)["status"] == "NE"
        else:
            _withheld(stage, root, narrow_cfg, says)
        victim.unlink()
    receipt.unlink()                                        # forged as if cut before it: only the receipt's evidence
    receipt.write_bytes(stage.receipt_bytes({**mine, "attempt_id": "f" * 16}))     # another attempt's receipt
    _withheld(stage, root, narrow_cfg, "attempts/attempt-1.json is not bound")
    receipt.unlink()

    def forge(mutate):
        doc = json.loads(keep)
        mutate(doc)
        comp.write_bytes(stage.receipt_bytes(doc))

    def measured(doc):                                      # a self-asserted MEASURED with numeric runtimes
        doc["rq2_runtime"].update(status="MEASURED", reason=None, reasons=[])
        for f in [*doc["folds"], doc["full_train_mapper"]]:
            f["runtime_seconds"] = f[stage.DIAGNOSTIC]

    def evidence(path, change, entry):                     # an evidence file changed, its new hash forged in
        held = path.read_bytes()
        path.write_bytes(stage.receipt_bytes({**json.loads(held), **change}))
        forge(lambda d: entry(d["rq2_runtime"]["fits"][first], sha256_bytes(path.read_bytes())))
        return held

    for path, change, entry, says in (
            (sidecar, {"attempt": "e" * 16}, lambda e, h: e.update(timing_sha256=h),
             f"timing/{first}.json does not time this record in an attempt that started it"),
            (marker, {"unit_identity_sha256": "0" * 64}, lambda e, h: e["started"].update({aid: h}),
             "the bound evidence belongs to more than one unit identity")):
        held = evidence(path, change, entry)
        _withheld(stage, root, narrow_cfg, says)
        path.write_bytes(held)

    for mutate, says in ((lambda d: d.pop("rq2_runtime"), "rq2_runtime must hold exactly"),
                         (measured, "does not re-derive from its bound evidence in status, reason, reasons"),
                         (lambda d: d["rq2_runtime"]["fits"][first].update({"class": "fitted"}),
                          rf"does not re-derive from its bound evidence in fits\.{first}"),
                         (lambda d: d["folds"][0].update(runtime_seconds={"ridge": 0.0, "nonlinear": 0.0}),
                          r"folds\[0\]\.runtime_seconds must be null \(RQ2 runtime NE\)"),
                         (lambda d: d["full_train_mapper"].update(runtime_seconds=0.0),
                          r"full_train_mapper\.runtime_seconds must be null \(RQ2 runtime NE\)"),
                         (lambda d: d["inputs"]["b_train"].update(sha256="0" * 64),
                          "records another inputs than this receipt")):
        forge(mutate)
        _withheld(stage, root, narrow_cfg, says)
    comp.write_bytes(keep)
    receipt.write_bytes(kept)
    with monkeypatch.context() as mp:                       # an unreadable fit-record folder: typed, never a number
        mp.setattr(stage, "_evidence_files", lambda folder, root: (_ for _ in ()).throw(PermissionError("denied")))
        _withheld(stage, root, narrow_cfg, r"cannot be read \(PermissionError: denied\)")    # fail closed everywhere
    assert _admit(stage, root, narrow_cfg)["status"] == "NE" and sha256_bytes(comp.read_bytes()) == sha256_bytes(keep)


@LINUX_INGRESS
def test_rq2_accounting_refuses_evidence_added_during_the_attempt(nl, stage, narrow_cfg, data, resume_ref, owned_root,
                                                                  monkeypatch):
    """Another writer adds, during the attempt, a well-formed started marker of another attempt for a fit this attempt
    already trained: the folder now derives that fit as restarted while the ledger has it fitted, so the accounting is
    refused before any output is published (no receipt, NE or MEASURED, is written from it) and the file is kept."""

    ref, real, calls = resume_ref, nl.train_network, []
    _resume_patch(monkeypatch, stage, nl, narrow_cfg, data)
    monkeypatch.setattr(stage, "new_attempt_id", lambda: "d" * 16)
    root, folder = _root_with(stage, ref, owned_root("r"))
    first, planted = ref.order[0], folder / "started" / f"{ref.order[0]}.{'e' * 16}.json"

    def racing(*a, **kw):
        calls.append(1)
        if len(calls) == 3:
            doc = json.loads((folder / "started" / f"{first}.{'d' * 16}.json").read_bytes())
            planted.write_bytes(stage.receipt_bytes({**doc, "attempt": "e" * 16}))
        return real(*a, **kw)

    monkeypatch.setattr(nl, "train_network", racing)
    with pytest.raises(stage.FitEvidenceRefused, match="differ from this attempt's ledger"):
        stage.nonlinear_comparator_stage(**_run(root))
    assert len(calls) == len(ref.order) and planted.is_file()
    assert not any(p.exists() for p in _outputs(stage, root)) and not (folder / "attempts").exists()


@LINUX_INGRESS
def test_a_legacy_v5_receipt_still_checks_but_its_runtime_is_refused(nl, stage, narrow_cfg, data, resume_ref,
                                                                    owned_root, monkeypatch):
    """A /5 comparator receipt (the uninterrupted reference's values in the /5 form: numeric runtime_seconds, no
    accounting) keeps passing check_report and the freeze closure for its other values, but rq2_runtime refuses its
    runtime with LegacyRuntimeRefused, never a number; so does a /6 receipt, whose accounting predates the
    performed-fit coverage and the attempt-start witness; an unknown schema is refused everywhere."""

    from cxr_audit.stageio.layout import Layout

    ref = resume_ref
    _resume_patch(monkeypatch, stage, nl, narrow_cfg, data)
    root = _copy_root(ref.root, owned_root("v5"))
    comp = stage.comparator_path(Layout(root), CELL, SEED)
    doc = json.loads(comp.read_bytes())
    assert doc["schema"] == stage.SCHEMA == "cxr_audit.nonlinear_comparator/7"
    assert _admit(stage, root, narrow_cfg)["status"] == "MEASURED"        # the /7 original is admitted
    # the same MEASURED accounting under /6, which predates coverage and the start witness: never admitted
    comp.write_bytes(stage.receipt_bytes({**doc, "schema": stage.LEGACY_RUNTIME_SCHEMA}))
    with pytest.raises(stage.LegacyRuntimeRefused, match="predates the performed-fit coverage") as exc:
        _admit(stage, root, narrow_cfg)                     # check_report and the closure pass first
    assert type(exc.value) is stage.LegacyRuntimeRefused
    doc.pop(stage.RQ2_KEY)
    for f in [*doc["folds"], doc["full_train_mapper"]]:
        f["runtime_seconds"] = f.pop(stage.DIAGNOSTIC)
    comp.write_bytes(stage.receipt_bytes({**doc, "schema": stage.LEGACY_SCHEMA}))
    with pytest.raises(stage.LegacyRuntimeRefused, match="carries no runtime accounting"):
        _admit(stage, root, narrow_cfg)                     # check_report and the closure pass first
    comp.write_bytes(stage.receipt_bytes({**doc, "schema": "cxr_audit.nonlinear_comparator/8"}))
    _withheld(stage, root, narrow_cfg, "nonlinear_comparator/8")


@LINUX_INGRESS
def test_rq2_runtime_refuses_a_missing_or_unreadable_outer_receipt_with_its_typed_refusal(nl, stage, narrow_cfg, data,
                                                                                          resume_ref, owned_root,
                                                                                          monkeypatch):
    """A missing, non-UTF-8, non-JSON or too deeply nested comparator receipt, or one this process cannot hold in
    memory, is refused by rq2_runtime with RuntimeAdmissionRefused itself, never a raw FileNotFoundError,
    UnicodeDecodeError, JSONDecodeError, RecursionError or MemoryError, and never a number."""

    from cxr_audit.stageio.layout import Layout

    _resume_patch(monkeypatch, stage, nl, narrow_cfg, data)
    root = _copy_root(resume_ref.root, owned_root("outer"))
    comp = stage.comparator_path(Layout(root), CELL, SEED)
    keep = comp.read_bytes()
    for raw, cause in ((None, "FileNotFoundError"), (b"\xff\xfe not UTF-8", "UnicodeDecodeError"),
                       (b'{"schema": ', "JSONDecodeError"),
                       (b"[" * 100_000 + b"]" * 100_000, "RecursionError")):     # nested beyond the parser's depth
        if raw is None:
            comp.unlink()
        else:
            comp.write_bytes(raw)
        with pytest.raises(stage.RuntimeAdmissionRefused, match=rf"cannot be read as JSON \({cause}\)") as exc:
            stage.rq2_runtime(comp, CELL, SEED, synthetic=True, run_root=root, cfg=narrow_cfg)
        assert type(exc.value) is stage.RuntimeAdmissionRefused
    comp.write_bytes(keep)
    with monkeypatch.context() as mp:                       # a receipt this process cannot hold in memory
        mp.setattr(stage, "read_json", lambda path: (_ for _ in ()).throw(MemoryError()))
        with pytest.raises(stage.RuntimeAdmissionRefused, match=r"cannot be read as JSON \(MemoryError\)") as exc:
            stage.rq2_runtime(comp, CELL, SEED, synthetic=True, run_root=root, cfg=narrow_cfg)
        assert type(exc.value) is stage.RuntimeAdmissionRefused
    assert _admit(stage, root, narrow_cfg)["status"] == "MEASURED"


# ------------------------- performed-fit coverage (integrator review of 2873a1a, R8; comparator /7)
def _forge_without(stage, narrow_cfg, root, drop):
    """The reference unit as a cut after its comparator receipt and before its attempt receipt leaves it (no attempt
    receipt), with the fits ``drop`` removed whole -- record, started marker and timing sidecar -- and the receipt's
    accounting re-derived consistently from what remains (inventory, classes, counts, sidecar sums, coverage counts),
    as a forger holding this module would; every fitted output and non-runtime value is unchanged. Returns the
    derivation's errors."""

    import shutil

    from cxr_audit.stageio.layout import Layout

    L = Layout(root)
    folder, comp = stage.fits_dir(L, CELL, SEED), stage.comparator_path(L, CELL, SEED)
    shutil.rmtree(folder / "attempts")
    doc = json.loads(comp.read_bytes())
    acc, settings = doc[stage.RQ2_KEY], stage.settings_from_mapping(doc["settings"], narrow_cfg)
    for fid in drop:
        for p in (folder / f"{fid}.json", folder / "started" / f"{fid}.{acc['attempt']}.json",
                  folder / "timing" / f"{fid}.json"):
            p.unlink()
    expect = {"unit": {"cell": CELL, "seed": SEED}, "synthetic": True, "settings": doc["settings"],
              "inputs": doc["inputs"]}
    block, errors = stage._derive_rq2(stage._evidence_files(folder, root), acc["attempt"],
                                      sorted(set(acc["fits"]) - set(drop)), stage.unit_fit_names(narrow_cfg, settings),
                                      expect, stage._performed_fits(doc, narrow_cfg))
    doc[stage.RQ2_KEY] = {**block, "scope": acc["scope"], "fits_dir": acc["fits_dir"]}
    if block["status"] != "MEASURED":                       # an NE unit's ordinary runtimes are null
        for f in [*doc["folds"], doc["full_train_mapper"]]:
            f["runtime_seconds"] = None
    comp.write_bytes(stage.receipt_bytes(doc))
    return errors


COVERAGE_CUTS = {   # cut: the fits removed whole, with their accounting entries
    "remove_one_inner": lambda order: [order[0]],
    "remove_one_refit": lambda order: ["refit-k2-s3"],
    "remove_one_full_train": lambda order: ["full-s4"],
    "whole_inner_fold": lambda order: [f for f in order if f.startswith("inner-k1-q2-")],
    "proper_subset": lambda order: [f for f in order if f.startswith(("refit-", "full-"))],
    "all_but_one": lambda order: order[1:],
}


@pytest.mark.parametrize("cut", sorted(COVERAGE_CUTS))
@LINUX_INGRESS
def test_runtime_coverage_withholds_any_proper_subset_of_the_performed_fits(nl, stage, narrow_cfg, data, resume_ref,
                                                                          owned_root, monkeypatch, cut):
    """The receipt's own folds, selection and full-train block establish which fits were performed. An accounting
    that binds a proper subset of them -- one inner, refit or full-train fit removed, a whole inner fold, every refit
    and full-train fit, all but one -- is withheld by check_report, the freeze closure and rq2_runtime for missing
    coverage alone, although every remaining fit is fitted, every count is consistent and nothing unbound remains.
    The complete uninterrupted unit is MEASURED."""

    ref = resume_ref
    _resume_patch(monkeypatch, stage, nl, narrow_cfg, data)
    root = _copy_root(ref.root, owned_root("cov"))
    assert _admit(stage, root, narrow_cfg)["status"] == "MEASURED"        # positive: the complete unit
    drop = COVERAGE_CUTS[cut](list(ref.order))
    errors = _forge_without(stage, narrow_cfg, root, drop)
    assert len(errors) == 1 and errors[0].startswith(
        f"runtime coverage is incomplete: the receipt's folds, selection and full-train block establish {len(drop)} "
        "performed fit(s) the accounting does not bind")
    comp = _outputs(stage, root)[2]
    acc = json.loads(comp.read_bytes())[stage.RQ2_KEY]
    assert (acc["status"], acc["diagnostic"]["n_fits"], acc["diagnostic"]["n_fitted"], acc["other"]) == (
        "MEASURED", len(ref.order) - len(drop), len(ref.order) - len(drop), {})    # a consistent forgery
    _assert_outputs(stage, _outputs(stage, root), ref.outputs)                  # the fitted outputs unchanged
    problems, runtime = stage._report_problems(json.loads(comp.read_bytes()), comp, CELL, SEED, synthetic=True,
                                               run_root=root, cfg=narrow_cfg, registry=None)
    assert problems == [] and runtime == [f"rq2_runtime: {errors[0]}"]         # missing coverage and nothing else
    _withheld(stage, root, narrow_cfg, "runtime coverage is incomplete")


@LINUX_INGRESS
def test_legitimately_skipped_refits_and_full_train_fits_keep_complete_coverage(nl, stage, narrow_cfg, data,
                                                                                resume_ref, owned_root, monkeypatch):
    """Valid skipped work: every inner fit of outer fold 0 fails (each is still recorded), so fold 0 selects no grid
    point and trains no refit, and the full-train mapper is NE and trains nothing. The receipt establishes exactly the
    120 fits performed; all are bound and fitted, so every reader admits MEASURED: no impossible fit is required."""

    ref, real, calls = resume_ref, nl.train_network, []
    _resume_patch(monkeypatch, stage, nl, narrow_cfg, data)
    root, _ = _root_with(stage, ref, owned_root("skip"))
    fold0 = narrow_cfg.n_inner * len(narrow_cfg.grid) * len(FAST["seeds"])

    def failing_fold0(*a, **kw):                            # outer fold 0's inner fits run first: each fails
        calls.append(1)
        net = real(*a, **kw)
        return dataclasses.replace(net, failed=True) if len(calls) <= fold0 else net

    monkeypatch.setattr(nl, "train_network", failing_fold0)
    stage.nonlinear_comparator_stage(**_run(root))
    report = json.loads(_outputs(stage, root)[2].read_bytes())
    first, block, acc = report["folds"][0], report["full_train_mapper"], report[stage.RQ2_KEY]
    assert first["selected"] is None and first["refit_epochs"] == [None] * 5 and first["refit_sha256"] == [None] * 5
    assert (block["status"], block["n_extra_fits"]) == ("NE", 0)
    N = len(ref.order) - 5 - 5                              # no refit of fold 0, no full-train fit
    assert len(calls) == N == 120 and len(acc["fits"]) == N
    assert not any(f.startswith(("refit-k0-", "full-")) for f in acc["fits"])
    assert acc["coverage"] == {"expected": N, "bound": N, "unestablished": []}
    got = _admit(stage, root, narrow_cfg)
    assert (got["status"], got["reason"], got["reasons"]) == ("MEASURED", None, [])
    assert got["value"]["folds"][0] == {"fold": 0, "ridge": 0.0, "nonlinear": 0.0}
    assert got["value"]["full_train_mapper"] == 0.0


@LINUX_INGRESS
def test_an_inner_fold_whose_performance_the_receipt_cannot_establish_is_ne(nl, ridge, stage, narrow_cfg, data,
                                                                            resume_ref, owned_root, monkeypatch):
    """Outer fold 0's inner fold 0 has validation rows but no observed cell, so the maths skips it without a fit: its
    scores and best epochs are NE exactly as if every one of its fits had failed. The receipt cannot tell the two apart
    and no record of it is bound, so coverage is unestablished: NE (FIT_COVERAGE_UNESTABLISHED) through every reader,
    never MEASURED and never refused as a forgery."""

    from cxr_audit.stageio.common import save_transition
    from cxr_audit.stageio.layout import Layout

    A_cf, B, M, groups, folds = data
    rows0 = np.flatnonzero(folds != 0)
    empty = rows0[ridge.inner_fold_labels(groups[rows0], narrow_cfg.n_inner, "cf0|inner") == 0]
    M_empty = M.copy()
    M_empty[empty] = False
    targets, _ = _resume_patch(monkeypatch, stage, nl, narrow_cfg, (A_cf, B, M_empty, groups, folds))
    root, _ = _root_with(stage, resume_ref, owned_root("unest"))
    layout = Layout(root)
    ts = ridge.fit_transitions(A_cf[0], A_cf, B, M_empty, groups, folds, KINDS,
                               transforms=[t.target_transform for t in targets])
    for k in range(5):
        save_transition(layout.transition(CELL, SEED, f"fold{k}"), ts.crossfit[k])
    save_transition(layout.transition(CELL, SEED, "full"), ts.full)        # S12's transitions of these masks
    stage.nonlinear_comparator_stage(**_run(root))
    report = json.loads(_outputs(stage, root)[2].read_bytes())
    first, acc = report["folds"][0], report[stage.RQ2_KEY]
    assert first["inner_fold_rows"][0] > 0 and all(row[0] is None for row in first["inner_scores"])
    assert not any(f.startswith("inner-k0-q0-") for f in acc["fits"])
    assert acc["coverage"] == {"expected": len(acc["fits"]), "bound": len(acc["fits"]),
                               "unestablished": ["inner-k0-q0"]}
    got = _admit(stage, root, narrow_cfg)
    _ne(got, ["FIT_COVERAGE_UNESTABLISHED"])


# ------------------------- the attempt-start witness (integrator review of 2873a1a, R9)
class _Ticks:
    """A nonzero fake clock for the maths' timers: every reading advances it by a quarter second."""

    def __init__(self):
        self.now = 0.0

    def perf_counter(self):
        self.now += 0.25
        return self.now


R9_CUTS = {"lost_ridge": "fit_transition",                  # inside fold 0's timed ridge fit
           "timed_setup": "fit_coordinates"}                # inside the timed set-up, before any started marker


@pytest.mark.parametrize("cut", sorted(R9_CUTS))
@LINUX_INGRESS
def test_an_attempt_lost_in_its_timed_ridge_or_setup_work_keeps_the_rerun_ne(nl, stage, narrow_cfg, data, resume_ref,
                                                                             owned_root, monkeypatch, cut):
    """Under a nonzero fake clock, an attempt is cut inside fold 0's timed ridge fit or inside the timed coordinate
    set-up, before any network fit or started marker: only its start witness exists. The rerun trains every network
    afresh and reuses none, yet the lost timed work keeps its RQ2 runtime NE (EARLIER_ATTEMPT_STARTED, the lost seconds
    UNMEASURED) through check_report, the freeze closure and rq2_runtime; its nonzero final-call seconds stay
    diagnostic only."""

    ref, real = resume_ref, nl.train_network
    _resume_patch(monkeypatch, stage, nl, narrow_cfg, data)
    monkeypatch.setattr(nl, "time", _Ticks())
    root, folder = _root_with(stage, ref, owned_root("r9"))
    calls, seen = _count(monkeypatch, nl, real), []

    def lost(*a, **kw):
        seen.append(1)
        raise _Cut(f"simulated interruption inside the {cut} work")

    with monkeypatch.context() as mp:
        mp.setattr(nl, R9_CUTS[cut], lost)
        with pytest.raises(_Cut):
            stage.nonlinear_comparator_stage(**_run(root))
    witnesses = sorted(p.name for p in (folder / "attempt_starts").iterdir())
    assert seen == [1] and calls == [] and len(witnesses) == 1     # cut before any network fit: only the witness
    assert not (folder / "started").exists() and not (folder / "failures").exists() and not list(folder.glob("*.json"))
    lost_attempt = witnesses[0].removesuffix(".json")
    stage.nonlinear_comparator_stage(**_run(root))
    assert len(calls) == len(ref.order)                     # every network trained afresh, none reused
    report = json.loads(_outputs(stage, root)[2].read_bytes())
    acc = report[stage.RQ2_KEY]
    assert all(v["class"] == "fitted" for v in acc["fits"].values()) and len(acc["fits"]) == len(ref.order)
    assert sorted(acc["attempt_starts"]) == sorted([lost_attempt, acc["attempt"]]) and acc["attempt"] != lost_attempt
    assert (acc["diagnostic"]["earlier_attempt_starts"], acc["diagnostic"]["earlier_attempt_seconds"]) == (
        1, "UNMEASURED")
    got = _admit(stage, root, narrow_cfg)
    assert (got["status"], got["value"], got["reason"], got["reasons"]) == (
        "NE", None, "EARLIER_ATTEMPT_STARTED", ["EARLIER_ATTEMPT_STARTED"])
    diag = got["diagnostic"]["diagnostic_final_call_seconds"]
    assert diag["full_train_mapper"] > 0 and all(f["ridge"] > 0 and f["nonlinear"] > 0 for f in diag["folds"])
    assert all(f["runtime_seconds"] is None for f in report["folds"])
    assert report["full_train_mapper"]["runtime_seconds"] is None


@LINUX_INGRESS
def test_a_unit_without_its_own_start_witness_is_never_measured(nl, stage, narrow_cfg, data, resume_ref, owned_root,
                                                                monkeypatch):
    """The complete reference unit with its attempt's start witness removed: the recorded MEASURED accounting is
    withheld (bound evidence missing), and an accounting re-derived without the witness is NE
    (ATTEMPT_START_UNWITNESSED) through every reader: an absent start history never admits a number."""

    ref = resume_ref
    _resume_patch(monkeypatch, stage, nl, narrow_cfg, data)
    root = _copy_root(ref.root, owned_root("unwitnessed"))
    folder, aid = stage.fits_dir(stage.Layout(root), CELL, SEED), ref.attempt["attempt_id"]
    (folder / "attempt_starts" / f"{aid}.json").unlink()
    _withheld(stage, root, narrow_cfg, f"bound evidence nonlinear_fits/attempt_starts/{aid}.json is missing")
    assert _forge_without(stage, narrow_cfg, root, []) == []
    _ne(_admit(stage, root, narrow_cfg), ["ATTEMPT_START_UNWITNESSED"])


# ------------------------- the bounded evidence ingress (integrator review of 2873a1a, R10)
@LINUX_INGRESS
def test_the_evidence_ingress_is_bounded_held_and_refuses_before_reading(nl, stage, narrow_cfg, data, resume_ref,
                                                                        owned_root, monkeypatch):
    """Through check_report, the freeze closure and rq2_runtime the fit-record folder is listed by metadata first: an
    entry count, a kind's size or the aggregate size beyond its limit, an oversized file of an admissible name, an
    inadmissible name, a FIFO, a link to a file, a linked evidence folder, a linked fit-record folder and a link
    swapped into the folder's path below the run root (crossfit/<cell>/seed<s>) each refuse the accounting before any
    body is read (a spy on the one body reader sees no call), and the refused entry is preserved; a file swapped for
    the same bytes between its listing and its read is refused by its held descriptor's identity. A platform without
    held reads and a MemoryError while the evidence is held refuse it too, fail closed (review round 2, MINOR-2). The
    intact unit reads every file, each at exactly its listed size. No real gigabytes: the limits are lowered, and the
    one file beyond a real limit is sparse."""

    from collections import Counter

    from cxr_audit.stageio.layout import Layout

    ref = resume_ref
    _resume_patch(monkeypatch, stage, nl, narrow_cfg, data)
    assert stage._held_reads_supported()
    root = _copy_root(ref.root, owned_root("ingress"))
    folder = stage.fits_dir(Layout(root), CELL, SEED)
    opened, kept, real_read = [], [], stage._read_held

    def spy(fd, name, rel, seen):                           # the one reader of an evidence body
        opened.append(rel)
        data = real_read(fd, name, rel, seen)
        kept.append((rel, len(data)))
        return data

    monkeypatch.setattr(stage, "_read_held", spy)
    sizes = {p.relative_to(folder).as_posix(): p.stat().st_size for p in folder.rglob("*") if p.is_file()}
    assert _admit(stage, root, narrow_cfg)["status"] == "MEASURED"
    counts = Counter(opened)
    assert set(counts) == set(sizes) and len(set(counts.values())) == 1     # every file, once per reader pass
    assert all(n == sizes[rel] for rel, n in kept)                         # each body exactly its listed size

    def refused(says):
        before = _snapshot(folder)
        opened.clear()
        _withheld(stage, root, narrow_cfg, re.escape(says))
        assert opened == [] and _snapshot(folder) == before                # nothing read, nothing cleaned up

    total = sum(sizes.values())
    for limit, value, says in (("MAX_EVIDENCE_ENTRIES", 5, "the folder holds more than 5 entries"),
                               ("MAX_RECORD_BYTES", 1000, "exceed the 1000-byte limit of its kind"),
                               ("MAX_SMALL_BYTES", 100, "exceed the 100-byte limit of its kind"),
                               ("MAX_EVIDENCE_BYTES", total - 1, f"exceeds {total - 1} bytes in all")):
        with monkeypatch.context() as mp:
            mp.setattr(stage, limit, value)
            refused(says)
    big = folder / f".{ref.order[0]}.json.4242.deadbeef.tmp"     # a record partial's name, beyond the real limit
    with open(big, "wb") as handle:
        handle.truncate(stage.MAX_RECORD_BYTES + 1)              # sparse: no bytes are written
    refused(f"its {stage.MAX_RECORD_BYTES + 1} bytes exceed the {stage.MAX_RECORD_BYTES}-byte limit of its kind")
    big.unlink()
    odd = folder / "timing" / "notes.txt"
    odd.write_bytes(b"left by a host tool\n")
    refused("timing/notes.txt is refused at the bounded evidence ingress (its name is none of the evidence shapes")
    odd.unlink()
    neither = "is refused at the bounded evidence ingress (it is neither a regular evidence file nor an evidence folder"
    if hasattr(os, "mkfifo"):
        fifo = folder / "started" / f"{ref.order[0]}.{'f' * 16}.json"
        os.mkfifo(fifo)                                          # never opened: no read can block on it
        refused(f"started/{fifo.name} {neither}")
        fifo.unlink()
    link = folder / "started" / f"{ref.order[1]}.{'f' * 16}.json"
    link.symlink_to(folder / "timing" / f"{ref.order[1]}.json")
    refused(f"started/{link.name} {neither}")
    link.unlink()
    timing, moved = folder / "timing", folder.parent / "timing.moved"
    timing.rename(moved)
    timing.symlink_to(moved, target_is_directory=True)
    refused(f"timing {neither}")
    timing.unlink()
    moved.rename(timing)
    whole = folder.with_name("nonlinear_fits.moved")
    folder.rename(whole)
    folder.symlink_to(whole, target_is_directory=True)
    refused("nonlinear_fits is not a directory")
    folder.unlink()
    whole.rename(folder)
    seed_dir = folder.parent                                     # an ancestor below the run root (crossfit/<c>/seed<s>)
    seed_moved = root / f"{seed_dir.name}.moved"                # outside crossfit/: no out-of-scope comparator file
    seed_dir.rename(seed_moved)
    seed_dir.symlink_to(seed_moved, target_is_directory=True)    # every other path still resolves through the link
    refused(f"the run-root path {seed_dir.relative_to(root).as_posix()} above nonlinear_fits/ is refused at the "
            "bounded evidence ingress (it cannot be opened as a directory without following a link")
    seed_dir.unlink()
    seed_moved.rename(seed_dir)
    for attr, patched, says in (
            ("_held_reads_supported", lambda: False, "offers no held, no-follow, non-blocking descriptor reads"),
            ("_read_held", lambda fd, name, rel, seen: (_ for _ in ()).throw(MemoryError()),
             "could not be held in memory (MemoryError)")):
        with monkeypatch.context() as mp:                        # cannot be checked here: refused, fail closed
            mp.setattr(stage, attr, patched)
            refused(says)
    victim = folder / "timing" / f"{ref.order[2]}.json"

    def swapping(fd, name, rel, seen):                      # the same bytes under another inode, after the listing
        if rel == f"timing/{victim.name}":
            spare = root / "swap.tmp"
            spare.write_bytes(victim.read_bytes())
            os.replace(spare, victim)
        return spy(fd, name, rel, seen)

    with monkeypatch.context() as mp:
        mp.setattr(stage, "_read_held", swapping)
        _withheld(stage, root, narrow_cfg, re.escape(f"timing/{victim.name} is refused at the bounded evidence ingress "
                                                     "(it changed between its listing and its read"))
    assert _admit(stage, root, narrow_cfg)["status"] == "MEASURED"     # the same bytes again: admitted


def _withheld_unit(stage, root, ref, cfg, why):
    """The unit the stage just published at ``root`` withholds only its runtime: every output but the runtime contract
    is the reference's, its accounting is exactly the withheld form (``NE``, ``RUNTIME_EVIDENCE_WITHHELD``, nothing
    bound, the reason ``why`` in its diagnostic) and every reader returns ``NE`` for it. Returns the accounting."""

    _assert_outputs(stage, _outputs(stage, root), ref.outputs)                  # every non-runtime value publishes
    acc = json.loads(_outputs(stage, root)[2].read_bytes())[stage.RQ2_KEY]
    assert (acc["status"], acc["reasons"], acc["fits"], acc["other"], acc["attempt_starts"], acc["coverage"]) == (
        "NE", ["RUNTIME_EVIDENCE_WITHHELD"], {}, {}, {}, None)
    assert why in acc["diagnostic"]["withheld"], acc["diagnostic"]["withheld"]
    _ne(_admit(stage, root, cfg), ["RUNTIME_EVIDENCE_WITHHELD"])
    return acc


PRODUCER_WITHHOLDS = {  # case: (what the stage's ingress meets, the reason its withheld accounting keeps)
    "no_held_reads": (("_held_reads_supported", lambda: False),
                      "offers no held, no-follow, non-blocking descriptor reads"),
    "memory": (("_evidence_files", lambda folder, root: (_ for _ in ()).throw(MemoryError())),
               "nonlinear_fits cannot be read (MemoryError)"),
    "recursion": (("_evidence_files", lambda folder, root: (_ for _ in ()).throw(RecursionError())),
                  "nonlinear_fits cannot be read (RecursionError)"),
}


@pytest.mark.parametrize("case", sorted(PRODUCER_WITHHOLDS))
def test_a_runtime_the_producer_cannot_read_is_withheld_and_every_other_value_publishes(nl, stage, narrow_cfg, data,
                                                                                       resume_ref, owned_root,
                                                                                       monkeypatch, case):
    """A host without held, no-follow descriptor reads (as Windows is), or a MemoryError or RecursionError while the
    evidence is read: the stage still publishes the unit with every non-runtime value of the reference, and its
    accounting withholds only the runtime (NE, RUNTIME_EVIDENCE_WITHHELD) in exactly the withheld form, which
    check_report, the freeze closure and rq2_runtime accept as NE. Runs on any host (integrator review round 1,
    MINOR-1 to MINOR-3)."""

    (attr, patched), why = PRODUCER_WITHHOLDS[case]
    _resume_patch(monkeypatch, stage, nl, narrow_cfg, data)
    root, _ = _root_with(stage, resume_ref, owned_root("withheld"))
    with monkeypatch.context() as mp:
        mp.setattr(stage, attr, patched)
        stage.nonlinear_comparator_stage(**_run(root))
    _withheld_unit(stage, root, resume_ref, narrow_cfg, why)


@LINUX_INGRESS
def test_an_inadmissible_evidence_entry_before_publishing_withholds_only_the_runtime(nl, stage, narrow_cfg, data,
                                                                                    resume_ref, owned_root,
                                                                                    monkeypatch):
    """A host-written file of no evidence shape in the fit-record folder before publication: the attempt's ingress
    refuses it without reading it, so the stage publishes every non-runtime value and withholds only the runtime
    (NE, RUNTIME_EVIDENCE_WITHHELD); the files are preserved, and with two of them the reason names the first in
    sorted order, whatever the listing order (review round 2, LOW-3). Every reader accepts the withheld accounting only
    in its exact form: a forged status, a bound file, a reason that is not text or a numeric ordinary runtime is
    refused."""

    ref = resume_ref
    _resume_patch(monkeypatch, stage, nl, narrow_cfg, data)
    root, folder = _root_with(stage, ref, owned_root("prod"))
    odd, ini = folder / "failures" / "notes.txt", folder / "failures" / "desktop.ini"
    odd.parent.mkdir(parents=True)
    odd.write_bytes(b"left by a host tool\n")
    ini.write_bytes(b"[.ShellClassInfo]\n")                 # written second, named first
    stage.nonlinear_comparator_stage(**_run(root))
    _withheld_unit(stage, root, ref, narrow_cfg, "nonlinear_fits/failures/desktop.ini is refused at the bounded "
                   "evidence ingress (its name is none of the evidence shapes of its folder; its bytes are not read)")
    assert odd.read_bytes() == b"left by a host tool\n" and ini.read_bytes() == b"[.ShellClassInfo]\n"
    comp = _outputs(stage, root)[2]
    keep = comp.read_bytes()
    for mutate, says in (
            (lambda d: d["rq2_runtime"].update(status="MEASURED"),
             "rq2_runtime is not a withheld accounting in status"),
            (lambda d: d["rq2_runtime"]["other"].update({"failures/notes.txt": None}),
             "rq2_runtime is not a withheld accounting in other"),
            (lambda d: d["rq2_runtime"]["diagnostic"].update(withheld=5),
             "rq2_runtime withholds the runtime without an attempt identifier and the reason it was withheld"),
            (lambda d: d["folds"][0].update(runtime_seconds={"ridge": 0.0, "nonlinear": 0.0}),
             r"folds\[0\]\.runtime_seconds must be null \(RQ2 runtime NE\)")):
        doc = json.loads(keep)
        mutate(doc)
        comp.write_bytes(stage.receipt_bytes(doc))
        _withheld(stage, root, narrow_cfg, says)
    comp.write_bytes(keep)
    _ne(_admit(stage, root, narrow_cfg), ["RUNTIME_EVIDENCE_WITHHELD"])


@LINUX_INGRESS
def test_a_malformed_earlier_attempt_witness_is_other_evidence_not_an_error(nl, stage, narrow_cfg, data, resume_ref,
                                                                            owned_root, monkeypatch):
    """A file under an earlier attempt's witness name that does not parse as a witness (truncated or foreign) is kept
    as other evidence: the unit publishes, NE (EARLIER_ATTEMPT_EVIDENCE) through every reader, never refused and never
    MEASURED; this attempt's own witness still has to verify (integrator review round 1, MINOR-1)."""

    _resume_patch(monkeypatch, stage, nl, narrow_cfg, data)
    monkeypatch.setattr(stage, "new_attempt_id", lambda: "d" * 16)
    root, folder = _root_with(stage, resume_ref, owned_root("witness"))
    odd = folder / "attempt_starts" / f"{'e' * 16}.json"
    odd.parent.mkdir()
    odd.write_bytes(b'{"schema": "cxr_audit.nonlinear_attempt_start/1", "attempt": ')     # torn, not a witness
    stage.nonlinear_comparator_stage(**_run(root))
    acc = json.loads(_outputs(stage, root)[2].read_bytes())[stage.RQ2_KEY]
    assert sorted(acc["attempt_starts"]) == ["d" * 16] and list(acc["other"]) == [f"attempt_starts/{odd.name}"]
    _ne(_admit(stage, root, narrow_cfg), ["EARLIER_ATTEMPT_EVIDENCE"])
    assert odd.read_bytes().endswith(b'"attempt": ')                            # preserved untouched


@LINUX_INGRESS
def test_an_over_long_json_integer_in_evidence_is_refused_typed_and_withheld_by_the_producer(
        nl, stage, narrow_cfg, data, resume_ref, owned_root, monkeypatch):
    """A failure-shaped evidence file holding a 5,000-digit integer (beyond Python's int-string digit limit, a plain
    ValueError of the parser, not a JSONDecodeError): bound in a complete unit's accounting it is refused at the
    ingress, so check_report and the freeze closure refuse the receipt and rq2_runtime raises RuntimeAdmissionRefused,
    never a raw ValueError; planted before a run it makes the producer withhold only the runtime and publish every
    other value (review round 3, MINOR-1)."""

    from cxr_audit.provenance.hashing import sha256_bytes

    ref = resume_ref
    name, digits = f"failures/{ref.order[0]}.failure-1.json", b"1" * 5000 + b"\n"
    _resume_patch(monkeypatch, stage, nl, narrow_cfg, data)
    says = (f"{name} is refused at the bounded evidence ingress (it is not a JSON document within the ingress limits "
            "(ValueError)")
    root = _copy_root(ref.root, owned_root("digits"))
    folder, comp = stage.fits_dir(stage.Layout(root), CELL, SEED), _outputs(stage, root)[2]
    (folder / "failures").mkdir(exist_ok=True)
    (folder / name).write_bytes(digits)
    doc = json.loads(comp.read_bytes())
    doc[stage.RQ2_KEY]["other"][name] = sha256_bytes(digits)
    comp.write_bytes(stage.receipt_bytes(doc))
    _withheld(stage, root, narrow_cfg, re.escape(says))
    assert (folder / name).read_bytes() == digits                              # preserved untouched
    root, folder = _root_with(stage, ref, owned_root("digitsprod"))
    (folder / "failures").mkdir()
    (folder / name).write_bytes(digits)
    stage.nonlinear_comparator_stage(**_run(root))
    _withheld_unit(stage, root, ref, narrow_cfg, f"nonlinear_fits/{says}")
    assert (folder / name).read_bytes() == digits


@LINUX_INGRESS
def test_a_too_deeply_nested_evidence_file_is_refused_by_every_reader_and_withheld_by_the_producer(
        nl, stage, narrow_cfg, data, resume_ref, owned_root, monkeypatch):
    """The integrator's forged proper subset -- one fit removed whole, the accounting re-derived, still labelled
    MEASURED with numeric runtimes -- plus an earlier-attempt witness whose started_utc nests about 1,100 levels deep,
    bound in the accounting's other: the ingress refuses the deep file as inadmissible evidence (beyond
    MAX_EVIDENCE_DEPTH), so check_report, the freeze closure and rq2_runtime each refuse the receipt; no recursion
    limit can turn it into a pass. Planted before a run, the same file makes the producer withhold only the runtime
    (review round 2, MAJOR-1)."""

    from cxr_audit.provenance.hashing import sha256_bytes

    ref, name = resume_ref, f"{'f' * 16}.json"
    _resume_patch(monkeypatch, stage, nl, narrow_cfg, data)
    deep = (b'{"attempt": "' + b"f" * 16 + b'", "component": "' + stage.FIT_ATTEMPT_START_COMPONENT.encode()
            + b'", "schema": "' + stage.FIT_ATTEMPT_START_SCHEMA.encode() + b'", "stage": "S12", "started_utc": '
            + b"[" * 1100 + b"]" * 1100 + b', "unit_identity_sha256": "' + b"0" * 64 + b'"}\n')
    assert len(deep) < stage.MAX_SMALL_BYTES
    says = (f"attempt_starts/{name} is refused at the bounded evidence ingress (its JSON nests deeper than the "
            f"{stage.MAX_EVIDENCE_DEPTH}-level limit")
    root = _copy_root(ref.root, owned_root("deep"))
    assert _admit(stage, root, narrow_cfg)["status"] == "MEASURED"        # positive: the complete unit
    errors = _forge_without(stage, narrow_cfg, root, [ref.order[0]])
    assert len(errors) == 1 and errors[0].startswith("runtime coverage is incomplete")
    folder, comp = stage.fits_dir(stage.Layout(root), CELL, SEED), _outputs(stage, root)[2]
    (folder / "attempt_starts" / name).write_bytes(deep)
    doc = json.loads(comp.read_bytes())
    assert doc[stage.RQ2_KEY]["status"] == "MEASURED" and doc["folds"][0]["runtime_seconds"] is not None
    doc[stage.RQ2_KEY]["other"][f"attempt_starts/{name}"] = sha256_bytes(deep)
    comp.write_bytes(stage.receipt_bytes(doc))
    _withheld(stage, root, narrow_cfg, re.escape(says))
    assert (folder / "attempt_starts" / name).read_bytes() == deep                # preserved untouched
    root, folder = _root_with(stage, ref, owned_root("deepprod"))
    (folder / "attempt_starts").mkdir()
    (folder / "attempt_starts" / name).write_bytes(deep)
    stage.nonlinear_comparator_stage(**_run(root))
    _withheld_unit(stage, root, ref, narrow_cfg, f"nonlinear_fits/{says}")
    assert (folder / "attempt_starts" / name).read_bytes() == deep


@LINUX_INGRESS
def test_an_all_failed_inner_fold_removed_with_its_rows_zeroed_is_never_measured(nl, stage, narrow_cfg, data,
                                                                               resume_ref, owned_root, monkeypatch):
    """Every fit of outer fold 0's inner fold 0 runs and fails (each recorded), so the complete unit is MEASURED. Its
    bundles -- record, started marker, timing sidecar -- are then removed with their accounting entries, the counts
    re-derived, and its inner_fold_rows set to 0 as if the fold had no validation row: the receipt still cannot tell
    a skipped fold from an all-failed one (inner_fold_rows is never consulted), so the re-derived accounting is NE
    (FIT_COVERAGE_UNESTABLISHED) through check_report, the freeze closure and rq2_runtime, and a self-asserted MEASURED
    is refused: never MEASURED (integrator review round 1, MAJOR-1)."""

    ref, real_call = resume_ref, stage.FitStore.__call__
    _resume_patch(monkeypatch, stage, nl, narrow_cfg, data)
    root, _ = _root_with(stage, ref, owned_root("allfail"))

    def failing(store, key, arrays, train):                 # inner fold 0 of outer fold 0: every fit runs and fails
        if stage.fit_name(key).startswith("inner-k0-q0-"):
            return real_call(store, key, arrays, lambda: dataclasses.replace(train(), failed=True))
        return real_call(store, key, arrays, train)

    with monkeypatch.context() as mp:
        mp.setattr(stage.FitStore, "__call__", failing)
        stage.nonlinear_comparator_stage(**_run(root))
    comp = _outputs(stage, root)[2]
    report = json.loads(comp.read_bytes())
    acc, folds = report[stage.RQ2_KEY], report["folds"]
    drop = sorted(f for f in acc["fits"] if f.startswith("inner-k0-q0-"))
    assert len(drop) == len(narrow_cfg.grid) * len(FAST["seeds"]) and folds[0]["inner_fold_rows"][0] > 0
    assert all(row[0] is None for row in folds[0]["inner_scores"])             # all failed: NE, as if skipped
    assert acc["coverage"] == {"expected": len(acc["fits"]), "bound": len(acc["fits"]), "unestablished": []}
    assert _admit(stage, root, narrow_cfg)["status"] == "MEASURED"           # positive: the complete unit
    assert _forge_without(stage, narrow_cfg, root, drop) == []                 # removed, counts re-derived
    doc = json.loads(comp.read_bytes())
    doc["folds"][0]["inner_fold_rows"][0] = 0                                  # the unchecked field zeroed too
    comp.write_bytes(stage.receipt_bytes(doc))
    acc = doc[stage.RQ2_KEY]
    assert (acc["status"], acc["coverage"]["unestablished"]) == ("NE", ["inner-k0-q0"])
    _ne(_admit(stage, root, narrow_cfg), ["FIT_COVERAGE_UNESTABLISHED"])
    keep = comp.read_bytes()
    doc["rq2_runtime"].update(status="MEASURED", reason=None, reasons=[])      # a forger asserting MEASURED
    for f in [*doc["folds"], doc["full_train_mapper"]]:
        f["runtime_seconds"] = f[stage.DIAGNOSTIC]
    comp.write_bytes(stage.receipt_bytes(doc))
    _withheld(stage, root, narrow_cfg, "does not re-derive from its bound evidence in status, reason, reasons")
    comp.write_bytes(keep)


@LINUX_INGRESS
def test_a_failure_record_stays_within_its_ingress_limit_whatever_the_message(nl, stage, narrow_cfg, data,
                                                                             resume_ref, owned_root, monkeypatch):
    """A fit fails with a message longer than a failure record's byte limit: the record stores it truncated to
    MAX_FAILURE_MESSAGE_CHARS characters (its length named) and stays within MAX_FAILURE_BYTES, so the rerun's
    ingress reads it as other evidence and the unit publishes, NE for the earlier attempt, never withheld for an
    oversized record (integrator review round 1, LOW-3)."""

    _resume_patch(monkeypatch, stage, nl, narrow_cfg, data)
    root, folder = _root_with(stage, resume_ref, owned_root("longmsg"))
    huge = "x" * (stage.MAX_FAILURE_BYTES + 1)

    def failing(*a, **kw):
        raise _Cut(huge)

    with monkeypatch.context() as mp:
        mp.setattr(nl, "train_network", failing)
        with pytest.raises(_Cut):
            stage.nonlinear_comparator_stage(**_run(root))
    (record,) = (folder / "failures").iterdir()
    message = json.loads(record.read_bytes())["error"]["message"]
    assert record.stat().st_size <= stage.MAX_FAILURE_BYTES
    assert message == f"{'x' * stage.MAX_FAILURE_MESSAGE_CHARS} [truncated from {len(huge)} characters]"
    stage.nonlinear_comparator_stage(**_run(root))
    acc = json.loads(_outputs(stage, root)[2].read_bytes())[stage.RQ2_KEY]
    assert f"failures/{record.name}" in acc["other"]
    _ne(_admit(stage, root, narrow_cfg), ["RESUMED_FIT_RESTARTED", "EARLIER_ATTEMPT_EVIDENCE",
                                          "EARLIER_ATTEMPT_STARTED"])


OWNED_LIFECYCLE = '''
import os
import shutil

import pytest
from conftest import register_owned_root


@pytest.fixture
def owned_root(request, tmp_path_factory):
    register_owned_root(request.node)

    def make(name):
        path = tmp_path_factory.mktemp(name)
        (path / "bytes.bin").write_bytes(b"x" * 4096)
        register_owned_root(request.node, path, tmp_path_factory.getbasetemp())
        return path

    return make


@pytest.fixture(scope="module")
def shared(tmp_path_factory):
    path = tmp_path_factory.mktemp("shared")
    (path / "bytes.bin").write_bytes(b"s")
    return path


@pytest.fixture
def broken_setup(owned_root):
    owned_root("setup_error")
    raise RuntimeError("setup fails after creating its root")


@pytest.fixture
def broken_teardown():
    yield
    raise RuntimeError("teardown fails")


def test_a_pass(owned_root, shared):
    owned_root("pass")
    assert (shared / "bytes.bin").read_bytes() == b"s"


def test_b_uses_shared_after_a(owned_root, shared):
    owned_root("pass_shared")
    assert (shared / "bytes.bin").read_bytes() == b"s"


def test_c_fail(owned_root):
    owned_root("fail")
    assert False


def test_d_skip(owned_root):
    owned_root("skip")
    pytest.skip("skipped after creating its root")


@pytest.mark.xfail(strict=False)
def test_e_xfail(owned_root):
    owned_root("xfail")
    assert False


@pytest.mark.xfail(strict=False)
def test_f_xpass(owned_root):
    owned_root("xpass")


def test_g_setup_error(broken_setup):
    pass


def test_h_teardown_error(owned_root, broken_teardown):
    owned_root("teardown_error")


def test_i_replaced(owned_root):
    path = owned_root("replaced")
    os.rename(path, path.with_name("replaced_moved"))
    path.mkdir()
    (path / "bytes.bin").write_bytes(b"new")


def test_j_link(owned_root, tmp_path_factory):
    outside = tmp_path_factory.mktemp("outside")
    (outside / "sentinel.bin").write_bytes(b"keep")
    path = owned_root("link")
    os.rename(path, path.with_name("link_moved"))
    try:
        os.symlink(outside, path, target_is_directory=True)
    except OSError:
        shutil.copytree(path.with_name("link_moved"), path)
        pytest.skip("no symbolic link privilege here")


def test_k_escaped(owned_root, request, tmp_path_factory):
    nested = tmp_path_factory.mktemp("escaped") / "inner"
    nested.mkdir()
    (nested / "bytes.bin").write_bytes(b"e")
    register_owned_root(request.node, nested, tmp_path_factory.getbasetemp())


def test_z_interrupted(owned_root):
    owned_root("interrupted")
    raise KeyboardInterrupt
'''


def test_owned_roots_are_released_only_after_a_passing_test_and_kept_otherwise(tmp_path):
    """The conftest's pass-only release, end to end in a fresh pytest process over a generated module with a byte copy
    of the real tests/conftest.py, under the runner's ``-o tmp_path_retention_policy=failed`` (review R1): a passing
    test's own root is removed after its teardown; a failed, skipped, xfailed, xpassed, setup-error, teardown-error or
    interrupted test keeps its root with its bytes; a replaced, linked or escaped target is refused as a visible
    teardown failure, kept and never followed (an outside sentinel survives); the module-scoped shared root stays live
    for every dependent test and is never registered."""

    import subprocess
    import sys

    from conftest import REPO

    suite, base = tmp_path / "suite", tmp_path / "bt"
    suite.mkdir()
    (suite / "conftest.py").write_bytes((REPO / "tests" / "conftest.py").read_bytes())
    (suite / "test_owned_lifecycle.py").write_text(OWNED_LIFECYCLE, encoding="utf-8")
    path = os.pathsep.join([str(REPO / "src"), *(p for p in sys.path if p)])
    out = subprocess.run([sys.executable, "-B", "-m", "pytest", "-q", "-rA", "-p", "no:cacheprovider",
                          "-o", "tmp_path_retention_policy=failed", f"--basetemp={base}",
                          "test_owned_lifecycle.py"], cwd=suite, capture_output=True, text=True,
                         check=False, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "PYTHONPATH": path})
    text = out.stdout + out.stderr
    assert out.returncode == 2, text                                 # interrupted
    present = sorted(p.name for p in base.iterdir())
    for gone in ("pass0", "pass_shared0"):
        assert gone not in present, text
    for kept in ("fail0", "skip0", "xfail0", "xpass0", "setup_error0", "teardown_error0", "interrupted0",
                 "replaced0", "replaced_moved", "escaped0", "shared0", "outside0"):
        assert kept in present, (kept, present, text)
        assert any(p.is_file() for p in (base / kept).rglob("*")), kept           # its bytes kept
    assert (base / "outside0" / "sentinel.bin").read_bytes() == b"keep"
    assert "replaced0: it is not the directory this test created" in text
    assert f"escaped0{os.sep}inner: it is not directly inside the session basetemp" in text, text
    if "no symbolic link privilege here" not in text:
        assert "link0: it is not the directory this test created" in text
        assert "link_moved" in present and os.path.lexists(base / "link0")
    assert "owned test roots not released, kept" in text
