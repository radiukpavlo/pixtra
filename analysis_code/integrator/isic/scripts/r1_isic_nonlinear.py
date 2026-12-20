"""PH-6 exploratory K43 adaptation, with exact ISIC A.2 fold roles and targets."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd

ROOT = Path("__R1_ISIC2017_PROJECT_HOME__")
EXPORT = "554392175b0086f9091bee7f4f165c125c902777"
TRAIN_RECEIPT = "dadc198a8d340d8bd95ee4ce44b2869596ed6a9bfe1f315e3b1694323b9437d0"
K43 = "5e4710f09dbf68241edf930d2e9ebb2331858b8a34746078fc23b82a325514fb"
K43_OVERLAY = "14313363b1b0ba3a0f8690d76c160c5bbd4fb887a27c1880b5a785af05d7dcbb"
K43_BASE = "b26566bc1497eeff87255ab583a3313f8ae820fd3782c32bcb86ac108fcbe1d4"
CELLS = ("cnxt_grid", "cnxt_gap", "rn50_grid", "rn50_gap")
LABEL = "exploratory adaptation, not the registered comparator"


def pinned(path, expected):
    with path.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != expected:
            raise ValueError("input pin differs: " + path.name)
    return path


def fit_errors(a, y, g, a_held, y_held, ridge, which, is_bool, st, nl, cfg, beta, tr):
    """Reuse the K43 network, loss, scoring and grid selection with ISIC A.2 coordinates."""
    train = y[:, which]
    test = y_held[:, which]
    fitted = ridge.fitted[which]
    observed = np.isfinite(train)
    # The same deterministic grouped splits as the ISIC linear transition.
    inner = tr.inner_folds(g, st["n_inner"], st["inner_salt"])
    scores = np.full((len(cfg.grid), st["n_inner"]), np.nan)
    best = np.full((*scores.shape, len(beta.seeds)), np.nan)

    def predict(net, z):
        return nl.model_space(nl.forward(net.params, z, form=beta.gelu)[0], is_bool)

    for q in range(st["n_inner"]):
        fit, valid = inner != q, inner == q
        prep = tr.fit_latent(a[fit], st["var_frac"], st["cap"])
        target = tr.fit_targets(train[fit], observed[fit], is_bool)
        coord, evaluation = prep.transform(a[fit]), prep.transform(a[valid])
        yy, yv = target.fwd(train[fit]), target.fwd(train[valid])
        enough = observed[fit].sum(axis=0) >= st["min_obs"]
        varying = np.array([len(np.unique(t[m])) > 1 for t, m in zip(train[fit].T, observed[fit].T, strict=True)])
        use = fitted & enough & varying
        om, ov = observed[fit] & use, observed[valid] & use
        scaling = SimpleNamespace(s=target.s, inverse=target.inv)
        if not ov.any():
            continue

        def score(samples, metric):
            return nl._inner_score(samples, train[valid], yv, ov, scaling, g[valid], is_bool, metric, beta)

        def monitor(params):
            return score([nl.model_space(nl.forward(params, evaluation, form=beta.gelu)[0], is_bool)], beta.monitor)

        for i, (lr, wd) in enumerate(cfg.grid):
            predicted = []
            for j, seed in enumerate(beta.seeds):
                net = nl.train_network(coord, yy, om, is_bool, lr=lr, wd=wd, seed=seed,
                                       settings=beta, cfg=cfg, epochs=beta.max_epochs, monitor=monitor)
                if net.failed:
                    predicted.append(np.full(yv.shape, np.nan))
                else:
                    best[i, q, j] = net.best_epoch
                    predicted.append(predict(net, evaluation))
            scores[i, q] = score(predicted, beta.grid_selection_metric)

    selected, _ = nl.select_grid_point(scores)
    if selected < 0:
        return np.full(test.shape, np.nan), False
    lr, wd = cfg.grid[selected]
    coords = ridge.prep.transform(a)
    held_coords = ridge.prep.transform(a_held)
    scaler = SimpleNamespace(s=ridge.tprep.s[which], inverse=lambda p: p * ridge.tprep.s[which] + ridge.tprep.mu[which])
    yy = (train - ridge.tprep.mu[which]) / scaler.s
    errors = []
    for j, seed in enumerate(beta.seeds):
        epochs = nl._refit_epochs(best[selected, :, j], beta.refit_epochs)
        if epochs is None:
            return np.full(test.shape, np.nan), False
        net = nl.train_network(coords, yy, observed & fitted, is_bool, lr=lr, wd=wd, seed=seed,
                               settings=beta, cfg=cfg, epochs=epochs)
        pred = nl.to_original(predict(net, held_coords), scaler, is_bool)
        errors.append(np.abs(pred - test))
    return np.where(fitted, np.mean(errors, axis=0), np.nan), True


def score_arms(errors, base, targets, names, groups, fitted, bs, st, analysis):
    """A.3 group-weighted skill and paired differences on the same eligible pattern targets."""
    rho, draws = {}, {}
    for j, target in enumerate(names):
        selected = np.isfinite(targets[:, j]) & np.isfinite(base[:, j])
        if not fitted[j] or len(np.unique(groups[selected])) < st["min_heldout_groups"]:
            continue
        if any(not np.isfinite(err[selected, j]).all() for err in errors.values()):
            continue
        mean, replicates = bs.pw_mean(np.where(selected, base[:, j], 0.0), selected)
        if not mean > 0:
            continue
        rho[target], draws[target] = {}, {}
        for arm, err in errors.items():
            point, reps = bs.pw_mean(np.where(selected, err[:, j], 0.0), selected)
            rho[target][arm] = 1.0 - point / mean
            draws[target][arm] = 1.0 - np.divide(reps, replicates, out=np.full_like(reps, np.nan), where=replicates > 0)

    families = [[t for t in analysis.FAMILIES[name] if t in rho] for name in st["rho_families"]]
    families = [family for family in families if family]
    empty = {"value": None, "ne": True}
    if len(families) < st["min_families"] or len(rho) < st["min_targets"]:
        return {arm: empty for arm in (*errors, "nonlinear-minus-linear")}
    point = {arm: np.mean([np.mean([rho[t][arm] for t in family]) for family in families]) for arm in errors}
    boot = {arm: np.mean([np.mean([draws[t][arm] for t in family], axis=0) for family in families], axis=0)
            for arm in errors}
    return {**{arm: analysis.interval(point[arm], boot[arm]) for arm in errors},
            "nonlinear-minus-linear": analysis.interval(point["nonlinear"] - point["linear"],
                                                        boot["nonlinear"] - boot["linear"])}


def run(index, run_path, script_pin, amendment):
    cell = CELLS[index]
    code = ROOT / "code" / EXPORT
    receipt = json.loads(pinned(ROOT / "results/train_analysis/ANALYZE_TRAIN_RECEIPT.json", TRAIN_RECEIPT).read_bytes())
    for path, pin in receipt["code_sha256"].items():
        pinned(code / path, pin)
    pinned(code / "src/cxr_audit/transition/nonlinear.py", K43)
    overlay = pinned(code / "configs/v4/nonlinear_comparator.yaml", K43_OVERLAY)
    base = pinned(run_path / "transition_base.yaml", K43_BASE)
    sys.path[:0] = [str(code / "isic"), str(code / "src")]
    from cxr_audit.transition import nonlinear as nl
    from isic2017 import analysis, transition
    from isic2017.common import hash_ids

    cfg = nl.load_config(base, overlay)
    beta = nl.settings_from_mapping(cfg.raw_settings, cfg)
    st = receipt["settings"]
    if cfg.n_inner != st["n_inner"]:
        raise ValueError("K43 and ISIC grouped inner fold counts differ")
    cache = ROOT / "cache"
    pins = receipt["train_inputs"]["members"]
    roles = [f"role_f{k}" for k in range(5)]
    frame = pd.read_parquet(pinned(cache / "train_index.parquet", pins["train_index.parquet"]),
                            columns=["image_id", "group_id", "split", *roles])
    target_frame = pd.read_parquet(pinned(cache / "train_B.parquet", pins["train_B.parquet"]),
                                   columns=["image_id", *analysis.TARGETS])
    if not frame["image_id"].equals(target_frame["image_id"]) or not frame["split"].eq("train").all():
        raise ValueError("not the common ISIC training substrate")
    if hash_ids(frame["image_id"]) != receipt["train_ordered_id_sha256"]:
        raise ValueError("training index pin differs")
    if not (frame[roles].eq("heldout").to_numpy().sum(axis=1) == 1).all():
        raise ValueError("unexpected fold membership")
    b = target_frame[list(analysis.TARGETS)].to_numpy(dtype=np.float64)
    which = np.array([analysis.TIDX[t] for t in analysis.RULE_TARGETS])
    is_bool = analysis.IS_BOOL[which]
    groups = frame["group_id"].astype(str).to_numpy()
    err_n = np.full(b[:, which].shape, np.nan)
    err_r, err_b = err_n.copy(), err_n.copy()
    fitted = np.ones(len(which), dtype=bool)
    folds = receipt["fold_complete_receipts_sha256"][cell]
    if len(folds) != 5:
        raise ValueError("unexpected fold count")
    ok = []
    for fold, pin in enumerate(folds):
        folder = ROOT / "artifacts" / cell / f"fold{fold}"
        record = json.loads(pinned(folder / "stage_complete.json", pin).read_bytes())
        if record["schema"] != "isic2017.stage/1" or record["stage"] != "complete":
            raise ValueError("original fit record differs")
        a = np.load(pinned(folder / "A.npy", record["members"]["A.npy"]), allow_pickle=False, mmap_mode="r")
        rows = np.load(pinned(folder / "rows.npy", record["members"]["rows.npy"]), allow_pickle=False)
        if not np.array_equal(rows, np.arange(len(frame))) or a.shape[0] != len(frame):
            raise ValueError("fold activations are not in train order")
        role = frame[roles[fold]].to_numpy()
        fit, held = role == "fit", role == "heldout"
        linear = analysis.fit_transition(a[fit], b[fit], groups[fit], st)
        n_error, success = fit_errors(a[fit], b[fit], groups[fit], a[held], b[held], linear.ridge,
                                      which, is_bool, st, nl, cfg, beta, transition)
        err_n[held] = n_error
        err_r[held] = np.abs(linear.ridge.predict(a[held])[:, which] - b[held][:, which])
        err_b[held] = np.abs(linear.mean[which] - b[held][:, which])
        fitted &= linear.ridge.fitted[which]
        ok.append(success)
        print("PH-6 fold finished", flush=True)
    bs = analysis.bootstrap(groups, st)
    estimates = score_arms({"linear": err_r, "nonlinear": err_n}, err_b, b[:, which],
                           analysis.RULE_TARGETS, groups, fitted, bs, st, analysis)
    if not all(ok):
        estimates["nonlinear"] = {"value": None, "ne": True}
        estimates["nonlinear-minus-linear"] = {"value": None, "ne": True}
    record = {"schema": "pixtra.r1.isic_nonlinear/1", "label": LABEL, "cell": cell,
              "scope": "ISIC heldout training folds", "training_receipt_sha256": TRAIN_RECEIPT,
              "runner_sha256": script_pin, "amendment_sha256": amendment,
              "fold_receipts_sha256": folds, "fold_selection_succeeded": ok, "estimates": estimates}
    with (run_path / f"{cell}_NONLINEAR.json").open("x", encoding="ascii", newline="\n") as f:
        json.dump(record, f, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    try:
        run(int(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4])
    except Exception as exc:
        print("PH-6 STOP: " + type(exc).__name__, file=sys.stderr)
        sys.exit(1)
    print("PH-6 cell OK")
