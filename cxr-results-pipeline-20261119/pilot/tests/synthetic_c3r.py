"""Synthetic train-only inputs for the C3r rule freeze (no real data): a cohort with patients, outer folds and fold
roles, latent matrices A (full and per fold), B-shaped targets for the v4 predicate candidates, s05-like P_ridge per
fold, core probabilities and calibrations. Used by the C3r tests and the timed synthetic run."""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np

PILOT = Path(__file__).resolve().parents[1]
REPO = PILOT.parent
for p in (str(PILOT), str(PILOT / "steps"), str(REPO / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

TCFG = {"lambda_grid": [0.0, 1e-6, 1e-4, 1e-2, 1e-1, 1.0, 10.0], "n_inner": 4, "min_observed_fit_rows": 10,
        "pca_variance": 0.99, "pca_cap": 128}


def make(n_patients: int = 150, k: int = 48, seed: int = 20261118, extra_target: str = "pilot_only_target"):
    import s16_prelim_rule_freeze as S16

    from cxr_audit.stageio.contract import load_registry

    rng = np.random.default_rng(seed)
    reg = load_registry()
    cand = [f for f in reg.features if f.block in ("A", "B", "C") and f.rule_role.startswith("candidate")
            and f.name not in S16.CENTROIDS]
    targets = [f.name for f in cand] + [extra_target]
    kinds = {f.name: f.kind for f in cand}
    per = rng.integers(1, 3, n_patients)
    patients = np.repeat([f"padchest_gr/P{i:05d}" for i in range(n_patients)], per)
    n = len(patients)
    ids = [f"padchest_gr/I{i:06d}.png" for i in range(n)]
    pat_fold = {p: i % 5 for i, p in enumerate(sorted(set(patients)))}
    outer = np.asarray([pat_fold[p] for p in patients])
    roles = {}
    for f in range(5):
        r = np.where(outer == f, "heldout", "fit").astype(object)
        sel = (outer != f) & (np.asarray([int(hashlib.sha256(p.encode()).hexdigest(), 16) % 10 for p in patients]) == 0)
        r[sel] = "select"
        roles[f] = r
    latent = rng.normal(size=(n, 6))
    def a_matrix(noise):
        return np.column_stack([latent @ rng.normal(size=(6, k)) * 0.5, rng.normal(size=(n, 0))]) + noise * rng.normal(size=(n, k))
    A_full = a_matrix(0.05)
    A_folds = {f: A_full + 0.02 * rng.normal(size=(n, k)) for f in range(5)}
    V = np.full((n, len(targets)), np.nan)
    M = np.zeros((n, len(targets)), dtype=bool)
    for j, t in enumerate(targets):
        s = latent @ rng.normal(size=6)
        kind = kinds.get(t, "fraction")
        if kind == "bool":
            v = (s + 0.3 * rng.normal(size=n) > 0).astype(float)
        elif kind == "count":
            v = np.clip(np.round(1.5 + s), 0, 6)
        else:
            v = 1.0 / (1.0 + np.exp(-s))
        obs = rng.random(n) < 0.85
        V[obs, j], M[obs, j] = v[obs], True
    is_bool = np.asarray([kinds.get(t) == "bool" for t in targets])
    score = latent[:, 0] + 0.5 * latent[:, 1]
    probs = {f: np.column_stack([1.0 / (1.0 + np.exp(-(score + 0.1 * rng.normal(size=n)))), rng.random((n, 2))])
             for f in range(5)}
    t_model = {f: 0.6 for f in range(5)}
    return {"targets": targets, "V": V, "M": M, "is_bool": is_bool, "patients": patients, "ids": ids,
            "outer_fold": outer, "roles": roles, "A_full": A_full, "A_folds": A_folds, "probs": probs,
            "t_model": t_model, "registry": reg}


PILOT_REGISTRY = PILOT / "configs" / "registry_pilot01.yaml"


def make_pilot(n_rows: int = 120, k: int = 16, seed: int = 20261118, n_heads: int = 3):
    """A synthetic train set shaped like the C0 cohort: exactly ``n_rows`` rows, the pilot registry's transition
    candidates as B columns (``<name>__value``, ``<name>__state``), the cohort table (sample_id, patient_id,
    outer_fold, role_f0..4), full and per-fold A, logits and core probabilities. Used by the end-to-end C3r test and
    the timed synthetic run; no real data."""
    import hashlib as _h

    import pandas as pd
    import yaml

    rng = np.random.default_rng(seed)
    reg = yaml.safe_load(PILOT_REGISTRY.read_text(encoding="utf-8"))
    feats = [f for f in reg["features"] if f.get("transition_role") in ("candidate", "candidate_secondary")]
    patients: list[str] = []
    i = 0
    while len(patients) < n_rows:
        patients += [f"padchest_gr/P{i:05d}"] * int(rng.integers(1, 3))
        i += 1
    patients = np.asarray(patients[:n_rows])
    ids = [f"padchest_gr/I{j:06d}.png" for j in range(n_rows)]
    upat = sorted(set(patients))
    pat_fold = {p: j % 5 for j, p in enumerate(upat)}
    outer = np.asarray([pat_fold[p] for p in patients])
    tenth = np.asarray([int(_h.sha256(p.encode()).hexdigest(), 16) % 10 for p in patients])
    roles = {}
    for f in range(5):
        r = np.where(outer == f, "heldout", "fit").astype(object)
        r[(outer != f) & (tenth == 0)] = "select"
        roles[f] = r
    latent = rng.normal(size=(n_rows, 6))
    load = rng.normal(size=(6, k))
    A_full = latent @ load * 0.5 + 0.05 * rng.normal(size=(n_rows, k))
    A_folds = {f: A_full + 0.02 * rng.normal(size=(n_rows, k)) for f in range(5)}
    B = {"sample_id": ids}
    for f in feats:
        s = latent @ rng.normal(size=6)
        if f["dtype"] == "bool":
            v = (s + 0.3 * rng.normal(size=n_rows) > 0).astype(float)
        elif f["dtype"].startswith("int"):
            v = np.clip(np.round(1.5 + s), 0, 6)
        else:
            v = 1.0 / (1.0 + np.exp(-s))
        obs = rng.random(n_rows) < 0.85
        B[f"{f['name']}__value"] = np.where(obs, v, np.nan)
        B[f"{f['name']}__state"] = np.where(obs, "OBSERVED", "MISSING")
    score = latent[:, 0] + 0.5 * latent[:, 1]

    def logits_of(noise):
        return np.column_stack([score + noise * rng.normal(size=n_rows), rng.normal(size=(n_rows, n_heads - 1))])

    logits = {f: logits_of(0.1) for f in range(5)}
    logits["full"] = logits_of(0.05)
    coh = pd.DataFrame({"sample_id": ids, "patient_id": patients, "outer_fold": outer,
                        **{f"role_f{f}": roles[f].astype(str) for f in range(5)}})
    return {"coh": coh, "B": pd.DataFrame(B), "A_full": A_full, "A_folds": A_folds, "logits": logits,
            "probs": {key: 1.0 / (1.0 + np.exp(-lg)) for key, lg in logits.items()}, "ids": ids,
            "patients": patients, "outer_fold": outer, "roles": roles, "registry_path": PILOT_REGISTRY}
