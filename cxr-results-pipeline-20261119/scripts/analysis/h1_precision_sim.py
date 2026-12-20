"""Precision simulation for H1 at the v4 test size (stream 3, 18 October 2026; SPEC §3.3, D12, D28).

H1 is judged by the 95 % patient-cluster percentile-bootstrap lower bound of the family aggregate rho(cnxt_grid) on
the PadChest-GR internal test split (2,000 replicates; SPEC §3.3 and §13.1). For that split this script estimates

  (1) the expected half-width of the 95 % interval of rho;
  (2) the smallest true rho for which P(lower bound > 0.10) >= 0.80 (H1);
  (3) the smallest true rho for which P(lower bound > 0) >= 0.80 ("beats the mean baseline").

Inputs are aggregates the September pilot saved under `pilot/results/pilot01/` (train split, five-fold cross-fitted,
held-out rows only) and the split counts of `configs/source_bindings/padchest_gr.json`. They are read as JSON with this
script's own code; `pilot/` is never imported or edited. No per-row value is read or written: the pilot files hold
aggregates only and every simulated row is synthetic. The output file holds aggregates only.

Model (each assumption is restated in the output under "assumptions"):
- A test row is a localized core-positive study with probability pi, otherwise not. The four area targets (union and
  three band fractions) are 0 on the other rows (the zero-inflation: 93 % of pilot rows); the two centroids are
  observed only on positive rows.
- Two-part error model per target, calibrated by least squares to the pilot's aggregates, including each target's
  bootstrap standard error: on zero rows the ridge prediction is N(mu0, sigma0^2) and the mean baseline errs by its
  constant training mean m; on positive rows the truth b follows a gamma law (area targets) or a normal / symmetric
  two-normal law (centroids) matched to the pilot mean, SD and baseline MAE, and the ridge prediction is
  a + beta * b + (sigma + kappa * |b - m|) * eta (heteroscedastic noise).
- The targets of one row are joined by a Gaussian copula with two loadings (omega_area, omega_cent), chosen so that
  the delta-method standard errors of the bands family, the centroid family and the aggregate match the pilot's
  bootstrap standard errors (interval width / 3.92).
- Transfer to v4: the ridge absolute errors are multiplied by lambda (A: on every row; B: on positive rows and
  centroids only; C: on zero rows only, centroids unchanged); lambda is solved so that the population aggregate equals
  the assumed true rho. The mean baseline does not change.

Usage (CPU only, inside the project container, GPU hidden; deterministic for a fixed seed and library versions):

    python scripts/analysis/h1_precision_sim.py --out protocol/qualification/h1_precision_sim_20261018.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import scipy
from scipy import optimize, special, stats

ROOT = Path(__file__).resolve().parents[2]
PILOT = ROOT / "pilot" / "results" / "pilot01"
BINDING = ROOT / "configs" / "source_bindings" / "padchest_gr.json"

UNION, TOP, MID, BOT = ("box_union_fraction", "box_band_top_fraction", "box_band_middle_fraction",
                        "box_band_bottom_fraction")
CX, CY = "box_centroid_x", "box_centroid_y"
AREA = (UNION, TOP, MID, BOT)
CENT = (CX, CY)
TARGETS = AREA + CENT
FAMILIES = {"union_area": (UNION,), "centroid": CENT, "bands": (TOP, MID, BOT)}
AGGREGATIONS = {"three_families": ("union_area", "centroid", "bands"), "two_families": ("union_area", "bands")}
Z975, Z80 = float(stats.norm.ppf(0.975)), float(stats.norm.ppf(0.80))
Z995 = float(stats.norm.ppf(0.995))
OMEGA_GRID = np.round(np.arange(0.0, 0.951, 0.05), 2)
RHO_GRID = np.round(np.arange(-0.10, 0.4001, 0.01), 2)
TRANSFER = {
    "A_uniform": "every ridge absolute error multiplied by lambda",
    "B_positives_first": "ridge errors on positive rows (area targets) and on the centroids multiplied by lambda; "
                         "zero-row errors unchanged",
    "C_zeros_first": "ridge errors on zero rows (area targets) multiplied by lambda; positive-row area errors and the "
                     "centroids unchanged (conservative: the high-variance part keeps its pilot size)",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def folded_mean(mu, s):
    """E|X| for X ~ N(mu, s^2)."""
    mu = np.asarray(mu, dtype=float)
    return s * math.sqrt(2.0 / math.pi) * np.exp(-0.5 * (mu / s) ** 2) + mu * (1.0 - 2.0 * special.ndtr(-mu / s))


def family_weights(aggregation: str) -> np.ndarray:
    fams = AGGREGATIONS[aggregation]
    w = np.zeros(len(TARGETS))
    for f in fams:
        for t in FAMILIES[f]:
            w[TARGETS.index(t)] = 1.0 / (len(fams) * len(FAMILIES[f]))
    return w


# ----------------------------------------------------------------------------------------------------------- inputs
def load_inputs() -> dict:
    tm = json.loads((PILOT / "transition_metrics.json").read_text(encoding="utf-8"))
    cs = json.loads((PILOT / "cohort_summary.json").read_text(encoding="utf-8"))
    rc = json.loads((PILOT / "review_controls.json").read_text(encoding="utf-8"))
    bd = json.loads(BINDING.read_text(encoding="utf-8"))
    per = {f["feature"]: f for f in tm["per_feature"] if f["feature"] in TARGETS}
    feats = {f["feature"]: f for f in cs["features"] if f["feature"] in TARGETS}
    pos = rc["extent_positive_only"]
    out = {"targets": {}}
    for t in TARGETS:
        f, c = per[t], feats[t]
        d = {k: f[k] for k in ("n_obs", "n_patients", "mae_ridge", "mae_mean", "rmse_ridge", "rmse_mean", "bias_ridge",
                               "pearson", "rho_ridge_vs_mean", "rho_ci")}
        d.update(mean=c["mean"], sd=c["sd"])
        if t in AREA:
            p = pos[t]
            d.update(n_pos=pos["n_images"], n_pos_patients=pos["n_patients"], mae_ridge_pos=p["mae_ridge"]["mae"],
                     mae_mean_pos=p["mae_mean"]["mae"], mean_pos=p["mae_zero"]["mae"],
                     spearman_pos=p["spearman_ridge"]["rho"])
        out["targets"][t] = d
    out["families"] = {k: {"rho": v["rho"], "ci": v["ci"]} for k, v in tm["primary"]["families"].items()}
    out["aggregate"] = {"rho": tm["primary"]["rho"], "ci": tm["primary"]["rho_ci"], "valid_reps": tm["primary"]["valid_reps"]}
    out["train"] = {"studies": cs["n_train_studies"], "patients": cs["n_train_patients"]}
    out["test_studies"] = bd["observed_structure"]["counts"]["studies_per_split"]["test"]
    out["validation_studies"] = bd["observed_structure"]["counts"]["studies_per_split"]["validation"]
    out["sha256"] = {str(p.relative_to(ROOT)).replace("\\", "/"): sha256(p) for p in
                     (PILOT / "transition_metrics.json", PILOT / "cohort_summary.json", PILOT / "review_controls.json",
                      BINDING)}
    return out


# ------------------------------------------------------------------------------------------------------ calibration
def calibrate_area(d: dict, u_grid: np.ndarray, u_s: np.ndarray, z_s: np.ndarray) -> dict:
    """Two-part model of one zero-inflated area target, fitted to seven pilot aggregates (six parameters)."""
    n, npos = d["n_obs"], d["n_pos"]
    nz = n - npos
    pi = npos / n
    m = (n * d["mae_mean"] - npos * d["mae_mean_pos"]) / nz            # zero-row baseline error = training mean
    rz = (n * d["mae_ridge"] - npos * d["mae_ridge_pos"]) / nz         # zero-row ridge MAE
    mu_p = d["mean_pos"]                                               # mean truth on positive rows
    ex2_pos = (d["sd"] ** 2 + d["mean"] ** 2) * n / npos
    var_p = max(ex2_pos - mu_p ** 2, 1e-12)
    k, scale = mu_p ** 2 / var_p, var_p / mu_p
    bq = stats.gamma.ppf(u_grid, k, scale=scale)
    bs = stats.gamma.ppf(u_s, k, scale=scale)
    rank_b = stats.rankdata(bs)
    em = np.abs(bq - m)
    mp = float(em.mean())
    eb, eb2 = bq.mean(), (bq ** 2).mean()
    se_pilot = (d["rho_ci"][1] - d["rho_ci"][0]) / (2 * Z975)

    def model(th):
        mu0, ls0, a, beta, ls, lk = th
        s0, s, kap = math.exp(ls0), math.exp(ls), math.exp(lk)
        mu_b = a + (beta - 1.0) * bq
        s_b = s + kap * em
        fm = folded_mean(mu_b, s_b)
        rz_m, rp_m = float(folded_mean(mu0, s0)), float(fm.mean())
        big_r, big_m = (1 - pi) * rz_m + pi * rp_m, (1 - pi) * m + pi * mp
        r = big_r / big_m
        e_z = (mu0 ** 2 + s0 ** 2) - 2 * r * m * rz_m + r ** 2 * m ** 2
        e_p = float(((mu_b ** 2 + s_b ** 2) - 2 * r * em * fm + r ** 2 * em ** 2).mean())
        se = math.sqrt((1 - pi) * e_z + pi * e_p) / (big_m * math.sqrt(n))
        bias = (1 - pi) * mu0 + pi * float(mu_b.mean())
        msq_pos = float((mu_b ** 2 + s_b ** 2).mean())
        rmse = math.sqrt((1 - pi) * (mu0 ** 2 + s0 ** 2) + pi * msq_pos)
        e_b, e_b2 = pi * eb, pi * eb2
        e_p1 = (1 - pi) * mu0 + pi * (a + beta * eb)
        e_p2 = (1 - pi) * (mu0 ** 2 + s0 ** 2) + pi * (float(((a + beta * bq) ** 2).mean()) + float((s_b ** 2).mean()))
        e_pb = pi * (a * eb + beta * eb2)
        pear = (e_pb - e_p1 * e_b) / math.sqrt(max((e_p2 - e_p1 ** 2) * (e_b2 - e_b ** 2), 1e-30))
        spear = float(np.corrcoef(stats.rankdata(beta * bs + (s + kap * np.abs(bs - m)) * z_s), rank_b)[0, 1])
        return rz_m, rp_m, bias, rmse, pear, spear, se

    names = ("ridge_mae_zero_rows", "ridge_mae_positive_rows", "ridge_bias", "ridge_rmse", "pearson_all_rows",
             "spearman_positive_rows", "rho_bootstrap_se")
    obs = (rz, d["mae_ridge_pos"], d["bias_ridge"], d["rmse_ridge"], d["pearson"], d["spearman_pos"], se_pilot)
    scl = (rz, d["mae_ridge_pos"], d["mae_ridge"], d["rmse_ridge"], 1.0, 1.0, se_pilot)
    wts = (3.0, 3.0, 1.0, 1.0, 1.0, 1.0, 3.0)

    def resid(th):
        return [w * (mv - ov) / sc for mv, ov, sc, w in zip(model(th), obs, scl, wts, strict=True)]

    best = None
    for beta0 in (0.2, 0.5, 0.8):
        for f0 in (0.3, 0.8):
            for k0 in (0.05, 0.5):
                x0 = [0.5 * rz, math.log(f0 * rz), 0.3 * mu_p * (1 - beta0), beta0,
                      math.log(0.3 * d["mae_ridge_pos"]), math.log(k0)]
                r = optimize.least_squares(resid, x0, method="trf", x_scale="jac", max_nfev=4000)
                if best is None or r.cost < best.cost:
                    best = r
    mu0, ls0, a, beta, ls, lk = (float(v) for v in best.x)
    fit = dict(zip(names, model(best.x), strict=True))
    tgt = dict(zip(names, obs, strict=True))
    rp_m = fit["ridge_mae_positive_rows"]
    rho_model = 1.0 - ((1 - pi) * fit["ridge_mae_zero_rows"] + pi * rp_m) / ((1 - pi) * m + pi * mp)
    # implied within-target correlation of the ridge and mean-baseline absolute errors on positive rows
    e_r = np.abs(a + (beta - 1.0) * bs + (math.exp(ls) + math.exp(lk) * np.abs(bs - m)) * z_s)
    return {"kind": "area", "m": m, "mu_p": mu_p, "sd_p": math.sqrt(var_p), "gamma_shape": k, "gamma_scale": scale,
                "mu0": mu0, "sigma0": math.exp(ls0), "a": a, "beta": beta, "sigma": math.exp(ls), "kappa": math.exp(lk), "pi_pilot": pi,
                "R_zero": fit["ridge_mae_zero_rows"], "R_pos": rp_m, "M_pos": mp, "fit_model": fit, "fit_target": tgt,
                "fit_cost": float(best.cost), "baseline_mae_pos_model": mp, "baseline_mae_pos_pilot": d["mae_mean_pos"],
                "rho_model_pilot_pi": rho_model, "rho_pilot": d["rho_ridge_vs_mean"],
                "corr_err_ridge_mean_pos": float(np.corrcoef(e_r, np.abs(bs - m))[0, 1])}


def calibrate_cent(d: dict, z_grid: np.ndarray, z_s: np.ndarray, sgn_s: np.ndarray) -> dict:
    """Model of one centroid target (positive rows only), fitted to five pilot aggregates (four parameters)."""
    mean, sd, mae_m, n = d["mean"], d["sd"], d["mae_mean"], d["n_obs"]
    lo = sd * math.sqrt(2.0 / math.pi)
    if mae_m <= lo:
        delta = 0.0
    else:
        hi_t = min(mae_m, 0.999 * sd)
        delta = optimize.brentq(lambda x: float(folded_mean(x, math.sqrt(sd ** 2 - x ** 2))) - hi_t, 0.0, 0.999 * sd)
    sw = math.sqrt(sd ** 2 - delta ** 2)
    bq = np.concatenate([mean - delta + sw * z_grid, mean + delta + sw * z_grid])
    bs = mean + sgn_s * delta + sw * z_s[:, 0]
    eta_s = z_s[:, 1]
    m = mean
    em = np.abs(bq - m)
    mm = float(em.mean())
    se_pilot = (d["rho_ci"][1] - d["rho_ci"][0]) / (2 * Z975)

    def model(th):
        a, beta, ls, lk = th
        s, kap = math.exp(ls), math.exp(lk)
        mu_b = a + (beta - 1.0) * bq
        s_b = s + kap * em
        fm = folded_mean(mu_b, s_b)
        mae = float(fm.mean())
        r = mae / mm
        se = math.sqrt(float(((mu_b ** 2 + s_b ** 2) - 2 * r * em * fm + r ** 2 * em ** 2).mean())) / (mm * math.sqrt(n))
        bias = float(mu_b.mean())
        rmse = math.sqrt(float((mu_b ** 2 + s_b ** 2).mean()))
        pear = beta * sd / math.sqrt(beta ** 2 * sd ** 2 + float((s_b ** 2).mean()))
        return mae, bias, rmse, pear, se

    names = ("ridge_mae", "ridge_bias", "ridge_rmse", "pearson", "rho_bootstrap_se")
    obs = (d["mae_ridge"], d["bias_ridge"], d["rmse_ridge"], d["pearson"], se_pilot)
    scl = (d["mae_ridge"], d["mae_ridge"], d["rmse_ridge"], 1.0, se_pilot)
    wts = (3.0, 1.0, 1.0, 1.0, 3.0)

    def resid(th):
        return [w * (mv - ov) / sc for mv, ov, sc, w in zip(model(th), obs, scl, wts, strict=True)]

    best = None
    for beta0 in (0.05, 0.3, 0.6):
        for k0 in (0.05, 0.5):
            x0 = [(1 - beta0) * mean, beta0, math.log(0.5 * d["rmse_ridge"]), math.log(k0)]
            r = optimize.least_squares(resid, x0, method="trf", x_scale="jac", max_nfev=4000)
            if best is None or r.cost < best.cost:
                best = r
    a, beta, ls, lk = (float(v) for v in best.x)
    fit = dict(zip(names, model(best.x), strict=True))
    tgt = dict(zip(names, obs, strict=True))
    e_r = np.abs(a + (beta - 1.0) * bs + (math.exp(ls) + math.exp(lk) * np.abs(bs - m)) * eta_s)
    return {"kind": "centroid", "m": m, "sd": sd, "mixture_delta": delta, "mixture_sd": sw, "a": a, "beta": beta, "sigma": math.exp(ls),
                "kappa": math.exp(lk), "R_pos": fit["ridge_mae"], "M_pos": mm, "fit_model": fit, "fit_target": tgt,
                "fit_cost": float(best.cost), "baseline_mae_model": mm, "baseline_mae_pilot": mae_m,
                "rho_model": 1.0 - fit["ridge_mae"] / mm, "rho_pilot": d["rho_ridge_vs_mean"],
                "corr_err_ridge_mean_pos": float(np.corrcoef(e_r, np.abs(bs - m))[0, 1])}


# ---------------------------------------------------------------------------------------------- synthetic rows
def draw_base(rng: np.random.Generator, n: int) -> dict:
    return {"uz": rng.random(n), "f1": rng.standard_normal(n), "f2": rng.standard_normal(n),
            "g": rng.standard_normal((n, 4)), "h": rng.standard_normal((n, 4)), "k": rng.standard_normal((n, 2)),
            "zc": rng.standard_normal((n, 2)), "sc": rng.random((n, 2))}


def rows_from_draws(dr: dict, cal: dict, pi: float, om_a: float, om_c: float) -> dict:
    """Per-row observation flags and absolute errors split by part (zero rows / positive rows)."""
    n = dr["uz"].shape[0]
    z = dr["uz"] < pi
    obs = np.zeros((n, 6), dtype=bool)
    e_m = np.zeros((n, 6))
    e_rz = np.zeros((n, 6))
    e_rp = np.zeros((n, 6))
    sa, sb = math.sqrt(om_a), math.sqrt(1.0 - om_a)
    ca, cb = math.sqrt(om_c), math.sqrt(1.0 - om_c)
    for j, t in enumerate(AREA):
        c = cal[t]
        obs[:, j] = True
        v = sa * dr["f2"] + sb * dr["h"][:, j]
        e_rz[~z, j] = np.abs(c["mu0"] + c["sigma0"] * v[~z])
        e_m[~z, j] = c["m"]
        if z.any():
            u = sa * dr["f1"][z] + sb * dr["g"][z, j]
            b = stats.gamma.ppf(np.clip(special.ndtr(u), 1e-12, 1 - 1e-12), c["gamma_shape"], scale=c["gamma_scale"])
            sd_b = c["sigma"] + c["kappa"] * np.abs(b - c["m"])
            e_rp[z, j] = np.abs(c["a"] + (c["beta"] - 1.0) * b + sd_b * v[z])
            e_m[z, j] = np.abs(b - c["m"])
    for i, t in enumerate(CENT):
        j = 4 + i
        c = cal[t]
        obs[:, j] = z
        if z.any():
            sgn = np.where(dr["sc"][z, i] < 0.5, -1.0, 1.0)
            b = c["m"] + sgn * c["mixture_delta"] + c["mixture_sd"] * dr["zc"][z, i]
            noise = ca * dr["f2"][z] + cb * dr["k"][z, i]
            sd_b = c["sigma"] + c["kappa"] * np.abs(b - c["m"])
            e_rp[z, j] = np.abs(c["a"] + (c["beta"] - 1.0) * b + sd_b * noise)
            e_m[z, j] = np.abs(b - c["m"])
    return {"z": z, "obs": obs, "e_m": e_m, "e_rz": e_rz, "e_rp": e_rp}


def copy_doubles(dr: dict, first: np.ndarray, second: np.ndarray) -> dict:
    out = {}
    for key, arr in dr.items():
        a = arr.copy()
        a[second] = arr[first]
        out[key] = a
    return out


def decorrelate(rows: dict, rng: np.random.Generator, cal: dict, pi: float, om_a: float, om_c: float) -> dict:
    """Independence bound: give each positive row the ridge errors (all six targets) of a random positive row of an
    independent synthetic set with the same law, so the ridge and mean-baseline errors are independent on positive
    rows. A permutation within the same set would leave the totals, and hence the sampling distribution, unchanged."""
    n = rows["z"].shape[0]
    other = rows_from_draws(draw_base(rng, n), cal, pi, om_a, om_c)
    idx, idx2 = np.flatnonzero(rows["z"]), np.flatnonzero(other["z"])
    out = dict(rows)
    e_rp = rows["e_rp"].copy()
    e_rp[idx] = other["e_rp"][rng.choice(idx2, size=idx.size)]
    out["e_rp"] = e_rp
    return out


# ------------------------------------------------------------------------------------- population and transfer
def population_terms(cal: dict, pi: float) -> dict:
    """Per-target population MAE pieces at prevalence pi (each part's ridge MAE scales linearly with its lambda)."""
    terms = {}
    for t in AREA:
        c = cal[t]
        mae_m = (1 - pi) * c["m"] + pi * c["M_pos"]
        terms[t] = {"zero": (1 - pi) * c["R_zero"] / mae_m, "pos": pi * c["R_pos"] / mae_m}
    for t in CENT:
        c = cal[t]
        terms[t] = {"zero": 0.0, "pos": c["R_pos"] / c["M_pos"]}
    return terms


def lambda_map(terms: dict, w: np.ndarray, model: str, rho_star: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
    """Return per-target (lambda_zero, lambda_pos) arrays of shape (G, 6) for each assumed true rho."""
    zero = np.array([terms[t]["zero"] for t in TARGETS])
    pos = np.array([terms[t]["pos"] for t in TARGETS])
    if model == "A_uniform":
        a0, a1 = 0.0, float(w @ (zero + pos))
        sz, sp = np.ones(6), np.ones(6)
    elif model == "B_positives_first":
        a0, a1 = float(w @ zero), float(w @ pos)
        sz, sp = np.zeros(6), np.ones(6)
    elif model == "C_zeros_first":
        a0, a1 = float(w @ pos), float(w @ zero)
        sz, sp = np.ones(6), np.zeros(6)
    else:
        raise ValueError(model)
    lam = (1.0 - rho_star - a0) / a1
    lam_z = np.where(sz[None, :] > 0, lam[:, None], 1.0)
    lam_p = np.where(sp[None, :] > 0, lam[:, None], 1.0)
    info = {"alpha0": a0, "alpha1": a1, "rho_at_lambda_1": 1.0 - a0 - a1, "rho_max_at_lambda_0": 1.0 - a0}
    return lam_z, lam_p, info | {"lambda": lam}


# --------------------------------------------------------------------------------------------- estimation
def patient_matrix(rows: dict, pid: np.ndarray, n_pat: int) -> np.ndarray:
    """Columns: [I*mean e_m (6), I*mean e_rz (6), I*mean e_rp (6), I (6)] per patient (patient-weighted MAE)."""
    x = np.zeros((n_pat, 24))
    for j in range(6):
        o = np.bincount(pid, weights=rows["obs"][:, j].astype(float), minlength=n_pat)
        has = o > 0
        safe = np.where(has, o, 1.0)
        for blk, key in enumerate(("e_m", "e_rz", "e_rp")):
            s = np.bincount(pid, weights=rows[key][:, j] * rows["obs"][:, j], minlength=n_pat)
            x[:, blk * 6 + j] = np.where(has, s / safe, 0.0)
        x[:, 18 + j] = has
    return x


def rho_from_sums(s: np.ndarray, lam_z: np.ndarray, lam_p: np.ndarray, w: np.ndarray) -> np.ndarray:
    """s: (..., 24) weighted sums; returns the aggregate rho for every lambda row, shape (G, ...)."""
    sm, srz, srp, si = s[..., 0:6], s[..., 6:12], s[..., 12:18], s[..., 18:24]
    est = (si > 0) & (sm > 0)
    shp = (lam_z.shape[0],) + (1,) * (s.ndim - 1) + (6,)
    num = lam_z.reshape(shp) * srz[None] + lam_p.reshape(shp) * srp[None]
    with np.errstate(divide="ignore", invalid="ignore"):
        rj = 1.0 - num / sm[None]
    if est.all():
        return rj @ w
    # general path: family means over estimable targets, then the mean over estimable families (SPEC §3.3)
    rj = np.where(est[None], rj, np.nan)
    fam_vals = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for ts in FAMILIES.values():
            idx = [TARGETS.index(t) for t in ts if w[TARGETS.index(t)] > 0]
            if idx:
                fam_vals.append(np.nanmean(rj[..., idx], axis=-1))
        fv = np.stack(fam_vals, axis=-1)
        agg = np.nanmean(fv, axis=-1)
    n_fam = np.isfinite(fv).sum(axis=-1)
    n_tgt = np.isfinite(np.where(w > 0, rj, np.nan)).sum(axis=-1)
    return np.where((n_fam >= 2) & (n_tgt >= 2), agg, np.nan)


def calibrate_omega(cal: dict, pilot: dict, rng: np.random.Generator, n_cal: int) -> dict:
    pi = cal[UNION]["pi_pilot"]
    n_p = pilot["targets"][UNION]["n_obs"]
    dr = draw_base(rng, n_cal)
    z = dr["uz"] < pi
    se_pilot = {k: (v["ci"][1] - v["ci"][0]) / (2 * Z975) for k, v in pilot["families"].items()}
    se_pilot["aggregate"] = (pilot["aggregate"]["ci"][1] - pilot["aggregate"]["ci"][0]) / (2 * Z975)
    psi_area, psi_cent = {}, {}
    for om in OMEGA_GRID:
        r = rows_from_draws(dr, cal, pi, float(om), float(om))
        e_r = r["e_rz"] + r["e_rp"]
        ps = np.zeros((n_cal, 6))
        for j, t in enumerate(TARGETS):
            o = r["obs"][:, j]
            mm, rr = r["e_m"][o, j].mean(), e_r[o, j].mean()
            share = o.mean()
            ps[:, j] = -np.where(o, e_r[:, j] - (rr / mm) * r["e_m"][:, j], 0.0) / (share * mm)
        psi_area[float(om)] = ps[:, :4]
        psi_cent[float(om)] = ps[:, 4:]
    best, table = None, []
    for oa in OMEGA_GRID:
        pa = psi_area[float(oa)]
        u_f, b_f = pa[:, 0], pa[:, 1:4].mean(axis=1)
        for oc in OMEGA_GRID:
            c_f = psi_cent[float(oc)].mean(axis=1)
            se = {"union_area": u_f.std() / math.sqrt(n_p), "bands": b_f.std() / math.sqrt(n_p),
                  "centroid": c_f.std() / math.sqrt(n_p), "aggregate": ((u_f + b_f + c_f) / 3).std() / math.sqrt(n_p)}
            loss = sum(math.log(se[k] / se_pilot[k]) ** 2 for k in ("bands", "centroid", "aggregate"))
            table.append((float(oa), float(oc), loss))
            if best is None or loss < best[2]:
                best = (float(oa), float(oc), loss, se)
    oa, oc, loss, se = best
    per_target_se = {}
    pa, pc = psi_area[oa], psi_cent[oc]
    for j, t in enumerate(TARGETS):
        col = pa[:, j] if j < 4 else pc[:, j - 4]
        lo, hi = pilot["targets"][t]["rho_ci"]
        per_target_se[t] = {"model_delta": float(col.std() / math.sqrt(n_p)), "pilot": (hi - lo) / (2 * Z975)}
    return {"omega_area": oa, "omega_cent": oc, "loss": loss, "n_rows": n_cal, "positives": int(z.sum()),
            "se_model_delta": se, "se_pilot": se_pilot, "per_target_se": per_target_se,
            "loss_surface_min_max": [min(x[2] for x in table), max(x[2] for x in table)]}


def validate_pilot_size(cal, pilot, om_a, om_c, rng, reps, decor: bool = False) -> dict:
    """Monte Carlo sampling SD of the estimates at the pilot size (i.i.d. rows, no clustering), lambda = 1."""
    pi = cal[UNION]["pi_pilot"]
    n = pilot["targets"][UNION]["n_obs"]
    lam1 = np.ones((1, 6))
    res = {k: [] for k in (*TARGETS, *FAMILIES, "aggregate")}
    w3 = family_weights("three_families")
    for _ in range(reps):
        r = rows_from_draws(draw_base(rng, n), cal, pi, om_a, om_c)
        if decor:
            r = decorrelate(r, rng, cal, pi, om_a, om_c)
        x = patient_matrix(r, np.arange(n), n)
        s = x.sum(axis=0)
        sm, srz, srp = s[0:6], s[6:12], s[12:18]
        rj = 1.0 - (srz + srp) / sm
        for j, t in enumerate(TARGETS):
            res[t].append(rj[j])
        for f, ts in FAMILIES.items():
            res[f].append(np.mean([rj[TARGETS.index(t)] for t in ts]))
        res["aggregate"].append(float(rho_from_sums(s, lam1, lam1, w3)[0]))
    out = {}
    for k, v in res.items():
        v = np.asarray(v)
        if k in TARGETS:
            lo, hi = pilot["targets"][k]["rho_ci"]
            pt = pilot["targets"][k]["rho_ridge_vs_mean"]
        elif k in FAMILIES:
            lo, hi = pilot["families"][k]["ci"]
            pt = pilot["families"][k]["rho"]
        else:
            lo, hi = pilot["aggregate"]["ci"]
            pt = pilot["aggregate"]["rho"]
        out[k] = {"model_mean": float(v.mean()), "model_sd": float(v.std(ddof=1)), "pilot_point": pt,
                  "pilot_se_from_ci": (hi - lo) / (2 * Z975), "pilot_ci": [lo, hi]}
    return out


def wilson(k: int, n: int) -> list[float]:
    if n == 0:
        return [float("nan"), float("nan")]
    p = k / n
    den = 1 + Z975 ** 2 / n
    c = (p + Z975 ** 2 / (2 * n)) / den
    h = Z975 * math.sqrt(p * (1 - p) / n + Z975 ** 2 / (4 * n * n)) / den
    return [c - h, c + h]


def threshold(rho: np.ndarray, power: np.ndarray, target: float = 0.80) -> float | None:
    """Smallest rho on the grid from which power stays >= target, linearly interpolated with the point below."""
    ok = power >= target
    if not ok.any() or not ok[-1]:
        return None
    i = len(ok) - 1
    while i > 0 and ok[i - 1]:
        i -= 1
    if i == 0:
        return float(rho[0])
    p0, p1 = power[i - 1], power[i]
    return float(rho[i - 1] + (target - p0) / (p1 - p0) * (rho[i] - rho[i - 1]))


# ----------------------------------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--replicates", type=int, default=2000)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261018)
    ap.add_argument("--validation-reps", type=int, default=1000)
    ap.add_argument("--n-cal", type=int, default=400_000)
    args = ap.parse_args()
    t_start = time.time()
    pilot = load_inputs()
    ss = np.random.SeedSequence(args.seed)
    s_grid, s_cal, s_val, s_main = ss.spawn(4)

    # calibration of the marginal two-part models
    q = 100_001
    u_grid = (np.arange(q) + 0.5) / q
    z_grid = stats.norm.ppf(u_grid)
    rg = np.random.default_rng(s_grid)
    u_s, z_s = rg.random(20_000), rg.standard_normal(20_000)
    zc_s, sg_s = rg.standard_normal((20_000, 2)), np.where(rg.random(20_000) < 0.5, -1.0, 1.0)
    cal = {}
    for t in AREA:
        cal[t] = calibrate_area(pilot["targets"][t], u_grid, u_s, z_s)
    for t in CENT:
        cal[t] = calibrate_cent(pilot["targets"][t], z_grid, zc_s, sg_s)
    pi0 = cal[UNION]["pi_pilot"]
    print(f"calibrated marginals in {time.time() - t_start:.1f} s", flush=True)

    omega = calibrate_omega(cal, pilot, np.random.default_rng(s_cal), args.n_cal)
    om_a, om_c = omega["omega_area"], omega["omega_cent"]
    print(f"omega_area={om_a} omega_cent={om_c} loss={omega['loss']:.4f}", flush=True)
    rng_val = np.random.default_rng(s_val)
    validation = validate_pilot_size(cal, pilot, om_a, om_c, rng_val, args.validation_reps)
    validation_indep = validate_pilot_size(cal, pilot, om_a, om_c, rng_val, max(50, args.validation_reps // 5),
                                           decor=True)
    print(f"pilot-size validation done at {time.time() - t_start:.1f} s", flush=True)

    # v4 test design: exact study count; patient clustering from the train ratio
    n_st = pilot["test_studies"]
    n_pat = round(n_st * pilot["train"]["patients"] / pilot["train"]["studies"])
    n_dbl = n_st - n_pat
    pid = np.concatenate([np.arange(n_pat - n_dbl), np.repeat(np.arange(n_pat - n_dbl, n_pat), 2)])
    second = np.flatnonzero(np.r_[False, pid[1:] == pid[:-1]])
    first = second - 1

    variants = {
        "base": {"pi": pi0, "omega": (om_a, om_c), "icc": 0.0, "decor": False},
        "prevalence_0.05": {"pi": 0.05, "omega": (om_a, om_c), "icc": 0.0, "decor": False},
        "prevalence_0.09": {"pi": 0.09, "omega": (om_a, om_c), "icc": 0.0, "decor": False},
        "icc_1": {"pi": pi0, "omega": (om_a, om_c), "icc": 1.0, "decor": False},
        "error_independence": {"pi": pi0, "omega": (om_a, om_c), "icc": 0.0, "decor": True},
        "omega_0": {"pi": pi0, "omega": (0.0, 0.0), "icc": 0.0, "decor": False},
        "omega_0.9": {"pi": pi0, "omega": (0.9, 0.9), "icc": 0.0, "decor": False},
    }
    conditions = []
    for vname, v in variants.items():
        terms = population_terms(cal, v["pi"])
        for agg in (AGGREGATIONS if vname == "base" else ("three_families",)):
            w = family_weights(agg)
            for model in TRANSFER:
                lz, lp, info = lambda_map(terms, w, model, RHO_GRID)
                feasible = info["lambda"] >= 0
                conditions.append({"variant": vname, "aggregation": agg, "model": model, "w": w, "lz": lz[feasible],
                                   "lp": lp[feasible], "rho": RHO_GRID[feasible], "info": info,
                                   "rho_hat": [], "lb99": [], "lb": [], "ub": [], "valid": []})
    rep_seeds = s_main.spawn(args.replicates)
    b = args.boot
    for r_i, sd in enumerate(rep_seeds):
        rng = np.random.default_rng(sd)
        idx = rng.integers(0, n_pat, size=(b, n_pat))
        wmat = np.bincount((idx + (np.arange(b) * n_pat)[:, None]).ravel(), minlength=b * n_pat)
        wmat = wmat.reshape(b, n_pat).astype(float)
        base_draws = draw_base(rng, n_st)
        perm_rng = np.random.default_rng(rng.integers(0, 2 ** 63))
        sums = {}
        for vname, v in variants.items():
            dr = copy_doubles(base_draws, first, second) if v["icc"] == 1.0 else base_draws
            rows = rows_from_draws(dr, cal, v["pi"], *v["omega"])
            if v["decor"]:
                rows = decorrelate(rows, perm_rng, cal, v["pi"], *v["omega"])
            x = patient_matrix(rows, pid, n_pat)
            sums[vname] = (x.sum(axis=0), wmat @ x)
        for c in conditions:
            s0, sb = sums[c["variant"]]
            pt = rho_from_sums(s0, c["lz"], c["lp"], c["w"])           # (G,)
            bt = rho_from_sums(sb, c["lz"], c["lp"], c["w"])           # (G, B)
            valid_share = np.isfinite(bt).mean(axis=1)
            ok = (valid_share >= 0.95) & np.isfinite(pt)
            if np.isfinite(bt).all():
                lb99, lb, ub = np.quantile(bt, [0.005, 0.025, 0.975], axis=1)
            else:
                lb99, lb, ub = np.nanquantile(bt, [0.005, 0.025, 0.975], axis=1)
            c["rho_hat"].append(pt)
            c["lb99"].append(np.where(ok, lb99, np.nan))
            c["lb"].append(np.where(ok, lb, np.nan))
            c["ub"].append(np.where(ok, ub, np.nan))
            c["valid"].append(ok)
        if (r_i + 1) % 100 == 0:
            print(f"replicate {r_i + 1}/{args.replicates} at {time.time() - t_start:.0f} s", flush=True)

    results = []
    for c in conditions:
        rh, lb99, lb, ub, ok = (np.asarray(c[k]) for k in ("rho_hat", "lb99", "lb", "ub", "valid"))
        nv = ok.sum(axis=0)
        hw = (ub - lb) / 2
        p10 = np.nansum(lb > 0.10, axis=0)
        p0 = np.nansum(lb > 0.0, axis=0)
        p0_99 = np.nansum(lb99 > 0.0, axis=0)
        rows = []
        for g, rs in enumerate(c["rho"]):
            rows.append({"rho_true": float(rs), "lambda": float(c["info"]["lambda"][RHO_GRID.tolist().index(rs)]),
                         "n_valid": int(nv[g]), "rho_hat_mean": float(np.nanmean(rh[:, g])),
                         "rho_hat_sd": float(np.nanstd(rh[:, g], ddof=1)),
                         "half_width_mean": float(np.nanmean(hw[:, g])),
                         "half_width_p10_p50_p90": [float(v) for v in np.nanpercentile(hw[:, g], [10, 50, 90])],
                         "lower_half_mean": float(np.nanmean(rh[:, g] - lb[:, g])),
                         "power_lb_gt_0.10": float(p10[g] / nv[g]), "power_lb_gt_0.10_mc95": wilson(int(p10[g]), int(nv[g])),
                         "power_lb_gt_0": float(p0[g] / nv[g]), "power_lb_gt_0_mc95": wilson(int(p0[g]), int(nv[g])),
                         "power_lb99_gt_0": float(p0_99[g] / nv[g]),
                         "power_lb99_gt_0_mc95": wilson(int(p0_99[g]), int(nv[g]))})
        pw10 = np.array([x["power_lb_gt_0.10"] for x in rows])
        pw0 = np.array([x["power_lb_gt_0"] for x in rows])
        pw0_99 = np.array([x["power_lb99_gt_0"] for x in rows])
        rg_ = np.array([x["rho_true"] for x in rows])
        info = {k: v for k, v in c["info"].items() if k != "lambda"}
        results.append({"variant": c["variant"], "aggregation": c["aggregation"], "transfer_model": c["model"],
                        "population_map": info, "threshold_rho_for_power80_lb_gt_0.10": threshold(rg_, pw10),
                        "threshold_rho_for_power80_lb_gt_0": threshold(rg_, pw0),
                        "threshold_rho_for_power80_lb99_gt_0": threshold(rg_, pw0_99), "grid": rows})

    # analytic comparator: pilot standard error scaled to the test size, normal approximation
    se_pilot_agg = omega["se_pilot"]["aggregate"]
    se_scaled = se_pilot_agg * math.sqrt(pilot["targets"][UNION]["n_obs"] / n_st)
    analytic = {"se_pilot_aggregate": se_pilot_agg, "se_scaled_to_test": se_scaled,
                "half_width_scaled": Z975 * se_scaled,
                "threshold_lb_gt_0.10": 0.10 + (Z975 + Z80) * se_scaled,
                "threshold_lb_gt_0": (Z975 + Z80) * se_scaled,
                "threshold_lb99_gt_0": (Z995 + Z80) * se_scaled,
                "note": "SE of the pilot aggregate (CI width / 3.92) times sqrt(3177 / 915); assumes the SE does not "
                        "change with the true rho"}

    def pick(variant, agg, model):
        return next(x for x in results if x["variant"] == variant and x["aggregation"] == agg
                    and x["transfer_model"] == model)

    head = {}
    for model in TRANSFER:
        rr = pick("base", "three_families", model)
        g = {x["rho_true"]: x for x in rr["grid"]}
        head[model] = {"threshold_lb_gt_0.10": rr["threshold_rho_for_power80_lb_gt_0.10"],
                       "threshold_lb_gt_0": rr["threshold_rho_for_power80_lb_gt_0"],
                       "threshold_lb99_gt_0": rr["threshold_rho_for_power80_lb99_gt_0"],
                       "half_width_at_rho": {str(k): g[k]["half_width_mean"] for k in (0.0, 0.05, 0.1, 0.15, 0.2, 0.25)
                                             if k in g}}
    sens = {}
    for x in results:
        if x["variant"] == "base" and x["aggregation"] == "three_families":
            continue
        key = f'{x["variant"]}|{x["aggregation"]}|{x["transfer_model"]}'
        g = {y["rho_true"]: y for y in x["grid"]}
        sens[key] = {"threshold_lb_gt_0.10": x["threshold_rho_for_power80_lb_gt_0.10"],
                     "threshold_lb_gt_0": x["threshold_rho_for_power80_lb_gt_0"],
                     "threshold_lb99_gt_0": x["threshold_rho_for_power80_lb99_gt_0"],
                     "half_width_at_rho_0.10": g[0.1]["half_width_mean"] if 0.1 in g else None}
    th10 = [v["threshold_lb_gt_0.10"] for v in head.values() if v["threshold_lb_gt_0.10"] is not None]
    th0 = [v["threshold_lb_gt_0"] for v in head.values() if v["threshold_lb_gt_0"] is not None]
    th0_99 = [v["threshold_lb99_gt_0"] for v in head.values() if v["threshold_lb99_gt_0"] is not None]

    out = {
        "purpose": "Design justification for H1 (SPEC §3.3; D12, D28): precision of the 95 % patient-cluster "
                   "percentile-bootstrap interval of rho(cnxt_grid) on the PadChest-GR internal test split, and the "
                   "smallest true rho detectable with power 0.80 for lower bound > 0.10 and > 0",
        "data_note": "aggregates only; inputs are the pilot's saved aggregates (train split, cross-fitted, held-out "
                     "rows) and the split counts of the source binding; every simulated row is synthetic; no sealed "
                     "partition was read",
        "script": {"path": "scripts/analysis/h1_precision_sim.py", "sha256": sha256(Path(__file__).resolve())},
        "inputs_sha256": pilot["sha256"],
        "software": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__},
        "settings": {"seed": args.seed, "replicates": args.replicates, "bootstrap_replicates": args.boot,
                     "percentile_interval": [0.025, 0.975], "bh_worst_case_quantile": 0.005,
                     "quantile_method": "numpy linear",
                     "validation_reps": args.validation_reps, "omega_calibration_rows": args.n_cal,
                     "rho_grid": [float(v) for v in RHO_GRID], "omega_grid": [float(v) for v in OMEGA_GRID],
                     "power_target": 0.80},
        "design": {"test_studies": n_st, "test_patients_assumed": n_pat, "patients_with_two_studies_assumed": n_dbl,
                   "train_studies": pilot["train"]["studies"], "train_patients": pilot["train"]["patients"],
                   "positive_localized_share_pilot": pi0,
                   "expected_positive_localized_test_studies": pi0 * n_st,
                   "aggregate_weights_three_families": dict(zip(TARGETS, family_weights("three_families").tolist(),
                                                                strict=True))},
        "assumptions": {
            "A1_test_size": "915 test studies (configs/source_bindings/padchest_gr.json, studies_per_split.test); "
                            "patients from the train ratio 3123/3185 (897 patients: 879 with one study, 18 with two); "
                            "all 915 studies localizable for the area targets (8 of 3185 train studies were not)",
            "A2_zero_inflation": "a study is a localized core-positive with probability pi = 216/3177 (pilot), "
                                 "independently; area targets are 0 elsewhere; centroids are observed on positives only",
            "A3_marginals": "two-part error model per target calibrated to the pilot aggregates (fit residuals under "
                            "calibration.marginal); pilot errors pooled over five fold encoders are treated as one "
                            "error law",
            "A4_ridge_vs_mean_error_correlation": "on zero rows the mean baseline errs by its constant training mean, "
                                                  "so its error does not co-vary with the ridge error; on positive "
                                                  "rows the correlation is implied by the calibrated model "
                                                  "(corr_err_ridge_mean_pos per target), which the calibration to "
                                                  "the pilot's per-target bootstrap SEs pins down; sensitivity "
                                                  "'error_independence' removes it on positive rows (a bound: "
                                                  "calibration.pilot_size_check_error_independence shows the SEs it "
                                                  "would have produced in the pilot)",
            "A5_cross_target_dependence": "Gaussian copula with loadings omega_area (truth and noise of the four area "
                                          "targets) and omega_cent (centroid noise, sharing the area noise factor), "
                                          "set by matching the pilot's family and aggregate bootstrap SEs; "
                                          "sensitivities omega 0 and 0.9",
            "A6_design_effect": "patient-weighted MAE; the second study of a two-study patient is independent (ICC 0) "
                                "in the base case and a copy of the first (ICC 1) in sensitivity 'icc_1'",
            "A7_transfer": TRANSFER,
            "A8_prevalence": "test share of localized core-positives equal to the pilot train share; sensitivities 0.05 "
                             "and 0.09",
            "A9_eligibility": "all six primary targets pass the data-support gates and the three families are "
                              "estimable (SPEC §3.3 v4 clarification); sensitivity 'two_families' drops the centroid "
                              "family",
            "A10_multiplicity": "H1 is judged by the 95 % lower bound against 0.10 with no correction (fixed "
                                "sequence). The key secondary estimand (lower bound > 0) is tested by "
                                "Benjamini-Hochberg at 0.05 in family F6 with four other tests, so its power lies "
                                "between P(99 % lower bound > 0) (the other four F6 tests null; BH then needs "
                                "p <= 0.05/5) and P(95 % lower bound > 0) (every other F6 test rejected); both "
                                "are reported (power_lb99_gt_0, power_lb_gt_0)",
        },
        "calibration": {"marginal": cal, "omega": omega, "pilot_size_validation": validation,
                        "pilot_size_check_error_independence": {k: {"model_sd": v["model_sd"],
                                                                    "pilot_se_from_ci": v["pilot_se_from_ci"]}
                                                                for k, v in validation_indep.items()
                                                                if k in (*FAMILIES, "aggregate")}},
        "analytic_comparator": analytic,
        "headline": {"base_three_families": head,
                     "design_threshold_lb_gt_0.10_max_over_transfer": max(th10) if th10 else None,
                     "design_threshold_lb_gt_0_max_over_transfer": max(th0) if th0 else None,
                     "design_threshold_lb99_gt_0_max_over_transfer": max(th0_99) if th0_99 else None,
                     "sensitivities": sens},
        "results": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(clean(out), indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(clean(out["headline"]["base_three_families"]), indent=1))
    print(f"design thresholds: lb>0.10 {out['headline']['design_threshold_lb_gt_0.10_max_over_transfer']}, "
          f"lb>0 {out['headline']['design_threshold_lb_gt_0_max_over_transfer']}; total {time.time() - t_start:.0f} s")
    return 0


def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return clean(o.tolist())
    if isinstance(o, (np.floating, float)):
        v = float(o)
        return None if not math.isfinite(v) else float(f"{v:.6g}")
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


if __name__ == "__main__":
    sys.exit(main())
