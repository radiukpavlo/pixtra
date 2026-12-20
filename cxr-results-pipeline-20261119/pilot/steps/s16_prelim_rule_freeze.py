"""C3r of the preliminary 2x2 run: the per-cell rule freeze, train-only, before any validation byte is read (G3
design R5 section 4; PI FINALs 20261118-1134, -1227, -1409).

For one cell, after the admission of 4.1 (OSF evidence, amendment row and review, the G3 code commit, the cell's C3
seal, the C0 receipt, the full-fit admission, no file under prelim01/vsel):

1. inputs (4.2): the C0-rebuilt cohort Y and B (the cell's verified copy), s05's fold<k>/transition/P_ridge.npy
   held-out rows (B-hat^cf), d^cf = fold<k>/probs.npy[:, 0] >= fold<k>/calibration.json t_model on held-out rows,
   the full-train bundle;
2. transitions (4.3): T on the full-train A of all rows, t_f on the full-train A of the rows with outer_fold != f,
   and T_k refitted with s05's exact arguments (parity with s05's P_ridge, max abs <= 1e-10, identical NaN pattern);
   one ``.npz`` payload each (``cxr_pilot.prelim_payload``) and their load parity (4.4) in ``load_parity.json``;
3. the learner (4.2): src ``data_support_gates`` and ``reconstruction_gate``, ``rank_eligible`` and q = 8, the
   Boolean calibrators (``fit_calibrator``) and ``decoder_spec``, ``discover`` (WEDD, 500-replicate stability,
   ``candidate_ladder``, ``learn_rulebook``), ``cross_validate``, ``fit_baselines`` and ``render_json``;
4. the frozen file ``PRELIM_FROZEN_RULES_<cell>.json`` (schema ``prelim01.frozen_rules/1``; canonical JSON, sidecar
   ``.sha256``);
5. the CPU/GPU parity fixture (4.6; needs torch): 32 salted train rows re-extracted on the CPU for the full model and
   each fold model, ``cpu_parity_fixture.npz`` and ``cpu_parity.json``.

Everything in 1-4 is torch-free; 5 imports torch lazily. Every stop raises ``C3rStop`` with a fixed code.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

PILOT = Path(__file__).resolve().parents[1]
REPO = PILOT.parent
sys.path.insert(0, str(PILOT))

SCHEMA = "prelim01.frozen_rules/1"
NESTED_SCHEMA = "prelim01.frozen_rules.nested/1"          # version of the nested record schemas (C4 strict_nested)
LABEL = "preliminary, single seed, development-stage"
HEAD = "Y_pcgr_core"
CELLS = ("cnxt_grid", "cnxt_gap", "rn50_grid", "rn50_gap")
FOLDS = (0, 1, 2, 3, 4)
Q = 8
CENTROIDS = ("box_centroid_x", "box_centroid_y")
FULL_INNER_SALT = "prelim01-full-inner|"
PARITY_SALT = "prelim01-cpu-parity|"
N_PARITY_ROWS = 32
A_REL_TOL = 1e-3
INVENTORY_PREFIX = "C3R_INVENTORY "        # stdout line read by the G3 launcher's c3r finish (A1.2 on the host)
P_RIDGE_TOL = 1e-10


class C3rStop(RuntimeError):
    """Fail-closed stop with a fixed code; the message holds no path or identifier."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


def outer_salt(f: int) -> str:
    return f"prelim01-full-outer{f}-inner|"


def tk_salt(k: int) -> str:
    return f"pilot01-inner|{k}|"                     # s05's exact salt


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(path: str | os.PathLike) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def canonical_json(obj: Any) -> bytes:
    """Sorted keys, 2-space indent, LF, ASCII, no NaN (4.5)."""
    return (json.dumps(obj, sort_keys=True, indent=2, ensure_ascii=True, allow_nan=False) + "\n").encode("ascii")


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, Mapping):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _jsonable(obj.tolist())
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return v if np.isfinite(v) else None
    return obj


# ----------------------------------------------------------------------------------------------- inputs (4.2)
def heldout_stack(per_fold: Sequence[np.ndarray], heldout: Sequence[np.ndarray]) -> np.ndarray:
    """Each row from the one fold in which it is held out (B-hat^cf, or any per-fold row quantity)."""
    masks = np.stack([np.asarray(h, dtype=bool) for h in heldout])
    if not (masks.sum(axis=0) == 1).all():
        raise C3rStop("HELDOUT_NOT_A_PARTITION")
    first = np.asarray(per_fold[0])
    out = np.full(first.shape, np.nan, dtype=np.float64)
    for k, P in enumerate(per_fold):
        P = np.asarray(P, dtype=np.float64)
        if P.shape != first.shape:
            raise C3rStop("FOLD_SHAPE")
        out[masks[k]] = P[masks[k]]
    return out


def d_cf(core_probs: Sequence[np.ndarray], t_models: Sequence[float], heldout: Sequence[np.ndarray]) -> np.ndarray:
    """d^cf: the held-out fold model's core decision probs[:, 0] >= t_model (4.2)."""
    dec = [(np.asarray(p, dtype=np.float64) >= float(t)).astype(np.float64) for p, t in zip(core_probs, t_models, strict=True)]
    return heldout_stack(dec, heldout).astype(int)


@dataclass(frozen=True)
class Predicates:
    specs: tuple                       # src FeatureSpec of every predicate feature, registry order
    excluded: tuple                    # ({"feature", "reason"}, ...)


def predicate_features(registry, pilot_targets: Sequence[str], tautology: Sequence[str]) -> Predicates:
    """v4 registry ``rule_role`` candidates in blocks A, B, C except the centroids and the D38 exclusions; a feature
    absent from the pilot B is excluded with ``NOT_IN_PILOT_B`` (4.2).

    Centroids (design 4.2 "except centroids"): the v4 registry gives box_centroid_x and box_centroid_y the rule role
    ``reconstruction_and_etm_only``, so the candidate-role filter alone already keeps them out. They are checked by
    name BEFORE that filter, so the exclusions audit records them (``CENTROID_NOT_A_PREDICATE``) and a later registry
    revision that marked them candidates would still not make them predicates."""
    banned = set(tautology)
    specs, excluded = [], []
    for f in registry.features:
        if f.block not in ("A", "B", "C"):
            continue
        if f.name in CENTROIDS:
            excluded.append({"feature": f.name, "reason": "CENTROID_NOT_A_PREDICATE"})
            continue
        if not f.rule_role.startswith("candidate"):
            continue
        if f.name in banned or HEAD in f.tautology_for:
            excluded.append({"feature": f.name, "reason": "D38_TAUTOLOGY"})
        elif f.name not in pilot_targets:
            excluded.append({"feature": f.name, "reason": "NOT_IN_PILOT_B"})
        else:
            specs.append(f)
    return Predicates(tuple(specs), tuple(excluded))


# ----------------------------------------------------------------------------------------------- transitions (4.3)
@dataclass
class TransitionSet:
    T: Any
    t_f: dict
    T_k: dict
    tk_parity: dict


def fit_transitions(A_full: np.ndarray, A_folds: Mapping[int, np.ndarray], V: np.ndarray, M: np.ndarray,
                    is_bool: np.ndarray, groups: np.ndarray, outer_fold: np.ndarray, roles: Mapping[int, np.ndarray],
                    tcfg: Mapping[str, Any], P_ridge: Mapping[int, np.ndarray] | None) -> TransitionSet:
    """T, the five t_f and the five T_k (4.3). T_k must reproduce s05's P_ridge (1e-10, same NaN pattern)."""
    from cxr_pilot import prelim_payload as PP
    from cxr_pilot import transition as TR

    args = (tcfg["lambda_grid"], tcfg["n_inner"], tcfg["min_observed_fit_rows"], tcfg["pca_variance"], tcfg["pca_cap"])
    T = TR.fit_ridge_nested(A_full, V, M, groups, is_bool, *args, FULL_INNER_SALT)
    t_f = {}
    for f in FOLDS:
        rows = outer_fold != f
        t_f[f] = TR.fit_ridge_nested(A_full[rows], V[rows], M[rows], groups[rows], is_bool, *args, outer_salt(f))
    T_k, parity = {}, {}
    for k in FOLDS:
        fit = roles[k] == "fit"
        A = A_folds[k]
        T_k[k] = TR.fit_ridge_nested(A[fit], V[fit], M[fit], groups[fit], is_bool, *args, tk_salt(k), A_all=A)
        if P_ridge is not None:
            parity[k] = PP.parity(T_k[k].predict(A), P_ridge[k], P_RIDGE_TOL, fitted=T_k[k].fitted)
            if parity[k]["verdict"] != "PASS":
                raise C3rStop("TK_P_RIDGE_PARITY")
    return TransitionSet(T, t_f, T_k, parity)


def write_payloads(ts: TransitionSet, out: Path, *, targets: Sequence[str], cell: str, A_full: np.ndarray,
                   A_folds: Mapping[int, np.ndarray], a_sha: Mapping[str, str], ids: Sequence[str],
                   outer_fold: np.ndarray, roles: Mapping[int, np.ndarray],
                   P_ridge: Mapping[int, np.ndarray] | None) -> tuple[dict, dict]:
    """The payload files and the load-parity record (4.4)."""
    from cxr_pilot import prelim_payload as PP

    ids = list(ids)
    jobs = [("T_full", ts.T, A_full, ids, a_sha["full"], PP.LOAD_PARITY_TOL, ts.T)]
    jobs += [(f"t_f{f}", ts.t_f[f], A_full, [s for s, o in zip(ids, outer_fold, strict=True) if o != f], a_sha["full"],
              PP.LOAD_PARITY_TOL, ts.t_f[f]) for f in FOLDS]
    jobs += [(f"T_k{k}", ts.T_k[k], A_folds[k], [s for s, r in zip(ids, roles[k], strict=True) if r == "fit"],
              a_sha[f"fold{k}"], PP.P_RIDGE_PARITY_TOL,
              PP.SavedPrediction(P_ridge[k]) if P_ridge is not None else ts.T_k[k]) for k in FOLDS]
    files, parity = {}, {}
    for name, fit, A, fit_ids, asha, tol, ref in jobs:
        pl = PP.payload_from_fit(fit, targets=targets, a_dim=A.shape[1], cell=cell, fit_row_ids=fit_ids, a_sha256=asha)
        sha = PP.save_payload(out / f"{name}.npz", pl)
        res = PP.load_parity(out / f"{name}.npz", sha, ref, A, ids, ids, tol=tol)
        if res["verdict"] != "PASS":
            raise C3rStop("LOAD_PARITY")
        files[name] = {"sha256": sha, "rank": int(pl["V"].shape[1]), "n_fitted": int(pl["fitted"].sum()),
                       "a_dim": pl["a_dim"], "fit_rows_sha256": pl["fit_rows_sha256"], "a_sha256": asha}
        parity[name] = res
    return files, parity


# ----------------------------------------------------------------------------------------------- learner (4.2)
BANDS = ("box_band_top_fraction", "box_band_middle_fraction", "box_band_bottom_fraction")


def choose_q(ranked: Sequence[str], q: int = Q) -> list[str]:
    """The first q of the reconstruction-gate ranking, never box_union_fraction together with all three bands (4.2):
    a candidate that would complete that set is skipped and the next one taken."""
    out: list[str] = []
    for name in ranked:
        trial = {*out, name}
        if "box_union_fraction" in trial and set(BANDS) <= trial:
            continue
        out.append(name)
        if len(out) == q:
            break
    return out


def pool_sha256(pool: Any) -> str:
    """sha256 of the canonical JSON of the candidate pool's rules (``Rule.to_dict``, pool order)."""
    return sha256_bytes(canonical_json(_jsonable([r.to_dict() for r in pool.rules])))


def learn(*, specs: Sequence, targets: Sequence[str], V: np.ndarray, M: np.ndarray, bhat_cf: np.ndarray,
          d: np.ndarray, patients: np.ndarray, sample_ids: Sequence[str], outer_fold: np.ndarray,
          mapped_final: np.ndarray, mapped_folds: Sequence[np.ndarray], rules_cfg: Mapping[str, Any],
          registry_order: Sequence[str], q: int = Q) -> dict[str, Any]:
    """Gates, ranking (q), decoders, discovery, cross-validation, baselines and the rendered rulebook."""
    from cxr_audit.data.splits import anchor_rows
    from cxr_audit.semtra.baselines import fit_baselines
    from cxr_audit.semtra.discovery import Attribute, cross_validate, discover
    from cxr_audit.semtra.production_rules import render_json
    from cxr_audit.stageio.fitting import chain_settings, discovery_constants
    from cxr_audit.transition.decoders import decoder_spec, fit_calibrator
    from cxr_audit.transition.metrics import (
        data_support_gates,
        rank_eligible,
        reconstruction_gate,
    )

    col = {t: j for j, t in enumerate(targets)}
    names = [f.name for f in specs]
    idx = [col[n] for n in names]
    kinds = [f.kind for f in specs]
    B, Mp, Bh = V[:, idx], M[:, idx], bhat_cf[:, idx]
    anchors = anchor_rows(list(patients), list(sample_ids))
    support = data_support_gates(B, Mp, targets=names, kinds=kinds, patients=patients, anchors=anchors)
    recon = reconstruction_gate(B, Bh, Mp, targets=names, kinds=kinds, patients=patients, sample_ids=list(sample_ids),
                                folds=outer_fold)
    ok_support = {r.target for r in support if r.passed}
    ranked = rank_eligible(recon, list(registry_order), eligible=lambda t: t in ok_support)
    chosen = choose_q(ranked, q)
    attrs, decoders = [], {}
    for f in specs:
        if f.name not in chosen:
            continue
        j, jj = col[f.name], names.index(f.name)
        cal = None
        if f.kind == "bool":
            rows = anchors & Mp[:, jj] & np.isfinite(Bh[:, jj])
            cal = fit_calibrator(Bh[rows, jj], B[rows, jj])
        spec = decoder_spec(f, cal)
        decoders[f.name] = {"spec": spec, "sha256": sha256_bytes(canonical_json(_jsonable(spec)))}
        attrs.append(Attribute(f.name, f.kind, f.display_name, f.display_unit, bhat_cf[:, j], V[:, j], M[:, j],
                               mapped_final[:, j], np.column_stack([m[:, j] for m in mapped_folds]), spec))
    if not attrs:
        raise C3rStop("NO_ELIGIBLE_PREDICATE")
    excl = tuple(rules_cfg["tautology_exclusions"].get(HEAD) or ())
    settings = chain_settings(rules_cfg, HEAD, excl, discovery_constants(rules_cfg))
    rows = np.ones(len(d), dtype=bool)
    disc = discover(attrs, rows=rows, anchors=anchors, folds=outer_fold, d=d, settings=settings,
                    metadata={"cell_stage": "C3r", "label": LABEL})
    cv = cross_validate(attrs, anchors=anchors, folds=outer_fold, d=d, settings=settings, final=disc.rulebook)
    from cxr_audit.semtra.production_rules import RulePolicy

    baselines = fit_baselines(disc.data, np.asarray(d)[anchors].astype(int), disc.attributes,
                              config=rules_cfg["baselines"], policy=RulePolicy.from_config(rules_cfg))
    body = render_json(disc.rulebook)
    return {"eligibility": {"data_support_checks": [vars(r) for r in support],
                            "reconstruction_check": [r.to_dict() if hasattr(r, "to_dict") else vars(r) for r in recon]},
            "ranking": ranked, "predicate_features": chosen, "decoders": decoders,
            "cut_points": disc.cut_points, "candidate_pool_sha256": pool_sha256(disc.pool),
            "rulebook": json.loads(body), "rulebook_sha256": sha256_bytes(body.encode("utf-8")),
            "cross_validated": cv, "baselines": {k: v.to_dict() for k, v in baselines.items()},
            "n_anchors": int(anchors.sum()), "_discovery": disc, "_baselines": baselines}


@dataclass
class Frozen:
    """The torch-free C3r result of one cell before the frozen file is written."""
    ts: TransitionSet
    files: dict
    load_parity_raw: bytes
    bhat_cf: np.ndarray
    d: np.ndarray
    preds: Predicates
    learned: dict


def freeze_core(*, cell: str, out: Path, ids: Sequence[str], patients: np.ndarray, outer_fold: np.ndarray,
                roles: Mapping[int, np.ndarray], targets: Sequence[str], V: np.ndarray, M: np.ndarray,
                is_bool: np.ndarray, A_full: np.ndarray, A_folds: Mapping[int, np.ndarray], a_sha: Mapping[str, str],
                P_ridge: Mapping[int, np.ndarray] | None, core_probs: Mapping[int, np.ndarray],
                t_models: Mapping[int, float], tcfg: Mapping[str, Any], rules_cfg: Mapping[str, Any],
                registry) -> Frozen:
    """Steps 1-3 of the module docstring for one cell, from arrays: transitions and T_k parity (4.3), payloads and
    ``load_parity.json`` (4.4), B-hat^cf and d^cf (4.2, saved as ``bhat_cf.npy`` and ``d_cf.npy``), the predicate
    features and the learner. ``run_c3r`` calls it after admission and input loading; the timed synthetic run calls
    it directly. Writes only under ``out``."""
    ts = fit_transitions(A_full, A_folds, V, M, is_bool, patients, outer_fold, roles, tcfg, P_ridge)
    files, parity = write_payloads(ts, out, targets=targets, cell=cell, A_full=A_full, A_folds=A_folds, a_sha=a_sha,
                                   ids=ids, outer_fold=outer_fold, roles=roles, P_ridge=P_ridge)
    from cxr_pilot.prelim_payload import ordered_ids_sha256

    rows_sha = ordered_ids_sha256(ids)
    tk = {str(k): {**v, "payload_sha256": files[f"T_k{k}"]["sha256"], "shape": list(np.shape(P_ridge[k])),
                   "rows_sha256": rows_sha} for k, v in ts.tk_parity.items()}
    lp_raw = canonical_json(_jsonable({"cell": cell, "payloads": parity, "tk_p_ridge": tk}))
    (out / "load_parity.json").write_bytes(lp_raw)
    held = [np.asarray(roles[k]) == "heldout" for k in FOLDS]
    per_fold = [P_ridge[k] for k in FOLDS] if P_ridge is not None else [ts.T_k[k].predict(A_folds[k]) for k in FOLDS]
    bhat_cf = heldout_stack(per_fold, held)
    d = d_cf([core_probs[k] for k in FOLDS], [t_models[k] for k in FOLDS], held)
    np.save(out / "bhat_cf.npy", bhat_cf)
    np.save(out / "d_cf.npy", d)
    preds = predicate_features(registry, targets, rules_cfg["tautology_exclusions"].get(HEAD) or ())
    learned = learn(specs=preds.specs, targets=targets, V=V, M=M, bhat_cf=bhat_cf, d=d, patients=patients,
                    sample_ids=ids, outer_fold=outer_fold, mapped_final=ts.T.predict(A_full),
                    mapped_folds=[ts.t_f[f].predict(A_full) for f in FOLDS], rules_cfg=rules_cfg,
                    registry_order=[f.name for f in registry.features])
    return Frozen(ts, files, lp_raw, bhat_cf, d, preds, learned)


def config_record(rules_cfg: Mapping[str, Any]) -> dict[str, Any]:
    """The policy and R27 parts of the frozen ``config`` key (4.5): ``RulePolicy.to_dict()``, the R27 discovery
    constants as read by src, the bootstrap seed, q and z (src ``Z_95``)."""
    from cxr_audit.semtra.production_rules import Z_95, RulePolicy
    from cxr_audit.stageio.fitting import discovery_constants

    return {"policy": RulePolicy.from_config(rules_cfg).to_dict(), "r27_constants": discovery_constants(rules_cfg),
            "seed": 20260906, "q": Q, "z": Z_95}


def frozen_body(*, cell: str, learned: Mapping[str, Any], code: Mapping[str, Any], config: Mapping[str, Any],
                inputs: Mapping[str, Any], admission: Mapping[str, Any], transitions: Mapping[str, Any],
                load_parity_sha256: str, full_train_bundle: Mapping[str, Any], fold_bundles: Mapping[str, Any],
                cpu_parity: Mapping[str, Any], exclusions: Sequence[Mapping[str, str]],
                tier_criteria: Mapping[str, Any]) -> dict[str, Any]:
    """The 4.5 key set (no key contains "gate"; ``validation_inputs_read`` is empty)."""
    keep = {k: v for k, v in learned.items() if not k.startswith("_")}
    body = {"schema": SCHEMA, "nested_schema": NESTED_SCHEMA, "label": LABEL, "cell": cell, "head": HEAD,
            "consequent_kind": "d_model",
            "code": code, "config": config, "inputs": inputs, "admission": admission, "transitions": transitions,
            "load_parity_sha256": load_parity_sha256, "full_train_bundle": full_train_bundle,
            "fold_bundles": fold_bundles, "cpu_parity": cpu_parity, "exclusions_audit": list(exclusions),
            "tier_criteria": tier_criteria, "validation_inputs_read": [], **keep}
    body["eligibility"] = {"data_support_checks": keep["eligibility"]["data_support_checks"],
                           "reconstruction_check": keep["eligibility"]["reconstruction_check"]}
    out = _jsonable(body)
    from cxr_pilot.prelim_schema import validate_keys

    validate_keys(out)
    return out


def write_frozen(g3: Path, cell: str, body: Mapping[str, Any]) -> str:
    """Atomic canonical write plus the ``.sha256`` sidecar; returns the hash."""
    raw = canonical_json(body)
    name = f"PRELIM_FROZEN_RULES_{cell}.json"
    tmp = g3 / (name + ".tmp")
    tmp.write_bytes(raw)
    os.replace(tmp, g3 / name)
    sha = sha256_bytes(raw)
    (g3 / (name + ".sha256")).write_text(f"{sha}  {name}\n", encoding="ascii", newline="\n")
    return sha


# ----------------------------------------------------------------------------------------------- CPU parity (4.6)
def parity_rows(cell: str, full_ids: Sequence[str], fold_ids: Mapping[int, Sequence[str]], valid: set[str],
                n: int = N_PARITY_ROWS) -> list[str]:
    """IDs in full/rows and every fold<k>/rows with a valid canvas, ranked by SHA256(salt + cell + "|" + id)."""
    common = set(full_ids) & valid
    for ids in fold_ids.values():
        common &= set(ids)
    ranked = sorted(common, key=lambda s: (hashlib.sha256((PARITY_SALT + cell + "|" + s).encode("utf-8")).hexdigest(), s))
    if len(ranked) < n:
        raise C3rStop("PARITY_ROWS")
    return ranked[:n]


def parity_verdict(a_cpu: np.ndarray, a_gpu: np.ndarray, l_cpu: np.ndarray, l_gpu: np.ndarray, t_core: float,
                   t_model: float) -> dict[str, Any]:
    """max |A_cpu - A_gpu| <= 1e-3 max |A_gpu|, and identical sigmoid(L_core / T_core) >= t_model decisions."""
    a_cpu, a_gpu = np.asarray(a_cpu, dtype=np.float64), np.asarray(a_gpu, dtype=np.float64)
    scale = float(np.max(np.abs(a_gpu)))
    diff = float(np.max(np.abs(a_cpu - a_gpu)))

    def dec(lg):
        return 1.0 / (1.0 + np.exp(-np.asarray(lg, dtype=np.float64)[:, 0] / t_core)) >= t_model

    same = bool(np.array_equal(dec(l_cpu), dec(l_gpu)))
    ok = bool(np.isfinite(diff) and diff <= A_REL_TOL * scale and same)
    return {"max_abs_diff": diff, "max_abs_gpu": scale, "rel_tol": A_REL_TOL, "decisions_equal": same,
            "verdict": "PASS" if ok else "FAIL"}


def cpu_extract(cfg: dict, cell: str, n_heads: int, ckpt: Path, npy: Path, rows: np.ndarray, n_rows: int
                ) -> tuple[np.ndarray, np.ndarray]:
    """CPU (logits, A) of the canvases ``rows`` of ``npy`` with the hash-bound checkpoint, through s03_gpu_fold's own
    ``CanvasSet``, ``loader`` and ``predict`` (ImageNet normalisation, eval mode, FP32, eval batch 16). Needs torch;
    threads from ``CXR_TORCH_THREADS`` (4), deterministic algorithms on."""
    import s03_gpu_fold as base
    import torch
    from cxr_pilot.prelim import build_prelim_cell

    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(int(os.environ.get("CXR_TORCH_THREADS", "4")))
    model = build_prelim_cell(cfg, cell, n_heads)
    model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
    y = np.zeros((n_rows, n_heads), dtype=np.float32)
    ds = base.CanvasSet(npy, np.asarray(rows, dtype=np.int64), y, 0, False)
    # base.loader needs persistent workers; the CPU check uses the same dataset in one in-process loader, sorted order
    dl = torch.utils.data.DataLoader(ds, batch_size=16, shuffle=False, num_workers=0)
    with torch.no_grad():
        logits, A, _r = base.predict(model, dl, cfg, torch.device("cpu"))
    return np.asarray(logits, dtype=np.float64), np.asarray(A, dtype=np.float64)


# ----------------------------------------------------------------------------------------------- stage entry
def main(argv: list[str] | None = None) -> int:
    """``python -B pilot/steps/s16_prelim_rule_freeze.py <c3r_command.json>``: the stage of one cell. The command
    file (``prelim01.g3_c3r_command/3``, which pins ``seal_commit``, ``c3_launch_record_sha256`` and
    ``c3_seal_sha256``) is verified by
    ``cxr_pilot.prelim_g3_stage.run_c3r``."""
    sys.path.insert(0, str(REPO / "src"))
    from cxr_pilot.prelim_g3_stage import StageStop, g3_listing, run_c3r

    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        print("C3R_STOP USAGE")
        return 2
    try:
        receipt = run_c3r(argv[0])
    except (C3rStop, StageStop) as exc:
        print(f"C3R_STOP {exc.code}")
        return 2
    print(json.dumps({"cell": receipt["cell"], "frozen_rules_sha256": receipt["frozen_rules_sha256"]}, sort_keys=True))
    # the g3 inventory for the launcher's host-side A1.2 check (names, sizes, sha256 only; no content)
    out = Path(json.loads(Path(argv[0]).read_text(encoding="utf-8"))["paths"]["out"])
    print(INVENTORY_PREFIX + json.dumps(g3_listing(out), sort_keys=True, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
