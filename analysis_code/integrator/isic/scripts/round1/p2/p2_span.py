"""Compute P2 with the frozen G3 fold-specific mapper and fitted chest head."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

sys.path[:0] = ["/code/src", "/code/pilot", "/runner"]
from cxr_audit.audits.decision_span import NULL_SEED, decision_span_audit
from cxr_pilot import prelim_payload as payload
from cxr_pilot import semantics
from cxr_pilot.prelim_g3_stage import core_decisions
import r1_cxr_ph2_cpu as retained

ART = retained.ROOT
FROZEN = {
    "cnxt_grid": "301edf6b79228fcdb75e40cc3429370a84682a5ca5a824239b94e192e30019ac",
    "cnxt_gap": "2262325b167bc45bc32888ef56892a92976d66f5ed30018b7692efba01879f98",
    "rn50_grid": "e1c59024d8dc3b952b049212acbd3a811eed4f8b6d5489b554cf9952e9f3faf5",
    "rn50_gap": "4c7514abad8eeca7001a0500869a0c22540bcfac1368995a9b6e22db06b10701",
}


def require(condition):
    if not condition:
        raise ValueError("P2 source or parity mismatch")


def cohort(seals):
    shas = {seal["cohort_copies_sha256"]["cohort_Y"] for seal in seals.values()}
    require(len(shas) == 1)
    named = ART / "cnxt_grid/cohort/Y_cohort_padchest_gr_train.parquet"
    frame = pd.read_parquet(retained.pin(named, shas.pop()),
                            columns=["sample_id", "patient_id", "split", *retained.ROLES])
    require(frame["split"].eq("train").all() and frame["sample_id"].is_unique
            and frame["patient_id"].notna().all()
            and frame[retained.ROLES].eq("heldout").sum(axis=1).eq(1).all())
    return frame


def path_array(parent, member, pins):
    return np.load(retained.pin(parent / member, pins[member]), allow_pickle=False)


def read_fold(cell, k, s03, book, frame):
    fold = ART / cell / f"fold{k}"
    g3 = ART / cell / "g3"
    pins = s03["members"]
    role = frame[retained.ROLES[k]].to_numpy()
    fit, held = role == "fit", role == "heldout"
    require(fit.any() and held.any() and np.array_equal(path_array(fold, "rows.npy", pins), np.arange(len(frame))))
    a = path_array(fold, "A.npy", pins).astype(float)
    logit = path_array(fold, "logits.npy", pins)[:, 0].astype(float)
    ck = Path(f"/ckpt/prelim01/{cell}/fold{k}/best.pt")
    bind = book["fold_bundles"][str(k)]
    require(bind["best_pt_sha256"] == pins[str(ck)] and bind["calibration_sha256"] == pins["calibration.json"])
    state = torch.load(retained.pin(ck, pins[str(ck)]), map_location="cpu", weights_only=True)
    weight = state["cell.head.linear.weight"][0].double().numpy()
    bias = float(state["cell.head.linear.bias"][0])
    require(a.shape == (len(frame), len(weight)) and np.isfinite(a).all() and np.isfinite(logit).all()
            and np.allclose(a @ weight + bias, logit, rtol=5e-5, atol=5e-5))
    key = f"T_k{k}"
    spec = book["transitions"][key]
    mapper = payload.load_payload(g3 / (key + ".npz"), spec["sha256"])
    require(mapper["cell"] == cell and mapper["a_sha256"] == spec["a_sha256"] == pins["A.npy"]
            and mapper["fit_rows_sha256"] == spec["fit_rows_sha256"]
            == payload.ordered_ids_sha256(frame.loc[fit, "sample_id"].tolist()))
    return a, logit, weight, fit, held, mapper, bind


def decision(logits, bind):
    return 1 / (1 + np.exp(-logits / bind["T_core"])) >= bind["t_model"]


def fold_endpoints(a, logits, weight, fit, held, m, bind, registry, fold):
    keep, sd, basis = m["keep"], m["lat_sd"], m["V"]
    z = ((a[:, keep] - m["lat_mu"]) / sd) @ basis
    w = m["W"][:, m["fitted"]]
    result = decision_span_audit(z[fit], logits[fit], z[held], logits[held], w)
    require(np.isfinite([result.r2, result.null_mean]).all())
    operator = np.zeros((a.shape[1], len(m["targets"])))
    operator[keep] = (basis @ np.nan_to_num(m["W"])) * np.nan_to_num(m["tgt_s"]) / sd[:, None]
    families = {}
    for j, name in enumerate(m["targets"].tolist()):
        family = registry[name]
        families.setdefault(family, []).append(j)
    effects = {}
    centred = a[held] - a[fit].mean(axis=0)
    original = decision(logits[held], bind)
    for i, (family, columns) in enumerate(sorted(families.items())):
        vectors = operator[:, columns]
        norm = np.linalg.norm(vectors, axis=0)
        valid = norm > 0
        directions = vectors[:, valid] / norm[valid]
        rng = np.random.default_rng(np.random.SeedSequence([NULL_SEED, fold, i]))
        random = rng.standard_normal(directions.shape)
        random /= np.linalg.norm(random, axis=0)
        for tag, matrix in (("concept", directions), ("random", random)):
            if not matrix.shape[1]:
                metrics = [np.full(held.sum(), np.nan)] * 3
            else:
                projection = centred @ directions
                delta = -projection * (weight @ matrix)
                changed = decision(logits[held, None] + delta, bind) != original[:, None]
                metrics = [delta.mean(1), np.abs(delta).mean(1), changed.mean(1)]
            for name, vector in zip(("signed-logit-change", "absolute-logit-change", "decision-flip-share"), metrics):
                effects[family, tag, name] = vector
    return result, effects


def run(amendment):
    torch.set_num_threads(4)
    receipt, seals, folds = retained.inventories()
    frame = cohort(seals)
    registry_path = retained.pin(Path("/code/pilot/configs/registry_pilot01.yaml"),
                                 "13d8860ce08c6d8e2517f487f324226e33b79cdcd0bc29afa719fc957275dbee")
    registry = {}
    for f in semantics.load_registry(registry_path)["features"]:
        if "name" in f:
            family = f.get("primary_family") or f["family"]
            registry[f["name"]] = family.replace("_", "-")
    books = {c: retained.read_doc(ART / c / "g3" / f"PRELIM_FROZEN_RULES_{c}.json", sha)
             for c, sha in FROZEN.items()}
    for (cell, k), (_, s03) in folds.items():
        read_fold(cell, k, s03, books[cell], frame)
    print("P2 activation, head and mapper parity PASS", flush=True)
    slots = {}
    for cell in FROZEN:
        prefix = "r1-span-cxr-" + cell.replace("_", "-") + "-oof-"
        spans, pooled, effects = [], [], {}
        for k in retained.FOLDS:
            data = read_fold(cell, k, folds[cell, k][1], books[cell], frame)
            result, fold_effects = fold_endpoints(*data, registry, k)
            spans.append((result.r2, result.null_mean))
            pooled.append(frame.loc[data[4], "patient_id"].to_numpy())
            for key, values in fold_effects.items():
                effects.setdefault(key, []).append(values)
        means = np.mean(spans, axis=0)
        for name, number in zip(("span", "null"), means):
            slots[prefix + name] = {"value": float(number), "ci95": None}
        patients = np.concatenate(pooled)
        bs = retained.ev.PatientBootstrap(patients, retained.N_BOOT, retained.BOOT_SEED)
        for key, vectors in sorted(effects.items()):
            v = np.concatenate(vectors)
            require(len(v) == len(patients))
            slots[prefix + "-".join(key)] = retained.summarize(bs, v)
    retained.ASSET = "r1_cxr_p2_span_values.tex"
    retained.write_outputs(slots, amendment)
    print("P2 aggregate stage PASS", flush=True)


if __name__ == "__main__":
    try:
        run(sys.argv[1])
    except Exception as exc:
        print("P2 STOP " + type(exc).__name__, file=sys.stderr)
        sys.exit(1)
