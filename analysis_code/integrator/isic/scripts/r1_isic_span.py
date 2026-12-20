"""PH-3 ISIC decision span and exact head ablation on the heldout folds."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

ROOT = Path("__R1_ISIC2017_PROJECT_HOME__")
CODE = "554392175b0086f9091bee7f4f165c125c902777"
TRAIN_SHA = "dadc198a8d340d8bd95ee4ce44b2869596ed6a9bfe1f315e3b1694323b9437d0"
SPAN_SHA = "a14c820e2a4153f0ec005381cbb23e6f518a780d742562b954b97009d808d823"
CELLS = ("cnxt_grid", "cnxt_gap", "rn50_grid", "rn50_gap")
MEASURES = ("signed-logit-change", "absolute-logit-change", "decision-flips")


def pinned(path, expected):
    with path.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != expected:
            raise ValueError("input pin differs: " + path.name)
    return path


def perturb(a, logits, w, fit_centre, directions, rng, decide):
    norm = np.linalg.norm(directions, axis=0)
    basis = directions[:, norm > 0] / norm[norm > 0]
    if basis.shape[1] == 0:
        return {method: {k: np.full(len(a), np.nan) for k in MEASURES} for method in ("concept", "random")}
    size = (a - fit_centre) @ basis
    reference = rng.standard_normal(basis.shape)
    reference /= np.linalg.norm(reference, axis=0)
    original = decide(logits)
    out = {}
    for method, vector in (("concept", basis), ("random", reference)):
        delta = -size * (w @ vector)
        flipped = decide(logits[:, None] + delta) != original[:, None]
        out[method] = dict(zip(MEASURES, (delta.mean(axis=1), np.abs(delta).mean(axis=1),
                                        flipped.mean(axis=1)), strict=True))
    return out


def run(index, out, script_pin, amendment):
    cell = CELLS[index]
    code = ROOT / "code" / CODE
    record = json.loads(pinned(ROOT / "results/train_analysis/ANALYZE_TRAIN_RECEIPT.json", TRAIN_SHA).read_bytes())
    for name, digest in record["code_sha256"].items():
        pinned(code / name, digest)
    pinned(code / "src/cxr_audit/audits/decision_span.py", SPAN_SHA)
    sys.path[:0] = [str(code / "isic"), str(code / "src")]
    from cxr_audit.audits.decision_span import NULL_SEED, decision_span_audit
    from isic2017 import analysis
    from isic2017.common import hash_ids

    cache = ROOT / "cache"
    members = record["train_inputs"]["members"]
    roles = [f"role_f{k}" for k in range(5)]
    frame = pd.read_parquet(pinned(cache / "train_index.parquet", members["train_index.parquet"]),
                            columns=["image_id", "group_id", "split", *roles])
    targets = pd.read_parquet(pinned(cache / "train_B.parquet", members["train_B.parquet"]),
                               columns=["image_id", *analysis.TARGETS])
    if not targets["image_id"].equals(frame["image_id"]) or not frame["split"].eq("train").all():
        raise ValueError("activation and concept roles differ")
    if hash_ids(frame["image_id"]) != record["train_ordered_id_sha256"]:
        raise ValueError("training index order differs")
    if not (frame[roles].eq("heldout").to_numpy().sum(axis=1) == 1).all():
        raise ValueError("wrong outer scoring roles")
    b = targets[list(analysis.TARGETS)].to_numpy(dtype=np.float64)
    groups = frame["group_id"].astype(str).to_numpy()
    st = record["settings"]
    fold_pins = record["fold_complete_receipts_sha256"][cell]
    if len(fold_pins) != 5:
        raise ValueError("wrong number of fold records")
    values = {f: {method: {k: np.full(len(frame), np.nan) for k in MEASURES} for method in ("concept", "random")}
              for f in analysis.FAMILIES}
    spans = {}
    for fold, pin in enumerate(fold_pins):
        folder = ROOT / "artifacts" / cell / f"fold{fold}"
        rec = json.loads(pinned(folder / "stage_complete.json", pin).read_bytes())
        if rec["schema"] != "isic2017.stage/1" or rec["stage"] != "complete":
            raise ValueError("unexpected fold receipt")
        mp = rec["members"]
        a = np.load(pinned(folder / "A.npy", mp["A.npy"]), allow_pickle=False)
        logit = np.load(pinned(folder / "logits.npy", mp["logits.npy"]), allow_pickle=False)[:, 0]
        rows = np.load(pinned(folder / "rows.npy", mp["rows.npy"]), allow_pickle=False)
        cal = json.loads(pinned(folder / "calibration.json", mp["calibration.json"]).read_bytes())
        if not np.array_equal(rows, np.arange(len(frame))) or cal["ordered_id_sha256"] != record["train_ordered_id_sha256"]:
            raise ValueError("fold activation order differs")
        ck = ROOT / "ckpt" / cell / f"fold{fold}" / "best.pt"
        state = torch.load(pinned(ck, mp[str(ck)]), map_location="cpu", weights_only=True)
        weight = state["cell.head.linear.weight"][0].double().numpy()
        bias = float(state["cell.head.linear.bias"][0])
        if not np.allclose(a @ weight + bias, logit, rtol=5.0e-5, atol=5.0e-5):
            raise ValueError("stored activations do not exactly enter the linear head")
        role = frame[roles[fold]].to_numpy()
        fit, held = role == "fit", role == "heldout"
        mapper = analysis.fit_transition(a[fit], b[fit], groups[fit], st).ridge
        trans = np.nan_to_num(mapper.W[:, mapper.fitted])
        span = decision_span_audit(mapper.prep.transform(a[fit]), logit[fit],
                                   mapper.prep.transform(a[held]), logit[held], trans,
                                   n_subspaces=1000, seed=NULL_SEED)
        spans[f"fold{fold}"] = span.to_dict()
        operator, _ = mapper.operator()
        full = np.zeros((a.shape[1], b.shape[1]))
        full[mapper.prep.keep] = operator
        decision = analysis.decision_record({"cell": cell, "fit": str(fold)}, cal["temperatures"],
                                            cal["t_model"], {"calibration_sha256": mp["calibration.json"]},
                                            analysis_decisions_sha256=st["analysis_decisions_sha256"])
        def decide(x):
            return analysis.decide(x, decision)
        for i, (family, targets) in enumerate(analysis.FAMILIES.items()):
            rng = np.random.default_rng(np.random.SeedSequence([NULL_SEED, fold, i]))
            delta = perturb(a[held], logit[held], weight, a[fit].mean(axis=0),
                            full[:, [analysis.TIDX[name] for name in targets]], rng, decide)
            for method, measures in delta.items():
                for name, vals in measures.items():
                    values[family][method][name][held] = vals
        print("PH-3 fold finished", flush=True)
    bs = analysis.bootstrap(groups, st)
    ablation = {family: {method: {name: analysis._gw(bs, vector) for name, vector in metrics.items()}
                         for method, metrics in reports.items()} for family, reports in values.items()}
    doc = {"schema": "pixtra.r1.isic_span/1", "cell": cell, "scope": "heldout training folds",
           "seed": NULL_SEED, "source_receipt_sha256": TRAIN_SHA, "fold_sha256": fold_pins,
           "runner_sha256": script_pin, "amendment_sha256": amendment, "span": spans, "ablation": ablation}
    with (out / f"{cell}_SPAN.json").open("x", encoding="ascii", newline="\n") as file:
        json.dump(doc, file, sort_keys=True, indent=2, allow_nan=False)
        file.write("\n")


if __name__ == "__main__":
    try:
        run(int(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4])
    except Exception as exc:
        print("PH-3 STOP: " + type(exc).__name__, file=sys.stderr)
        sys.exit(1)
    print("PH-3 ISIC cell OK")
