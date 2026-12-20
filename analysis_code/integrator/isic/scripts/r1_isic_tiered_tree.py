"""PH-5 tier the existing ISIC pilot CART leaves on the frozen gate roles."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path("__R1_ISIC2017_PROJECT_HOME__")
CODE = "554392175b0086f9091bee7f4f165c125c902777"
TRAIN_SHA = "dadc198a8d340d8bd95ee4ce44b2869596ed6a9bfe1f315e3b1694323b9437d0"
CELL = "cnxt_grid"


def verified(path, expected):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError("input pin differs: " + path.name)
    return path


def leaf_depths(tree):
    from sklearn.tree import _tree

    out = []
    stack = [(0, 0)]
    while stack:
        node, depth = stack.pop()
        a, b = tree.children_left[node], tree.children_right[node]
        if a == _tree.TREE_LEAF:
            out.append(depth)
        else:
            stack.extend(((a, depth + 1), (b, depth + 1)))
    return out


def run(output, script_sha, amendment):
    code = ROOT / "code" / CODE
    stage_dir = ROOT / "results/train_analysis"
    receipt = json.loads(verified(stage_dir / "ANALYZE_TRAIN_RECEIPT.json", TRAIN_SHA).read_bytes())
    for name, digest in receipt["code_sha256"].items():
        verified(code / name, digest)
    sys.path[:0] = [str(code / "isic"), str(code / "src")]
    from cxr_audit.semtra.production_rules import assign_tier
    from isic2017 import analysis
    from isic2017.common import hash_ids

    source_json = f"{CELL}.json"
    recorded = json.loads(verified(stage_dir / source_json, receipt["outputs"][source_json]).read_bytes())
    cache = ROOT / "cache"
    members = receipt["train_inputs"]["members"]
    roles = [f"role_f{i}" for i in range(5)]
    frame = pd.read_parquet(verified(cache / "train_index.parquet", members["train_index.parquet"]),
                            columns=["image_id", "group_id", "split", *roles])
    truth = pd.read_parquet(verified(cache / "train_B.parquet", members["train_B.parquet"]),
                            columns=["image_id", *analysis.TARGETS])
    ids = frame["image_id"].to_numpy()
    if not frame["image_id"].equals(truth["image_id"]) or not frame["split"].eq("train").all():
        raise ValueError("training substrate differs")
    if hash_ids(ids) != receipt["train_ordered_id_sha256"] or not (frame[roles].eq("heldout").sum(axis=1) == 1).all():
        raise ValueError("outer heldout membership differs")
    groups = frame["group_id"].astype(str).to_numpy()
    b = truth[list(analysis.TARGETS)].to_numpy(dtype=np.float64)
    st = receipt["settings"]
    patterns = [analysis.TIDX[name] for name in analysis.RULE_TARGETS]
    d = np.full(len(frame), -1)
    arms = {name: {"decision": d.copy(), "certified": np.zeros(len(frame), bool)} for name in ("tree", "pilot-search")}
    stats = {"leaf-count": 0, "tier-certified": 0, "tier-provisional": 0, "tier-uncertified": 0}
    depths = []
    pins = receipt["fold_complete_receipts_sha256"][CELL]
    if len(pins) != 5 or len(recorded["folds"]) != 5:
        raise ValueError("wrong number of folds")
    for fold, pin in enumerate(pins):
        folder = ROOT / "artifacts" / CELL / f"fold{fold}"
        rec = json.loads(verified(folder / "stage_complete.json", pin).read_bytes())
        if rec["schema"] != "isic2017.stage/1" or rec["stage"] != "complete":
            raise ValueError("fold pin differs")
        mp = rec["members"]
        a = np.load(verified(folder / "A.npy", mp["A.npy"]), allow_pickle=False)
        logits = np.load(verified(folder / "logits.npy", mp["logits.npy"]), allow_pickle=False)[:, 0]
        rows = np.load(verified(folder / "rows.npy", mp["rows.npy"]), allow_pickle=False)
        if not np.array_equal(rows, np.arange(len(ids))):
            raise ValueError("latent row order differs")
        fr = recorded["folds"][fold]
        archive = ROOT / "artifacts" / "analysis" / CELL / f"fold{fold}"
        decision = analysis.load_decision_record(archive / "decision_record.json", fr["decision_record_sha256"])
        book = json.loads(verified(archive / "rulebook.json", fr["rulebook_sha256"]).read_bytes())
        d_fold = analysis.decide(logits, decision)
        role = frame[roles[fold]].to_numpy()
        fit, gate, held = role == "fit", role == "gate", role == "heldout"
        mapper = analysis.fit_transition(a[fit], b[fit], groups[fit], st).ridge
        features = mapper.predict(a)
        features[fit] = mapper.oof
        sm = analysis.symbols(book, features[:, patterns])
        agreement = analysis.rule_agreement(book, sm[gate], d_fold[gate], label_tiers=True)
        if agreement != fr["gate"]:
            raise ValueError("frozen predicate routes could not be reproduced")
        train_anchors = analysis.anchor_rows(ids, groups, fit, st["anchor_salt"])
        tree = analysis.fit_baselines(sm[train_anchors], d_fold[train_anchors], st)["cart"]
        if tree is None or tree.get_n_leaves() != fr["baselines"]["cart_leaves"]:
            raise ValueError("existing pilot CART leaf count differs")
        depths += leaf_depths(tree.tree_)
        gate_leaf, held_leaf = tree.apply(sm[gate]), tree.apply(sm[held])
        g_pred, h_pred = tree.predict(sm[gate]), tree.predict(sm[held])
        certification = {}
        for leaf in np.flatnonzero(tree.tree_.children_left == -1):
            mask = gate_leaf == leaf
            tier = assign_tier(int(mask.sum()), int(np.sum(g_pred[mask] == d_fold[gate][mask])))
            certification[leaf] = tier == "CERTIFIED"
            stats["leaf-count"] += 1
            stats[f"tier-{tier.lower()}"] += 1
        arms["tree"]["decision"][held] = h_pred
        arms["tree"]["certified"][held] = [certification[int(leaf)] for leaf in held_leaf]
        pred, fired = analysis.apply_rulebook(book, sm[held])
        arms["pilot-search"]["decision"][held] = pred
        arms["pilot-search"]["certified"][held] = [agreement[i]["tier"] == "CERTIFIED" for i in fired]
        d[held] = d_fold[held]
    bs = analysis.bootstrap(groups, st)
    all_rows = np.ones(len(d), dtype=bool)
    if (d < 0).any():
        raise ValueError("tree did not score all heldout rows")
    report = {}
    for arm, vals in arms.items():
        match = vals["decision"] == d
        report[arm] = {
            "fidelity": analysis.stat_ci(bs, all_rows, lambda j: float(match[j].mean())),
            "balanced-fidelity": analysis.stat_ci(bs, all_rows, lambda j: analysis.balanced_fidelity(vals["decision"][j], d[j])),
            "certified-coverage": analysis.stat_ci(bs, all_rows, lambda j: float(vals["certified"][j].mean())),
            "fidelity-negative": analysis.stat_ci(bs, d == 0, lambda j: float(match[j].mean())),
            "fidelity-positive": analysis.stat_ci(bs, d == 1, lambda j: float(match[j].mean())),
        }
    if report["tree"]["fidelity"] != recorded["rules"]["baselines_heldout"]["cart"]["fidelity"]:
        raise ValueError("tree fidelity differs from the pinned CART baseline")
    report["tree"].update(stats, **{"mean-conditions": float(np.mean(depths))})
    doc = {"schema": "pixtra.r1.isic_tiered_tree/1", "cell": CELL,
           "scope": "existing pilot predicates; frozen gates and heldout training folds",
           "comparison": "pilot-search rulebook; Algorithm 2 pending",
           "source_receipt_sha256": TRAIN_SHA, "runner_sha256": script_sha, "amendment_sha256": amendment,
           **report}
    with output.open("x", encoding="ascii", newline="\n") as f:
        json.dump(doc, f, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    try:
        run(Path(sys.argv[1]), sys.argv[2], sys.argv[3])
    except Exception as e:
        print("PH-5 STOP: " + type(e).__name__, file=sys.stderr)
        sys.exit(1)
    print("PH-5 pilot-predicate tiered tree OK")
