"""PH-4 registered rule chain on the approved nested ISIC eligibility substrate."""

from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import sys
import traceback

import numpy as np
import pandas as pd

ROOT = Path("__R1_ISIC2017_PROJECT_HOME__")
CODE = "554392175b0086f9091bee7f4f165c125c902777"
RECEIPT = "dadc198a8d340d8bd95ee4ce44b2869596ed6a9bfe1f315e3b1694323b9437d0"
RULES_PIN = "ad7702b1e3fb275a98ad5c4484b2efbd65ace4dfe9c0bc92d14237f6aedac18a"
RULE_CODE = {
    "semtra/discovery.py": "b24bfba197a36fbae8907ae6409a693e76193b787f9461bedab1fce46470e595",
    "semtra/wedd.py": "7b164bb8a1516215c26d661272ddc2156ab70a069263ab5230e09f2cbb1dc144",
    "semtra/production_rules.py": "72ab39a39693d9f6764bffdf019c990b84dbb3c24261b64e0b7467352208577c",
    "semtra/roughsets.py": "c8750fd23f3d8067e43e1a4a5496e53b210ad063b17f3bfdf253237773738ff3",
    "semtra/baselines.py": "2289e534ae8707ef49e289d305a705059f38fc87f0881cf8caf352e4c5e89836",
    "transition/decoders.py": "4529e8c5dc3db430891e013560af36137acd221d0372a2b1100afcfe23dbc073",
}
CELLS = ("cnxt_grid", "cnxt_gap", "rn50_grid", "rn50_gap")
LABEL = "post hoc adaptation of the eligibility substrate"


def pinned(path, digest):
    with path.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != digest:
            raise ValueError("input pin differs: " + path.name)
    return path


def nested_views(a, reference, groups, fit, analysis, transition, st, fold):
    fit_rows = np.flatnonzero(fit)
    g = groups[fit_rows]
    salt = st["inner_salt"] + f"ph4|outer{fold}|"
    tags = transition.inner_folds(g, 5, salt)
    if set(tags.tolist()) != set(range(5)):
        raise ValueError("nested group-disjoint mapper views did not cover five folds")
    oof = np.full_like(reference, np.nan)
    views = np.full((*reference.shape, 5), np.nan)
    for view in range(5):
        train, held = fit_rows[tags != view], fit_rows[tags == view]
        model = analysis.fit_transition(a[train], reference[train], groups[train], st).ridge
        mapped = model.predict(a[fit_rows])
        views[fit_rows, :, view] = mapped
        oof[held] = mapped[tags == view]
    assignments = np.full(len(a), -1)
    assignments[fit_rows] = tags
    return oof, views, assignments


def discovery_anchors(ids, groups, fit, analysis, settings):
    selected = analysis.anchor_rows(ids, groups, fit, settings["anchor_salt"])
    mask = np.zeros(len(fit), dtype=bool)
    mask[selected] = True
    if not mask.any() or (mask & ~fit).any() or len(np.unique(groups[mask])) != int(mask.sum()):
        raise ValueError("discovery anchors do not match one per fit-role group")
    return mask


def fit_boolean_calibrator(values, target, anchors, decoders):
    observed = anchors & np.isfinite(values) & np.isfinite(target)
    return decoders.fit_calibrator(values[observed], target[observed])


def positive_nondefault_fired(routes, predicted):
    return bool(np.any((routes >= 0) & (predicted == 1)))


def boot_metrics(analysis, bs, d, pred, cert, default):
    rows = np.ones(len(d), dtype=bool)
    agree = pred == d
    return {
        "fidelity": analysis.stat_ci(bs, rows, lambda j: float(agree[j].mean())),
        "balanced-fidelity": analysis.stat_ci(bs, rows, lambda j: analysis.balanced_fidelity(pred[j], d[j])),
        "certified-coverage": analysis.stat_ci(bs, rows, lambda j: float(cert[j].mean())),
        "default-share": analysis.stat_ci(bs, rows, lambda j: float(default[j].mean())),
        "fidelity-negative": analysis.stat_ci(bs, d == 0, lambda j: float(agree[j].mean())),
        "fidelity-positive": analysis.stat_ci(bs, d == 1, lambda j: float(agree[j].mean())),
    }


def run(index, out, script_sha, amendment):
    cell = CELLS[index]
    code = ROOT / "code" / CODE
    results = ROOT / "results/train_analysis"
    doc = json.loads(pinned(results / "ANALYZE_TRAIN_RECEIPT.json", RECEIPT).read_bytes())
    for name, sha in doc["code_sha256"].items():
        pinned(code / name, sha)
    for name, sha in RULE_CODE.items():
        pinned(code / "src/cxr_audit" / name, sha)
    rules_path = pinned(out / "registered_rules.yaml", RULES_PIN)
    sys.path[:0] = [str(code / "isic"), str(code / "src")]
    from cxr_audit.config import load_yaml
    from cxr_audit.eval.bootstrap import SEED
    from cxr_audit.semtra import baselines, discovery, production_rules as rules
    from cxr_audit.transition import decoders
    from isic2017 import adapter, analysis, transition
    from isic2017.common import hash_ids

    rules_cfg = load_yaml(rules_path)
    policy = rules.RulePolicy.from_config(rules_cfg)
    settings = discovery.ChainSettings(
        policy=policy, head=adapter.HEADS[0], exclusions=(),
        max_per_class=rules_cfg["candidate_ladder"]["max_candidates_per_class"],
        min_class_support=rules_cfg["eligibility"]["min_consequent_class_support_train_anchors"],
        max_disagreement=rules_cfg["eligibility"]["max_post_discretization_object_disagreement"], seed=SEED,
    )
    cache = ROOT / "cache"
    pins = doc["train_inputs"]["members"]
    role_keys = [f"role_f{i}" for i in range(5)]
    frame = pd.read_parquet(pinned(cache / "train_index.parquet", pins["train_index.parquet"]),
                            columns=["image_id", "group_id", "split", *role_keys])
    target = pd.read_parquet(pinned(cache / "train_B.parquet", pins["train_B.parquet"]),
                             columns=["image_id", *analysis.TARGETS])
    if not target["image_id"].equals(frame["image_id"]) or not frame["split"].eq("train").all():
        raise ValueError("unexpected ISIC train substrate")
    ids, groups = frame["image_id"].to_numpy(), frame["group_id"].astype(str).to_numpy()
    if hash_ids(ids) != doc["train_ordered_id_sha256"] or not (frame[role_keys].eq("heldout").sum(axis=1) == 1).all():
        raise ValueError("training fold membership differs")
    b = target[list(analysis.TARGETS)].to_numpy(dtype=np.float64)
    st = doc["settings"]
    rows = len(b)
    score = np.full(rows, -1)
    arms = {arm: (score.copy(), np.zeros(rows, bool), np.zeros(rows, bool))
            for arm in ("algorithm2", "pilot-search", "tree")}
    pilot = json.loads(pinned(results / f"{cell}.json", doc["outputs"][f"{cell}.json"]).read_bytes())
    counts, tree_counts, fail_targets, condition_counts, tree_depths = Counter(), Counter(), set(), [], []
    failed_conditions = positive_fires = 0
    excluded_conditions = 0
    print_rows = None
    pilot_positive_flags = []
    main_targets = [name for name in analysis.RULE_TARGETS if "_centroid_" not in name]
    fold_pins = doc["fold_complete_receipts_sha256"][cell]
    if len(fold_pins) != 5 or len(pilot["folds"]) != 5:
        raise ValueError("unexpected fold receipts")
    for fold, pin in enumerate(fold_pins):
        path = ROOT / "artifacts" / cell / f"fold{fold}"
        rec = json.loads(pinned(path / "stage_complete.json", pin).read_bytes())
        if rec["schema"] != "isic2017.stage/1" or rec["stage"] != "complete":
            raise ValueError("bad completed fit")
        members = rec["members"]
        a = np.load(pinned(path / "A.npy", members["A.npy"]), allow_pickle=False)
        logits = np.load(pinned(path / "logits.npy", members["logits.npy"]), allow_pickle=False)[:, 0]
        stored_rows = np.load(pinned(path / "rows.npy", members["rows.npy"]), allow_pickle=False)
        if not np.array_equal(stored_rows, np.arange(rows)):
            raise ValueError("fit row alignment differs")
        role = frame[role_keys[fold]].to_numpy()
        fit, gate, held = role == "fit", role == "gate", role == "heldout"
        f_pilot = pilot["folds"][fold]
        archive = ROOT / "artifacts" / "analysis" / cell / f"fold{fold}"
        decision = analysis.load_decision_record(archive / "decision_record.json", f_pilot["decision_record_sha256"])
        book = json.loads(pinned(archive / "rulebook.json", f_pilot["rulebook_sha256"]).read_bytes())
        d = analysis.decide(logits, decision)
        score[held] = d[held]
        anchors = discovery_anchors(ids, groups, fit, analysis, st)

        full = analysis.fit_transition(a[fit], b[fit], groups[fit], st).ridge
        xref = full.predict(a)
        nested, maps, labels = nested_views(a, b, groups, fit, analysis, transition, st, fold)
        ref = np.where(fit[:, None], xref, np.nan)
        attributes = []
        for name in main_targets:
            j = analysis.TIDX[name]
            is_bool = analysis.IS_BOOL[j]
            kind = "bool" if is_bool else "fraction"
            spec = SimpleNamespace(name=name, kind=kind, domain=(0.0, 1.0))
            calibrator = fit_boolean_calibrator(nested[:, j], b[:, j], anchors, decoders) if is_bool else None
            decoder = decoders.decoder_spec(spec, calibrator)
            attributes.append(discovery.Attribute(
                name, kind, name.replace("_", " "), None, nested[:, j], b[:, j], np.isfinite(b[:, j]),
                ref[:, j], maps[:, j, :], decoder,
            ))
        found = discovery.discover(attributes, rows=fit, anchors=anchors, folds=labels, d=d, settings=settings)
        ineligible = set(analysis.RULE_TARGETS) - set(found.attributes)
        for rule in book["rules"]:
            for _, name, _ in rule["antecedents"]:
                if name in ineligible:
                    failed_conditions += 1
                    fail_targets.add(name)
                    excluded_conditions += int(name not in main_targets)

        raw = pd.DataFrame({name: xref[:, analysis.TIDX[name]] for name in found.attributes}, index=np.arange(rows))
        eligible = found.usable
        gate_data = discovery.decision_frame(raw.loc[gate], eligible)
        held_data = discovery.decision_frame(raw.loc[held], eligible)
        fitted_book = rules.certify(found.rulebook, gate_data, d[gate])
        fired = rules.first_fire(fitted_book, held_data)
        rr, cert, default = arms["algorithm2"]
        rr[held] = [fitted_book.rules[i].consequent for i in fired]
        default[held] = fired == len(fitted_book.rules) - 1
        cert[held] = [i != len(fitted_book.rules) - 1 and fitted_book.certification[i]["tier"] == "CERTIFIED"
                      for i in fired]
        positive_fires += int(any(fitted_book.rules[i].consequent == 1 and i < len(fitted_book.rules) - 1
                                  for i in fired))
        for rule, certification in zip(fitted_book.rules[:-1], fitted_book.certification[:-1], strict=True):
            counts[certification["tier"]] += 1
            condition_counts.append(rule.n_conditions)
        if fold == 0:
            print_rows = [{"conditions": list(rule.names), "consequent": rule.consequent,
                           "level": rule.level, "tier": q["tier"], "default": rule.is_default,
                           "coverage": q["matched"] / int(gate.sum()), "fidelity": q["precision"]}
                          for rule, q in zip(fitted_book.rules, fitted_book.certification, strict=True)]

        rr, cert, default = arms["tree"]
        tree = baselines.fit_cart(found.data, d[anchors], found.attributes,
                                  max_leaves=policy.max_rules, min_samples_leaf=st["cart"]["min_samples_leaf"],
                                  policy=policy)
        tree = baselines.certify(tree, gate_data, d[gate], policy)
        leaves = baselines.decide(tree, held_data)
        rr[held] = [tree.leaves[i].consequent for i in leaves]
        cert[held] = [tree.certification[i]["tier"] == "CERTIFIED" for i in leaves]
        tree_counts.update(q["tier"] for q in tree.certification)
        tree_depths.extend(len(leaf.literals) for leaf in tree.leaves)

        rr, cert, default = arms["pilot-search"]
        features = xref[:, [analysis.TIDX[name] for name in analysis.RULE_TARGETS]]
        sm_gate = analysis.symbols(book, features[gate])
        agreement = analysis.rule_agreement(book, sm_gate, d[gate], label_tiers=True)
        if agreement != f_pilot["gate"]:
            raise ValueError("pilot gate routes differ from their frozen record")
        pred, fired = analysis.apply_rulebook(book, analysis.symbols(book, features[held]))
        rr[held], default[held] = pred, fired < 0
        pilot_positive_flags.append(positive_nondefault_fired(fired, pred))
        cert[held] = [agreement[i]["tier"] == "CERTIFIED" for i in fired]
        print("PH-4 outer fold finished", flush=True)

    if (score < 0).any() or any((pred < 0).any() for pred, _, _ in arms.values()):
        raise ValueError("a heldout score is missing")
    bs = analysis.bootstrap(groups, st)
    reports = {arm: boot_metrics(analysis, bs, score, *state) for arm, state in arms.items()}
    frozen_pilot = pilot["rules"]["routes_heldout"]
    for metric, reference in (("fidelity", "fidelity"), ("balanced-fidelity", "balanced_fidelity"),
                              ("certified-coverage", "qualified_coverage")):
        if reports["pilot-search"][metric] != frozen_pilot[reference]:
            raise ValueError("pilot heldout aggregate differs from its frozen record")
    reports["algorithm2"].update({"nondefault-rule-count": sum(counts.values()),
        "mean-conditions": float(np.mean(condition_counts)) if condition_counts else None,
        "folds-positive-rule-fires": positive_fires, "gatefail-conditions": failed_conditions,
        "gatefail-targets": len(fail_targets), "policy-excluded-conditions": excluded_conditions,
        **{f"tier-{word.lower()}": counts[word] for word in ("CERTIFIED", "PROVISIONAL", "UNCERTIFIED")}})
    reports["tree"].update({"leaf-count": sum(tree_counts.values()), "mean-conditions": float(np.mean(tree_depths)),
        **{f"tier-{word.lower()}": tree_counts[word] for word in ("CERTIFIED", "PROVISIONAL", "UNCERTIFIED")}})
    result = {"schema": "pixtra.r1.isic_algorithm2/1", "scope": "heldout training folds", "label": LABEL,
              "cell": cell, "runner_sha256": script_sha, "amendment_sha256": amendment,
              "train_receipt_sha256": RECEIPT, "fold_receipts_sha256": fold_pins,
              "primary_printable_fold0": print_rows if cell == CELLS[0] else None,
              "pilot_positive_fires": {"amendment_sha256": "0bdc4358a121d44389f09846be3d307ef59485208a072043760007d31faad557",
                                       "folds": pilot_positive_flags, "scope": "heldout training folds"},
              **reports}
    with (out / f"{cell}_ALGORITHM2.json").open("x", encoding="ascii", newline="\n") as f:
        json.dump(result, f, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    try:
        run(int(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4])
    except Exception as exc:
        location = traceback.extract_tb(exc.__traceback__)[-1]
        print(f"PH-4 STOP: {type(exc).__name__} at {Path(location.filename).name}:{location.lineno}",
              file=sys.stderr)
        sys.exit(1)
    print("PH-4 and PH-5 nested comparison cell OK")
