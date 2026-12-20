"""Format completed per-cell Round 1 aggregates and their display table bodies."""

from __future__ import annotations

import argparse
import csv
import json
from hashlib import file_digest
import math
from pathlib import Path
from statistics import mean
import sys

FORMAT = "0b9007f0407ef22f027118cd8312996b11680129a3d0ef32c7e8f94528d0e9d3"
CELLS = ("cnxt_grid", "cnxt_gap", "rn50_grid", "rn50_gap")
FIELDS = ("asset", "place", "slot", "how", "status", "printed", "source", "pointer", "raw", "sha256")


def sha(p):
    with p.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def present(text):
    return text if text else "NE"


ALGORITHM2_TABLES = ("supp_r1_alg2isic_summary_rows.tex", "supp_r1_alg2isic_rulebook_rows.tex",
                     "supp_r1_tree_rows.tex")
ROUTE_METRICS = ("fidelity", "balanced-fidelity", "certified-coverage", "fidelity-negative", "fidelity-positive")


def emit_algorithm2(b, cell, source, resolve, record, escape, tables, args):
    if (b["label"] != "post hoc adaptation of the eligibility substrate" or b["scope"] != "heldout training folds"
            or b["runner_sha256"] != args.runner_sha256 or b["amendment_sha256"] != args.amendment_sha256):
        raise ValueError("Algorithm 2 runner or scope differs")

    cell_name = cell.replace("_", "-")
    alg = f"r1-alg2isic-{cell_name}"
    tree = f"r1-tree-{cell_name}"
    pilot = f"r1-rulemetrics-{cell_name}"
    counts = {}
    for endpoint in ("nondefault-rule-count", "folds-positive-rule-fires", "gatefail-conditions", "gatefail-targets",
                     "policy-excluded-conditions", "tier-certified", "tier-provisional", "tier-uncertified"):
        counts[endpoint] = resolve(f"{alg}-{endpoint}", source, f"/algorithm2/{endpoint}", "count", interval=False)
    resolve(f"{alg}-mean-conditions", source, "/algorithm2/mean-conditions", "share", interval=False)
    for endpoint in ("leaf-count", "tier-certified", "tier-provisional", "tier-uncertified", "mean-conditions"):
        kind = "share" if endpoint == "mean-conditions" else "count"
        resolve(f"{tree}-{endpoint}", source, f"/tree/{endpoint}", kind, interval=False)

    for arm, prefix, label in (
        ("tree", tree, "Classification tree"),
        ("pilot-search", pilot, "Frozen pilot-search rulebook"),
        ("algorithm2", alg, "Nested Algorithm 2 rulebook"),
    ):
        pr = prefix if arm != "pilot-search" else f"r1-tree-{cell_name}-pilot"
        metrics = tuple(
            resolve(f"{pilot}-oof-{m}" if arm == "pilot-search" and m.startswith("fidelity-") else f"{pr}-oof-{m}",
                    source, f"/{arm}/{m}", "share")
            for m in ROUTE_METRICS
        )
        tables[ALGORITHM2_TABLES[2]].append((escape(cell), label, *metrics))
        if arm == "algorithm2":
            tiers = " / ".join(counts[f"tier-{tier}"] for tier in ("certified", "provisional", "uncertified"))
            tables[ALGORITHM2_TABLES[0]].append((escape(cell), tiers, *metrics[:3]))
    resolve(f"{alg}-oof-default-share", source, "/algorithm2/default-share", "share")

    fired = b["pilot_positive_fires"]
    flags = fired["folds"]
    if (fired["amendment_sha256"] != args.ph1_amendment_sha256 or fired["scope"] != "heldout training folds"
            or len(flags) != 5 or any(not isinstance(flag, bool) for flag in flags)):
        raise ValueError("PH-1 positive-firing authority or fold set differs")
    for index, flag in enumerate(flags):
        record(f"{pilot}-fold{index}-positive-rule-fired", source, f"/pilot_positive_fires/folds/{index}",
               "Yes" if flag else "No", flag, "first_firing_flag")
    record(f"{pilot}-folds-positive-rule-fires", source, "/pilot_positive_fires/folds", str(sum(flags)), flags,
           "count_first_firing_flags")
    record(f"{pilot}-oof-positive-rule-fired", source, "/pilot_positive_fires/folds", "Yes" if any(flags) else "No", flags,
           "any_first_firing_flag")

    rules = b["primary_printable_fold0"]
    if cell != CELLS[0]:
        if rules is not None:
            raise ValueError("printable rulebook is from an unapproved cell")
        return
    if not rules or len(rules) > 13 or [rule["default"] for rule in rules] != [False] * (len(rules) - 1) + [True]:
        raise ValueError("printable rulebook does not end in a single default")
    for i, rule in enumerate(rules):
        if rule["consequent"] not in (0, 1) or len(rule["conditions"]) > 3:
            raise ValueError("printable rule outside the approved policy")
        root = f"/primary_printable_fold0/{i}"
        order = str(i + 1)
        prefix = f"{alg}-printed-rule-{order}"
        consequent = ("not melanoma", "melanoma")[rule["consequent"]]
        conditions = " AND ".join(rule["conditions"]).replace("_", " ")
        wording = f"Default: {consequent}" if rule["default"] else f"IF {conditions} THEN {consequent}"
        printed_rule = escape(wording)
        record(f"{prefix}-text", source, root, printed_rule, rule, "print_rule")
        coverage = resolve(f"{prefix}-gate-coverage", source, root + "/coverage", "share", interval=False)
        fidelity = resolve(f"{prefix}-gate-fidelity", source, root + "/fidelity", "share", interval=False)
        tables[ALGORITHM2_TABLES[1]].append((order, printed_rule, escape(rule["level"] or "--"),
                                           escape(rule["tier"]), coverage, fidelity))


def run(args):
    sys.path.insert(0, str(args.pipeline))
    from results_pipeline.fmt import load_format
    from results_pipeline.ledger import Ledger, MISSING, Ref, Slot
    from results_pipeline.supp_tables import tex_escape

    if sha(args.format) != FORMAT:
        raise ValueError("format file digest differs")
    pinfile = args.input_dir / "PINS.json"
    pins = json.loads(pinfile.read_bytes())
    expected = (CELLS[0],) if args.kind == "TREE" else CELLS
    if set(pins) != {f"{cell}_{args.kind}.json" for cell in expected}:
        raise ValueError("unexpected aggregate path set")
    schemas = {"SPAN": "pixtra.r1.isic_span/1", "NONLINEAR": "pixtra.r1.isic_nonlinear/1",
               "CASCADE": "pixtra.r1.isic_cascade/1", "TREE": "pixtra.r1.isic_tiered_tree/1", "ALGORITHM2": "pixtra.r1.isic_algorithm2/1", "RANK": "pixtra.r1.isic_rank/1"}
    docs, shas = {}, {}
    for name, pin in pins.items():
        path = args.input_dir / name
        if sha(path) != pin:
            raise ValueError("aggregate input digest differs")
        doc = json.loads(path.read_bytes())
        if doc["schema"] != schemas[args.kind] or name != f"{doc['cell']}_{args.kind}.json":
            raise ValueError("aggregate identity differs")
        source = f"isic1:r1/{name}"
        docs[source], shas[source] = doc, pin
    ledger = Ledger(docs, shas, load_format(args.format))
    file_names = {"SPAN": ("span", "supp_r1_span_rows.tex"), "NONLINEAR": ("nlmap", None),
                  "CASCADE": ("cascade", "supp_r1_cascade_rows.tex"), "TREE": ("tree", "supp_r1_tree_rows.tex"),
                  "ALGORITHM2": ("alg2isic", None), "RANK": ("isic_attribution_rank", None)}
    prefix, table = file_names[args.kind]
    asset = f"r1_{prefix}_values.tex"
    values, rows = {}, []
    tables = {name: [] for name in ALGORITHM2_TABLES} if args.kind == "ALGORITHM2" else {}

    def resolve(key, src, ptr, kind="rho", interval=True):
        value = ledger.resolve(Slot(key, "est", (Ref(src, ptr),), kind=kind, interval=interval), asset)
        if value.status == MISSING or value.text is None or key in values:
            raise ValueError("slot is missing or duplicated")
        values[key] = value.text
        return value.text

    def record(key, src, ptr, printed, raw, how):
        if key in values:
            raise ValueError("slot is duplicated")
        values[key] = printed
        ledger.rows.append({"asset": asset, "place": key, "slot": key, "how": how, "status": "OK",
                            "printed": printed, "source": src, "pointer": ptr, "raw": raw, "sha256": shas[src]})

    for cell in expected:
        src = f"isic1:r1/{cell}_{args.kind}.json"
        b = docs[src]
        cell_name = cell.replace("_", "-")
        key = f"r1-{prefix}-{cell_name}"
        if args.kind == "SPAN":
            if set(b["span"]) != {f"fold{i}" for i in range(5)}:
                raise ValueError("unexpected span fold set")
            for metric, column in (("span", "r2"), ("null", "null_mean")):
                data = [fold[column] for fold in b["span"].values()]
                point = mean(data) if all(math.isfinite(x) for x in data) else None
                printed = ledger.fmt["ne"]
                if point is not None:
                    from results_pipeline.fmt import number
                    printed = number(point, "rho", ledger.fmt)
                slot = f"{key}-oof-{metric}"
                ledger.rows.append({"asset": asset, "place": slot, "slot": slot, "how": "mean_of_fixed_folds",
                                    "status": "NE" if point is None else "OK", "printed": printed,
                                    "source": src, "pointer": f"/span/*/{column}", "raw": data, "sha256": shas[src]})
                values[slot] = printed
            for index, family in enumerate(b["ablation"]):
                measures = {}
                for method in ("concept", "random"):
                    for metric in ("absolute-logit-change", "signed-logit-change", "decision-flips"):
                        slot = f"{key}-oof-{family}-{method}-{metric}"
                        measures[method, metric] = resolve(slot, src, f"/ablation/{family}/{method}/{metric}",
                                                            "share" if metric == "decision-flips" else "rho")
                rows.append((escape_label("ISIC " + family, tex_escape), tex_escape(cell),
                             values[f"{key}-oof-span"] if index == 0 else "--",
                             values[f"{key}-oof-null"] if index == 0 else "--",
                             measures["concept", "absolute-logit-change"], measures["random", "absolute-logit-change"],
                             measures["concept", "decision-flips"]))
        elif args.kind == "NONLINEAR":
            if b["label"] != "exploratory adaptation, not the registered comparator":
                raise ValueError("nonlinear adaptation label missing")
            for name, leaf in (("rho", "nonlinear"), ("rho-diff", "nonlinear-minus-linear"), ("rho-linear", "linear")):
                resolve(f"{key}-oof-{name}", src, f"/estimates/{leaf}", "delta" if name == "rho-diff" else "rho")
        elif args.kind == "CASCADE":
            order = ["head", "features7", "features6", "features5", "features4", "features3", "features2", "features1",
                     "input"] if cell.startswith("cnxt") else ["head", "layer4", "layer3", "layer2", "layer1", "input"]
            if set(order) != set(b["stages"]):
                raise ValueError("unexpected cascade stage set")
            for stage in order:
                for method in b["stages"][stage]:
                    alias = "exact" if method == "exact-grid" else method
                    m = []
                    for metric, short, kind in (("mass-share", "mass", "share"), ("pointing", "point", "share"),
                                                ("rank-correlation", "rankcorr", "rho")):
                        m.append(resolve(f"{key}-{alias}-{short}-{stage}", src,
                                         f"/stages/{stage}/{method}/{metric}", kind))
                    rows.append((tex_escape(cell), tex_escape(method), tex_escape(stage), *m))
        elif args.kind == "RANK":
            if (b["scope"] != "frozen heldout randomization cohort" or b["runner_sha256"] != args.runner_sha256
                    or b["amendment_sha256"] != args.amendment_sha256
                    or b["methods_sha256"] != "5dd004d3e1b94169024b486f10b38e9d032bae21ea785923cbebc4a330387369"):
                raise ValueError("rank cohort, runner or method identity differs")
            for mode in ("head", "head-last-stage"):
                methods = ("gradcampp", "ig", "occlusion", "exact") if cell.endswith("_gap") else (
                    "gradcampp", "ig", "occlusion")
                for method in methods:
                    name = "exact-cam" if method == "exact" else method
                    resolve(f"r1-pointing-isic-{cell_name}-rank-{name}-{mode}", src, f"/estimates/{mode}/{method}")
        elif args.kind == "ALGORITHM2":
            emit_algorithm2(b, cell, src, resolve, record, tex_escape, tables, args)
        elif args.kind == "TREE":
            for endpoint in ("leaf-count", "mean-conditions", "tier-certified", "tier-provisional", "tier-uncertified"):
                resolve(f"{key}-{endpoint}", src, f"/tree/{endpoint}",
                        "share" if endpoint == "mean-conditions" else "count", interval=False)
            for arm in ("tree", "pilot-search"):
                row = []
                for endpoint in ("fidelity", "balanced-fidelity", "certified-coverage", "fidelity-negative",
                                 "fidelity-positive"):
                    slot = f"{key}-oof-{endpoint}" if arm == "tree" else f"{key}-{arm}-{endpoint}"
                    row.append(resolve(slot, src, f"/{arm}/{endpoint}", "share"))
                rows.append((tex_escape(arm), *row))
    if set(values) != {row["slot"] for row in ledger.rows}:
        raise ValueError("value and provenance sets differ")
    args.out.mkdir()
    with (args.out / asset).open("x", encoding="ascii", newline="\n") as f:
        for key, value in sorted(values.items()):
            f.write(rf"\resultvalue{{{key}}}{{{value}}}" + "\n")
    (args.out / "SLOT_NAMES.txt").write_text("\n".join(sorted(values)) + "\n", encoding="ascii", newline="\n")
    with (args.out / "number_provenance.csv").open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(ledger.rows)
    if table:
        tables[table] = rows
    for name, body in tables.items():
        with (args.out / name).open("x", encoding="ascii", newline="\n") as f:
            for row in body:
                f.write(" & ".join(present(cell) for cell in row) + r" \\" + "\n")
    materials = {p.name: sha(p) for p in args.out.iterdir()}
    with (args.out / "COMPLETE.json").open("x", encoding="ascii", newline="\n") as f:
        json.dump({**materials, "value_asset": asset, "table_assets": list(tables), "slots": len(values),
                   "cell_pins_sha256": sha(pinfile)}, f, sort_keys=True, indent=2)
        f.write("\n")
    print(f"{prefix} values OK: {len(values)} slots")


def escape_label(name, escape):
    return escape(name.replace("_", " "))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--kind", choices=("SPAN", "NONLINEAR", "CASCADE", "TREE", "ALGORITHM2", "RANK"), required=True)
    for name in ("pipeline", "format", "input-dir", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    for name in ("runner-sha256", "amendment-sha256", "ph1-amendment-sha256"):
        parser.add_argument("--" + name)
    try:
        run(parser.parse_args())
    except Exception as exc:
        print("Round 1 cell aggregate STOP: " + type(exc).__name__, file=sys.stderr)
        sys.exit(1)
