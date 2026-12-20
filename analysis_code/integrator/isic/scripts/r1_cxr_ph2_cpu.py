"""Recompute PH-2 chest baselines and archived-map rank on development rows only."""

from __future__ import annotations

import argparse
import csv
from decimal import Decimal, ROUND_HALF_UP
from hashlib import file_digest, sha256
import json
import math
from pathlib import Path
import re
import sys
import traceback

import numpy as np
import pandas as pd
from scipy.stats import rankdata
import evaluate as ev

ROOT = Path("/artifacts")
OUT = Path("/out")
RECEIPT = "6707207aba33e35270dd0ad3216a8048e7a04e1e58984373dd9b021e86be0a67"
CONFIG = "063a2b7243a02987107ff298cc75f8824e7672e2a67a25ade664da39475d1aed"
SEALS = {
    "cnxt_grid": "43d92d327a4c404305974e09ae07182768cf1711aa215cf1b084ffe0addc20b5",
    "cnxt_gap": "35d935464364ff2aa7a2de784a0b349a01043e7c99a206dc43f548ca5341b63b",
    "rn50_grid": "f858943252d73fbef8334b895c46362e6c0564f5f21ae1eb927b67361faf31fd",
    "rn50_gap": "31003d40cb44b9a69d10a886cc27fe5104bc87d9e6476fe68119a2726f434237",
}
FOLDS = range(5)
ROLES = [f"role_f{k}" for k in FOLDS]
METHODS = ("exact", "gradcam", "gradcampp", "ig", "occlusion")
MODES = ("head", "head_last_stage")
CORE = frozenset(("alveolar pattern", "consolidation", "infiltrates"))
N_BOOT, BOOT_SEED = 2000, 20260906
ASSET = "r1_cxr_pointing_recovery_values.tex"


def digest(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def pin(path, value):
    if not isinstance(value, str) or not re.fullmatch(r"[a-f0-9]{64}", value) or digest(path) != value:
        raise ValueError("named input digest differs")
    return path


def read_doc(path, value):
    return json.loads(pin(path, value).read_bytes())


def inventories():
    receipt = read_doc(ROOT / "results/attribution/ATTRIBUTION_RECEIPT.json", RECEIPT)
    if (receipt["schema"] != "prelim01.attrib1655/1" or receipt["s03_config_sha256"] != CONFIG
            or set(receipt["inputs_fold_receipts"]) != {f"{cell}/fold{f}" for cell in SEALS for f in FOLDS}):
        raise ValueError("accepted attribution scope differs")
    seals, folds = {}, {}
    for cell, sh in SEALS.items():
        seal = read_doc(ROOT / cell / "C3_CELL_SEAL.json", sh)
        if seal["schema"] != "prelim01.c3_cell_seal/2" or seal["cell"] != cell or seal["folds"] != list(FOLDS):
            raise ValueError("C3 cell seal identity differs")
        if seal["cpu_identity"]["s03_config_sha256"] != CONFIG:
            raise ValueError("C3 source config differs")
        seals[cell] = seal
        for k in FOLDS:
            rel = f"{cell}/fold{k}"
            s18 = read_doc(ROOT / "attrib1655" / rel / "FOLD_DONE.json", receipt["inputs_fold_receipts"][rel])
            s03 = read_doc(ROOT / rel / "stage_complete.json", seal["fold_receipts_sha256"][str(k)])
            info, old = s18["identity"], s03["identity"]
            if (s03["schema"] != "prelim01.stage/1" or s03["stage"] != "complete"
                    or old["cell"] != cell or old["fit"] != str(k) or old["config_sha256"] != CONFIG
                    or info["schema"] != "prelim01.attrib1655_fold/1" or info["cell"] != cell or info["fold"] != k
                    or info["head"] != 0 or tuple(info["methods"]) != METHODS or info["s03_config_sha256"] != CONFIG
                    or info["methods_sha256"] != receipt["methods_sha256"]
                    or info["script_sha256"] != receipt["script_sha256"]):
                raise ValueError("attribution or fitted-fold identity differs")
            ckpt_key = f"/ckpt/prelim01/{cell}/fold{k}/best.pt"
            if info["ckpt_sha256"] != s03["members"][ckpt_key]:
                raise ValueError("attribution and fitted-fold checkpoint digests differ")
            if old["inputs"]["cohort_Y"] != seal["cohort_copies_sha256"]["cohort_Y"]:
                raise ValueError("cohort pin differs from the C3 seal")
            folds[cell, k] = s18, s03
    return receipt, seals, folds


def cohort_geometry(seals, folds):
    extract_pins = {s["cpu_identity"]["release_train_manifest_sha256"] for s in seals.values()}
    cohort_pins = {s["cohort_copies_sha256"]["cohort_Y"] for s in seals.values()}
    canvas_pins = {rec[1]["identity"]["inputs"]["canvas_index"] for rec in folds.values()}
    if not (len(extract_pins) == len(cohort_pins) == len(canvas_pins) == 1):
        raise ValueError("folds disagree on common geometry and cohort")
    cpath = pin(ROOT / "cnxt_grid/cohort/Y_cohort_padchest_gr_train.parquet", next(iter(cohort_pins)))
    index = pd.read_parquet(cpath, columns=["sample_id", "patient_id", "split", *ROLES])
    gpath = pin(ROOT / "cache/canvas_512_index.parquet", next(iter(canvas_pins)))
    canvas = pd.read_parquet(gpath, columns=["sample_id", "pad_x", "pad_y", "canvas_w", "canvas_h"])
    if (not index["split"].eq("train").all() or not index["sample_id"].is_unique
            or not index["sample_id"].equals(canvas["sample_id"]) or index["patient_id"].isna().any()
            or not index[ROLES].eq("heldout").sum(axis=1).eq(1).all()):
        raise ValueError("development row alignment differs")
    manifest = read_doc(ROOT / "release_train/MANIFEST.json", next(iter(extract_pins)))
    if manifest["schema"] != "prelim01.release_train/1":
        raise ValueError("geometry extract is not the C0 train-only extract")
    name = "grounded_reports_train.json"
    entry = manifest["files"][name]
    geometry = pin(ROOT / "release_train" / name, entry["sha256"])
    if geometry.stat().st_size != entry["bytes"]:
        raise ValueError("geometry size differs")
    return index, canvas, geometry


def overlap(rect, boxes):
    xl, yl, xh, yh = rect
    return any(min(xh, b[2]) > max(xl, b[0]) and min(yh, b[3]) > max(yl, b[1]) for b in boxes)


def grid_hits(info, boxes):
    px, py, width, height = (float(info[k]) for k in ("pad_x", "pad_y", "canvas_w", "canvas_h"))
    if not all(math.isfinite(x) for x in (px, py, width, height)) or min(width, height) <= 0:
        raise ValueError("invalid letterbox transform")
    hits = np.zeros(16, dtype=bool)
    for i in range(4):
        for j in range(4):
            rect = (max((j * 128 - px) / width, 0.), max((i * 128 - py) / height, 0.),
                    min(((j + 1) * 128 - px) / width, 1.), min(((i + 1) * 128 - py) / height, 1.))
            hits[i * 4 + j] = rect[2] > rect[0] and rect[3] > rect[1] and overlap(rect, boxes)
    return hits


def fold_rows(path, pin_sha, index, k):
    rows = np.load(pin(path, pin_sha), allow_pickle=False)
    if (rows.ndim != 1 or rows.dtype != np.dtype("int64") or (rows < 0).any() or (rows >= len(index)).any()
            or not np.array_equal(rows, np.unique(rows)) or not index[ROLES[k]].eq("heldout").to_numpy()[rows].all()):
        raise ValueError("artifact rows differ from heldout role")
    return rows


def geometry_for(rows, index, canvas, path):
    selected = {index.at[int(r), "sample_id"]: int(r) for r in rows}
    hits = {}
    with path.open("rb") as f:
        for entry in json.load(f):
            key = "padchest_gr/" + entry["ImageID"]
            if key not in selected:
                continue
            r = selected[key]
            findings = [item for item in entry["findings"] if item.get("abnormal") and CORE.intersection(item["labels"])]
            if r in hits or not findings or any(not f.get("boxes") for f in findings):
                raise ValueError("named eligible row lacks complete core geometry")
            boxes = np.asarray([box for item in findings for box in item["boxes"]], dtype=float)
            if (boxes.ndim != 2 or boxes.shape[1] != 4 or not np.isfinite(boxes).all()
                    or (boxes < 0).any() or (boxes > 1).any() or (boxes[:, 2:] <= boxes[:, :2]).any()):
                raise ValueError("invalid core rectangle")
            hits[r] = grid_hits(canvas.iloc[r], boxes)
    if set(hits) != set(rows.tolist()):
        raise ValueError("train-only geometry does not cover all pinned rows")
    return hits


def rank(left, right):
    a, b = [rankdata(x.reshape(-1, 16), axis=1) for x in (left, right)]
    a -= a.mean(1, keepdims=True)
    b -= b.mean(1, keepdims=True)
    scale = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    return np.divide((a * b).sum(1), scale, out=np.full(len(a), np.nan), where=scale > 0)


def to_4x4(mapped, name):
    if name == "gradcam":
        return mapped.astype(np.float64).reshape(-1, 4, 4, 4, 4).sum(axis=(2, 4))
    return mapped


def summarize(bs, v):
    ok = np.isfinite(v)
    if not ok.any():
        return {"value": None, "ci95": None}
    point, samples = bs.pw_mean(np.where(ok, v, 0), ok)
    lower, upper, _ = ev.ci(samples)
    return {"value": float(point), "ci95": [float(lower), float(upper)] if np.isfinite([lower, upper]).all() else None}


def per_cell(cell, receipt, attachments, eligible, hits, index):
    rows, exact, gc_ranks, grid_ranks = [], [], {m: [] for m in MODES}, {m: [] for m in MODES}
    grid = cell.endswith("_grid")
    for f in FOLDS:
        s18, s03 = attachments[cell, f]
        path = ROOT / "attrib1655" / cell / f"fold{f}"
        old = ROOT / cell / f"fold{f}"
        sr = eligible[cell, f]
        trained = np.load(pin(path / "maps4.npy", s18["members"]["maps4.npy"]), allow_pickle=False)
        if trained.shape != (len(sr), len(METHODS), 4, 4) or not np.isfinite(trained).all():
            raise ValueError("retained attribution map failed shape or finite check")
        random_rows = fold_rows(old / "rand_rows.npy", s03["members"]["rand_rows.npy"], index, f)
        take = np.searchsorted(random_rows, sr)
        if (take >= len(random_rows)).any() or not np.array_equal(random_rows[take], sr):
            raise ValueError("eligible rows do not join to frozen randomization")
        rows.append(sr)
        for method, stem, target, shape in (
            ("gradcam", "gradcam", gc_ranks, (16, 16)),
            ("exact", "grid_contrib", grid_ranks, (4, 4)),
        ):
            if method == "exact" and not grid:
                continue
            for mode in MODES:
                name = f"{stem}_rand_{mode}.npy"
                mapped = np.load(pin(old / name, s03["members"][name]), allow_pickle=False)
                if mapped.shape != (len(random_rows), *shape) or not np.isfinite(mapped).all():
                    raise ValueError("retained randomization map failed shape or finite check")
                target[mode].append(rank(trained[:, METHODS.index(method)], to_4x4(mapped[take], method)))
        positive = np.maximum(trained[:, 0].reshape(-1, 16), 0)
        exact.append(np.array([bool(m.max() > 0 and hits[int(q)][int(m.argmax())]) for q, m in zip(sr, positive, strict=True)]))
    row_order = np.concatenate(rows)
    if len(row_order) == 0 or len(row_order) != len(set(row_order.tolist())):
        raise ValueError("pooled eligible rows differ")
    groups = index["patient_id"].to_numpy()[row_order]
    bs = ev.PatientBootstrap(groups, N_BOOT, BOOT_SEED + 13)
    rs = ev.PatientBootstrap(groups, N_BOOT, BOOT_SEED + 17)
    point = np.concatenate(exact).astype(float)
    center = np.array([hits[int(q)][10] for q in row_order], dtype=float)
    uniform = np.array([hits[int(q)].mean() for q in row_order], dtype=float)
    vals = {method: summarize(bs, vector) for method, vector in (
        ("center", center), ("uniform", uniform), ("center-minus-exact", center - point),
        ("uniform-minus-exact", uniform - point),
    )}
    recorded = receipt["cells"][cell]["methods"]["exact"]["cell_hit"]
    reconstructed = summarize(bs, point)
    if (not math.isclose(recorded["patient_weighted"], reconstructed["value"], abs_tol=1e-8)
            or not np.allclose(recorded["ci"], reconstructed["ci95"], rtol=0, atol=1e-8)):
        raise ValueError("reconstructed exact pointing differs from the admitted benchmark")
    for method, by_mode in (("gradcam", gc_ranks), ("exact", grid_ranks)):
        for mode in MODES:
            if by_mode[mode]:
                val = summarize(rs, np.concatenate(by_mode[mode]))
                vals[f"rankcorr-{method}-{mode.replace('_', '-')}"] = val
                if mode == "head":
                    vals[f"rankcorr-{method}"] = val
    return vals


def fmt(value):
    def number(x):
        d = Decimal(repr(float(x))).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP)
        return format(abs(d) if not d else d, ".3f").replace("-", "$-$")
    p, ci = value["value"], value["ci95"]
    if p is None:
        return "NE"
    return f"{number(p)} ({number(ci[0])} to {number(ci[1])})" if ci is not None else f"{number(p)} (interval NE)"


def write_outputs(values, amendment):
    with (OUT / ASSET).open("x", encoding="ascii", newline="\n") as f:
        for key, printed in sorted(values.items()):
            f.write(rf"\resultvalue{{{key}}}{{{fmt(printed)}}}" + "\n")
    fields = ("asset", "place", "slot", "how", "status", "printed", "source", "pointer", "raw", "sha256")
    with (OUT / "number_provenance.csv").open("x", encoding="ascii", newline="\n") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for key, value in sorted(values.items()):
            writer.writerow({"asset": ASSET, "place": key, "slot": key, "how": "named_dev_artifacts_patient_bootstrap",
                             "status": "NE" if value["value"] is None else "OK", "printed": fmt(value),
                             "source": "CXR attribution receipt and C3 development-fold seals",
                             "pointer": key, "raw": json.dumps(value, sort_keys=True), "sha256": RECEIPT})
    (OUT / "SLOT_NAMES.txt").write_text("\n".join(sorted(values)) + "\n", encoding="ascii")
    with (OUT / "COMPLETE.json").open("x", encoding="ascii", newline="\n") as f:
        materials = (ASSET, "number_provenance.csv", "SLOT_NAMES.txt")
        json.dump({"files": {key: digest(OUT / key) for key in materials}, "value_asset": ASSET,
                   "amendment_sha256": amendment, "source_attribution_receipt_sha256": RECEIPT,
                   "source_c3_seals_sha256": SEALS, "slots": len(values)}, f, sort_keys=True, indent=2)
        f.write("\n")


def run(amendment):
    receipt, seals, attachments = inventories()
    index, canvas, path = cohort_geometry(seals, attachments)
    eligible = {}
    for (cell, fold), (s18, _) in attachments.items():
        rfile = ROOT / "attrib1655" / cell / f"fold{fold}/rows.npy"
        rows = fold_rows(rfile, s18["members"]["rows.npy"], index, fold)
        if sha256(rows.tobytes()).hexdigest() != s18["identity"]["rows_sha256"]:
            raise ValueError("attribution row order differs from receipt")
        if ("cnxt_grid", fold) in eligible and not np.array_equal(rows, eligible["cnxt_grid", fold]):
            raise ValueError("original common benchmark population differs across cells")
        eligible[cell, fold] = rows
    hits = geometry_for(np.unique(np.concatenate(list(eligible.values()))), index, canvas, path)
    bench_path = ROOT / "results/attribution/ATTRIBUTION_BENCHMARK.json"
    bench = read_doc(bench_path, receipt["outputs"]["results/attribution/ATTRIBUTION_BENCHMARK.json"])
    values = {}
    for cell in SEALS:
        for endpoint, value in per_cell(cell, bench, attachments, eligible, hits, index).items():
            values[f"r1-pointing-cxr-{cell.replace('_', '-')}-{endpoint}"] = value
    write_outputs(values, amendment)
    print(f"PH-2 chest CPU OK: {len(values)} aggregate slots")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--amendment-sha256", required=True)
    args = parser.parse_args()
    try:
        run(args.amendment_sha256)
    except Exception as exc:
        loc = traceback.extract_tb(exc.__traceback__)[-1]
        print(f"PH-2 chest CPU STOP: {type(exc).__name__} at {Path(loc.filename).name}:{loc.lineno}", file=sys.stderr)
        sys.exit(1)
