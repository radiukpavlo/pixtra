"""Create the authorised group-only HAM map and score frozen cluster intervals."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path("__R1_ISIC2017_PROJECT_HOME__")
CODE = "025af3d9e9c98277037bc3b84c11ab991056cb85"
PI = "80a6f8f0ac3f9ebead046f6047bf15424eb1f1d5ee07d8726505b992b9c765c3"
J2 = "ca12185bca8e525af1768b2d643a3b4bcbf511986c9d799e4328b9fad2c3fcc0"
COMPLETED = "bf85c39c9eecd4f50a627f8ed96165127381358d2d470557ac4d187adfb053b5"
FREEZE = "d894ea30dad30d608cce3b2b983b083a013b6a8ba0c83ce9180e433664322328"
LINKS = "fda95ad4e2e0b4ad1dd1ef09b7b7c6b4715959e0902fa39a7b30604e4fd9e08b"
COLUMNS = ("image_id", "lesion_id")
LABEL_FREE_METADATA_BYTES = 690218


def sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def pinned(path, expected):
    if sha(path) != expected:
        raise ValueError("pinned input differs: " + path.name)
    return path


def put(path, doc):
    with path.open("x", encoding="ascii", newline="\n") as file:
        json.dump(doc, file, sort_keys=True, indent=2, allow_nan=False)
        file.write("\n")


def group_projection(path, ids):
    """Retain only the two authorised fields during parsing. Never hash this file."""
    frame = pd.read_csv(path, usecols=list(COLUMNS), dtype=str, keep_default_na=False)
    if set(frame.columns) != set(COLUMNS) or frame["image_id"].duplicated().any():
        raise ValueError("projected metadata index is not unique")
    if set(frame["image_id"]) != set(ids) or frame["lesion_id"].eq("").any():
        raise ValueError("group projection does not match the J2 index")
    return frame.set_index("image_id")["lesion_id"].reindex(ids).to_numpy(dtype=str)


def prepare(run, authority_sha, script_sha, mode):
    authority_file = pinned(run / "AUTHORITY.json", authority_sha)
    authority = json.loads(authority_file.read_bytes())
    if (authority["pi_sha256"] != PI or authority["runner_sha256"] != script_sha
            or authority["read_columns"] != list(COLUMNS)
            or Path(__file__).parent != run or run.parent != ROOT / "records"
            or not run.name.startswith("r1_ph10_groups_")):
        raise ValueError("group-only authority differs")
    code = ROOT / "code" / CODE
    j2_path = ROOT / "results/external_ham10000/HAM_RECEIPT.json"
    j2 = json.loads(pinned(j2_path, J2).read_bytes())
    completed = ROOT / "artifacts/sealing/HAM_EXTERNAL_COMPLETED.json"
    pinned(completed, COMPLETED)
    for name, digest in j2["code_sha256"].items():
        pinned(code / name, digest)
    sys.path[:0] = [str(code / "isic"), str(code / "src")]
    from isic2017 import analysis, ham10000
    from isic2017.common import hash_ids

    frozen = ROOT / "artifacts/frozen"
    body = json.loads(pinned(frozen / "FREEZE_RECEIPT.json", FREEZE).read_bytes())
    cache = ROOT / "ham10000/cache"
    receipt = json.loads(pinned(cache / ham10000.CACHE_RECEIPT, j2["ham_cache_receipt_sha256"]).read_bytes())
    index = pinned(cache / "ham_index.parquet", receipt["members"]["ham_index.parquet"])
    ids = pd.read_parquet(index, columns=["image_id"])["image_id"].tolist()
    order_sha = hash_ids(ids)
    if order_sha != receipt["ordered_id_sha256"] or len(ids) != receipt["n_images"]:
        raise ValueError("J2 row order differs")
    groups_file = run / "GROUPS.npy"
    group_receipt = run / "GROUP_MAP_RECEIPT.json"
    if mode == "create":
        if any((run / name).exists() for name in ("MAP_STARTED.json", groups_file.name, group_receipt.name)):
            raise ValueError("group map already opened or completed")
        meta = ROOT / "ham10000/raw/HAM10000_metadata"
        if meta.stat().st_size != LABEL_FREE_METADATA_BYTES:
            raise ValueError("metadata size differs")
        put(run / "MAP_STARTED.json", {"authority_sha256": authority_sha})
        groups = group_projection(meta, ids)
        with groups_file.open("xb") as file:
            np.save(file, groups, allow_pickle=False)
        put(group_receipt, {"authority_sha256": authority_sha, "group_map_sha256": sha(groups_file),
                           "ordered_id_sha256": order_sha, "j2_receipt_sha256": J2,
                           "cache_receipt_sha256": j2["ham_cache_receipt_sha256"]})
    else:
        saved_map = json.loads(group_receipt.read_bytes())
        if (saved_map["authority_sha256"] != authority_sha or saved_map["j2_receipt_sha256"] != J2
                or saved_map["ordered_id_sha256"] != order_sha):
            raise ValueError("existing group map binding differs")
        groups = np.load(pinned(groups_file, saved_map["group_map_sha256"]), allow_pickle=False)
        if groups.shape != (len(ids),):
            raise ValueError("existing group map shape differs")
    records = ROOT / "ham10000/records"
    links = pinned(records / ham10000.LINKS, LINKS)
    with np.load(links, allow_pickle=False) as archive:
        max_hamming = int(archive["max_hamming"])
    subset = {"non-linked": ham10000.nonlinked_mask({"records": records}, ids, max_hamming),
              "full": np.ones(len(ids), dtype=bool)}
    result = {"schema": "pixtra.r1.ham_rule_fidelity_intervals/1", "ham_receipt_sha256": J2,
              "frozen_receipt_sha256": FREEZE, "group_map_receipt_sha256": sha(group_receipt),
              "cells": {}}
    return analysis, ham10000, body, frozen, records, subset, groups, completed, result


def run(run_dir, authority_sha, script_sha, mode, scored, scored_sha, extracted, tag):
    if sha(Path(__file__)) != script_sha or mode not in ("create", "reuse"):
        raise ValueError("unverified group-only script or mode")
    if tag not in ("cnxt", "rn50") or (mode == "create") != (tag == "cnxt"):
        raise ValueError("unexpected group creation order")
    if scored.parent.parent != ROOT / "records" or extracted.parent != ROOT / "records":
        raise ValueError("unexpected score or activation roots")
    points = json.loads(pinned(scored, scored_sha).read_bytes())
    if points["ham_receipt_sha256"] != J2 or set(points["cells"]) != {f"{tag}_grid", f"{tag}_gap"}:
        raise ValueError("wrong accepted point estimate cohort")
    analysis, ham, body, frozen, records, masks, groups, completed, out = prepare(
        run_dir, authority_sha, script_sha, mode)
    st = body["settings"]
    bs = ham.bootstraps(groups, masks, st)
    target_indices = [analysis.TIDX[name] for name in analysis.RULE_TARGETS]
    for cell, point_record in points["cells"].items():
        a_path = extracted / f"{cell}_A.npy"
        activation_sha = sha(a_path)
        if point_record.get("activation_sha256", activation_sha) != activation_sha:
            raise ValueError("scored activation digest differs")
        a = np.load(a_path, mmap_mode="r", allow_pickle=False)
        if a.ndim != 2 or a.shape[0] != len(groups) or not np.isfinite(a).all():
            raise ValueError("scored activation shape differs")
        files = body["per_cell"][cell]
        folder = frozen / cell
        model = analysis.load_decision_record(folder / "decision_record.json", files["decision_record_sha256"])
        logits_file = records / "cells" / f"{cell}.npz"
        with np.load(pinned(logits_file, point_record["retained_logits_source_sha256"]), allow_pickle=False) as archive:
            logits = archive["logits_full"][:, 0]
        if logits.shape != (len(groups),) or not np.isfinite(logits).all():
            raise ValueError("retained logits are misaligned")
        d = analysis.decide(logits, model)
        rulebook = json.loads(pinned(folder / "rulebook.json", files["rulebook_sha256"]).read_bytes())
        transition = analysis.FrozenTransition.from_file(pinned(folder / "transition.npz", files["transition_sha256"]))
        symbols = analysis.symbols(rulebook, transition.predict(a)[:, target_indices])
        estimate, _ = analysis.apply_rulebook(rulebook, symbols)
        values = {}
        for cohort, mask in masks.items():
            lhs, rhs = estimate[mask], d[mask]
            rows = np.ones(len(lhs), dtype=bool)
            reports = {"fidelity": {"value": None}, "balanced-fidelity": {"value": None}}
            if rows.any():
                reports["fidelity"] = analysis.stat_ci(bs[cohort], rows, lambda j: float(np.mean(lhs[j] == rhs[j])))
                reports["balanced-fidelity"] = analysis.stat_ci(
                    bs[cohort], rows, lambda j: analysis.balanced_fidelity(lhs[j], rhs[j]))
            for key, report in reports.items():
                if report["value"] != point_record["subsets"][cohort][key]["value"]:
                    raise ValueError("bootstrap point differs from the accepted point estimate")
            values[cohort] = reports
        out["cells"][cell] = {"subsets": values, "activation_sha256": activation_sha}
    pinned(completed, COMPLETED)
    put(run_dir / f"HAM_INTERVALS_{tag}.json", out)
    print("PH-10 group-bootstrap aggregate OK")


if __name__ == "__main__":
    try:
        run(Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4], Path(sys.argv[5]), sys.argv[6],
            Path(sys.argv[7]), sys.argv[8])
    except Exception as exc:
        print("PH-10 group-map or interval STOP: " + type(exc).__name__, file=sys.stderr)
        sys.exit(1)
