"""PH-10, one independent label-free HAM10000 representation extraction."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path("__R1_ISIC2017_PROJECT_HOME__")
CODE_COMMIT = "025af3d9e9c98277037bc3b84c11ab991056cb85"
PI_SHA = "96897b0468a4f4302e70f07acaf3e5fcae1eab7f456b3b08dcb71ba8caf33874"
HAM_RECEIPT = "ca12185bca8e525af1768b2d643a3b4bcbf511986c9d799e4328b9fad2c3fcc0"
HAM_COMPLETED = "bf85c39c9eecd4f50a627f8ed96165127381358d2d470557ac4d187adfb053b5"
FREEZE = "d894ea30dad30d608cce3b2b983b083a013b6a8ba0c83ce9180e433664322328"
LINKS = "fda95ad4e2e0b4ad1dd1ef09b7b7c6b4715959e0902fa39a7b30604e4fd9e08b"
CELL_PINS = {
    "cnxt_grid": "72c99a228674ad46a2b292cf7df9982254797ad480f56ccd27b831116252a91b",
    "cnxt_gap": "93a2ad7f54934c5c6bb72b3b84ba3eb633d57dc9947a05df57a4545373b499da",
    "rn50_grid": "29838bc8b27b120a367d8f978801fbe3a61d37b2680449e6f4ec11c74e57ef12",
    "rn50_gap": "1c510efadb66b7378f83698048ab490bac4d0cfcb733ec958b2d694e4e66f9a9",
}


def sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def pinned(path, expected):
    if sha(path) != expected:
        raise ValueError("input pin differs: " + path.name)
    return path


def write_new(path, data):
    with path.open("x", encoding="ascii", newline="\n") as file:
        json.dump(data, file, sort_keys=True, indent=2, allow_nan=False)
        file.write("\n")


def score(run, previous):
    if run.parent != ROOT / "records" or previous.parent != ROOT / "records":
        raise ValueError("unexpected isolate roots")
    j2 = json.loads(pinned(ROOT / "results/external_ham10000/HAM_RECEIPT.json", HAM_RECEIPT).read_bytes())
    pinned(ROOT / "artifacts/sealing/HAM_EXTERNAL_COMPLETED.json", HAM_COMPLETED)
    frozen = ROOT / "artifacts/frozen"
    body = json.loads(pinned(frozen / "FREEZE_RECEIPT.json", FREEZE).read_bytes())
    code = ROOT / "code" / CODE_COMMIT
    for path, pin in j2["code_sha256"].items():
        pinned(code / path, pin)
    sys.path[:0] = [str(code / "isic"), str(code / "src")]
    import pandas as pd
    from isic2017 import analysis, ham10000
    from isic2017.common import hash_ids

    cache = ROOT / "ham10000/cache"
    info = json.loads(pinned(cache / ham10000.CACHE_RECEIPT, j2["ham_cache_receipt_sha256"]).read_bytes())
    index_path = pinned(cache / "ham_index.parquet", info["members"]["ham_index.parquet"])
    ids = pd.read_parquet(index_path, columns=["image_id"])["image_id"].tolist()
    if hash_ids(ids) != info["ordered_id_sha256"] or len(ids) != info["n_images"]:
        raise ValueError("label-free index order differs")
    records = ROOT / "ham10000/records"
    links = pinned(records / ham10000.LINKS, LINKS)
    with np.load(links, allow_pickle=False) as link_doc:
        distance = int(link_doc["max_hamming"])
    cohorts = {"non-linked": ham10000.nonlinked_mask({"records": records}, ids, distance),
               "full": np.ones(len(ids), dtype=bool)}
    cells = {}
    for cell in ("cnxt_grid", "cnxt_gap"):
        a_path = previous / f"{cell}_A.npy"
        a_sha = sha(a_path)
        a = np.load(a_path, allow_pickle=False, mmap_mode="r")
        if a.ndim != 2 or a.shape[0] != len(ids) or not np.isfinite(a).all():
            raise ValueError("preserved A is not aligned")
        found = body["per_cell"][cell]
        folder = frozen / cell
        arrays = records / "cells" / f"{cell}.npz"
        with np.load(pinned(arrays, CELL_PINS[cell]), allow_pickle=False) as saved:
            logits = saved["logits_full"][:, 0]
            if (str(saved["ckpt_sha256"]) != found["ckpt_sha256"]["full"]
                    or str(saved["cache_receipt_sha256"]) != j2["ham_cache_receipt_sha256"]):
                raise ValueError("retained logits scope differs")
        if logits.shape != (len(ids),) or not np.isfinite(logits).all():
            raise ValueError("retained logits are invalid")
        decisions = analysis.load_decision_record(folder / "decision_record.json", found["decision_record_sha256"])
        original = analysis.decide(logits, decisions)
        mapper = analysis.FrozenTransition.from_file(pinned(folder / "transition.npz", found["transition_sha256"]))
        book = json.loads(pinned(folder / "rulebook.json", found["rulebook_sha256"]).read_bytes())
        feature_indices = [analysis.TIDX[name] for name in analysis.RULE_TARGETS]
        estimate, _ = analysis.apply_rulebook(book, analysis.symbols(book, mapper.predict(a)[:, feature_indices]))
        scored = {}
        for name, mask in cohorts.items():
            agreement = estimate[mask] == original[mask]
            balanced = analysis.balanced_fidelity(estimate[mask], original[mask])
            scored[name] = {"fidelity": {"value": float(agreement.mean()) if len(agreement) else None},
                            "balanced-fidelity": {"value": float(balanced) if np.isfinite(balanced) else None}}
        cells[cell] = {"subsets": scored, "activation_sha256": a_sha, "retained_logits_source_sha256": CELL_PINS[cell],
                       "rulebook_sha256": found["rulebook_sha256"]}
    pinned(ROOT / "artifacts/sealing/HAM_EXTERNAL_COMPLETED.json", HAM_COMPLETED)
    path = run / "HAM_RULE_FIDELITY.json"
    write_new(path, {"schema": "pixtra.r1.ham_rule_fidelity/1", "scope": "preserved cells only, label-free scoring",
                     "ham_receipt_sha256": HAM_RECEIPT, "frozen_receipt_sha256": FREEZE,
                     "cohort_links_sha256": LINKS, "cells": cells})
    print("PH-10 two preserved cells scored")


if __name__ == "__main__":
    try:
        score(Path(sys.argv[1]), Path(sys.argv[2]))
    except Exception as error:
        print("PH-10 preserved scorer STOP: " + type(error).__name__, file=sys.stderr)
        sys.exit(1)
