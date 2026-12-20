"""PH-10 authorised retry of the two remaining label-free representations."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path("__R1_ISIC2017_PROJECT_HOME__")
CODE_COMMIT = "025af3d9e9c98277037bc3b84c11ab991056cb85"
PI_SHA = "b492acaa8fd6703a099cee41df456caf08ab2d94a8f4ad555f6f499f4e508522"
HAM_RECEIPT = "ca12185bca8e525af1768b2d643a3b4bcbf511986c9d799e4328b9fad2c3fcc0"
HAM_COMPLETED = "bf85c39c9eecd4f50a627f8ed96165127381358d2d470557ac4d187adfb053b5"
FREEZE = "d894ea30dad30d608cce3b2b983b083a013b6a8ba0c83ce9180e433664322328"
LINKS = "fda95ad4e2e0b4ad1dd1ef09b7b7c6b4715959e0902fa39a7b30604e4fd9e08b"
CELL_PINS = {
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


def authorise(run, script_sha, amendment_sha):
    record = run / "AUTHORITY.json"
    doc = json.loads(record.read_bytes())
    want = {"pi_sha256": PI_SHA, "runner_sha256": script_sha, "amendment_sha256": amendment_sha,
            "scope": "HAM10000 identity-view A extraction, remaining ResNet cells only, no labels",
            "ham_receipt_sha256": HAM_RECEIPT, "freeze_sha256": FREEZE}
    if doc != want or sha(Path(__file__)) != script_sha:
        raise ValueError("independent PH-10 authority does not match")
    for name in ("STARTED.json", "COMPLETE.json", "HAM_RULE_FIDELITY.json"):
        if (run / name).exists():
            raise ValueError("PH-10 extraction already started")
    return sha(record)


def validate_logits(observed, retained):
    if observed.shape != retained.shape or not np.isfinite(observed).all() or not np.isfinite(retained).all():
        raise ValueError("logit-alignment")
    if not np.allclose(observed, retained, atol=5.0e-5, rtol=5.0e-5):
        raise ValueError("identity-logit-tolerance")


def run_extract(run, script_sha, amendment_sha):
    if run.parent != ROOT / "records" or not run.name.startswith("r1_ph10_retry_"):
        raise ValueError("not the separate PH-10 run directory")
    authority = authorise(run, script_sha, amendment_sha)
    ham_receipt_path = ROOT / "results/external_ham10000/HAM_RECEIPT.json"
    ham_completed_path = ROOT / "artifacts/sealing/HAM_EXTERNAL_COMPLETED.json"
    j2 = json.loads(pinned(ham_receipt_path, HAM_RECEIPT).read_bytes())
    completed = json.loads(pinned(ham_completed_path, HAM_COMPLETED).read_bytes())
    if completed["receipt_sha256"] != HAM_RECEIPT or j2["freeze_receipt_sha256"] != FREEZE:
        raise ValueError("J2 completion does not bind the freeze")
    code = ROOT / "code" / CODE_COMMIT
    for name, pin in j2["code_sha256"].items():
        pinned(code / name, pin)
    sys.path[:0] = [str(code / "isic"), str(code / "src")]
    from isic2017 import adapter, analysis, ham10000, infer, sealing, train
    from isic2017.common import hash_ids
    from steps import fit

    cfg = fit.load_all(str(code / "isic/configs/isic2017.yaml"),
                       str(code / "isic/configs/isic2017_run.yaml"))
    hcfg, hcfg_sha = ham10000.load_ham_config(code / "isic/configs/isic2017_ham10000.yaml")
    if cfg["_config_sha256"] != j2["config_sha256"] or hcfg_sha != j2["ham_config_sha256"]:
        raise ValueError("J2 configuration pin differs")
    freeze_folder = ROOT / "artifacts/frozen"
    body = json.loads(pinned(freeze_folder / "FREEZE_RECEIPT.json", FREEZE).read_bytes())
    if body["schema"] != sealing.FREEZE_SCHEMA or body["body_sha256"] != sealing.body_sha256(body):
        raise ValueError("freeze body differs")
    for name, pin in body["code_sha256"].items():
        pinned(code / name, pin)
    if not set(CELL_PINS) <= set(body["per_cell"]):
        raise ValueError("freeze cell set differs")
    paths = ham10000.ham_paths(cfg, hcfg)
    if paths["cache"] != ROOT / "ham10000/cache" or paths["completed"] != ham_completed_path:
        raise ValueError("unexpected label-free source roots")
    pinned(paths["records"] / ham10000.LINKS, LINKS)
    for cell, pin in CELL_PINS.items():
        entry = body["per_cell"][cell]
        pinned(paths["cells"] / f"{cell}.npz", pin)
        pinned(infer.ckpt_file(cfg, cell, "full"), entry["ckpt_sha256"]["full"])
        for name, key in (("transition.npz", "transition_sha256"), ("decision_record.json", "decision_record_sha256"),
                          ("rulebook.json", "rulebook_sha256")):
            pinned(freeze_folder / cell / name, entry[key])
    if not torch.cuda.is_available():
        raise RuntimeError("no GPU available for the authorised extraction")
    device = torch.device("cuda")
    torch.set_num_threads(int(cfg["_run"]["torch_threads"]))
    flag = train.RequeueFlag().install()
    write_new(run / "STARTED.json", {"authority_sha256": authority, "j2_completed_sha256": HAM_COMPLETED})
    cache = ham10000.verify_cache(paths)
    if cache["receipt_sha256"] != j2["ham_cache_receipt_sha256"]:
        raise ValueError("HAM cache differs from J2")
    subgroups = {
        "non-linked": ham10000.nonlinked_mask(paths, cache["ids"], int(cfg["grouping"]["max_hamming"])),
        "full": np.ones(cache["n"], dtype=bool),
    }
    coords = np.arange(cache["n"])
    zero = np.zeros((len(coords), len(adapter.HEADS)), dtype=np.float32)
    features = [analysis.TIDX[name] for name in analysis.RULE_TARGETS]
    cells = {}
    for cell, pin in CELL_PINS.items():
        with np.load(paths["cells"] / f"{cell}.npz", allow_pickle=False) as archive:
            retained = archive["logits_full"][:, 0]
            entry = body["per_cell"][cell]
            if (str(archive["ckpt_sha256"]) != entry["ckpt_sha256"]["full"]
                    or str(archive["cache_receipt_sha256"]) != cache["receipt_sha256"]):
                raise ValueError("retained prediction binding differs")
        folder = freeze_folder / cell
        decision = json.loads((folder / "decision_record.json").read_bytes())
        rulebook = json.loads((folder / "rulebook.json").read_bytes())
        mapper = analysis.FrozenTransition.from_file(folder / "transition.npz")
        print("PH-10 checkpoint admission", flush=True)
        model, ckpt_sha = infer.load_model(cfg, cell, "full", device)
        if ckpt_sha != entry["ckpt_sha256"]["full"]:
            raise ValueError("loaded frozen checkpoint differs")
        dataloader = train.loader(train.CanvasRGBSet(cache["npy"], coords, zero, 0, False),
                                  int(cfg["_run"]["eval_batch"]), cfg["_run"])
        print("PH-10 forward pass", flush=True)
        logits, a, rows = train.predict(model, dataloader, cfg["imaging"], device, flag)
        if not np.array_equal(rows, coords) or not np.isfinite(a).all() or a.shape != (len(coords), model.a_dim):
            raise ValueError("activation extraction order or shape differs")
        if retained.shape != (len(rows),) or not np.isfinite(retained).all():
            raise ValueError("retained classifier logits are invalid")
        # Fidelity is defined against the original decisions, including near-threshold rows.
        validate_logits(logits[:, 0], retained)
        original_decision = analysis.decide(retained, decision)
        print("PH-10 original-decision scoring", flush=True)
        symbols = analysis.symbols(rulebook, mapper.predict(a)[:, features])
        predicted, _ = analysis.apply_rulebook(rulebook, symbols)
        values = {}
        for name, use in subgroups.items():
            match = predicted[use] == original_decision[use]
            balanced = analysis.balanced_fidelity(predicted[use], original_decision[use])
            values[name] = {
                "fidelity": {"value": float(match.mean()) if len(match) else None},
                "balanced-fidelity": {"value": float(balanced) if np.isfinite(balanced) else None},
            }
        with (run / f"{cell}_A.npy").open("xb") as file:
            np.save(file, a, allow_pickle=False)
        print("PH-10 cell complete", flush=True)
        cells[cell] = {"subsets": values, "retained_logits_source_sha256": pin,
                       "checkpoint_sha256": ckpt_sha, "rulebook_sha256": entry["rulebook_sha256"]}
        del model

    pinned(ham_completed_path, HAM_COMPLETED)
    pinned(ham_receipt_path, HAM_RECEIPT)
    pinned(freeze_folder / "FREEZE_RECEIPT.json", FREEZE)
    aggregate = run / "HAM_RULE_FIDELITY.json"
    write_new(aggregate, {
        "schema": "pixtra.r1.ham_rule_fidelity/1", "scope": "label-free, frozen rulebook vs retained classifier",
        "authority_sha256": authority, "frozen_receipt_sha256": FREEZE, "ham_receipt_sha256": HAM_RECEIPT,
        "cache_receipt_sha256": cache["receipt_sha256"], "cache_index_sha256": hash_ids(cache["ids"]),
        "cohort_links_sha256": LINKS, "cells": cells,
        "interval": "unavailable without a separate admitted label-free lesion-group mapping",
    })
    write_new(run / "COMPLETE.json", {"aggregate_sha256": sha(aggregate), "authority_sha256": authority})


if __name__ == "__main__":
    try:
        run_extract(Path(sys.argv[1]), sys.argv[2], sys.argv[3])
    except Exception as error:
        code = str(error) if str(error) in {"logit-alignment", "identity-logit-tolerance"} else "see-stage"
        print("PH-10 retry STOP: " + type(error).__name__ + " " + code, file=sys.stderr)
        sys.exit(1)
    print("PH-10 label-free aggregate OK")
