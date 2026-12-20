"""P6 matched identity extraction and frozen group intervals under FINAL 0059."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path("__R1_ISIC2017_PROJECT_HOME__")
CODE = "025af3d9e9c98277037bc3b84c11ab991056cb85"
VENV = "fd6af2a7d522a521d94e1e6dbf6c85578a1a1454"
PI = "576741d653f684ca12b0cfb239b2688cd62c0b12059e6574c47816525c56052e"
STEP_AB = "cca02935bf4849f873c05edfcac62d66cc88c7acb452941206b47c16a5409936"
ENV = "f4fb05f28065af64b20a2dc304d88ca06ee0017fb7bee1fd78d48a718f00ee1e"
J2 = "ca12185bca8e525af1768b2d643a3b4bcbf511986c9d799e4328b9fad2c3fcc0"
COMPLETED = "bf85c39c9eecd4f50a627f8ed96165127381358d2d470557ac4d187adfb053b5"
FREEZE = "d894ea30dad30d608cce3b2b983b083a013b6a8ba0c83ce9180e433664322328"
LINKS = "fda95ad4e2e0b4ad1dd1ef09b7b7c6b4715959e0902fa39a7b30604e4fd9e08b"
RUN_CONFIG = "0f84b3ab697b758016b569b3dd454ac2be80a87d40ebffc96cd5e4c757435f44"
GROUP_DIR = ROOT / "records/r1_ph10_groups_20261211T132523Z"
GROUP_RECEIPT = "ee36c54207caeeca20aaad3a341ad4e928e5352c08457efd5247e7a6f480c959"
CELL_PINS = {
    "rn50_grid": "29838bc8b27b120a367d8f978801fbe3a61d37b2680449e6f4ec11c74e57ef12",
    "rn50_gap": "1c510efadb66b7378f83698048ab490bac4d0cfcb733ec958b2d694e4e66f9a9",
}


class Stop(RuntimeError):
    pass


def require(condition, label):
    if not condition:
        raise Stop(label)


def sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def pinned(path, expected, label):
    require(isinstance(expected, str) and re.fullmatch(r"[0-9a-f]{64}", expected), label)
    require(sha(path) == expected, label)
    return path


def read_pinned(path, expected, label):
    require(isinstance(expected, str) and re.fullmatch(r"[0-9a-f]{64}", expected), label)
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == expected, label)
    return json.loads(raw)


def write_new(path, data):
    with path.open("x", encoding="ascii", newline="\n") as file:
        json.dump(data, file, sort_keys=True, indent=2, allow_nan=False)
        file.write("\n")


def report(label):
    print("P6 step_c " + label, flush=True)


def authorise(run, authority_sha, precheck_sha):
    record_root = ROOT / "records"
    require(run.parent == record_root and run.name.startswith("r1_p6_step_c_")
            and not run.is_symlink() and run.resolve(strict=True).parent == record_root.resolve(), "run_directory")
    require(Path(__file__).resolve() == (run / "p6_extract.py").resolve(), "runner_location")
    authority = read_pinned(run / "AUTHORITY.json", authority_sha, "authority_hash")
    expected = {
        "schema": "pixtra.r1.p6_step_c_authority/1",
        "scope": "one matched HAM ResNet identity extraction and frozen group intervals",
        "pi_sha256": PI, "step_ab_result_sha256": STEP_AB, "precheck_sha256": precheck_sha,
        "ham_receipt_sha256": J2, "ham_completed_sha256": COMPLETED, "freeze_sha256": FREEZE,
        "environment_receipt_sha256": ENV, "group_map_receipt_sha256": GROUP_RECEIPT,
        "run_config_sha256": RUN_CONFIG,
    }
    hashes = {
        "p6_extract.py": "runner_sha256", "p6_frozen_intervals.py": "interval_runner_sha256",
        "p6_step_c.sbatch": "wrapper_sha256", "p6_amendment.md": "amendment_sha256",
        "PRECHECK.md": "precheck_sha256", "PI_FINAL_0059.md": "pi_sha256", "STEP_AB_RESULT.md": "step_ab_result_sha256",
    }
    require(set(authority) == set(expected) | set(hashes.values()), "authority_fields")
    require(all(authority[key] == value for key, value in expected.items()), "authority_scope")
    for name, key in hashes.items():
        pinned(run / name, authority[key], "authority_artifact")
    require(not any(path.exists() or path.is_symlink() for path in
                    (run / "STARTED.json", run / "RESULTS")), "already_started")
    return authority


def check_environment():
    venv = ROOT / "code" / VENV / ".venv"
    require(Path(sys.prefix).resolve() == venv.resolve(), "venv_prefix")
    live = subprocess.run([sys.executable, "-I", "-m", "pip", "freeze", "--all"],
                          check=True, capture_output=True, text=True).stdout.splitlines()
    receipt = ROOT / "receipts/env_receipt_fd6af2a7d522.json"
    require(live == read_pinned(receipt, ENV, "environment_receipt")["freeze"], "pip_freeze")
    report("environment MATCH")


def check_code(code, inputs):
    code_root = code.resolve(strict=True)
    for name, pin in inputs.items():
        candidate = (code / name).resolve(strict=True)
        require(candidate.is_relative_to(code_root), "code_path")
        pinned(candidate, pin, "code_pin")


def admit_cache(ham, paths, j2, max_hamming, np):
    receipt = read_pinned(paths["cache"] / ham.CACHE_RECEIPT, j2["ham_cache_receipt_sha256"], "cache_receipt")
    require(receipt.get("schema") == ham.CACHE_SCHEMA
            and set(receipt.get("members", {})) == set(ham.CACHE_MEMBERS), "cache_schema")
    n, order_sha = receipt["n_images"], receipt["ordered_id_sha256"]
    require(type(n) is int and n > 0 and isinstance(order_sha, str)
            and re.fullmatch(r"[0-9a-f]{64}", order_sha), "cache_order")
    canvas = pinned(paths["cache"] / "ham_canvas_512.npy",
                    receipt["members"]["ham_canvas_512.npy"], "canvas_pin")
    mapped = np.load(canvas, mmap_mode="r", allow_pickle=False)
    require(mapped.ndim == 4 and mapped.shape[0] == n
            and ham.array_payload_sha256(mapped) == receipt["canvas_payload_sha256"], "canvas_payload")
    del mapped
    links = pinned(paths["records"] / ham.LINKS, LINKS, "cohort_links")
    with np.load(links, allow_pickle=False) as archive:
        require(str(archive["ordered_id_sha256"]) == order_sha
                and int(archive["max_hamming"]) == max_hamming, "cohort_order")
        dmin = archive["dmin"]
    require(dmin.ndim == 2 and dmin.shape[0] == n, "cohort_shape")
    masks = {"non-linked": ~(dmin <= max_hamming).any(axis=1), "full": np.ones(n, dtype=bool)}
    return canvas, n, order_sha, masks


def validate_logits(observed, retained, np):
    if observed.shape != retained.shape or not np.isfinite(observed).all() or not np.isfinite(retained).all():
        raise Stop("logit-alignment")
    if not np.allclose(observed, retained, atol=5.0e-5, rtol=5.0e-5):
        raise Stop("identity-logit-tolerance")


def identity_cells(cfg, paths, j2, body, canvas, n, dev, flag, train, infer, adapter, np):
    coords = np.arange(n)
    zero = np.zeros((len(coords), len(adapter.HEADS)), dtype=np.float32)
    admitted = {}
    for cell, pin in CELL_PINS.items():
        flag.check()
        report(cell + " identity START")
        train.set_determinism(int(cfg["classifier"]["seed"]))
        entry = body["per_cell"][cell]
        retained_file = pinned(paths["cells"] / f"{cell}.npz", pin, "retained_logits_pin")
        with np.load(retained_file, allow_pickle=False) as archive:
            retained = archive["logits_full"][:, 0]
            require(str(archive["ckpt_sha256"]) == entry["ckpt_sha256"]["full"]
                    and str(archive["cache_receipt_sha256"]) == j2["ham_cache_receipt_sha256"],
                    "retained_logits_binding")
        require(retained.shape == (len(coords),) and np.isfinite(retained).all(), "retained_logits_order")
        pinned(infer.ckpt_file(cfg, cell, "full"), entry["ckpt_sha256"]["full"], "checkpoint_pin")
        model, ckpt_sha = infer.load_model(cfg, cell, "full", dev)
        require(ckpt_sha == entry["ckpt_sha256"]["full"], "loaded_checkpoint")
        dataloader = train.loader(train.CanvasRGBSet(canvas, coords, zero, 0, False),
                                  int(cfg["_run"]["eval_batch"]), cfg["_run"])
        logits, a, rows = train.predict(model, dataloader, cfg["imaging"], dev, flag)
        require(np.array_equal(rows, coords) and np.isfinite(a).all()
                and a.shape == (len(coords), model.a_dim), "activation_order")
        validate_logits(logits[:, 0], retained, np)
        admitted[cell] = {"a": a, "retained": retained, "checkpoint_sha256": ckpt_sha}
        del dataloader, model, logits, rows
        report(cell + " identity PASS")
    return admitted


def score_cells(admitted, masks, body, frozen, analysis, np):
    features = [analysis.TIDX[name] for name in analysis.RULE_TARGETS]
    outcomes, cells = {}, {}
    for cell, accepted in admitted.items():
        entry = body["per_cell"][cell]
        folder = frozen / cell
        decision = analysis.load_decision_record(folder / "decision_record.json", entry["decision_record_sha256"])
        rulebook = read_pinned(folder / "rulebook.json", entry["rulebook_sha256"], "rulebook")
        transition = pinned(folder / "transition.npz", entry["transition_sha256"], "transition")
        mapper = analysis.FrozenTransition.from_file(transition)
        original = analysis.decide(accepted["retained"], decision)
        symbols = analysis.symbols(rulebook, mapper.predict(accepted["a"])[:, features])
        predicted, _ = analysis.apply_rulebook(rulebook, symbols)
        values = {}
        for name, use in masks.items():
            match = predicted[use] == original[use]
            balanced = analysis.balanced_fidelity(predicted[use], original[use])
            values[name] = {
                "fidelity": {"value": float(match.mean()) if len(match) else None},
                "balanced-fidelity": {"value": float(balanced) if np.isfinite(balanced) else None},
            }
        cells[cell] = {"subsets": values, "retained_logits_source_sha256": CELL_PINS[cell],
                       "checkpoint_sha256": accepted["checkpoint_sha256"], "rulebook_sha256": entry["rulebook_sha256"]}
        outcomes[cell] = (predicted, original)
    return cells, outcomes


def publish(run, authority_sha, admitted, point_doc, interval_doc, flag, np):
    # Publish the complete set together on the same filesystem.
    with tempfile.TemporaryDirectory(prefix=".p6_stage_", dir=run, ignore_cleanup_errors=True) as stage:
        staged = Path(stage) / "RESULTS"
        staged.mkdir(mode=0o700)
        for cell, accepted in admitted.items():
            flag.check()
            a_path = staged / f"{cell}_A.npy"
            with a_path.open("xb") as file:
                np.save(file, accepted["a"], allow_pickle=False)
            digest = sha(a_path)
            point_doc["cells"][cell]["activation_sha256"] = digest
            interval_doc["cells"][cell]["activation_sha256"] = digest
        points = staged / "HAM_RULE_FIDELITY.json"
        intervals = staged / "HAM_INTERVALS_rn50.json"
        write_new(points, point_doc)
        write_new(intervals, interval_doc)
        write_new(staged / "COMPLETE.json", {
            "aggregate_sha256": sha(points), "intervals_sha256": sha(intervals), "authority_sha256": authority_sha,
        })
        flag.check()
        target = run / "RESULTS"
        require(not target.exists() and not target.is_symlink(), "results_present")
        staged.rename(target)


def run_extract(run, authority_sha, precheck_sha):
    authority = authorise(run, authority_sha, precheck_sha)
    check_environment()
    import numpy as np
    import torch

    code = ROOT / "code" / CODE
    ham_receipt_path = ROOT / "results/external_ham10000/HAM_RECEIPT.json"
    completed_path = ROOT / "artifacts/sealing/HAM_EXTERNAL_COMPLETED.json"
    frozen = ROOT / "artifacts/frozen"
    freeze_path = frozen / "FREEZE_RECEIPT.json"
    j2 = read_pinned(ham_receipt_path, J2, "j2_receipt")
    completed = read_pinned(completed_path, COMPLETED, "completed_receipt")
    require(completed["receipt_sha256"] == J2 and j2["freeze_receipt_sha256"] == FREEZE, "j2_freeze")
    body = read_pinned(freeze_path, FREEZE, "freeze_receipt")
    check_code(code, j2["code_sha256"])
    check_code(code, body["code_sha256"])
    sys.path[:0] = [str(code / "isic"), str(code / "src")]
    from isic2017 import adapter, analysis, ham10000, infer, sealing, train
    from steps import fit

    require(body["schema"] == sealing.FREEZE_SCHEMA and body["body_sha256"] == sealing.body_sha256(body)
            and set(CELL_PINS) <= set(body["per_cell"]), "freeze_body")
    run_config = pinned(code / "isic/configs/isic2017_run.yaml", RUN_CONFIG, "run_config_pin")
    cfg = fit.load_all(str(code / "isic/configs/isic2017.yaml"), str(run_config))
    hcfg, hcfg_sha = ham10000.load_ham_config(code / "isic/configs/isic2017_ham10000.yaml")
    require(cfg["_config_sha256"] == j2["config_sha256"] and hcfg_sha == j2["ham_config_sha256"]
            and cfg["_run_config_sha256"] == RUN_CONFIG, "config_binding")
    paths = ham10000.ham_paths(cfg, hcfg)
    require(paths["cache"] == ROOT / "ham10000/cache" and paths["completed"] == completed_path
            and paths["records"] == ROOT / "ham10000/records"
            and paths["cells"] == ROOT / "ham10000/records/cells", "ham_roots")

    torch.set_num_threads(int(cfg["_run"]["torch_threads"]))
    available = torch.cuda.is_available()
    count = torch.cuda.device_count()
    report("CUDA available=" + str(available).lower() + " count=" + str(count))
    require(available, "cuda_unavailable")
    require(count == 1, "cuda_device_count")
    try:
        torch.cuda.init()
    except Exception as error:
        raise Stop("cuda_initialization") from error
    report("CUDA initialization PASS")
    flag = train.RequeueFlag().install()
    flag.check()
    write_new(run / "STARTED.json", {"authority_sha256": authority_sha, "j2_completed_sha256": COMPLETED})

    canvas, n, order_sha, masks = admit_cache(ham10000, paths, j2, int(cfg["grouping"]["max_hamming"]), np)
    interval_code = pinned(run / "p6_frozen_intervals.py", authority["interval_runner_sha256"], "interval_runner")
    spec = importlib.util.spec_from_file_location("p6_frozen_intervals", interval_code)
    interval_runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(interval_runner)
    groups = interval_runner.load_groups(GROUP_DIR, GROUP_RECEIPT, J2, j2["ham_cache_receipt_sha256"],
                                         order_sha, n, read_pinned, pinned, require, np)

    admitted = identity_cells(cfg, paths, j2, body, canvas, n, torch.device("cuda"),
                              flag, train, infer, adapter, np)
    require(set(admitted) == set(CELL_PINS), "global_identity")
    report("BOTH identity PASS")

    flag.check()
    cells, outcomes = score_cells(admitted, masks, body, frozen, analysis, np)
    interval_cells = interval_runner.frozen_intervals(groups, masks, body["settings"], outcomes,
                                                       cells, ham10000, analysis, flag, require, np)
    report("frozen intervals PASS")
    for path, pin in ((completed_path, COMPLETED), (ham_receipt_path, J2), (freeze_path, FREEZE)):
        pinned(path, pin, "closing_provenance")
    point_doc = {
        "schema": "pixtra.r1.ham_rule_fidelity/1", "scope": "label-free, frozen rulebook vs retained classifier",
        "authority_sha256": authority_sha, "frozen_receipt_sha256": FREEZE, "ham_receipt_sha256": J2,
        "cache_receipt_sha256": j2["ham_cache_receipt_sha256"], "cache_index_sha256": order_sha,
        "cohort_links_sha256": LINKS, "cells": cells, "interval": "HAM_INTERVALS_rn50.json",
    }
    interval_doc = {
        "schema": "pixtra.r1.ham_rule_fidelity_intervals/1", "ham_receipt_sha256": J2,
        "frozen_receipt_sha256": FREEZE, "group_map_receipt_sha256": GROUP_RECEIPT, "cells": interval_cells,
    }
    publish(run, authority_sha, admitted, point_doc, interval_doc, flag, np)


if __name__ == "__main__":
    try:
        require(len(sys.argv) == 4, "arguments")
        run_extract(Path(sys.argv[1]), sys.argv[2], sys.argv[3])
    except Stop as error:
        report("STOP " + str(error))
        sys.exit(1)
    except Exception:
        report("STOP unexpected_exception")
        sys.exit(1)
    report("PASS")
