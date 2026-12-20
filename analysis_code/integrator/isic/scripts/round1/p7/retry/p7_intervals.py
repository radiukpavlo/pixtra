"""P7 intervals after in-memory reproduction of the original C5 primary certification."""

from pathlib import Path
import csv
import hashlib
import json
import sys

import numpy as np
import yaml

sys.path[:0] = ["/workspace/src", "/workspace/pilot", "/workspace/pilot/steps", "/runner"]
from cxr_audit.semtra.discovery import decision_frame, instability_flags
from cxr_pilot import prelim_certify as certify
from cxr_pilot import prelim_g3_stage as g3
from cxr_pilot import prelim_infer as c5
from cxr_pilot import prelim_payload as payload
from cxr_pilot.common import load_config
from cxr_pilot.prelim_rebuild import canvas_payload
import r1_cxr_ph2_cpu as retained

CODE = Path("/workspace")
COMMAND = Path("/task/c5_command_primary.json")
COMMAND_SHA = "7f20f65599375f3154932d0defb457f9c222604c01684d956b2ee90103df6526"
C5_SHA = "ead5b41e5244b33f4e8818c93f3d6491266db5c1bf27781db8f2aea4d92474e1"


def require(condition):
    if not condition:
        raise ValueError("P7 original C5 parity failed")


def selection_indexes(path, allocation):
    manifest = retained.read_doc(path / "MANIFEST.json", allocation["manifest_sha256"])
    index = retained.pin(path / "canvas_512_index.parquet", manifest["files"]["canvas_512_index.parquet"])
    npy = retained.pin(path / "canvas_512.npy", manifest["files"]["canvas_512.npy"])
    require(index.is_file())
    mm = np.load(npy, mmap_mode="r", allow_pickle=False)
    require(canvas_payload(mm)["sha256"] == manifest["canvas_payload_sha256"] == allocation["canvas_payload_sha256"])
    del mm
    return c5.select_index(path, allocation), npy


def reproduce(runtime, cfg, cell, body, book_sha, folder, ckpt, npy, index, pos, patients, allocation,
              allocation_sha, commit, rules, expected):
    bundle = body["full_train_bundle"]
    file = retained.pin(ckpt / cell / "full/best.pt", bundle["best_pt_sha256"])
    with np.load(folder / "cpu_parity_fixture.npz", allow_pickle=False) as fixture:
        n_heads = fixture["logits_gpu_full"].shape[1]
    a, logits = c5._infer(runtime, cfg, cell, n_heads, file, npy, index["canvas_row"].to_numpy())
    decisions = g3.core_decisions(logits, bundle["T_core"], bundle["t_model"]).astype(np.int64)[pos]
    cuts = {name: row for name, row in body["cut_points"].items() if row.get("predicates")}
    names = sorted(cuts)
    transitions = body["transitions"]
    def map_at(key):
        p = payload.load_payload(folder / f"{key}.npz", transitions[key]["sha256"])
        return certify.decision_values(p, a[pos], names)
    values = map_at("T_full")
    flags, _ = instability_flags(values, [map_at(f"t_f{k}") for k in range(5)], cuts)
    frame = decision_frame(values, cuts)
    proof = certify.certify_cell(body=body, frozen_sha256=book_sha, receipt=allocation,
                                receipt_sha256=allocation_sha, code_commit=commit, frame=frame,
                                d_model=decisions, clusters=patients, flags=flags, rules_cfg=rules)
    require(hashlib.sha256(c5._canon(proof)).hexdigest() == expected["certification_sha256"])
    masks, consequents = certify.rule_masks(body["rulebook"], frame)
    fired = certify.first_fire_index(np.asarray(masks, dtype=bool), len(decisions))
    agreements = np.asarray(consequents)[fired] == decisions
    settings = {"replicates": certify.N_BOOT, "seed": certify.SEED, "unit": "patient", "interval": "percentile"}
    return decisions, agreements, proof["routes"]["overall"], settings


def class_intervals(decisions, agreements, point_record, settings, patients):
    uniq, inv = np.unique(np.asarray(patients, dtype=object).astype(str), return_inverse=True)
    require(len(uniq) >= 2 and settings["unit"] == "patient" and settings["interval"] == "percentile")
    groups = [np.flatnonzero(inv == k) for k in range(len(uniq))]
    rng = np.random.default_rng(settings["seed"])
    samples = [[], []]
    for _ in range(settings["replicates"]):
        pick = rng.integers(0, len(uniq), len(uniq))
        rows = np.concatenate([groups[k] for k in pick])
        for c, dest in enumerate(samples):
            mask = decisions[rows] == c
            if mask.any():
                dest.append(float(np.mean(agreements[rows][mask])))
    result = {}
    for c, word in enumerate(("negative", "positive")):
        mask = decisions == c
        require(int(mask.sum()) == point_record[f"n_d{c}"]
                and int(agreements[mask].sum()) == point_record[f"agree_d{c}"])
        value = float(np.mean(agreements[mask])) if mask.any() else None
        result[word] = {"value": value, "ci95": certify._percentile(samples[c]) if value is not None else None}
    return result


def run(amendment):
    cmd = c5.load_c5_command(retained.pin(COMMAND, COMMAND_SHA))
    require(not cmd["ensemble"])
    paths = {k: Path(v) for k, v in cmd["paths"].items()}
    primary = retained.read_doc(paths["inference"] / c5.INFERENCE_RECEIPT, C5_SHA)
    allocation_sha = cmd["allocation_receipt"]["sha256"]
    allocation = retained.read_doc(Path(cmd["allocation_receipt"]["path"]), allocation_sha)
    config = load_config(g3.pinned(cmd["s03_config"], "S03_CONFIG"))
    rules = yaml.safe_load((CODE / "configs/v4/rules.yaml").read_text(encoding="utf-8"))
    runtime = c5.TorchRuntime()
    verified = {}
    for cell in cmd["cells"]:
        entry = cmd["frozen_rules"][cell]
        digest, body = g3.validate_frozen(entry, cell, CODE)
        folder = Path(entry["path"]).parent
        cpu = body["cpu_parity"]
        for name in ("cpu_parity.json", "cpu_parity_fixture.npz"):
            pin = cpu["fixture_sha256"] if name.endswith(".npz") else cpu["receipt_sha256"]
            retained.pin(folder / name, pin)
        check = c5.combination_check(cell, "full", body, folder, paths["ckpt"], config,
                                     runtime.meta(), runtime, cmd["code_commit"], CODE)
        require(check["status"] == "PASS")
        verified[cell] = (body, digest, folder)
    index, npy = selection_indexes(paths["vsel"], allocation)
    pos, patients = c5._anchor_positions(index)
    inputs = []
    for cell, (body, digest, folder) in verified.items():
        expected = primary["cells"][cell]
        require(expected["status"] == "DONE")
        result = reproduce(runtime, config, cell, body, digest, folder, paths["ckpt"], npy, index, pos,
                           patients, allocation, allocation_sha, cmd["code_commit"], rules, expected)
        inputs.append((cell, result))
    print("P7 C5 primary certification parity PASS", flush=True)
    slots = {}
    for cell, data in inputs:
        for cls, interval in class_intervals(*data, patients).items():
            slot = f"r1-rulemetrics-cxr-{cell.replace('_','-')}-valsel-fidelity-{cls}-with-ci"
            slots[slot] = interval
    asset = "r1_cxr_p7_fidelity_intervals.tex"
    out = Path("/out")
    with (out / asset).open("x", encoding="ascii", newline="\n") as f:
        for slot, interval in sorted(slots.items()):
            f.write(rf"\resultvalue{{{slot}}}{{{retained.fmt(interval)}}}" + "\n")
    with (out / "number_provenance.csv").open("x", encoding="ascii", newline="\n") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(("asset", "place", "slot", "how", "status", "printed", "source", "pointer", "raw", "sha256"))
        for slot, interval in sorted(slots.items()):
            writer.writerow((asset, slot, slot, "c5_patient_cluster_percentile", "NE" if interval["value"] is None else "OK",
                             retained.fmt(interval), "C5 primary inference receipt", slot, json.dumps(interval), C5_SHA))
    with (out / "SLOT_NAMES.txt").open("x", encoding="ascii", newline="\n") as f:
        f.write("\n".join(sorted(slots)) + "\n")
    with (out / "COMPLETE.json").open("x", encoding="ascii", newline="\n") as f:
        json.dump({"files": {name: retained.digest(out / name) for name in (asset, "number_provenance.csv", "SLOT_NAMES.txt")},
                   "slots": len(slots), "amendment_sha256": amendment, "c5_sha256": C5_SHA}, f, sort_keys=True)
        f.write("\n")
    print("P7 aggregate stage PASS", flush=True)


if __name__ == "__main__":
    try:
        run(sys.argv[1])
    except Exception as exc:
        print("P7 STOP " + type(exc).__name__, file=sys.stderr)
        sys.exit(1)
