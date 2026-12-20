"""A complete synthetic C3r output folder (<cell>/g3) for the C4 and C5 admission tests (G3 design R5 4.3-4.6; Codex
fix-check 131500Z H1): real ``.npz`` payloads and load parity from the C3r producer (``s16.freeze_core`` on the
synthetic train set of ``synthetic_c3r``), calibration copies, CPU parity files and a fully populated frozen file.
No real data."""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import synthetic_c3r as SY
import yaml

PILOT = Path(__file__).resolve().parents[1]
REPO = PILOT.parent
T_CORE, T_MODEL = 1.2, 0.4


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def file_sha(p: Path) -> str:
    return sha(Path(p).read_bytes())


def build_g3(g3: Path, cell: str, admission: dict, *, n_patients: int = 60, k: int = 16) -> dict:
    """Write the full C3r output of one cell into ``g3``; returns {"path", "sha256"} of the frozen file."""
    import s16_prelim_rule_freeze as S16

    g3.mkdir(parents=True, exist_ok=True)
    d = SY.make(n_patients=n_patients, k=k)
    rules = yaml.safe_load((REPO / "configs/v4/rules.yaml").read_text(encoding="utf-8"))
    ts0 = S16.fit_transitions(d["A_full"], d["A_folds"], d["V"], d["M"], d["is_bool"], d["patients"], d["outer_fold"],
                              d["roles"], SY.TCFG, None)
    P = {j: ts0.T_k[j].predict(d["A_folds"][j]) for j in range(5)}
    a_sha = {"full": sha(d["A_full"].tobytes()), **{f"fold{j}": sha(d["A_folds"][j].tobytes()) for j in range(5)}}
    fr = S16.freeze_core(cell=cell, out=g3, ids=d["ids"], patients=d["patients"], outer_fold=d["outer_fold"],
                         roles=d["roles"], targets=d["targets"], V=d["V"], M=d["M"], is_bool=d["is_bool"],
                         A_full=d["A_full"], A_folds=d["A_folds"], a_sha=a_sha, P_ridge=P,
                         core_probs={j: d["probs"][j][:, 0] for j in range(5)}, t_models={j: 0.6 for j in range(5)},
                         tcfg=SY.TCFG, rules_cfg=rules, registry=d["registry"])
    from cxr_audit.data.splits import anchor_rows

    np.save(g3 / "anchors.npy", anchor_rows(list(d["patients"]), d["ids"]))
    np.save(g3 / "folds.npy", np.asarray(d["outer_fold"], dtype=np.int64))
    cal = {"temperatures": {"Y_pcgr_core": T_CORE, "Y_aux_a": 1.0}, "t_model": T_MODEL, "fit_on": "select"}
    bundles = {}
    for model in ("full", *(f"fold{j}" for j in range(5))):
        f = g3 / f"calibration_{model}.json"
        f.write_text(json.dumps(cal, sort_keys=True), encoding="ascii")
        bundles[model] = {"best_pt_sha256": sha(f"ckpt {model}".encode()), "calibration_sha256": file_sha(f),
                          "T_core": T_CORE, "t_model": T_MODEL}
    from cxr_pilot import prelim_g3_stage as G

    rng = np.random.default_rng(7)
    rows = S16.parity_rows(cell, d["ids"], {j: d["ids"] for j in range(5)}, set(d["ids"]))
    models = {}
    for model in bundles:
        a_gpu = rng.normal(size=(32, k)).astype(np.float32)
        lg = rng.normal(size=(32, 3))
        models[model] = {"a_gpu": a_gpu, "l_gpu": lg, "a_cpu": a_gpu.astype(np.float64) + 1e-6, "l_cpu": lg,
                         "T_core": T_CORE, "t_model": T_MODEL, "ckpt_sha256": bundles[model]["best_pt_sha256"]}
    s03 = yaml.safe_load((REPO / "pilot/configs/prelim01.yaml").read_text(encoding="utf-8"))
    meta = {"cache_payload_sha256": "a1" * 32, "cache_index_sha256": "b2" * 32, "torch_version": "0.0+synthetic",
            "threads": G.CPU_THREADS, "deterministic": True, "image_id": G.IMAGE_ID, "code_commit": "a" * 40,
            "trunk": G.trunk_identity(s03, cell)}
    cpu = G.write_cpu_parity(S16, g3, rows, np.zeros((32, 512, 512), dtype=np.float32), models, meta)
    seal = {"cell": cell, "admitted": True, "reason": "ADMITTED",
            "folds": {str(j): {"admitted": True, "reason": "ADMITTED", "receipt_sha256": sha(f"stage {j}".encode())}
                      for j in range(5)},
            "cohort_copies_sha256": {"cohort_Y": "5" * 64, "cohort_B": "6" * 64, "heads_json": "7" * 64}}
    cert = rules["certification"]
    body = S16.frozen_body(
        cell=cell, learned=fr.learned,
        code={"commit": "a" * 40, "s16_sha256": "1" * 64, "stage_sha256": "2" * 64},
        config={"rules_yaml_sha256": file_sha(REPO / "configs/v4/rules.yaml"), "s03_config_sha256": "3" * 64,
                "registry_sha256": file_sha(REPO / "registry/semantic_registry.yaml"),
                "transition_yaml_sha256": file_sha(REPO / "configs/transition.yaml"),
                "transition": G.expected_transition_args(REPO),
                **S16.config_record(rules)},
        inputs={"a_sha256": a_sha, "c3_seal": seal, "c3_seal_sha256": sha(b"synthetic seal"),
                "c0_receipt_sha256": "4" * 64,
                "cohort_y_sha256": "5" * 64, "cohort_b_sha256": "6" * 64,
                "bhat_cf_sha256": file_sha(g3 / "bhat_cf.npy"), "d_cf_sha256": file_sha(g3 / "d_cf.npy"),
                "anchors_sha256": file_sha(g3 / "anchors.npy"), "folds_sha256": file_sha(g3 / "folds.npy"),
                "ordered_ids_sha256": sha("".join(f"{s}\n" for s in d["ids"]).encode())},
        admission=admission, transitions=fr.files, load_parity_sha256=sha(fr.load_parity_raw),
        full_train_bundle={**bundles["full"], "n_epochs": 7, "temperatures": cal["temperatures"]},
        fold_bundles={str(j): bundles[f"fold{j}"] for j in range(5)},
        cpu_parity=cpu,
        exclusions=fr.preds.excluded,
        tier_criteria={"certification": cert, "sha256": sha(S16.canonical_json(S16._jsonable(cert)))})
    digest = S16.write_frozen(g3, cell, body)
    write_receipt(g3, cell, digest)
    return {"path": str(g3 / f"PRELIM_FROZEN_RULES_{cell}.json"), "sha256": digest}


def copy_g3(golden: Path, dst: Path, cell: str) -> dict:
    shutil.copytree(golden, dst)
    f = dst / f"PRELIM_FROZEN_RULES_{cell}.json"
    return {"path": str(f), "sha256": file_sha(f)}


def load_body(g3: Path, cell: str) -> dict:
    return json.loads((g3 / f"PRELIM_FROZEN_RULES_{cell}.json").read_text(encoding="utf-8"))


def rewrite(g3: Path, cell: str, body: dict, load_parity: dict | None = None) -> dict:
    """Rewrite load_parity.json (when given, re-binding its hash in the body) and the frozen file with its sidecar,
    so a test changes evidence without a plain hash mismatch."""
    import s16_prelim_rule_freeze as S16

    if load_parity is not None:
        raw = (json.dumps(load_parity, sort_keys=True, indent=2) + "\n").encode("ascii")
        (g3 / "load_parity.json").write_bytes(raw)
        body["load_parity_sha256"] = sha(raw)
    digest = S16.write_frozen(g3, cell, body)
    write_receipt(g3, cell, digest)
    return {"path": str(g3 / f"PRELIM_FROZEN_RULES_{cell}.json"), "sha256": digest}


def write_receipt(g3: Path, cell: str, digest: str) -> None:
    """The C3R_RECEIPT.json run_c3r writes last (cell and the frozen file's sha256)."""
    import s16_prelim_rule_freeze as S16

    (g3 / "C3R_RECEIPT.json").write_bytes(S16.canonical_json({"schema": "prelim01.c3r_receipt/1", "cell": cell,
                                                              "frozen_rules_sha256": digest}))
