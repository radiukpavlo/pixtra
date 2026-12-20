"""Stage orchestration of the G3 containers C3r and C5+C6 (G3 design R5 sections 4-7).

Each stage reads one command file, re-verifies every pinned input before the first data byte, and writes only under
its output subpaths. C4 lives in ``release_select``. The scientific steps are in ``pilot/steps/s16_prelim_rule_freeze``
(C3r), ``cxr_pilot.prelim_infer`` (C5) and ``pilot/steps/s17_prelim_valsel_certify`` (C6).
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
from pathlib import Path
from typing import Any

import numpy as np

PILOT = Path(__file__).resolve().parents[1]
REPO = PILOT.parent
C3R_SCHEMA = "prelim01.g3_c3r_command/3"            # /2: seal_commit and c3_launch_record_sha256 (gap 6, option A);
#                                                       /3: c3_seal_sha256, the C3 custody digest of the seal (gap 7)
C3R_KEYS = ("schema", "cell", "code_commit", "amendment", "hashed_inputs", "s03_config", "rules_yaml_sha256",
            "paths", "cpu_parity", "seal_commit", "c3_launch_record_sha256", "c3_seal_sha256")
C3R_PATHS = ("artifacts", "ckpt", "cache", "vsel", "out")
C3R_ROLES = ("osf_registration", "freeze1_record", "c0_receipt")
HEX64 = re.compile(r"[0-9a-f]{64}")


class StageStop(RuntimeError):
    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


def sha256_file(path: str | os.PathLike) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def pinned(entry: Any, code: str) -> Path:
    if not isinstance(entry, dict) or not isinstance(entry.get("path"), str) or not (
            isinstance(entry.get("sha256"), str) and HEX64.fullmatch(entry["sha256"])):
        raise StageStop(code)
    p = Path(entry["path"])
    if p.is_symlink() or not p.is_file() or sha256_file(p) != entry["sha256"]:
        raise StageStop(code)
    return p


def verify_hashed(entries: Any, required: tuple[str, ...]) -> dict[str, str]:
    if not isinstance(entries, list):
        raise StageStop("HASHED_INPUT")
    roles: dict[str, str] = {}
    for e in entries:
        pinned(e, "HASHED_INPUT")
        if not isinstance(e.get("role"), str) or e["role"] in roles:
            raise StageStop("HASHED_INPUT")
        roles[e["role"]] = e["sha256"]
    if not set(required) <= set(roles):
        raise StageStop("HASHED_INPUT_MISSING")
    return roles


def load_command(path: str | os.PathLike, schema: str, keys: tuple[str, ...], path_keys: tuple[str, ...]) -> dict:
    try:
        cmd = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError):
        raise StageStop("COMMAND_UNREADABLE") from None
    if (not isinstance(cmd, dict) or set(cmd) != set(keys) or cmd.get("schema") != schema
            or not isinstance(cmd.get("paths"), dict) or set(cmd["paths"]) != set(path_keys)
            or not isinstance(cmd.get("code_commit"), str) or not re.fullmatch(r"[0-9a-f]{40}", cmd["code_commit"])):
        raise StageStop("COMMAND_SCHEMA")
    return cmd


def no_file_under(root: Path) -> bool:
    """True when ``root`` holds no file (empty subfolders made by ``prep`` are allowed)."""
    return not root.exists() or not any(p.is_file() or p.is_symlink() for p in root.rglob("*"))


def load_step(name: str):
    """A pilot step module loaded from its file, registered in ``sys.modules`` before it executes (dataclasses with
    postponed annotations look their module up there; an unregistered module fails at class creation)."""
    import sys

    key = f"prelim_g3_{name}"
    if key in sys.modules:
        return sys.modules[key]
    spec = importlib.util.spec_from_file_location(key, PILOT / "steps" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[key] = mod
    try:
        spec.loader.exec_module(mod)
    except BaseException:
        del sys.modules[key]
        raise
    return mod


# ----------------------------------------------------------------------------------------------- C3r
def admit_full(ctx, cell: str) -> tuple[bool, dict]:
    """The full-fit admission (4.1): s03's ``make_identity`` with ``full_train_plan``, then ``StageStore.done``.
    Returns (admitted, plan); the plan's ``n_epochs`` goes into the frozen ``full_train_bundle``."""
    from .common import read_json

    s03 = ctx.s03
    mb, accum, choice_sha = ctx.microbatch(cell)
    heads = read_json(ctx.paths["cohort"] / "heads.json")["heads"]
    plan = s03.full_train_plan(ctx.paths, ctx.cfg, cell, heads, mb, accum, choice_sha, ctx.inputs)
    ident = s03.make_identity(ctx.cfg, cell, "full", mb, accum, choice_sha, ctx.inputs, plan)
    out, ck = ctx.paths["artifacts"] / cell / "full", ctx.paths["ckpt"] / cell / "full"
    store = s03.StageStore(out, ident)
    try:
        return bool(store.done("complete", s03.required("complete", out, ck, cell, True))), plan
    except (RuntimeError, OSError, ValueError):
        return False, plan


def run_c3r(command_path: str | os.PathLike, repo: Path = REPO, code_probe=None, seal_probe=None) -> dict[str, Any]:
    """C3r for one cell; returns the receipt. Writes only under ``paths.out`` (prelim01/<cell>/g3).

    Admission (4.1), all before the first artifact byte: the command file schema; the executing clone is
    ``code_commit`` with a clean tree; the entered amendment row with its APPROVE review naming the main commit
    (``validate_amendment``, as C4 after Codex review 130000Z H1); the OSF registration, Freeze 1 record and C0
    receipt re-hash; no file under prelim01/vsel; an empty output folder; configs/v4/rules.yaml re-hashes; the cell's
    C3 seal checked at its own commit (:func:`check_seal_at`; ``seal_commit`` and the C3 launch record's sha256 are
    pinned in the command, the record itself is checked by the launcher) and the full-fit admission."""
    import pandas as pd
    import yaml

    from . import prelim_admit as PA
    from .common import load_config, read_json

    S16 = load_step("s16_prelim_rule_freeze")
    cmd = load_command(command_path, C3R_SCHEMA, C3R_KEYS, C3R_PATHS)
    cell = cmd["cell"]
    if (cell not in S16.CELLS or not isinstance(cmd["cpu_parity"], bool)
            or not (isinstance(cmd["seal_commit"], str) and re.fullmatch(r"[0-9a-f]{40}", cmd["seal_commit"]))
            or not (isinstance(cmd["c3_launch_record_sha256"], str) and HEX64.fullmatch(cmd["c3_launch_record_sha256"]))
            or not (isinstance(cmd["c3_seal_sha256"], str) and HEX64.fullmatch(cmd["c3_seal_sha256"]))):
        raise StageStop("COMMAND_SCHEMA")
    verify_code_identity(repo, cmd["code_commit"], **({"probe": code_probe} if code_probe else {}))
    amendment = validate_amendment(cmd["amendment"])
    paths = {k: Path(v) for k, v in cmd["paths"].items()}
    roles = verify_hashed(cmd["hashed_inputs"], C3R_ROLES)
    if not no_file_under(paths["vsel"]):
        raise StageStop("VALIDATION_FILES_EXIST")               # C3r precedes every validation byte read
    out = paths["out"]
    if out.is_symlink() or not out.is_dir() or any(out.iterdir()):
        raise StageStop("OUT_NOT_EMPTY")
    rules_path = repo / "configs/v4/rules.yaml"
    if sha256_file(rules_path) != cmd["rules_yaml_sha256"]:
        raise StageStop("RULES_YAML")
    s03_cfg = pinned(cmd["s03_config"], "S03_CONFIG")
    try:
        ctx = PA.build_context(s03_cfg)
        seal = check_seal_at(ctx, cell, cmd["seal_commit"], repo, **({"probe": seal_probe} if seal_probe else {}))
    except PA.AdmissionError as exc:
        raise StageStop(f"ADMISSION_{exc.code}") from None
    if not isinstance(seal, dict) or seal.get("admitted") is not True or seal.get("reason") != PA.ADMITTED:
        raise StageStop("C3_SEAL_NOT_ADMITTED")
    seal_file = paths["artifacts"] / cell / PA.SEAL            # gap 7: the mounted seal is the C3 custody copy's
    if seal_file.is_symlink() or not seal_file.is_file() or sha256_file(seal_file) != cmd["c3_seal_sha256"]:
        raise StageStop("SEAL_DIGEST")
    admitted, plan = admit_full(ctx, cell)
    if not admitted or type(plan.get("n_epochs")) is not int:
        raise StageStop("FULL_FIT_NOT_ADMITTED")
    cfg = load_config(s03_cfg)
    art = paths["artifacts"] / cell
    y_path = art / "cohort" / "Y_cohort_padchest_gr_train.parquet"
    b_path = art / "cohort" / "B_padchest_gr_train.parquet"
    coh, Bdf = pd.read_parquet(y_path), pd.read_parquet(b_path)
    if Bdf["sample_id"].tolist() != coh["sample_id"].tolist():
        raise StageStop("COHORT_B_ALIGNMENT")
    from . import semantics as PS

    s05 = load_step("s05_transition")
    targets, V, M, is_bool = s05.numeric_projection(Bdf, PS.load_registry(Path(cfg["paths"]["registry"])))
    n = len(coh)
    ids = coh["sample_id"].tolist()
    patients = coh["patient_id"].to_numpy()
    outer = coh["outer_fold"].to_numpy()
    roles_f = {k: coh[f"role_f{k}"].to_numpy() for k in S16.FOLDS}
    A_folds, P_ridge, probs, cal, a_sha, fold_bundles = {}, {}, {}, {}, {}, {}
    for k in S16.FOLDS:
        fd = art / f"fold{k}"
        if not np.array_equal(np.load(fd / "rows.npy"), np.arange(n)):
            raise StageStop("FOLD_ROWS")
        A_folds[k] = np.load(fd / "A.npy").astype(np.float64)
        a_sha[f"fold{k}"] = sha256_file(fd / "A.npy")
        P_ridge[k] = np.load(fd / "transition" / "P_ridge.npy")
        probs[k] = np.load(fd / "probs.npy")
        cal[k] = read_json(fd / "calibration.json")
        (out / calibration_name(f"fold{k}")).write_bytes((fd / "calibration.json").read_bytes())
        ckpt = paths["ckpt"] / cell / f"fold{k}" / "best.pt"
        fold_bundles[str(k)] = {"best_pt_sha256": sha256_file(ckpt),
                                "calibration_sha256": sha256_file(fd / "calibration.json"),
                                "T_core": float(cal[k]["temperatures"][S16.HEAD]), "t_model": float(cal[k]["t_model"])}
    full = art / "full"
    if not np.array_equal(np.load(full / "rows.npy"), np.arange(n)):
        raise StageStop("FULL_ROWS")
    A_full = np.load(full / "A.npy").astype(np.float64)
    a_sha["full"] = sha256_file(full / "A.npy")
    full_cal = read_json(full / "calibration.json")
    (out / calibration_name("full")).write_bytes((full / "calibration.json").read_bytes())
    tcfg = {k: cfg["transition"][k] for k in TRANSITION_ARGS}
    if _norm(tcfg) != _norm(expected_transition_args(repo)):
        raise StageStop("TRANSITION_CONFIG")                # the R5 4.3 arguments as configs/transition.yaml states
    from cxr_audit.data.splits import anchor_rows
    from cxr_audit.stageio.contract import load_registry as v4_registry

    reg = v4_registry()
    rules_cfg = yaml.safe_load(rules_path.read_text(encoding="utf-8"))
    fr = S16.freeze_core(cell=cell, out=out, ids=ids, patients=patients, outer_fold=outer, roles=roles_f,
                         targets=targets, V=V, M=M, is_bool=is_bool, A_full=A_full, A_folds=A_folds, a_sha=a_sha,
                         P_ridge=P_ridge, core_probs={k: probs[k][:, 0] for k in S16.FOLDS},
                         t_models={k: cal[k]["t_model"] for k in S16.FOLDS}, tcfg=tcfg, rules_cfg=rules_cfg,
                         registry=reg)
    np.save(out / "anchors.npy", anchor_rows(list(patients), ids))
    np.save(out / "folds.npy", np.asarray(outer, dtype=np.int64))
    cpu = {"status": "NOT_RUN"}
    if cmd["cpu_parity"]:
        cpu = run_cpu_parity(S16, cfg, cell, coh, paths, art, full_cal, cal, out, cmd["code_commit"])
    full_bundle = {"best_pt_sha256": sha256_file(paths["ckpt"] / cell / "full" / "best.pt"),
                   "calibration_sha256": sha256_file(full / "calibration.json"),
                   "n_epochs": plan["n_epochs"], "temperatures": full_cal["temperatures"],
                   "T_core": float(full_cal["temperatures"][S16.HEAD]), "t_model": float(full_cal["t_model"])}
    cert_block = rules_cfg["certification"]
    body = S16.frozen_body(
        cell=cell, learned=fr.learned,
        code={"commit": cmd["code_commit"], "s16_sha256": sha256_file(PILOT / "steps" / "s16_prelim_rule_freeze.py"),
              "stage_sha256": sha256_file(Path(__file__))},
        config={"rules_yaml_sha256": cmd["rules_yaml_sha256"], "s03_config_sha256": cmd["s03_config"]["sha256"],
                "registry_sha256": sha256_file(repo / "registry/semantic_registry.yaml"),
                "transition_yaml_sha256": sha256_file(repo / "configs/transition.yaml"),
                "transition": tcfg, **S16.config_record(rules_cfg)},
        inputs={"a_sha256": a_sha, "c3_seal": seal, "c3_seal_sha256": sha256_file(art / PA.SEAL),
                "c0_receipt_sha256": roles["c0_receipt"],
                "cohort_y_sha256": sha256_file(y_path), "cohort_b_sha256": sha256_file(b_path),
                "bhat_cf_sha256": sha256_file(out / "bhat_cf.npy"), "d_cf_sha256": sha256_file(out / "d_cf.npy"),
                "anchors_sha256": sha256_file(out / "anchors.npy"), "folds_sha256": sha256_file(out / "folds.npy"),
                "ordered_ids_sha256": hashlib.sha256("".join(f"{s}\n" for s in ids).encode()).hexdigest()},
        admission={"osf_registration": roles["osf_registration"], "freeze1_record": roles["freeze1_record"],
                   "amendment": amendment},
        transitions=fr.files, load_parity_sha256=hashlib.sha256(fr.load_parity_raw).hexdigest(),
        full_train_bundle=full_bundle, fold_bundles=fold_bundles, cpu_parity=cpu, exclusions=fr.preds.excluded,
        tier_criteria={"certification": cert_block,
                       "sha256": hashlib.sha256(S16.canonical_json(S16._jsonable(cert_block))).hexdigest()})
    sha = S16.write_frozen(out, cell, body)
    receipt = {"schema": "prelim01.c3r_receipt/1", "cell": cell, "frozen_rules_sha256": sha,
               "load_parity_sha256": body["load_parity_sha256"], "cpu_parity": cpu.get("verdicts", cpu)}
    (out / C3R_RECEIPT).write_bytes(S16.canonical_json(S16._jsonable(receipt)))
    return receipt


def trunk_identity(cfg: dict, cell: str, repo: Path = REPO) -> dict[str, str]:
    """The CheXpert trunk a cell loads (``build_prelim_cell``): its backbone from configs/v4/models.yaml and the sha256
    the s03 configuration pins for it (``load_trunk`` verifies the file against that value)."""
    import yaml

    cells = yaml.safe_load((repo / "configs/v4/models.yaml").read_text(encoding="utf-8"))["cells"]
    backbone = cells[cell]["backbone"]
    return {"backbone": backbone, "sha256": cfg["trunks"][backbone]["sha256"]}


def run_cpu_parity(S16, cfg, cell, coh, paths, art, full_cal, cal, out, code_commit: str) -> dict[str, Any]:
    """4.6: 32 salted train rows; CPU A and logits per model against the GPU rows; fixture and receipt."""
    import pandas as pd
    import torch

    from .common import read_json

    idx = pd.read_parquet(paths["cache"] / "canvas_512_index.parquet")
    if idx["sample_id"].tolist() != coh["sample_id"].tolist():
        raise StageStop("CACHE_ALIGNMENT")
    ids = coh["sample_id"].tolist()
    valid = set(idx.loc[idx["qc_decode_ok"].astype(bool), "sample_id"])
    rows = S16.parity_rows(cell, ids, {k: ids for k in S16.FOLDS}, valid)
    pos = [ids.index(s) for s in rows]
    cache_npy = paths["cache"] / "canvas_512.npy"
    canv = np.asarray(np.load(cache_npy, mmap_mode="r")[pos], dtype=np.float32)
    heads = read_json(paths["artifacts"] / "cohort" / "heads.json")["heads"] if (
        paths["artifacts"] / "cohort" / "heads.json").is_file() else None
    n_heads = len(heads) if heads else int(np.load(art / "full" / "logits.npy", mmap_mode="r").shape[1])
    specs = [("full", art / "full", paths["ckpt"] / cell / "full" / "best.pt", full_cal)]
    specs += [(f"fold{k}", art / f"fold{k}", paths["ckpt"] / cell / f"fold{k}" / "best.pt", cal[k]) for k in S16.FOLDS]
    models = {}
    for name, adir, ckpt, c in specs:
        l_cpu, a_cpu = S16.cpu_extract(cfg, cell, n_heads, ckpt, cache_npy, np.asarray(pos), len(ids))
        models[name] = {"a_gpu": np.load(adir / "A.npy", mmap_mode="r")[pos],
                        "l_gpu": np.load(adir / "logits.npy", mmap_mode="r")[pos], "a_cpu": a_cpu, "l_cpu": l_cpu,
                        "T_core": float(c["temperatures"][S16.HEAD]), "t_model": float(c["t_model"]),
                        "ckpt_sha256": sha256_file(ckpt)}
    meta = {"cache_payload_sha256": sha256_file(cache_npy),
            "cache_index_sha256": sha256_file(paths["cache"] / "canvas_512_index.parquet"),
            "torch_version": torch.__version__, "threads": torch.get_num_threads(),
            "deterministic": torch.are_deterministic_algorithms_enabled(), "image_id": os.environ.get("CXR_IMAGE_ID"),
            "code_commit": code_commit, "trunk": trunk_identity(cfg, cell)}
    return write_cpu_parity(S16, out, rows, canv, models, meta)


def write_cpu_parity(S16, out: Path, rows: list[str], canvases: np.ndarray, models: dict, meta: dict) -> dict[str, Any]:
    """The fixture (``cpu_parity_fixture.npz``) and receipt (``cpu_parity.json``) of 4.6 from the per-model arrays;
    returns the frozen file's ``cpu_parity`` record. A FAIL verdict is recorded, never raised."""
    fixture = {"sample_ids": np.asarray(rows), "canvases": np.asarray(canvases, dtype=np.float32)}
    results, verdicts, ckpts = {}, {}, {}
    for name, m in models.items():
        v = S16.parity_verdict(m["a_cpu"], m["a_gpu"], m["l_cpu"], m["l_gpu"], m["T_core"], m["t_model"])
        key = "full" if name == "full" else name[len("fold"):]
        fixture[f"a_gpu_{key}"] = np.asarray(m["a_gpu"])
        fixture[f"a_cpu_{key}"] = np.asarray(m["a_cpu"], dtype=np.float64)
        fixture[f"logits_cpu_{key}"] = np.asarray(m["l_cpu"], dtype=np.float64)
        # deviation 22 (Codex fix-check 3, 152000Z (d)): the GPU logits of the same 32 train rows, so C4 and C5
        # recompute the core decisions instead of trusting decisions_equal
        fixture[f"logits_gpu_{key}"] = np.asarray(m["l_gpu"], dtype=np.float64)
        results[name], verdicts[name], ckpts[name] = v, v["verdict"], m["ckpt_sha256"]
    np.savez_compressed(out / "cpu_parity_fixture.npz", **fixture)
    rec = {"salt": S16.PARITY_SALT, "ordered_ids_sha256": hashlib.sha256("".join(f"{s}\n" for s in rows).encode()).hexdigest(),
           **meta, "checkpoints_sha256": ckpts, "results": results, "verdicts": verdicts}
    (out / "cpu_parity.json").write_bytes(S16.canonical_json(S16._jsonable(rec)))
    return {"fixture_sha256": sha256_file(out / "cpu_parity_fixture.npz"),
            "receipt_sha256": sha256_file(out / "cpu_parity.json"), "verdicts": verdicts}


# ----------------------------------------------------------------------------------------------- admission evidence
FROZEN_SCHEMA = "prelim01.frozen_rules/1"
FROZEN_REQUIRED = ("schema", "label", "cell", "head", "consequent_kind", "code", "config", "inputs", "admission",
                   "transitions", "load_parity_sha256", "full_train_bundle", "fold_bundles", "cpu_parity",
                   "eligibility", "ranking", "predicate_features", "decoders", "cut_points", "candidate_pool_sha256",
                   "rulebook", "rulebook_sha256", "cross_validated", "baselines", "tier_criteria",
                   "validation_inputs_read")
TRANSITIONS = ("T_full", *(f"t_f{f}" for f in range(5)), *(f"T_k{k}" for k in range(5)))
VERDICT_LINE = re.compile(r"^Verdict:\s*([A-Z_]+)\.?\s*$", re.MULTILINE)


def rulebook_render_sha256(rulebook: dict) -> str:
    """sha256 of src ``render_json``'s bytes for this rulebook dict (sorted keys, indent 2, LF)."""
    raw = json.dumps(rulebook, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def validate_frozen(entry: Any, cell: str, repo: Path = REPO) -> tuple[str, dict]:
    """The frozen rule file of one cell (design 4.5), refused (StageStop) unless: its bytes and sidecar match; it is
    schema ``prelim01.frozen_rules/1`` with every 4.5 key; cell, head Y_pcgr_core and consequent d_model; no
    validation input read; a rulebook of src Rules ending with exactly one default whose render hash equals
    ``rulebook_sha256``; T, the five t_f and five T_k payload files present with their recorded sha256; the full and
    five fold bundles with checkpoint hashes, T_core > 0 and 0 < t_model <= 1; and ``load_parity.json`` hashing to
    ``load_parity_sha256`` with PASS for every payload and for each T_k's P_ridge parity; then the typed nested
    contract of :func:`validate_frozen_evidence`."""
    p = pinned(entry, "FROZEN_RULES")
    side = p.with_name(p.name + ".sha256")
    try:
        if side.read_text(encoding="ascii").split()[0] != entry["sha256"]:
            raise StageStop("FROZEN_SIDECAR")
        body = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError, IndexError):
        raise StageStop("FROZEN_SIDECAR") from None
    if (not isinstance(body, dict) or any(k not in body for k in FROZEN_REQUIRED) or body["schema"] != FROZEN_SCHEMA
            or body["cell"] != cell or body["head"] != "Y_pcgr_core" or body["consequent_kind"] != "d_model"
            or body["validation_inputs_read"] != []):
        raise StageStop("FROZEN_CONTRACT")
    try:
        from cxr_audit.semtra.production_rules import Rule

        rules = [Rule.from_dict(r) for r in body["rulebook"]["rules"]]
    except (KeyError, TypeError, ValueError):
        raise StageStop("FROZEN_RULEBOOK") from None
    if (not rules or not rules[-1].is_default or any(r.is_default for r in rules[:-1])
            or rulebook_render_sha256(body["rulebook"]) != body["rulebook_sha256"]):
        raise StageStop("FROZEN_RULEBOOK")
    tr = body["transitions"]
    if not isinstance(tr, dict) or set(tr) != set(TRANSITIONS):
        raise StageStop("FROZEN_TRANSITIONS")
    for name in TRANSITIONS:
        f = p.with_name(f"{name}.npz")
        if not isinstance(tr[name], dict) or not f.is_file() or sha256_file(f) != tr[name].get("sha256"):
            raise StageStop("FROZEN_TRANSITIONS")
    bundles = [body["full_train_bundle"], *[body["fold_bundles"].get(str(k)) for k in range(5)]] if isinstance(
        body["fold_bundles"], dict) else [None]
    for b in bundles:
        if (not isinstance(b, dict) or not (isinstance(b.get("best_pt_sha256"), str) and HEX64.fullmatch(b["best_pt_sha256"]))
                or not isinstance(b.get("T_core"), (int, float)) or not b["T_core"] > 0
                or not isinstance(b.get("t_model"), (int, float)) or not 0 < b["t_model"] <= 1):
            raise StageStop("FROZEN_BUNDLES")
    lp = p.with_name("load_parity.json")
    try:
        raw = lp.read_bytes()
        rec = json.loads(raw)
    except (OSError, ValueError):
        raise StageStop("LOAD_PARITY") from None
    if (hashlib.sha256(raw).hexdigest() != body["load_parity_sha256"] or not isinstance(rec, dict)
            or rec.get("cell") != cell or not isinstance(rec.get("payloads"), dict)
            or set(rec["payloads"]) != set(TRANSITIONS)
            or any(not isinstance(v, dict) or v.get("verdict") != "PASS" for v in rec["payloads"].values())
            or not isinstance(rec.get("tk_p_ridge"), dict) or set(rec["tk_p_ridge"]) != {str(k) for k in range(5)}
            or any(not isinstance(v, dict) or v.get("verdict") != "PASS" for v in rec["tk_p_ridge"].values())):
        raise StageStop("LOAD_PARITY")
    validate_frozen_evidence(p, body, cell, repo)       # typed 4.5 contract (Codex fix-check 131500Z H1)
    return entry["sha256"], body


def validate_amendment(block: Any) -> dict[str, str]:
    """The entered amendment row (design 3.1, 4.1): ``main_commit`` (40 hex), the row text and its review pinned by
    sha256; the review must name that commit and carry ``Verdict: APPROVE`` as its only verdict line."""
    if not isinstance(block, dict) or set(block) != {"main_commit", "row", "review"}:
        raise StageStop("AMENDMENT")
    commit = block["main_commit"]
    if not isinstance(commit, str) or not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise StageStop("AMENDMENT")
    pinned(block["row"], "AMENDMENT_ROW")
    review = pinned(block["review"], "AMENDMENT_REVIEW").read_text(encoding="utf-8", errors="strict")
    verdicts = VERDICT_LINE.findall(review)
    if verdicts != ["APPROVE"] or commit not in review:
        raise StageStop("AMENDMENT_NOT_APPROVED")
    return {"main_commit": commit, "row_sha256": block["row"]["sha256"], "review_sha256": block["review"]["sha256"]}


def git_head_and_status(repo: Path) -> tuple[str, str]:
    """(HEAD, ``status --porcelain --ignored``) of the executing clone; raises StageStop when git is unavailable."""
    import subprocess

    env = {**os.environ, "GIT_OPTIONAL_LOCKS": "0"}
    try:
        head = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True,
                              timeout=60, env=env, check=True).stdout.strip()
        st = subprocess.run(["git", "-C", str(repo), "status", "--porcelain", "--ignored"], capture_output=True,
                            text=True, timeout=60, env=env, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        raise StageStop("CODE_IDENTITY") from None
    return head, st


def verify_code_identity(repo: Path, commit: str, probe=git_head_and_status) -> None:
    """The executing code is the command file's commit with a clean tree, ignored files included (as G1)."""
    head, status = probe(repo)
    if head != commit or status.strip():
        raise StageStop("CODE_IDENTITY")


# ----------------------------------------------------------------------------------------------- typed 4.5 evidence
# Codex fix-check 131500Z H1: every nested field of the frozen file is typed and, where it names a file, bound to that
# file's bytes on disk; each load-parity record is bound to the payload it admits. Unknown and missing fields are
# refused. Where R5 4.5 fixes no inner structure (eligibility rows, cross_validated, the policy, the R27 constants, the
# transition config, the C3 seal), the producer's structure is required and the stage fails closed on anything else;
# these are listed as design gaps in the G3 code report.
FROZEN_KEYS = frozenset((*FROZEN_REQUIRED, "exclusions_audit", "n_anchors", "nested_schema"))
LABEL = "preliminary, single seed, development-stage"
Z_95 = 1.959963984540054
BOOT_SEED = 20260906
Q_PREDICATES = 8
BASELINES = frozenset(("cart", "one_r", "majority"))
EXCLUSION_REASONS = frozenset(("CENTROID_NOT_A_PREDICATE", "D38_TAUTOLOGY", "NOT_IN_PILOT_B"))
CODE_KEYS = frozenset(("commit", "s16_sha256", "stage_sha256"))
CONFIG_HEX = ("rules_yaml_sha256", "s03_config_sha256", "registry_sha256", "transition_yaml_sha256")
CONFIG_KEYS = frozenset((*CONFIG_HEX, "transition", "policy", "r27_constants", "seed", "q", "z"))
INPUT_FILES = {"bhat_cf_sha256": "bhat_cf.npy", "d_cf_sha256": "d_cf.npy", "anchors_sha256": "anchors.npy",
               "folds_sha256": "folds.npy"}
INPUT_HEX = ("c0_receipt_sha256", "cohort_y_sha256", "cohort_b_sha256", "ordered_ids_sha256", *INPUT_FILES)
INPUT_KEYS = frozenset((*INPUT_HEX, "a_sha256", "c3_seal", "c3_seal_sha256"))
A_KEYS = frozenset(("full", *(f"fold{k}" for k in range(5))))
ADMISSION_KEYS = frozenset(("osf_registration", "freeze1_record", "amendment"))
AMENDMENT_KEYS = frozenset(("main_commit", "row_sha256", "review_sha256"))
TRANSITION_KEYS = frozenset(("sha256", "rank", "n_fitted", "a_dim", "fit_rows_sha256", "a_sha256"))
PAYLOAD_PARITY_KEYS = frozenset(("max_abs_diff", "nan_pattern_equal", "infinite", "intended_nan_mask", "tol", "verdict",
                                 "payload_sha256", "a_dim", "a_width", "rows_sha256", "rows_equal"))
TK_PARITY_KEYS = frozenset(("max_abs_diff", "nan_pattern_equal", "infinite", "intended_nan_mask", "tol", "verdict",
                            "payload_sha256", "shape", "rows_sha256"))
BUNDLE_KEYS = frozenset(("best_pt_sha256", "calibration_sha256", "T_core", "t_model"))
FULL_BUNDLE_KEYS = frozenset((*BUNDLE_KEYS, "n_epochs", "temperatures"))
CPU_KEYS = frozenset(("fixture_sha256", "receipt_sha256", "verdicts"))
CPU_MODELS = frozenset(("full", *(f"fold{k}" for k in range(5))))
TOL = {"T_full": 1e-12, **{f"t_f{f}": 1e-12 for f in range(5)}, **{f"T_k{k}": 1e-10 for k in range(5)}}


def calibration_name(model: str) -> str:
    """The copy of a model's calibration.json that C3r writes into <cell>/g3 (``full`` or ``fold<k>``)."""
    return f"calibration_{model}.json"


def _is_hex(v: Any) -> bool:
    return isinstance(v, str) and bool(HEX64.fullmatch(v))


def _is_int(v: Any, lo: int = 0) -> bool:
    return type(v) is int and v >= lo


def _is_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and bool(np.isfinite(v))


def _keys(obj: Any, keys: frozenset, code: str) -> dict:
    if not isinstance(obj, dict) or set(obj) != set(keys):
        raise StageStop(code)
    return obj


def _file_sha(folder: Path, name: str, sha: Any, code: str) -> Path:
    f = folder / name
    if not _is_hex(sha) or f.is_symlink() or not f.is_file() or sha256_file(f) != sha:
        raise StageStop(code)
    return f


def _canon_sha(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, indent=2, ensure_ascii=True, allow_nan=False) + "\n"
    return hashlib.sha256(raw.encode("ascii")).hexdigest()


def _bundle(b: Any, keys: frozenset, folder: Path, model: str) -> None:
    b = _keys(b, keys, "FROZEN_BUNDLES")
    if (not _is_hex(b["best_pt_sha256"]) or not _is_num(b["T_core"]) or not b["T_core"] > 0
            or not _is_num(b["t_model"]) or not 0 < b["t_model"] <= 1):
        raise StageStop("FROZEN_BUNDLES")
    f = _file_sha(folder, calibration_name(model), b["calibration_sha256"], "FROZEN_CALIBRATION")
    try:
        cal = json.loads(f.read_text(encoding="utf-8"))
        same = (float(cal["temperatures"]["Y_pcgr_core"]) == b["T_core"] and float(cal["t_model"]) == b["t_model"])
    except (OSError, ValueError, KeyError, TypeError):
        raise StageStop("FROZEN_CALIBRATION") from None
    if not same:
        raise StageStop("FROZEN_CALIBRATION")
    if "temperatures" in keys:
        t = b["temperatures"]
        if (not _is_int(b["n_epochs"], 1) or not isinstance(t, dict) or not t
                or not all(isinstance(k, str) and _is_num(v) and v > 0 for k, v in t.items())
                or t.get("Y_pcgr_core") != b["T_core"] or t != cal["temperatures"]):
            raise StageStop("FROZEN_BUNDLES")


def _load_array(folder: Path, name: str, sha: Any, code: str) -> np.ndarray:
    f = _file_sha(folder, name, sha, code)
    try:
        return np.load(f, allow_pickle=False)
    except (OSError, ValueError):
        raise StageStop(code) from None


def validate_frozen_evidence(p: Path, body: dict, cell: str, repo: Path = REPO) -> dict[str, Any]:
    """The typed R5 4.5 contract of one frozen file whose bytes, schema and rulebook render hash are already checked
    (``validate_frozen``). Returns the loaded transition payloads. Refuses (StageStop) any unknown or missing key, any
    field of the wrong type or format, any file-bound hash that differs from the file in <cell>/g3, and any
    load-parity record that is not bound to the payload it admits (payload sha256, A width and ``a_dim``, the
    ordered-ID row digest, a finite maximum difference within the R5 tolerance)."""
    from . import prelim_payload as PP

    g3 = p.parent
    check_g3_inventory(g3, cell, p)                     # G3 design R5 addendum A1.2
    if set(body) != FROZEN_KEYS or body["label"] != LABEL:
        raise StageStop("FROZEN_CONTRACT")
    code = _keys(body["code"], CODE_KEYS, "FROZEN_CODE")
    if (not (isinstance(code["commit"], str) and re.fullmatch(r"[0-9a-f]{40}", code["commit"]))
            or not _is_hex(code["s16_sha256"]) or not _is_hex(code["stage_sha256"])):
        raise StageStop("FROZEN_CODE")
    cfg = _keys(body["config"], CONFIG_KEYS, "FROZEN_CONFIG")
    if (not all(_is_hex(cfg[k]) for k in CONFIG_HEX) or cfg["seed"] != BOOT_SEED or type(cfg["seed"]) is not int
            or cfg["q"] != Q_PREDICATES or type(cfg["q"]) is not int or cfg["z"] != Z_95
            or not all(isinstance(cfg[k], dict) and cfg[k] for k in ("transition", "policy", "r27_constants"))):
        raise StageStop("FROZEN_CONFIG")
    rules_yaml = repo / "configs/v4/rules.yaml"
    if (cfg["rules_yaml_sha256"] != sha256_file(rules_yaml)
            or cfg["registry_sha256"] != sha256_file(repo / "registry/semantic_registry.yaml")
            or cfg["transition_yaml_sha256"] != sha256_file(repo / "configs/transition.yaml")):
        raise StageStop("FROZEN_CONFIG_IDENTITY")
    inp = _keys(body["inputs"], INPUT_KEYS, "FROZEN_INPUTS")
    a_sha = _keys(inp["a_sha256"], A_KEYS, "FROZEN_INPUTS")
    if (not all(_is_hex(inp[k]) for k in INPUT_HEX) or not all(_is_hex(v) for v in a_sha.values())
            or not isinstance(inp["c3_seal"], dict) or not inp["c3_seal"]):
        raise StageStop("FROZEN_INPUTS")
    arrays = {name: _load_array(g3, name, inp[key], "FROZEN_INPUT_FILES") for key, name in INPUT_FILES.items()}
    n = len(arrays["folds.npy"])
    if (arrays["anchors.npy"].dtype != bool or arrays["anchors.npy"].shape != (n,) or arrays["d_cf.npy"].shape != (n,)
            or arrays["bhat_cf.npy"].ndim != 2 or arrays["bhat_cf.npy"].shape[0] != n or n == 0
            or not set(np.unique(arrays["d_cf.npy"]).tolist()) <= {0, 1}
            or not set(np.unique(arrays["folds.npy"]).tolist()) <= set(range(5))):
        raise StageStop("FROZEN_INPUT_FILES")
    if body["n_anchors"] != int(arrays["anchors.npy"].sum()) or type(body["n_anchors"]) is not int:
        raise StageStop("FROZEN_INPUT_FILES")
    adm = _keys(body["admission"], ADMISSION_KEYS, "FROZEN_ADMISSION")
    am = _keys(adm["amendment"], AMENDMENT_KEYS, "FROZEN_ADMISSION")
    if (not _is_hex(adm["osf_registration"]) or not _is_hex(adm["freeze1_record"])
            or not (isinstance(am["main_commit"], str) and re.fullmatch(r"[0-9a-f]{40}", am["main_commit"]))
            or not _is_hex(am["row_sha256"]) or not _is_hex(am["review_sha256"])):
        raise StageStop("FROZEN_ADMISSION")
    # transitions: each payload loads as a real npz with the recorded fields and binds to its A and rows
    payloads, targets = {}, None
    for name in TRANSITIONS:
        rec = _keys(body["transitions"][name], TRANSITION_KEYS, "FROZEN_TRANSITIONS")
        if not (_is_hex(rec["sha256"]) and _is_int(rec["rank"]) and _is_int(rec["n_fitted"])
                and _is_int(rec["a_dim"], 1) and _is_hex(rec["fit_rows_sha256"]) and _is_hex(rec["a_sha256"])):
            raise StageStop("FROZEN_TRANSITIONS")
        try:
            pl = PP.load_payload(g3 / f"{name}.npz", rec["sha256"])
        except (OSError, ValueError, KeyError, TypeError, EOFError):
            raise StageStop("FROZEN_PAYLOAD") from None
        a_key = "full" if not name.startswith("T_k") else f"fold{name[3:]}"
        if (pl["cell"] != cell or pl["a_dim"] != rec["a_dim"] or int(pl["V"].shape[1]) != rec["rank"]
                or int(pl["fitted"].sum()) != rec["n_fitted"] or pl["fit_rows_sha256"] != rec["fit_rows_sha256"]
                or pl["a_sha256"] != rec["a_sha256"] or rec["a_sha256"] != a_sha[a_key]
                or (targets is not None and pl["targets"].tolist() != targets)):
            raise StageStop("FROZEN_PAYLOAD")
        targets = pl["targets"].tolist()
        payloads[name] = pl
    if arrays["bhat_cf.npy"].shape[1] != len(targets):
        raise StageStop("FROZEN_INPUT_FILES")
    # load parity bound to the admitted payloads (R5 4.4) and the T_k comparisons with s05's P_ridge (R5 4.3)
    try:
        lp = json.loads((g3 / "load_parity.json").read_bytes())
    except (OSError, ValueError):
        raise StageStop("LOAD_PARITY") from None
    for name in TRANSITIONS:
        r = _keys(lp["payloads"][name], PAYLOAD_PARITY_KEYS, "LOAD_PARITY_BINDING")
        ok = (r["verdict"] == "PASS" and r["payload_sha256"] == body["transitions"][name]["sha256"]
              and type(r["a_dim"]) is int and r["a_dim"] == payloads[name]["a_dim"] and r["a_width"] == r["a_dim"]
              and r["rows_sha256"] == inp["ordered_ids_sha256"] and r["rows_equal"] is True
              and r["nan_pattern_equal"] is True and r["infinite"] is False and r["intended_nan_mask"] is True
              and r["tol"] == TOL[name] and _is_num(r["max_abs_diff"]) and 0 <= r["max_abs_diff"] <= TOL[name])
        if not ok:
            raise StageStop("LOAD_PARITY_BINDING")
    for k in range(5):
        r = _keys(lp["tk_p_ridge"][str(k)], TK_PARITY_KEYS, "TK_PARITY_BINDING")
        name = f"T_k{k}"
        ok = (r["verdict"] == "PASS" and r["payload_sha256"] == body["transitions"][name]["sha256"]
              and r["shape"] == [n, len(targets)] and r["rows_sha256"] == inp["ordered_ids_sha256"]
              and r["nan_pattern_equal"] is True and r["infinite"] is False and r["intended_nan_mask"] is True
              and r["tol"] == TOL[name] and _is_num(r["max_abs_diff"]) and 0 <= r["max_abs_diff"] <= TOL[name])
        if not ok:
            raise StageStop("TK_PARITY_BINDING")
    # bundles with calibration copies verified on disk
    _bundle(body["full_train_bundle"], FULL_BUNDLE_KEYS, g3, "full")
    fb = _keys(body["fold_bundles"], frozenset(str(k) for k in range(5)), "FROZEN_BUNDLES")
    for k in range(5):
        _bundle(fb[str(k)], BUNDLE_KEYS, g3, f"fold{k}")
    # CPU parity evidence (a FAIL verdict is admitted here; C5 refuses that model, R5 4.6)
    cpu = _keys(body["cpu_parity"], CPU_KEYS, "FROZEN_CPU_PARITY")
    verdicts = _keys(cpu["verdicts"], CPU_MODELS, "FROZEN_CPU_PARITY")
    if not all(v in ("PASS", "FAIL") for v in verdicts.values()):
        raise StageStop("FROZEN_CPU_PARITY")
    _file_sha(g3, "cpu_parity_fixture.npz", cpu["fixture_sha256"], "FROZEN_CPU_PARITY")
    rec_f = _file_sha(g3, "cpu_parity.json", cpu["receipt_sha256"], "FROZEN_CPU_PARITY")
    try:
        cpu_rec = json.loads(rec_f.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise StageStop("FROZEN_CPU_PARITY") from None
    if not isinstance(cpu_rec, dict) or cpu_rec.get("verdicts") != verdicts:
        raise StageStop("FROZEN_CPU_PARITY")
    # learner evidence
    pf, ranking = body["predicate_features"], body["ranking"]
    if (not isinstance(ranking, list) or not ranking or not all(isinstance(x, str) for x in ranking)
            or len(set(ranking)) != len(ranking) or not set(ranking) <= set(targets)
            or not isinstance(pf, list) or not 1 <= len(pf) <= Q_PREDICATES or len(set(pf)) != len(pf)
            or not set(pf) <= set(ranking)):
        raise StageStop("FROZEN_PREDICATES")
    dec = body["decoders"]
    if not isinstance(dec, dict) or set(dec) != set(pf):
        raise StageStop("FROZEN_DECODERS")
    for v in dec.values():
        v = _keys(v, frozenset(("spec", "sha256")), "FROZEN_DECODERS")
        if not isinstance(v["spec"], dict) or not v["spec"] or v["sha256"] != _canon_sha(v["spec"]):
            raise StageStop("FROZEN_DECODERS")
    cut = body["cut_points"]
    # src discover's record per attribute: kind, the decoder spec, the retained cuts; a Boolean attribute also needs
    # the finite state bounds that ``decision_frame`` reads (lower, upper)
    if not isinstance(cut, dict) or not cut or not set(cut) <= set(pf) or not all(
            isinstance(c, dict) and isinstance(c.get("kind"), str) and c["kind"]
            and isinstance(c.get("decoder"), dict) and c["decoder"]
            and isinstance(c.get("retained_cuts"), list) and all(_is_num(x) for x in c["retained_cuts"])
            and (c["kind"] != "bool" or (_is_num(c.get("lower")) and _is_num(c.get("upper"))))
            for c in cut.values()):
        raise StageStop("FROZEN_CUT_POINTS")
    if not _is_hex(body["candidate_pool_sha256"]):
        raise StageStop("FROZEN_CONTRACT")
    rb = body["rulebook"]
    if (rb.get("head") != "Y_pcgr_core" or rb.get("consequent_kind") != "d_model"
            or rb.get("n_rules") != len(rb["rules"]) - 1
            or not all({q.get("feature") for q in r.get("predicates") or ()} <= set(cut) for r in rb["rules"])):
        raise StageStop("FROZEN_RULEBOOK")
    elig = _keys(body["eligibility"], frozenset(("data_support_checks", "reconstruction_check")), "FROZEN_ELIGIBILITY")
    for rows in elig.values():
        if not isinstance(rows, list) or not rows or not all(
                isinstance(r, dict) and isinstance(r.get("target"), str) for r in rows):
            raise StageStop("FROZEN_ELIGIBILITY")
    if not isinstance(body["cross_validated"], dict) or not body["cross_validated"]:
        raise StageStop("FROZEN_CROSS_VALIDATED")
    bl = body["baselines"]
    if not isinstance(bl, dict) or set(bl) != BASELINES:
        raise StageStop("FROZEN_BASELINES")
    try:
        from cxr_audit.semtra.baselines import Baseline

        for v in bl.values():
            Baseline.from_dict(v)
    except (KeyError, TypeError, ValueError):
        raise StageStop("FROZEN_BASELINES") from None
    tc = _keys(body["tier_criteria"], frozenset(("certification", "sha256")), "FROZEN_TIER_CRITERIA")
    import yaml

    repo_cert = yaml.safe_load(rules_yaml.read_text(encoding="utf-8"))["certification"]
    if tc["certification"] != json.loads(json.dumps(repo_cert)) or tc["sha256"] != _canon_sha(tc["certification"]):
        raise StageStop("FROZEN_TIER_CRITERIA")
    ex = body["exclusions_audit"]
    if not isinstance(ex, list) or not all(
            isinstance(e, dict) and set(e) == {"feature", "reason"} and isinstance(e["feature"], str)
            and e["reason"] in EXCLUSION_REASONS for e in ex):
        raise StageStop("FROZEN_EXCLUSIONS")
    strict_nested(body, cell, g3, targets, repo)       # real producer schemas (Codex fix-check 2, 143000Z)
    return payloads


# ----------------------------------------------------------------------------------------------- strict nested records
# Codex fix-check 2 (143000Z) H1: nested records are checked against the real producer schemas and, where a canonical
# object exists, by EQUALITY with that object derived from the hash-checked repository files (rules.yaml, the v4
# registry, transition.yaml, prelim01.yaml, models.yaml). Schema version of these nested records: NESTED_SCHEMA.
NESTED_SCHEMA = "prelim01.frozen_rules.nested/1"
IMAGE_ID = "sha256:5734d71c34450556292213df1394977cf13bdefa31c8bc89afec5557c2455062"     # R5 7.1
CPU_THREADS = 4                                                                          # R5 4.6
TRANSITION_ARGS = ("lambda_grid", "n_inner", "min_observed_fit_rows", "pca_variance", "pca_cap")
SEAL_KEYS = frozenset(("cell", "admitted", "folds", "cohort_copies_sha256", "reason"))
SEAL_FOLD_KEYS = frozenset(("admitted", "reason", "receipt_sha256"))
COHORT_COPY_KEYS = frozenset(("cohort_Y", "cohort_B", "heads_json"))
SUPPORT_KEYS = frozenset(("target", "passed", "reasons", "counts", "details"))
GATE_KEYS = frozenset(("target", "kind", "n_anchor_patients", "mae_cf", "mae_baseline", "improvement", "brier_cf",
                       "brier_baseline", "passed", "reasons"))
INTERVAL_KEYS = frozenset(("estimate", "lower", "upper", "n_valid", "replicates", "status", "reason"))
CV_KEYS = frozenset(("status", "reason", "counting", "n_folds", "n_held_out", "fidelity", "balanced_fidelity",
                     "by_ladder_level", "rules", "folds", "stability"))
CV_RULE_BASE = frozenset(("index", "names", "consequent", "level", "is_default", "recurrence", "folds", "status",
                          "matched", "correct", "precision", "wilson_lb", "wilson_ub"))
CV_FOLD_KEYS = frozenset(("fold", "n_held_out", "n_rules", "fidelity", "rules"))
CV_STABILITY_KEYS = frozenset(("pairwise_folds", "folds_vs_final", "relaxed_match", "seeds"))
CPU_REC_KEYS = frozenset(("salt", "ordered_ids_sha256", "cache_payload_sha256", "cache_index_sha256", "torch_version",
                          "threads", "deterministic", "image_id", "code_commit", "trunk", "checkpoints_sha256",
                          "results", "verdicts"))
CPU_RESULT_KEYS = frozenset(("max_abs_diff", "max_abs_gpu", "rel_tol", "decisions_equal", "verdict"))
CPU_REL_TOL = 1e-3
N_PARITY = 32


def _norm(obj: Any) -> Any:
    """The JSON form a producer object takes in the frozen file (tuples as lists, non-finite floats as null)."""
    def plain(v):
        if isinstance(v, dict):
            return {str(k): plain(x) for k, x in v.items()}
        if isinstance(v, (list, tuple)):
            return [plain(x) for x in v]
        if isinstance(v, np.ndarray):
            return plain(v.tolist())
        if isinstance(v, (bool, np.bool_)):
            return bool(v)
        if isinstance(v, np.integer):
            return int(v)
        if isinstance(v, (float, np.floating)):
            return float(v) if np.isfinite(v) else None
        return v
    return json.loads(json.dumps(plain(obj), sort_keys=True))


def _rate(v: Any) -> bool:
    return v is None or (_is_num(v) and 0 <= v <= 1)


def expected_transition_args(repo: Path = REPO) -> dict[str, Any]:
    """The five transition arguments of R5 4.3 as configs/transition.yaml states them."""
    import yaml

    t = yaml.safe_load((repo / "configs/transition.yaml").read_text(encoding="utf-8"))
    pca = t["latent_preprocessing"]["pca"]
    return {"lambda_grid": list(t["estimator"]["lambda_grid"]), "n_inner": t["nested_folds"]["inner"],
            "min_observed_fit_rows": t["target_transforms"]["min_observed_fitting_rows"],
            "pca_variance": pca["variance_retained"], "pca_cap": pca["rank_cap"]}


def _strict_seal(seal: Any, cell: str, inp: dict) -> None:
    from .prelim_admit import ADMITTED

    s = _keys(seal, SEAL_KEYS, "FROZEN_C3_SEAL")
    folds = _keys(s["folds"], frozenset(str(k) for k in range(5)), "FROZEN_C3_SEAL")
    copies = _keys(s["cohort_copies_sha256"], COHORT_COPY_KEYS, "FROZEN_C3_SEAL")
    if (s["cell"] != cell or s["admitted"] is not True or s["reason"] != ADMITTED
            or not all(_is_hex(v) for v in copies.values())
            or copies["cohort_Y"] != inp["cohort_y_sha256"] or copies["cohort_B"] != inp["cohort_b_sha256"]):
        raise StageStop("FROZEN_C3_SEAL")
    for f in folds.values():
        f = _keys(f, SEAL_FOLD_KEYS, "FROZEN_C3_SEAL")
        if f["admitted"] is not True or f["reason"] != ADMITTED or not _is_hex(f["receipt_sha256"]):
            raise StageStop("FROZEN_C3_SEAL")


# Codex fix-check 3 (152000Z) H1 (a): the exact count fields src ``data_support_gates`` emits per kind (no block-C
# target, no applicability mask and no definition map in C3r, so no other count or detail exists), and the pass/fail
# recomputed from them with src's thresholds (``cxr_audit.transition.metrics`` MIN_*; rules.yaml holds none of them).
SUPPORT_COUNTS_BOOL = frozenset(("observed_patients", "anchor_rows", "observed_anchor_rows", "positive_patients",
                                 "negative_patients"))
SUPPORT_COUNTS_OTHER = frozenset(("observed_patients", "anchor_rows", "observed_anchor_rows", "distinct_values",
                                  "training_sd"))
RATE_TOL = 1e-9


def _close(a: Any, b: Any, tol: float = RATE_TOL) -> bool:
    """Both None, or both finite numbers within ``tol`` (absolute, scaled by max(1, |b|))."""
    if a is None or b is None:
        return a is None and b is None
    return _is_num(a) and _is_num(b) and abs(a - b) <= tol * max(1.0, abs(b))


def support_reasons(kind: str, c: dict) -> list[str]:
    """The reasons src ``data_support_gates`` gives for these counts (same order, same thresholds)."""
    from cxr_audit.transition import metrics as TM

    reasons = []
    if c["observed_patients"] < TM.MIN_REFERENCE_PATIENTS:
        reasons.append("REFERENCE_AVAILABILITY")
    if kind == "bool":
        if min(c["positive_patients"], c["negative_patients"]) < TM.MIN_BINARY_SUPPORT:
            reasons.append("BINARY_SUPPORT")
    elif c["distinct_values"] < TM.MIN_DISTINCT_VALUES or not c["training_sd"] > 0:
        reasons.append("VARIABILITY")
    return reasons


def _support_row_ok(r: dict, kind: str, n_anchors: int) -> bool:
    """Every count of the kind with type and range, consistent with each other and with the frozen anchor count;
    no detail; reasons and ``passed`` equal to the recomputation."""
    c = r["counts"]
    if not isinstance(c, dict) or set(c) != (SUPPORT_COUNTS_BOOL if kind == "bool" else SUPPORT_COUNTS_OTHER):
        return False
    if not all(_is_int(v) for k, v in c.items() if k != "training_sd"):
        return False
    ok = (c["anchor_rows"] == n_anchors and c["observed_anchor_rows"] <= c["observed_patients"] <= c["anchor_rows"]
          and r["details"] == {} and isinstance(r["reasons"], list) and isinstance(r["passed"], bool))
    if kind == "bool":
        ok = ok and (c["positive_patients"] <= c["observed_patients"] and c["negative_patients"] <= c["observed_patients"]
                     and c["positive_patients"] + c["negative_patients"] >= c["observed_patients"])
    else:
        sd = c["training_sd"]
        ok = ok and (_is_num(sd) and sd >= 0 and (c["distinct_values"] == 0) == (c["observed_patients"] == 0)
                     and (c["distinct_values"] > 1 or sd == 0))
    return bool(ok and r["reasons"] == support_reasons(kind, c) and r["passed"] is (not r["reasons"]))


def _gate_row_ok(r: dict, iv: dict) -> bool:
    """A reconstruction row in exactly src ``reconstruction_gate``'s forms: the fewer-than-min-patients NE row, or
    finite MAEs, an Interval in a valid ok/NE form (``percentile_interval``) whose point estimate equals
    1 - mae_cf / mae_baseline, Brier values exactly for Booleans, and reasons/``passed`` recomputed with src's
    thresholds."""
    from cxr_audit.eval.bootstrap import MIN_VALID_FRACTION, REPLICATES
    from cxr_audit.transition import metrics as TM

    if not isinstance(r["reasons"], list) or not isinstance(r["passed"], bool):
        return False
    if r["n_anchor_patients"] < TM.MIN_GATE_PATIENTS:
        ne = {"estimate": None, "lower": None, "upper": None, "n_valid": 0, "replicates": REPLICATES, "status": "NE",
              "reason": "fewer_than_min_anchor_patients"}
        return (iv == ne and all(r[k] is None for k in ("mae_cf", "mae_baseline", "brier_cf", "brier_baseline"))
                and r["passed"] is False and r["reasons"] == ["DISCOVERY_SUPPORT"])
    mae, base = r["mae_cf"], r["mae_baseline"]
    if (not _is_num(mae) or not _is_num(base) or mae < 0 or base < 0 or iv["replicates"] != REPLICATES
            or not _is_int(iv["replicates"]) or not _is_int(iv["n_valid"]) or iv["n_valid"] > iv["replicates"]):
        return False
    est, lo, hi, enough = iv["estimate"], iv["lower"], iv["upper"], iv["n_valid"] >= MIN_VALID_FRACTION * REPLICATES
    if iv["status"] == "ok":
        form = (iv["reason"] == "" and _is_num(est) and _is_num(lo) and _is_num(hi) and lo <= hi and enough)
    elif iv["status"] == "NE" and iv["reason"] == "point_estimate_undefined":
        form = est is None and lo is None and hi is None
    elif iv["status"] == "NE" and iv["reason"] == "fewer_than_95_percent_valid_replicates":
        form = _is_num(est) and lo is None and hi is None and not enough
    else:
        form = False
    if not form or not _close(est, 1.0 - mae / base if base > 0 else None):
        return False
    reasons = []
    if iv["status"] != "ok":
        reasons.append("RECONSTRUCTION_NE")
    else:
        if est < TM.MIN_IMPROVEMENT:
            reasons.append("RECONSTRUCTION_POINT_ESTIMATE")
        if not lo > 0:
            reasons.append("RECONSTRUCTION_LOWER_BOUND")
    bcf, bmb = r["brier_cf"], r["brier_baseline"]
    if r["kind"] == "bool":
        if not (_is_num(bcf) and _is_num(bmb) and bcf >= 0 and bmb >= 0):
            return False
        if not bcf < bmb:
            reasons.append("BRIER_NOT_IMPROVED")
    elif bcf is not None or bmb is not None:
        return False
    return r["reasons"] == reasons and r["passed"] is (not reasons)


def _strict_eligibility(body: dict, S16, reg, rules_cfg: dict, targets: list[str]) -> None:
    from cxr_audit.eval.bootstrap import Interval
    from cxr_audit.transition.metrics import GateResult, SupportResult, rank_eligible

    preds = S16.predicate_features(reg, targets, rules_cfg["tautology_exclusions"].get("Y_pcgr_core") or ())
    names = [f.name for f in preds.specs]
    kinds = {f.name: f.kind for f in preds.specs}
    if body["exclusions_audit"] != _norm(list(preds.excluded)):
        raise StageStop("FROZEN_EXCLUSIONS")
    sup, rec = body["eligibility"]["data_support_checks"], body["eligibility"]["reconstruction_check"]
    if [r.get("target") for r in sup] != names or [r.get("target") for r in rec] != names:
        raise StageStop("FROZEN_ELIGIBILITY")
    passed_support, observed_anchor = set(), {}
    for r in sup:
        r = _keys(r, SUPPORT_KEYS, "FROZEN_ELIGIBILITY")
        if not _support_row_ok(r, kinds[r["target"]], body["n_anchors"]):
            raise StageStop("FROZEN_ELIGIBILITY")
        SupportResult(**r)
        observed_anchor[r["target"]] = r["counts"]["observed_anchor_rows"]
        if r["passed"]:
            passed_support.add(r["target"])
    gates = []
    for r in rec:
        r = _keys(r, GATE_KEYS, "FROZEN_ELIGIBILITY")
        iv = _keys(r["improvement"], INTERVAL_KEYS, "FROZEN_ELIGIBILITY")
        if (r["kind"] != kinds[r["target"]] or not _is_int(r["n_anchor_patients"])
                or r["n_anchor_patients"] != observed_anchor[r["target"]] or not _gate_row_ok(r, iv)):
            raise StageStop("FROZEN_ELIGIBILITY")
        gates.append(GateResult(**{**r, "improvement": Interval(**iv)}))
    try:
        ranked = rank_eligible(gates, [f.name for f in reg.features], eligible=lambda t: t in passed_support)
    except (ValueError, TypeError):
        raise StageStop("FROZEN_RANKING") from None
    if body["ranking"] != ranked or body["predicate_features"] != S16.choose_q(ranked, Q_PREDICATES):
        raise StageStop("FROZEN_RANKING")


def _strict_decoders(body: dict, reg) -> None:
    from cxr_audit.transition.decoders import check_bound, check_spec, decoder_spec

    feats = {f.name: f for f in reg.features}
    pf, cut = body["predicate_features"], body["cut_points"]
    if set(cut) != set(pf):
        raise StageStop("FROZEN_CUT_POINTS")
    for name in pf:
        f, spec = feats[name], body["decoders"][name]["spec"]
        try:
            check_spec(spec)
            check_bound(f, spec)
        except (ValueError, TypeError, KeyError):
            raise StageStop("FROZEN_DECODERS") from None
        if f.kind != "bool" and spec != _norm(decoder_spec(f, None)):
            raise StageStop("FROZEN_DECODERS")
        if cut[name]["kind"] != f.kind or cut[name]["decoder"] != spec:
            raise StageStop("FROZEN_CUT_POINTS")


CV_LEVEL_KEYS = frozenset(("cases", "coverage", "fidelity", "balanced_fidelity"))
CV_FOLD_RULE_KEYS = frozenset(("names", "consequent", "level", "is_default"))
CV_JACCARD_KEYS = frozenset(("pairs", "exact", "relaxed", "exact_values", "relaxed_values", "undefined_pairs"))
CV_RELAXED_MATCH = "same_consequent_same_features_overlapping_value_sets"
CV_SEEDS = {"status": "SEPARATE_ARTIFACT", "artifact": "seed_stability.json",
            "reason": "compared after every stability seed's S14 (rule-discovery --seed-stability)"}


def _level_ok(rec: Any, n: int) -> bool:
    """One ``by_ladder_level`` record of src ``_agreement``: cases, coverage = cases / n, fidelity and balanced
    fidelity as rates, both null exactly when the level decided no case."""
    if not isinstance(rec, dict) or set(rec) != CV_LEVEL_KEYS or not _is_int(rec["cases"]) or rec["cases"] > n:
        return False
    empty = rec["cases"] == 0
    return (_close(rec["coverage"], rec["cases"] / n if n else None) and _rate(rec["fidelity"])
            and _rate(rec["balanced_fidelity"]) and (rec["fidelity"] is None) == empty
            and (not empty or rec["balanced_fidelity"] is None))


def _fold_rule_ok(rec: Any, ladder: list[str], last: bool) -> bool:
    """One rule of a fold rulebook as src ``cross_validated_certification`` lists it; the default is last only."""
    if not isinstance(rec, dict) or set(rec) != CV_FOLD_RULE_KEYS:
        return False
    names, default = rec["names"], rec["is_default"]
    return (isinstance(names, list) and all(isinstance(x, str) and x for x in names) and type(default) is bool
            and default is last and type(rec["consequent"]) is int and rec["consequent"] in (0, 1)
            and ((default and names == [] and rec["level"] is None)
                 or (not default and bool(names) and rec["level"] in ladder)))


def _rule_from_record(rec: dict, kinds: dict[str, str]):
    """A fold rule rebuilt from the predicate names its record lists (src ``Predicate.name``: ``feature op value``,
    ``feature in (lo, hi]`` or ``feature == state``), each parsed with the feature's registry kind (``integer`` for
    counts) and refused unless it renders back to exactly the listed name (Codex fix-check 4, 160000Z (2))."""
    from cxr_audit.semtra.production_rules import Predicate, Rule

    preds = []
    try:
        for name in rec["names"]:
            feature, op, text = name.split(" ", 2)
            if op == "in":
                if not (text.startswith("(") and text.endswith("]")):
                    raise ValueError(name)
                lo, hi = text[1:-1].split(", ")
                value = (float(lo), float(hi))
            elif op == "==":
                value = text
            elif op in ("<=", ">", ">="):
                value = float(text)
            else:
                raise ValueError(name)
            pred = Predicate(feature, op, value, integer=kinds[feature] == "count")
            if pred.name != name:
                raise ValueError(name)
            preds.append(pred)
        return Rule(tuple(preds), rec["consequent"], rec["level"], rec["is_default"])
    except (ValueError, TypeError, KeyError):
        raise StageStop("FROZEN_CROSS_VALIDATED") from None


def _jaccard_ok(rec: Any, pairs: list) -> bool:
    """A rule-set stability record of src ``_mean_jaccard``: every exact and relaxed value recomputed with src
    ``rule_set_jaccard`` from the actual rulebooks (NaN as null when both hold only the default), then the means and
    the undefined-pair count (Codex fix-check 4, 160000Z (2))."""
    from cxr_audit.semtra.production_rules import rule_set_jaccard

    if (not isinstance(rec, dict) or set(rec) != CV_JACCARD_KEYS or not _is_int(rec["pairs"])
            or rec["pairs"] != len(pairs)):
        return False
    for kind in ("exact", "relaxed"):
        vals = rec[f"{kind}_values"]
        want = [rule_set_jaccard(a, b, relaxed=kind == "relaxed") for a, b in pairs]
        want = [v if np.isfinite(v) else None for v in want]
        if (not isinstance(vals, list) or len(vals) != len(want)
                or not all(_close(v, w, 1e-12) for v, w in zip(vals, want, strict=True))):
            return False
        finite = [v for v in want if v is not None]
        if not _close(rec[kind], float(np.mean(finite)) if finite else None):
            return False
    return _is_int(rec["undefined_pairs"]) and rec["undefined_pairs"] == sum(v is None for v in rec["exact_values"])


def _strict_cv(body: dict, rules_cfg: dict, g3: Path, reg) -> None:
    """The cross-validation record of src ``cross_validated_certification`` (Codex fix-check 3, 152000Z, H1 (b)
    and (c)): complete schemas for the top level, every ladder-level record, every fold and fold-rule record, every
    final-rule record and the stability block; per-fold held-out counts recomputed from the frozen anchors.npy and
    folds.npy; level cases summing to the held-out total and the pooled fidelity equal to both the level- and the
    fold-weighted means; each final rule's recurrence and folds DERIVED from the five fold rulebooks with the
    producer's identity (``Rule.key``: names and consequent; Codex fix-check 4, 160000Z (1)) and its status following
    from them; precision = correct / matched and the Wilson bounds recomputed with the frozen z,
    0 <= lb <= precision <= ub <= 1; matched counts within their folds' held-out totals; the stability Jaccard values
    recomputed from the rulebooks (fix-check 4 (2))."""
    from cxr_audit.semtra.production_rules import Rule, RulePolicy, wilson_interval

    cv = _keys(body["cross_validated"], CV_KEYS, "FROZEN_CROSS_VALIDATED")
    ladder = [name for name, _a, _b in RulePolicy.from_config(rules_cfg).ladder]
    levels = ladder + ["default"]
    rb_rules = body["rulebook"]["rules"]
    folds = cv["folds"]
    anchors, fold_of = np.load(g3 / "anchors.npy"), np.load(g3 / "folds.npy")
    held = [int((anchors & (fold_of == k)).sum()) for k in range(5)]
    n = cv["n_held_out"]
    ok = (cv["status"] in ("OK", "NE") and cv["counting"] == "first_fire_decision_list" and cv["n_folds"] == 5
          and type(cv["n_folds"]) is int and _is_int(n) and n == body["n_anchors"] == sum(held)
          and (cv["status"] == "OK") == (n > 0) and cv["reason"] == ("" if n else "no_held_out_anchor")
          and _rate(cv["fidelity"]) and _rate(cv["balanced_fidelity"]) and (cv["fidelity"] is None) == (n == 0)
          and isinstance(cv["by_ladder_level"], dict) and sorted(cv["by_ladder_level"]) == sorted(levels)
          and all(_level_ok(v, n) for v in cv["by_ladder_level"].values())
          and sum(v["cases"] for v in cv["by_ladder_level"].values()) == n
          and isinstance(folds, list) and [f.get("fold") if isinstance(f, dict) else None for f in folds] == list(range(5))
          and isinstance(cv["rules"], list) and len(cv["rules"]) == len(rb_rules))
    if ok and n:
        lv = cv["by_ladder_level"].values()
        ok = _close(cv["fidelity"], sum(v["fidelity"] * v["cases"] for v in lv if v["cases"]) / n)
    if not ok:
        raise StageStop("FROZEN_CROSS_VALIDATED")
    fold_rules = {}
    for f in folds:
        f = _keys(f, CV_FOLD_KEYS, "FROZEN_CROSS_VALIDATED")
        rules = f["rules"]
        if (not _is_int(f["n_held_out"]) or f["n_held_out"] != held[f["fold"]] or not _is_int(f["n_rules"])
                or not _rate(f["fidelity"]) or (f["fidelity"] is None) != (f["n_held_out"] == 0)
                or not isinstance(rules, list) or len(rules) != f["n_rules"] + 1
                or not all(_fold_rule_ok(x, ladder, i == len(rules) - 1) for i, x in enumerate(rules))):
            raise StageStop("FROZEN_CROSS_VALIDATED")
        fold_rules[f["fold"]] = rules
    if n and not _close(cv["fidelity"], sum(f["fidelity"] * f["n_held_out"] for f in folds if f["n_held_out"]) / n):
        raise StageStop("FROZEN_CROSS_VALIDATED")
    # the producer's recurrence: each fold rule whose key (names, consequent) is a final rule's key adds that fold
    index = {(tuple(x.get("names") or ()), x.get("consequent")): i for i, x in enumerate(rb_rules)}
    derived: list[list[int]] = [[] for _ in rb_rules]
    for k in range(5):
        for x in fold_rules[k]:
            hit = index.get((tuple(x["names"]), x["consequent"]))
            if hit is not None:
                derived[hit].append(k)
    z, total_matched = body["config"]["z"], 0
    for i, (r, final) in enumerate(zip(cv["rules"], rb_rules, strict=True)):
        if not isinstance(r, dict) or not CV_RULE_BASE <= set(r) or not set(r) <= CV_RULE_BASE | {"reason"}:
            raise StageStop("FROZEN_CROSS_VALIDATED")
        rf = r["folds"]
        same = (r["index"] == i and type(r["index"]) is int and r["names"] == final.get("names")
                and r["consequent"] == final.get("consequent") and r["is_default"] == final.get("is_default", False)
                and r["level"] == final.get("level") and rf == derived[i] and _is_int(r["recurrence"])
                and r["recurrence"] == len(rf))
        if r["status"] == "OK":
            m, c = r["matched"], r["correct"]
            status_ok = (r["recurrence"] > 0 and "reason" not in r and _is_int(m) and _is_int(c) and c <= m
                         and m <= sum(held[k] for k in set(rf)))
            if status_ok:
                lb, ub = wilson_interval(c, m, z)
                p = r["precision"]
                status_ok = (_close(p, c / m if m else None, 1e-12) and _close(r["wilson_lb"], lb, 1e-12)
                             and _close(r["wilson_ub"], ub, 1e-12) and 0 <= r["wilson_lb"] <= r["wilson_ub"] <= 1
                             and (p is None or r["wilson_lb"] - 1e-12 <= p <= r["wilson_ub"] + 1e-12))
                total_matched += m
        else:
            status_ok = (r["status"] == "NE" and r["recurrence"] == 0 and r.get("reason") == "recurs_in_no_fold_rulebook"
                         and all(r[k] is None for k in ("matched", "correct", "precision", "wilson_lb", "wilson_ub")))
        if not (same and status_ok):
            raise StageStop("FROZEN_CROSS_VALIDATED")
    if total_matched > n:
        raise StageStop("FROZEN_CROSS_VALIDATED")
    st = _keys(cv["stability"], CV_STABILITY_KEYS, "FROZEN_CROSS_VALIDATED")
    kinds = {f.name: f.kind for f in reg.features}
    books = [[_rule_from_record(x, kinds) for x in fold_rules[k]] for k in range(5)]
    try:
        final_rules = [Rule.from_dict(x) for x in rb_rules]
    except (KeyError, TypeError, ValueError):
        raise StageStop("FROZEN_CROSS_VALIDATED") from None
    if any(list(fr.names) != x.get("names") for fr, x in zip(final_rules, rb_rules, strict=True)):
        raise StageStop("FROZEN_CROSS_VALIDATED")
    pairwise = [(books[a], books[b]) for a in range(5) for b in range(a + 1, 5)]
    if (st["relaxed_match"] != CV_RELAXED_MATCH or st["seeds"] != CV_SEEDS or not _jaccard_ok(st["pairwise_folds"], pairwise)
            or not _jaccard_ok(st["folds_vs_final"], [(bk, final_rules) for bk in books])):
        raise StageStop("FROZEN_CROSS_VALIDATED")


FIXTURE_ARRAYS = ("a_gpu", "a_cpu", "logits_cpu", "logits_gpu")       # per model key; logits_gpu is deviation 22


def core_decisions(logits: np.ndarray, t_core: float, t_model: float) -> np.ndarray:
    """sigmoid(L_core / T_core) >= t_model on column 0 (the core head), as s16 ``parity_verdict``."""
    return 1.0 / (1.0 + np.exp(-np.asarray(logits, dtype=np.float64)[:, 0] / t_core)) >= t_model


def fixture_model(fx: dict, key: str, t_core: float, t_model: float) -> tuple[np.ndarray, np.ndarray, bool]:
    """(a_gpu, a_cpu, core decisions equal) of one model of the CPU parity fixture, refused (FROZEN_CPU_PARITY)
    unless the four arrays are finite, 2-D, 32 rows, A widths equal and logit widths equal (>= 1 head). The decision
    equality is recomputed from the GPU and CPU logits with the frozen T_core and t_model (Codex fix-check 3 (d))."""
    arrs = [np.asarray(fx[f"{p}_{key}"], dtype=np.float64) for p in FIXTURE_ARRAYS]
    a_gpu, a_cpu, l_cpu, l_gpu = arrs
    if (any(x.ndim != 2 or x.shape[0] != N_PARITY or x.shape[1] < 1 or not np.isfinite(x).all() for x in arrs)
            or a_gpu.shape != a_cpu.shape or l_gpu.shape != l_cpu.shape):
        raise StageStop("FROZEN_CPU_PARITY")
    same = bool(np.array_equal(core_decisions(l_cpu, t_core, t_model), core_decisions(l_gpu, t_core, t_model)))
    return a_gpu, a_cpu, same


def _strict_cpu(body: dict, g3: Path, repo: Path, cell: str) -> None:
    import yaml

    rec = json.loads((g3 / "cpu_parity.json").read_text(encoding="utf-8"))
    rec = _keys(rec, CPU_REC_KEYS, "FROZEN_CPU_PARITY")
    trunk = _keys(rec["trunk"], frozenset(("backbone", "sha256")), "FROZEN_CPU_PARITY")
    cells = yaml.safe_load((repo / "configs/v4/models.yaml").read_text(encoding="utf-8"))["cells"]
    s03 = yaml.safe_load((repo / "pilot/configs/prelim01.yaml").read_text(encoding="utf-8"))
    backbone = cells[cell]["backbone"]
    ckpts = _keys(rec["checkpoints_sha256"], CPU_MODELS, "FROZEN_CPU_PARITY")
    bundles = {"full": body["full_train_bundle"], **{f"fold{k}": body["fold_bundles"][str(k)] for k in range(5)}}
    from .prelim_payload import ordered_ids_sha256

    if (rec["salt"] != "prelim01-cpu-parity|" or not _is_hex(rec["ordered_ids_sha256"])
            or not _is_hex(rec["cache_payload_sha256"]) or not _is_hex(rec["cache_index_sha256"])
            or not isinstance(rec["torch_version"], str) or not rec["torch_version"]
            or rec["threads"] != CPU_THREADS or type(rec["threads"]) is not int or rec["deterministic"] is not True
            or rec["image_id"] != IMAGE_ID or rec["code_commit"] != body["code"]["commit"]
            or trunk["backbone"] != backbone or trunk["sha256"] != s03["trunks"][backbone]["sha256"]
            or any(ckpts[m] != bundles[m]["best_pt_sha256"] for m in CPU_MODELS)):
        raise StageStop("FROZEN_CPU_PARITY")
    results = _keys(rec["results"], CPU_MODELS, "FROZEN_CPU_PARITY")
    try:
        with np.load(g3 / "cpu_parity_fixture.npz", allow_pickle=False) as z:
            fx = {k: z[k] for k in z.files}
    except (OSError, ValueError):
        raise StageStop("FROZEN_CPU_PARITY") from None
    want = {"sample_ids", "canvases", *(f"{p}_{m}" for p in FIXTURE_ARRAYS
                                        for m in ("full", *(str(k) for k in range(5))))}
    canv = fx.get("canvases")
    if (set(fx) != want or fx["sample_ids"].shape != (N_PARITY,)
            or ordered_ids_sha256([str(s) for s in fx["sample_ids"]]) != rec["ordered_ids_sha256"]
            or canv.dtype != np.float32 or canv.shape != (N_PARITY, 512, 512) or not np.isfinite(canv).all()):
        raise StageStop("FROZEN_CPU_PARITY")
    for m in CPU_MODELS:
        r = _keys(results[m], CPU_RESULT_KEYS, "FROZEN_CPU_PARITY")
        key = "full" if m == "full" else m[4:]
        a_gpu, a_cpu, same = fixture_model(fx, key, bundles[m]["T_core"], bundles[m]["t_model"])
        diff, scale = float(np.max(np.abs(a_cpu - a_gpu))), float(np.max(np.abs(a_gpu)))
        verdict = "PASS" if (diff <= CPU_REL_TOL * scale and same) else "FAIL"
        if (r["rel_tol"] != CPU_REL_TOL or r["decisions_equal"] is not same or not _is_num(r["max_abs_diff"])
                or not _is_num(r["max_abs_gpu"]) or not np.isclose(r["max_abs_diff"], diff, rtol=1e-12, atol=0)
                or not np.isclose(r["max_abs_gpu"], scale, rtol=1e-12, atol=0) or r["verdict"] != verdict
                or rec["verdicts"][m] != verdict):
            raise StageStop("FROZEN_CPU_PARITY")


def strict_nested(body: dict, cell: str, g3: Path, targets: list[str], repo: Path = REPO) -> None:
    """The nested producer records of the frozen file: schema version; policy and R27 constants equal to the
    canonical objects from configs/v4/rules.yaml; the five transition arguments equal to configs/transition.yaml; the
    complete C3 seal; support and reconstruction rows with their result fields (src ``SupportResult``, ``GateResult``
    and ``Interval`` constructors), the predicate list, exclusions, ranking and the q = 8 choice recomputed from them;
    decoder specs (src ``check_spec``, ``check_bound``; non-Boolean specs equal ``decoder_spec``) equal to the cut
    points' decoders; the complete cross-validation record; the complete CPU parity receipt and fixture, verdicts
    recomputed (a FAIL is admitted)."""
    import yaml

    from cxr_audit.semtra.production_rules import RulePolicy
    from cxr_audit.stageio.contract import load_registry
    from cxr_audit.stageio.fitting import discovery_constants

    if body["nested_schema"] != NESTED_SCHEMA:
        raise StageStop("FROZEN_NESTED_SCHEMA")
    rules_cfg = yaml.safe_load((repo / "configs/v4/rules.yaml").read_text(encoding="utf-8"))
    cfg = body["config"]
    if (cfg["policy"] != _norm(RulePolicy.from_config(rules_cfg).to_dict())
            or cfg["r27_constants"] != _norm(discovery_constants(rules_cfg))):
        raise StageStop("FROZEN_POLICY")
    if cfg["transition"] != _norm(expected_transition_args(repo)):
        raise StageStop("FROZEN_TRANSITION_CONFIG")
    _strict_seal(body["inputs"]["c3_seal"], cell, body["inputs"])
    if not _is_hex(body["inputs"]["c3_seal_sha256"]):
        raise StageStop("FROZEN_C3_SEAL")
    S16 = load_step("s16_prelim_rule_freeze")
    reg = load_registry()
    _strict_eligibility(body, S16, reg, rules_cfg, targets)
    _strict_decoders(body, reg)
    _strict_cv(body, rules_cfg, g3, reg)
    _strict_cpu(body, g3, repo, cell)


# ----------------------------------------------------------------------------------------------- producer identity
PRODUCER_KEYS = frozenset(("commit", "s16_sha256", "stage_sha256"))
PIN_KEYS = frozenset((*PRODUCER_KEYS, "launch_record_sha256"))      # the C4 command's producers[cell]
PRODUCER_FILES = {"s16_sha256": "pilot/steps/s16_prelim_rule_freeze.py",
                  "stage_sha256": "pilot/cxr_pilot/prelim_g3_stage.py"}


def git_producer_probe(repo: Path, commit: str) -> tuple[bool, dict[str, str]]:
    """(``commit`` is HEAD or an ancestor of HEAD, {path: sha256 of the blob at ``commit``}) via git, read only.
    Raises StageStop("CODE_IDENTITY") when git is unavailable or fails."""
    import subprocess

    env = {**os.environ, "GIT_OPTIONAL_LOCKS": "0"}
    try:
        anc = subprocess.run(["git", "-C", str(repo), "merge-base", "--is-ancestor", commit, "HEAD"],
                             capture_output=True, timeout=60, env=env, check=False)
        if anc.returncode not in (0, 1):
            raise StageStop("CODE_IDENTITY")
        blobs = {}
        for path in PRODUCER_FILES.values():
            out = subprocess.run(["git", "-C", str(repo), "show", f"{commit}:{path}"], capture_output=True,
                                 timeout=60, env=env, check=True).stdout
            blobs[path] = hashlib.sha256(out).hexdigest()
    except (OSError, subprocess.SubprocessError):
        raise StageStop("CODE_IDENTITY") from None
    return anc.returncode == 0, blobs


def verify_producer_identity(code: Any, pin: Any, repo: Path = REPO, probe=git_producer_probe) -> dict[str, str]:
    """C4's binding of a frozen file's producer (Codex fix-check 2, 143000Z, gap 5; fix-check 3, 152000Z, (e)): the
    pin is copied from the cell's C3r launch record (A1.4) and names that record's sha256 (``launch_record_sha256``,
    format-checked here; the launcher compares the pin with the record on disk before C4 starts, because the record
    is host-side and not mounted). The frozen ``code`` record must equal the pin's commit and source hashes, the
    pinned commit must be the executing HEAD or an ancestor of it, and the two source hashes must equal the blobs at
    that commit."""
    pin = _keys(pin, PIN_KEYS, "PRODUCER_IDENTITY")
    if (not (isinstance(pin["commit"], str) and re.fullmatch(r"[0-9a-f]{40}", pin["commit"]))
            or not _is_hex(pin["s16_sha256"]) or not _is_hex(pin["stage_sha256"])
            or not _is_hex(pin["launch_record_sha256"]) or code != {k: pin[k] for k in PRODUCER_KEYS}):
        raise StageStop("PRODUCER_IDENTITY")
    is_ancestor, blobs = probe(repo, pin["commit"])
    if is_ancestor is not True or any(blobs.get(path) != pin[key] for key, path in PRODUCER_FILES.items()):
        raise StageStop("PRODUCER_IDENTITY")
    return dict(pin)


# ----------------------------------------------------------------------------------------------- C3 seal at its commit
# Gap 6, option A (coordinator decision after Codex fix-check 3): the C3 seal (prelim_admit, reviewed G2 code,
# unchanged) hashes every pilot/cxr_pilot/*.py of the tree that sealed it, so C3r at a later commit cannot rebuild it
# from its own tree. C3r rebuilds the seal payload with the code identity taken from the blobs at ``seal_commit``
# (pinned in the C3r command from the host-side C3 launch record, which the launcher checks): seal_commit must be HEAD
# or its ancestor, the seal must list exactly the CPU step files plus the pilot/cxr_pilot/*.py files at seal_commit,
# and every other seal field is recomputed from the mounted train-side inputs exactly as ``check_cell`` does.
CXR_PILOT_DIR = "pilot/cxr_pilot/"


def git_seal_probe(repo: Path, commit: str) -> tuple[bool, dict[str, str]]:
    """(``commit`` is HEAD or an ancestor of HEAD, {path: sha256 of the blob at ``commit``}) for the CPU step files and
    the top-level pilot/cxr_pilot/*.py files at ``commit`` (the file set ``prelim_admit.cpu_identity`` hashes), via
    git, read only. Raises StageStop("CODE_IDENTITY") when git is unavailable or fails."""
    import subprocess

    from .prelim_admit import CPU_STEP_FILES

    env = {**os.environ, "GIT_OPTIONAL_LOCKS": "0"}
    try:
        anc = subprocess.run(["git", "-C", str(repo), "merge-base", "--is-ancestor", commit, "HEAD"],
                             capture_output=True, timeout=60, env=env, check=False)
        if anc.returncode not in (0, 1):
            raise StageStop("CODE_IDENTITY")
        ls = subprocess.run(["git", "-C", str(repo), "ls-tree", "-z", commit, "--", CXR_PILOT_DIR],
                            capture_output=True, timeout=60, env=env, check=True).stdout.decode("utf-8")
        files = []
        for entry in filter(None, ls.split("\0")):
            meta, path = entry.split("\t", 1)
            rest = path[len(CXR_PILOT_DIR):]
            if meta.split()[1] == "blob" and path.startswith(CXR_PILOT_DIR) and "/" not in rest and rest.endswith(".py"):
                files.append(path)
        blobs = {}
        for path in (*CPU_STEP_FILES, *sorted(files)):
            out = subprocess.run(["git", "-C", str(repo), "show", f"{commit}:{path}"], capture_output=True,
                                 timeout=60, env=env, check=True).stdout
            blobs[path] = hashlib.sha256(out).hexdigest()
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        raise StageStop("CODE_IDENTITY") from None
    return anc.returncode == 0, blobs


def seal_payload_at(ctx, cell: str, adm: dict, code: dict[str, str]) -> dict:
    """``prelim_admit._seal_payload`` with the CPU identity's ``code_sha256`` replaced by ``code`` (the blobs at the
    seal commit); every other field, the CPU receipt binding included, is recomputed the same way. Raises
    AdmissionError."""
    from . import prelim_admit as PA

    cd = PA.cell_dir(ctx, cell)
    ident = {**PA.cpu_identity(ctx, cell), "code_sha256": dict(code)}
    ident_sha = PA._sha256_json(ident)
    cohort = PA.verify_cohort_copies(ctx, cell)
    receipts, fold_files, raw = {}, {}, {}
    for f in adm["folds"]:
        for stage in PA.CPU_STAGES:
            receipts[f"fold{f}/{PA.cpu_receipt_path(Path(), stage).name}"] = PA.verify_cpu_receipt(
                ctx, cell, f, stage, adm["folds"][f]["receipt_sha256"], ident_sha)
        for rel in PA.FOLD_CPU_FILES:
            p = cd / f"fold{f}" / rel
            if not p.is_file():
                raise PA.AdmissionError("CPU_OUTPUT_MISSING", f"fold {f} {rel}")
            fold_files[f"fold{f}/{rel}"] = PA.sha256_file(p)
    for name in PA.RAW_RESULT_FILES:
        p = cd / PA.RAW_RESULTS / name
        if not p.is_file():
            raise PA.AdmissionError("RAW_RESULT_MISSING", name)
        raw[name] = PA.sha256_file(p)
    return {"schema": PA.SEAL_SCHEMA, "cell": cell, "folds": sorted(adm["folds"]),
            "fold_receipts_sha256": {str(f): r["receipt_sha256"] for f, r in adm["folds"].items()},
            "cpu_identity": ident, "cpu_identity_sha256": ident_sha, "cohort_copies_sha256": cohort,
            "cpu_receipts_sha256": receipts, "fold_cpu_outputs_sha256": fold_files, "raw_results_sha256": raw}


def check_seal_at(ctx, cell: str, seal_commit: str, repo: Path = REPO, probe=git_seal_probe) -> dict:
    """``prelim_admit.check_cell(need_seal=True)`` with the seal's code identity bound to ``seal_commit``: the folds and
    cohort copies are admitted by ``check_cell(need_seal=False)``; the seal must exist with its schema and cell; the
    seal commit must be HEAD or an ancestor; the seal's listed code files must equal the probe's file set at the seal
    commit; and the seal must equal :func:`seal_payload_at` field by field. Returns check_cell's record shape."""
    from . import prelim_admit as PA

    adm = PA.check_cell(ctx, cell, need_seal=False)
    if not adm["admitted"]:
        return adm
    path = PA.cell_dir(ctx, cell) / PA.SEAL
    if not path.is_file():
        return {**adm, "admitted": False, "reason": PA.NO_SEAL}
    try:
        seal = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {**adm, "admitted": False, "reason": PA.SEAL_INVALID}
    if not isinstance(seal, dict) or seal.get("schema") != PA.SEAL_SCHEMA or seal.get("cell") != cell:
        return {**adm, "admitted": False, "reason": PA.SEAL_INVALID}
    is_ancestor, blobs = probe(repo, seal_commit)
    listed = (seal.get("cpu_identity") or {}).get("code_sha256") if isinstance(seal.get("cpu_identity"), dict) else None
    if is_ancestor is not True or not isinstance(listed, dict) or set(listed) != set(blobs):
        return {**adm, "admitted": False, "reason": PA.SEAL_STALE, "detail": "SEAL_CODE"}
    try:
        now = seal_payload_at(ctx, cell, adm, blobs)
    except PA.AdmissionError as exc:
        return {**adm, "admitted": False, "reason": PA.SEAL_STALE, "detail": exc.code}
    if any(seal.get(k) != now[k] for k in now):
        return {**adm, "admitted": False, "reason": PA.SEAL_STALE}
    adm["reason"] = PA.ADMITTED
    return adm


def g3_listing(g3: Path) -> list[dict[str, Any]]:
    """The inventory line C3r prints at its end (A1.2 check on the host, coordinator decision): every entry of
    <cell>/g3 sorted by name, as {name, size, sha256}; a non-file entry is listed with size and sha256 null."""
    out = []
    for e in sorted(g3.iterdir(), key=lambda q: q.name):
        ok = e.is_file() and not e.is_symlink()
        out.append({"name": e.name, "size": e.stat().st_size if ok else None, "sha256": sha256_file(e) if ok else None})
    return out


# ----------------------------------------------------------------------------------------------- g3 inventory (A1.2)
C3R_RECEIPT = "C3R_RECEIPT.json"


def g3_inventory(cell: str) -> frozenset[str]:
    """The exact file set of <cell>/g3 after C3r (R5 addendum A1.2), plus ``C3R_RECEIPT.json``, which run_c3r writes
    last and which names the frozen file's sha256."""
    return frozenset((f"PRELIM_FROZEN_RULES_{cell}.json", f"PRELIM_FROZEN_RULES_{cell}.json.sha256",
                      *(f"{name}.npz" for name in TRANSITIONS), "load_parity.json",
                      *INPUT_FILES.values(), *(calibration_name(m) for m in sorted(CPU_MODELS)),
                      "cpu_parity.json", "cpu_parity_fixture.npz", C3R_RECEIPT))


def check_g3_inventory(g3: Path, cell: str, frozen: Path) -> None:
    """Refuse (G3_INVENTORY) unless <cell>/g3 holds exactly :func:`g3_inventory`: regular files only, no
    subfolder, no link, no other file; the C3r receipt names this cell and the frozen file's sha256."""
    try:
        entries = list(g3.iterdir())
    except OSError:
        raise StageStop("G3_INVENTORY") from None
    if (any(e.is_symlink() or not e.is_file() for e in entries)
            or {e.name for e in entries} != g3_inventory(cell)):
        raise StageStop("G3_INVENTORY")
    try:
        rec = json.loads((g3 / C3R_RECEIPT).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise StageStop("G3_INVENTORY") from None
    if (not isinstance(rec, dict) or rec.get("cell") != cell
            or rec.get("frozen_rules_sha256") != sha256_file(frozen)):
        raise StageStop("G3_INVENTORY")
