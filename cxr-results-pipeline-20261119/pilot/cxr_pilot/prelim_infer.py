"""C5 (validation inference, CPU) and its C6 certification in the same container (G3 design R5 sections 5, 6, 7.2;
addendum A1.1, A1.5; deviation 22; Codex C5 review 20261118-180000Z H1, H2, M1, M2).

Order, all fail-closed (``StageStop`` with a fixed code; no message holds a path, an identifier or a value):

1. **Admission (metadata only):** the command file (``prelim01.g3_c5_command/1``); the executing clone is
   ``code_commit`` with a clean tree; the allocation receipt re-hashes to its pin, names this commit and the command's
   frozen-rule digests; in ensemble mode the primary receipt and every primary certification it names re-hash (M2);
   the output folders hold only what the mode allows (a left-over staging folder refuses); every frozen file passes
   the typed C4 validator (``validate_frozen``).
2. **Combination check, per model, before ANY select byte is opened (R5 5; H1):** the checkpoint sha256 equals the
   frozen bundle and ``cpu_parity.json``; the trunk, image ID, torch version, thread count, determinism flags and code
   commit equal ``cpu_parity.json``; that model's parity verdict is PASS; then CPU A is re-extracted on the 32 fixture
   canvases: max |A - a_cpu| <= 1e-6 max |a_cpu|, max |A - a_gpu| <= 1e-3 max |a_gpu| and identical core decisions
   against the GPU logits of the fixture (deviation 22). A failure refuses that model (recorded, never raised). A cell
   with a refused model is "not certified (not run)"; when no cell is admitted, only the refusal receipt is published
   and no select manifest, index or canvas is opened.
3. **Select payload, admitted cells only:** the vsel MANIFEST and every file it lists re-hash and the canvas payload
   digest equals the receipt's; then the index; then inference: A and logits of the eligible select canvases (sorted
   sample_id, batch 16, FP32, CPU), held IN MEMORY ONLY (H2: no per-image array is written anywhere); B-hat from the
   loaded T payload (SPEC 9.3, no fitting); d_model = sigmoid(L_core / T_core) >= t_model with the frozen full-train
   bundle (A1.1); one anchor per select patient (``splits.select_anchors``); the frozen decoders and cut points
   (``decision_frame``); UNSTABLE_ESTIMATE flags from the five t_f payloads.
4. **C6 in the same container:** ``prelim_certify.certify_cell`` -> results/g3/rules_valsel_<cell>.json (R5 10.1).

``ensemble`` mode (``c5 --ensemble``, R5 6.3, deviation 28) is its own run after a primary C5: the same admission and
the combination check of the full model and the five fold models; the full-model certification is re-derived and must
reproduce the primary certification's sha256 (aggregate provenance); then the E26 ensemble and the per-fold diagnostic
are written beside it (rules_valsel_<cell>.ensemble.json); the primary files stay unchanged.

Publication (M1): ``Publisher`` stages and fsyncs every file in a unique ``.i-<8 hex>`` folder per output folder,
publishes it without replacing anything, and publishes the receipt last as the only success marker; a failure leaves
that staging folder in place.
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
import uuid
from pathlib import Path
from typing import Any

import numpy as np

from . import prelim_g3_stage as G

PILOT = Path(__file__).resolve().parents[1]
REPO = PILOT.parent
C5_SCHEMA = "prelim01.g3_c5_command/1"
C5_KEYS = ("schema", "code_commit", "ensemble", "cells", "frozen_rules", "allocation_receipt", "s03_config",
           "primary_inference_receipt", "paths")
C5_PATHS = ("vsel", "inference", "results", "ckpt")
CELLS = ("cnxt_grid", "cnxt_gap", "rn50_grid", "rn50_gap")
FIXTURE_SELF_TOL = 1e-6
C5_RECEIPT_SCHEMA = "prelim01.c5_receipt/1"
STAGING_PREFIX = ".i-"                 # short: staging paths stay far below the Windows path limit
INFERENCE_RECEIPT = "INFERENCE_RECEIPT.json"
ENSEMBLE_RECEIPT = "ENSEMBLE_RECEIPT.json"
EVAL_ROWS = 16


class TorchRuntime:
    """CPU extraction through s16's ``cpu_extract`` (s03_gpu_fold's dataset and ``predict``; eval mode, FP32, batch
    16), torch threads from ``CXR_TORCH_THREADS`` (4) and deterministic algorithms on, as in C3r (R5 4.6)."""

    def __init__(self) -> None:
        import torch

        torch.use_deterministic_algorithms(True)
        torch.set_num_threads(int(os.environ.get("CXR_TORCH_THREADS", "4")))
        self.torch = torch

    def meta(self) -> dict[str, Any]:
        t = self.torch
        return {"torch_version": t.__version__, "threads": t.get_num_threads(),
                "deterministic": t.are_deterministic_algorithms_enabled()}

    def extract(self, cfg, cell, n_heads, ckpt, npy, rows, n_rows):
        return G.load_step("s16_prelim_rule_freeze").cpu_extract(cfg, cell, n_heads, ckpt, npy, rows, n_rows)


def _hex40(v: Any) -> bool:
    import re

    return isinstance(v, str) and bool(re.fullmatch(r"[0-9a-f]{40}", v))


def load_c5_command(path) -> dict[str, Any]:
    cmd = G.load_command(path, C5_SCHEMA, C5_KEYS, C5_PATHS)
    cells, fr = cmd["cells"], cmd["frozen_rules"]
    pir = cmd["primary_inference_receipt"]
    if (not isinstance(cells, list) or not cells or cells != sorted(set(cells)) or not set(cells) <= set(CELLS)
            or not isinstance(fr, dict) or set(fr) != set(cells) or type(cmd["ensemble"]) is not bool
            or (cmd["ensemble"] and not isinstance(pir, dict)) or (not cmd["ensemble"] and pir is not None)):
        raise G.StageStop("COMMAND_SCHEMA")
    return cmd


def verify_vsel(vsel: Path, receipt: dict[str, Any]) -> None:
    """R5 5 "re-verified": MANIFEST.json equals the receipt's digest, every listed file re-hashes, and the canvas payload
    digest (recomputed) equals the receipt's."""
    from .prelim_rebuild import canvas_payload

    man_path = vsel / "MANIFEST.json"
    try:
        man = json.loads(man_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise G.StageStop("VSEL_MANIFEST") from None
    files = man.get("files") if isinstance(man, dict) else None
    if (G.sha256_file(man_path) != receipt.get("manifest_sha256") or not isinstance(files, dict)
            or set(files) != {"master_select.csv", "select_patients.json", "canvas_512.npy", "canvas_512_index.parquet"}):
        raise G.StageStop("VSEL_MANIFEST")
    for name, sha in files.items():
        p = vsel / name
        if p.is_symlink() or not p.is_file() or G.sha256_file(p) != sha:
            raise G.StageStop("VSEL_MANIFEST")
    arr = np.load(vsel / "canvas_512.npy", mmap_mode="r")
    try:
        payload = canvas_payload(arr)
    finally:
        if getattr(arr, "_mmap", None) is not None:
            arr._mmap.close()
        del arr
    if payload["sha256"] != receipt.get("canvas_payload_sha256") or payload["sha256"] != man.get("canvas_payload_sha256"):
        raise G.StageStop("VSEL_MANIFEST")


def select_index(vsel: Path, receipt: dict[str, Any]):
    """The canvas index: eligible rows sorted by sample_id with canvas rows 0..n-1 in that order; counts equal the
    receipt's select-side counts."""
    import pandas as pd

    idx = pd.read_parquet(vsel / "canvas_512_index.parquet")
    if list(idx.columns) != ["sample_id", "patient_id", "study_id", "eligible", "canvas_row"]:
        raise G.StageStop("VSEL_INDEX")
    if idx["sample_id"].tolist() != sorted(idx["sample_id"]) or idx["sample_id"].duplicated().any():
        raise G.StageStop("VSEL_INDEX")
    elig = idx[idx["eligible"].astype(bool)].reset_index(drop=True)
    if (elig["canvas_row"].tolist() != list(range(len(elig))) or len(idx) != receipt.get("n_select_studies")
            or len(idx) - len(elig) != receipt.get("n_qc_excluded_select")):
        raise G.StageStop("VSEL_INDEX")
    return elig


def combination_check(cell: str, model: str, body: dict, g3: Path, ckpt_root: Path, cfg: dict, meta: dict,
                      runtime, code_commit: str, repo: Path = REPO) -> dict[str, Any]:
    """R5 5 for one model; returns {"status": "PASS", ...} or {"status": "REFUSED", "code": ...}."""
    def refused(code: str) -> dict[str, Any]:
        return {"status": "REFUSED", "code": code}

    bundle = body["full_train_bundle"] if model == "full" else body["fold_bundles"][model[len("fold"):]]
    cpu = json.loads((g3 / "cpu_parity.json").read_text(encoding="utf-8"))
    ckpt = ckpt_root / cell / model / "best.pt"
    if (ckpt.is_symlink() or not ckpt.is_file() or G.sha256_file(ckpt) != bundle["best_pt_sha256"]
            or cpu["checkpoints_sha256"].get(model) != bundle["best_pt_sha256"]):
        return refused("COMBINATION_CHECKPOINT")
    if cpu["trunk"] != G.trunk_identity(cfg, cell, repo):
        return refused("COMBINATION_TRUNK")
    if cpu["image_id"] != G.IMAGE_ID or os.environ.get("CXR_IMAGE_ID") != G.IMAGE_ID:
        return refused("COMBINATION_IMAGE")
    if (meta.get("torch_version") != cpu["torch_version"] or meta.get("threads") != cpu["threads"]
            or meta.get("deterministic") is not cpu["deterministic"]):
        return refused("COMBINATION_RUNTIME")
    if cpu["code_commit"] != code_commit:
        return refused("COMBINATION_CODE")
    if cpu["verdicts"].get(model) != "PASS":
        return refused("CPU_PARITY_FAIL")
    key = "full" if model == "full" else model[len("fold"):]
    with np.load(g3 / "cpu_parity_fixture.npz", allow_pickle=False) as z:
        fx = {k: z[k] for k in z.files}
    t_core, t_model = bundle["T_core"], bundle["t_model"]
    a_gpu, a_cpu, _same = G.fixture_model(fx, key, t_core, t_model)
    l_gpu = np.asarray(fx[f"logits_gpu_{key}"], dtype=np.float64)
    with tempfile.TemporaryDirectory() as tmp:
        npy = Path(tmp) / "fixture_canvases.npy"
        np.save(npy, np.asarray(fx["canvases"], dtype=np.float32))
        logits, A = runtime.extract(cfg, cell, l_gpu.shape[1], ckpt, npy, np.arange(G.N_PARITY), G.N_PARITY)
    A, logits = np.asarray(A, dtype=np.float64), np.asarray(logits, dtype=np.float64)
    if (A.shape != a_cpu.shape or logits.shape != l_gpu.shape or not np.isfinite(A).all()
            or not np.isfinite(logits).all()):
        return refused("FIXTURE_SHAPE")
    self_diff = float(np.max(np.abs(A - a_cpu)))
    gpu_diff = float(np.max(np.abs(A - a_gpu)))
    if not self_diff <= FIXTURE_SELF_TOL * float(np.max(np.abs(a_cpu))):
        return refused("FIXTURE_CPU_REPRODUCTION")
    if not gpu_diff <= G.CPU_REL_TOL * float(np.max(np.abs(a_gpu))):
        return refused("FIXTURE_GPU_TOLERANCE")
    if not np.array_equal(G.core_decisions(logits, t_core, t_model), G.core_decisions(l_gpu, t_core, t_model)):
        return refused("FIXTURE_DECISIONS")
    return {"status": "PASS", "max_abs_diff_vs_cpu": self_diff, "max_abs_diff_vs_gpu": gpu_diff}


def _sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _canon(obj: Any) -> bytes:
    return (json.dumps(obj, sort_keys=True, indent=2, ensure_ascii=True, allow_nan=False) + "\n").encode("ascii")


def _fsync_dir(d: Path) -> None:
    if hasattr(os, "O_DIRECTORY"):                     # POSIX (the container); Windows has no directory fsync
        fd = os.open(d, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def _io(path: Path) -> str:
    """The path for staging I/O: on Windows (the offline test host) the extended-length (long-path prefixed) form of
    the absolute path, so a long test temp prefix cannot hit the 260-character limit; elsewhere (the Linux container)
    unchanged."""
    if os.name == "nt":
        a = os.path.abspath(path)
        return a if a.startswith("\\\\?\\") else "\\\\?\\" + a
    return str(path)


class Publisher:
    """Codex C5 review M1: per output folder a unique incomplete staging folder (``.i-<8 hex>``, short); each
    file is written and fsynced there, then published under its final name with a hard link (``os.link`` never
    replaces an existing file; OUTPUT_EXISTS otherwise), the folder fsynced, and the staged name removed. The receipt
    is published LAST and is the only success marker; ``close`` removes the then-empty staging folders. Any failure
    leaves the staging folder and its files in place for review (no automatic cleanup, no rerun)."""

    def __init__(self, dirs: dict[str, Path], mode: str) -> None:
        self.mode, self.stage = mode, {}
        tag = f"{STAGING_PREFIX}{uuid.uuid4().hex[:8]}"
        for key, d in dirs.items():
            self.stage[key] = d / tag
            os.mkdir(_io(self.stage[key]))

    def publish(self, key: str, name: str, data: bytes) -> str:
        staged = self.stage[key] / name
        with open(_io(staged), "xb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        final = self.stage[key].parent / name
        try:
            os.link(_io(staged), _io(final))
        except FileExistsError:
            raise G.StageStop("OUTPUT_EXISTS") from None
        _fsync_dir(final.parent)
        os.unlink(_io(staged))
        return _sha_bytes(data)

    def close(self) -> None:
        for d in self.stage.values():
            os.rmdir(_io(d))


def _anchor_positions(elig) -> tuple[np.ndarray, list[str]]:
    """Positions (in the eligible order) of one anchor per select patient (``splits.select_anchors``, the configured
    "anchor-v3|" salt) and the patient of each, in patient order."""
    from cxr_audit.data.splits import select_anchors

    studies: dict[str, list[str]] = {}
    for sid, pid in zip(elig["sample_id"], elig["patient_id"], strict=True):
        studies.setdefault(pid, []).append(sid)
    anchors = select_anchors(studies)
    where = {s: i for i, s in enumerate(elig["sample_id"])}
    patients = list(anchors)
    return np.asarray([where[anchors[p]] for p in patients], dtype=np.int64), patients


def verify_primary(cmd: dict[str, Any], paths: dict[str, Path]) -> dict[str, Any]:
    """Codex C5 review M2 and fix-check 228d1ea M2a, before any ensemble work: the pinned primary receipt has the
    receipt schema, mode primary, this command's code commit, allocation receipt and frozen digests, and no per-image
    inference file; EVERY cell it lists is DONE (not only the requested cells), its results list is exactly the
    certification file of each listed cell, and EVERY referenced file re-hashes to its receipt digest (a missing or
    changed file of any listed cell refuses); every requested cell is among them."""
    pr_path = G.pinned(cmd["primary_inference_receipt"], "PRIMARY_RECEIPT")
    try:
        primary = json.loads(pr_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise G.StageStop("PRIMARY_RECEIPT") from None
    cells = cmd["cells"]
    files = primary.get("files") if isinstance(primary, dict) else None
    pc = primary.get("cells") if isinstance(primary, dict) else None
    fr = primary.get("frozen_rules_sha256") if isinstance(primary, dict) else None
    if (pr_path.parent != paths["inference"] or pr_path.name != INFERENCE_RECEIPT
            or primary.get("schema") != C5_RECEIPT_SCHEMA or primary.get("mode") != "primary"
            or primary.get("code_commit") != cmd["code_commit"]
            or primary.get("allocation_receipt_sha256") != cmd["allocation_receipt"]["sha256"]
            or not isinstance(fr, dict) or any(fr.get(c) != cmd["frozen_rules"][c]["sha256"] for c in cells)
            or not isinstance(files, dict) or files.get("inference") != [] or not isinstance(files.get("results"), list)
            or not isinstance(pc, dict)):
        raise G.StageStop("PRIMARY_RECEIPT")
    listed = sorted(pc)
    if (not listed or not set(cells) <= set(listed) or not set(listed) <= set(CELLS)
            or sorted(files["results"]) != sorted(f"rules_valsel_{c}.json" for c in listed)
            or set(fr) != set(listed)):
        raise G.StageStop("PRIMARY_RECEIPT")
    for cell in listed:
        rec, name = pc[cell], f"rules_valsel_{cell}.json"
        if not isinstance(rec, dict) or rec.get("status") != "DONE":
            raise G.StageStop("PRIMARY_RECEIPT")
        q = paths["results"] / name
        if q.is_symlink() or not q.is_file() or G.sha256_file(q) != rec.get("certification_sha256"):
            raise G.StageStop("PRIMARY_RECEIPT")
    return primary


def _infer(runtime, cfg, cell, n_heads, ckpt, npy, rows):
    logits, A = runtime.extract(cfg, cell, n_heads, ckpt, npy, rows, len(rows))
    A, logits = np.asarray(A, dtype=np.float64), np.asarray(logits, dtype=np.float64)
    if A.shape[0] != len(rows) or logits.shape != (len(rows), n_heads) or not (
            np.isfinite(A).all() and np.isfinite(logits).all()):
        raise G.StageStop("INFERENCE_SHAPE")
    return A, logits


def run_c5(command_path, repo: Path = REPO, code_probe=None, runtime=None, n_boot: int | None = None) -> dict[str, Any]:
    """C5 + C6 end to end in one container; returns the inference (or ensemble) receipt. Writes only aggregates and
    digests under ``paths.results`` and the receipt under ``paths.inference``; per-image arrays stay in memory."""
    import yaml

    from cxr_audit.semtra.discovery import decision_frame, instability_flags
    from cxr_audit.semtra.production_rules import RulePolicy

    from . import prelim_certify as PC
    from . import prelim_payload as PP
    from .common import load_config
    from .prelim_schema import validate_result
    from .release_select import RECEIPT_SCHEMA

    n_boot = PC.N_BOOT if n_boot is None else n_boot
    # (1) admission: command, code, allocation receipt metadata, the primary (ensemble), the output folders
    cmd = load_c5_command(command_path)
    G.verify_code_identity(repo, cmd["code_commit"], **({"probe": code_probe} if code_probe else {}))
    paths = {k: Path(v) for k, v in cmd["paths"].items()}
    cells, ensemble = cmd["cells"], cmd["ensemble"]
    rec_path = G.pinned(cmd["allocation_receipt"], "ALLOCATION_RECEIPT")
    receipt = json.loads(rec_path.read_text(encoding="utf-8"))
    if (not isinstance(receipt, dict) or receipt.get("schema") != RECEIPT_SCHEMA
            or receipt.get("commit") != cmd["code_commit"] or not isinstance(receipt.get("frozen_rules_sha256"), dict)
            or any(receipt["frozen_rules_sha256"].get(c) != cmd["frozen_rules"][c]["sha256"] for c in cells)):
        raise G.StageStop("ALLOCATION_RECEIPT")
    primary = verify_primary(cmd, paths) if ensemble else None
    allowed = {"inference": {INFERENCE_RECEIPT} if ensemble else set(),
               "results": set(primary["files"]["results"]) if ensemble else set()}
    for key in ("inference", "results"):
        d = paths[key]
        if d.is_symlink() or not d.is_dir() or {e.name for e in d.iterdir()} - allowed[key]:
            raise G.StageStop("OUT_NOT_EMPTY")
    s03 = G.pinned(cmd["s03_config"], "S03_CONFIG")
    cfg = load_config(s03)
    rules_cfg = yaml.safe_load((repo / "configs/v4/rules.yaml").read_text(encoding="utf-8"))
    policy = RulePolicy.from_config(rules_cfg)
    runtime = runtime or TorchRuntime()
    meta = runtime.meta()
    models = ["full", *(f"fold{k}" for k in range(5))] if ensemble else ["full"]
    # (2) every frozen file and every model's combination and fixture check BEFORE any select byte is opened (H1)
    checked = {}
    for cell in cells:
        entry = cmd["frozen_rules"][cell]
        sha, body = G.validate_frozen(entry, cell, repo)
        g3 = Path(entry["path"]).parent
        checks = {m: combination_check(cell, m, body, g3, paths["ckpt"], cfg, meta, runtime, cmd["code_commit"], repo)
                  for m in models}
        checked[cell] = (sha, body, g3, checks)
    admitted = [c for c in cells if all(checked[c][3][m]["status"] == "PASS" for m in models)]
    pub = Publisher({"inference": paths["inference"], "results": paths["results"]}, "ensemble" if ensemble else "primary")
    out_cells, files_res = {}, []
    for cell in cells:
        if cell not in admitted:
            out_cells[cell] = {"combination": checked[cell][3], "status": "NOT_RUN"}
    # (3)+(4): only for admitted cells, and only now, the select payload is verified and read (in memory only, H2)
    if admitted:
        verify_vsel(paths["vsel"], receipt)
        elig = select_index(paths["vsel"], receipt)
        rows = elig["canvas_row"].to_numpy()
        npy = paths["vsel"] / "canvas_512.npy"
        pos, patients = _anchor_positions(elig)
    for cell in admitted:
        sha, body, g3, checks = checked[cell]
        rec: dict[str, Any] = {"combination": checks}
        payloads = {n: PP.load_payload(g3 / f"{n}.npz", body["transitions"][n]["sha256"]) for n in G.TRANSITIONS}
        # the usable attributes (records with predicates), as src ``discover`` passes to the decision frame
        cut = {n: r for n, r in body["cut_points"].items() if r.get("predicates")}
        names = sorted(cut)
        with np.load(g3 / "cpu_parity_fixture.npz", allow_pickle=False) as z:
            n_heads = int(z["logits_gpu_full"].shape[1])
        fb = body["full_train_bundle"]
        A, logits = _infer(runtime, cfg, cell, n_heads, paths["ckpt"] / cell / "full" / "best.pt", npy, rows)
        d_all = G.core_decisions(logits, fb["T_core"], fb["t_model"]).astype(np.int64)
        values = PC.decision_values(payloads["T_full"], A[pos], names)
        mappers = [PC.decision_values(payloads[f"t_f{f}"], A[pos], names) for f in range(5)]
        flags, _summary = instability_flags(values, mappers, cut)
        cert = PC.certify_cell(body=body, frozen_sha256=sha, receipt=receipt,
                               receipt_sha256=cmd["allocation_receipt"]["sha256"], code_commit=cmd["code_commit"],
                               frame=decision_frame(values, cut), d_model=d_all[pos], clusters=patients, flags=flags,
                               rules_cfg=rules_cfg, n_boot=n_boot)
        cert_bytes = _canon(cert)
        del A, logits, values, mappers, flags
        if not ensemble:
            res_name = f"rules_valsel_{cell}.json"
            rec.update(status="DONE", N=cert["N"], certification_sha256=pub.publish("results", res_name, cert_bytes))
        else:
            # aggregate provenance: the re-derived full-model certification reproduces the primary's bytes
            prim = primary["cells"][cell]
            if _sha_bytes(cert_bytes) != prim["certification_sha256"]:
                raise G.StageStop("PRIMARY_PROVENANCE")
            dec, frames, d_folds = [], [], []
            for k in range(5):
                A_k, lg_k = _infer(runtime, cfg, cell, n_heads, paths["ckpt"] / cell / f"fold{k}" / "best.pt", npy, rows)
                vals_k = PC.decision_values(payloads[f"T_k{k}"], A_k[pos], names)
                dec.append(vals_k.to_numpy(dtype=np.float64))
                frames.append(decision_frame(vals_k, cut))
                b = body["fold_bundles"][str(k)]
                d_folds.append(G.core_decisions(lg_k[pos], b["T_core"], b["t_model"]).astype(np.int64))
                del A_k, lg_k
            import pandas as pd

            ens = pd.DataFrame(np.mean(np.stack(dec), axis=0), columns=names)   # NaN in any T_k stays NaN
            out = {"schema": "prelim01.rule_certification_ensemble/1", "label": PC.LABEL, "cell": cell,
                   "frozen_rules_sha256": sha, "allocation_receipt_sha256": cmd["allocation_receipt"]["sha256"],
                   "primary_certification_sha256": prim["certification_sha256"], "code_commit": cmd["code_commit"],
                   "ensemble_sensitivity": PC.ensemble_sensitivity(body["rulebook"], decision_frame(ens, cut),
                                                                   d_all[pos], patients, policy, n_boot),
                   "per_fold_diagnostic": PC.per_fold_diagnostic(body["rulebook"], frames, d_folds)}
            validate_result(out)
            res_name = f"rules_valsel_{cell}.ensemble.json"
            rec.update(status="DONE", ensemble_sha256=pub.publish("results", res_name, _canon(out)))
        files_res.append(res_name)
        out_cells[cell] = rec
    final = {"schema": C5_RECEIPT_SCHEMA, "label": PC.LABEL, "mode": "ensemble" if ensemble else "primary",
             "code_commit": cmd["code_commit"], "allocation_receipt_sha256": cmd["allocation_receipt"]["sha256"],
             "frozen_rules_sha256": {c: cmd["frozen_rules"][c]["sha256"] for c in cells}, "runtime": meta,
             "cells": {c: out_cells[c] for c in cells}, "files": {"inference": [], "results": files_res}}
    validate_result(final)
    pub.publish("inference", ENSEMBLE_RECEIPT if ensemble else INFERENCE_RECEIPT, _canon(final))
    pub.close()
    return final
