"""Fail-closed admission of preliminary fold outputs for the CPU path C3 (Codex review G2 H2; re-check N2, N3).

A fold of a cell is admitted only when its ``stage_complete.json`` verifies under the identity that
``pilot/steps/s03_prelim_fold.py`` gives that fold: the identity is rebuilt with s03's own ``make_identity`` from the
config s03 ran with (pilot/configs/prelim01.yaml, whose SHA-256 is part of the identity), s03's ``input_identity``
(the passed C0 receipt under paths.ckpt and the hashes of the reused cohort and canvas inputs) and s03's
``microbatch``; then ``StageStore(fold_dir, identity).done("complete", required("complete", ...))`` checks the exact
member inventory and every member's SHA-256. No member is optional: ``best.pt`` under paths.ckpt is a required member,
so C3 must mount /ckpt/prelim01 (read-only is enough).

Cohort copies (re-check N3): C3 reads the cohort tables from ``<cell>/cohort``. Every admission (per cell and
aggregate-only) checks the three consumed copies (Y, B, heads.json) against the digests the passed C0 receipt
records (``recorded.inputs`` cohort_Y, cohort_B, heads_json, which s03's ``input_identity`` binds); the seal records
them.

CPU stage receipts (re-check N2): the unchanged pilot 01 steps reuse fold caches (s05 skips a fold whose
``transition/transition_info.json`` exists, s06 one whose ``semtra/semtra_fold.json`` and ``semtra/routes.json``
exist). After s05 (then s06) has run for a cell, ``bind_stage`` writes ``<cell>/fold<k>/C3_CPU_<stage>.json`` holding
the fold's current ``stage_complete.json`` digest, the CPU identity (``<cell>/config.yaml``, the s03 config and C0
receipt digests, the C0-bound cohort digests, the registry, the train-only extract manifest, the CheXmask subset and
the CPU code) and the SHA-256 of every file of that stage's fold directory (s06 also binds the s05 receipt).
``preflight`` runs before any CPU step of a per-cell run: an existing CPU output (or receipt) that is not bound to the
current receipts and identity stops the run with a fixed code, and an existing seal is never overwritten (a current
seal skips the cell's CPU steps; a stale one stops the run). Recovery is an explicit fresh C3 state of the cell
directory made by the operator (stale CPU outputs, receipts and seal moved aside, never rewritten in place).

After a cell's CPU steps have run, ``seal_cell`` writes ``<cell>/C3_CELL_SEAL.json`` (create-only) binding the fold
receipts, the CPU identity, the cohort copy digests, the CPU stage receipts, the fold-level CPU outputs read by s12 and
the cell's raw step results by SHA-256. ``check_cell`` is the admission used by s12, s13, s15 and the wrapper: every
requested fold admitted, the cohort copies equal to the C0-bound digests, and the seal present, matching the current
receipts and re-hashing equal. Wrong identity, incomplete inventory, missing or corrupt members, a missing receipt or a
stale/missing seal all mean "not admitted", each with a fixed reason code.

    PYTHONPATH=pilot python -B -m cxr_pilot.prelim_admit preflight --s03-config pilot/configs/prelim01.yaml --cell cnxt_grid
    PYTHONPATH=pilot python -B -m cxr_pilot.prelim_admit bind --stage s05 --s03-config pilot/configs/prelim01.yaml --cell cnxt_grid
    PYTHONPATH=pilot python -B -m cxr_pilot.prelim_admit seal --s03-config pilot/configs/prelim01.yaml --cell cnxt_grid
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NamedTuple

import yaml

PILOT = Path(__file__).resolve().parents[1]
REPO = PILOT.parent
S03_PATH = PILOT / "steps" / "s03_prelim_fold.py"
CELLS = ("cnxt_grid", "cnxt_gap", "rn50_grid", "rn50_gap")
FOLDS = (0, 1, 2, 3, 4)
SEAL = "C3_CELL_SEAL.json"
SEAL_SCHEMA = "prelim01.c3_cell_seal/2"
RAW_RESULTS = "raw_results"
CELL_CONFIG = "config.yaml"
COHORT = "cohort"
# the cohort tables C3 reads from <cell>/cohort, keyed as C0_RECEIPT.json recorded.inputs (and s03.input_identity)
COHORT_FILES = {"cohort_Y": "Y_cohort_padchest_gr_train.parquet", "cohort_B": "B_padchest_gr_train.parquet",
                "heads_json": "heads.json"}
# fold-level CPU outputs read by s12 (written by s05 and s06 in C3; not s03 receipt members)
FOLD_CPU_FILES = ("transition/P_ridge.npy", "transition/P_mean.npy", "semtra/routes.json", "semtra/semtra_fold.json")
# CPU stages whose fold directories the unchanged pilot 01 steps reuse as caches, and the files each must hold
CPU_STAGES = {"s05": "transition", "s06": "semtra"}
CPU_STAGE_REQUIRED = {"s05": ("transition_info.json", "P_ridge.npy", "P_mean.npy"),
                      "s06": ("semtra_fold.json", "routes.json")}
CPU_RECEIPT_SCHEMA = "prelim01.c3_cpu_receipt/1"
CPU_IDENTITY_SCHEMA = "prelim01.c3_cpu_identity/1"
CPU_STEP_FILES = tuple(f"pilot/steps/{s}.py" for s in (
    "s04_predictive", "s05_transition", "s06_semtra", "s07_localization", "s07b_gradcam_diagnostics",
    "s09_review_checks", "s10_review_controls"))
EXTRACT_MANIFEST = "MANIFEST.json"
CHEXMASK_SUBSET = "chexmask_padchest_train.parquet"
# raw per-cell results of the reused pilot 01 steps (s04, s05, s06, s07, s07b, s09, s10)
RAW_RESULT_FILES = ("predictive_metrics.json", "transition_metrics.json", "semtra_metrics.json",
                    "localization_metrics.json", "gradcam_diagnostics.json", "review_checks.json",
                    "review_controls.json")

ADMITTED = "ADMITTED"
UNKNOWN_CELL = "UNKNOWN_CELL"
BAD_FOLD = "BAD_FOLD"
MICROBATCH_RECORD = "MICROBATCH_RECORD_INVALID"
NO_RECEIPT = "NO_COMPLETE_RECEIPT"
IDENTITY_MISMATCH = "IDENTITY_MISMATCH"
RECEIPT_INVALID = "RECEIPT_OR_MEMBERS_INVALID"
FOLD_NOT_ADMITTED = "FOLD_NOT_ADMITTED"
NO_SEAL = "NO_CELL_SEAL"
SEAL_INVALID = "CELL_SEAL_INVALID"
SEAL_STALE = "CELL_SEAL_STALE"
SEAL_PRESENT = "CELL_SEAL_PRESENT"                   # seal_cell/bind_stage never overwrite or extend a sealed cell
STALE_SEAL_PRESENT = "STALE_CELL_SEAL_PRESENT"       # preflight: a seal exists and is not current; it is kept
COHORT_COPY_MISSING = "COHORT_COPY_MISSING"
COHORT_COPY_MISMATCH = "COHORT_COPY_MISMATCH"
CPU_IDENTITY_UNREADABLE = "CPU_IDENTITY_INPUTS_UNREADABLE"
CPU_CONFIG_MISMATCH = "CPU_CONFIG_MISMATCH"
CPU_RECEIPT_MISSING = "CPU_RECEIPT_MISSING"          # CPU outputs exist without a binding receipt
CPU_RECEIPT_INVALID = "CPU_RECEIPT_INVALID"
CPU_RECEIPT_PRESENT = "CPU_RECEIPT_PRESENT"
CPU_UPSTREAM_STALE = "CPU_UPSTREAM_STALE"            # bound to another stage_complete.json (or s05 receipt)
CPU_IDENTITY_STALE = "CPU_IDENTITY_STALE"            # bound to another CPU recipe/input identity
CPU_OUTPUT_MISSING = "CPU_OUTPUT_MISSING"
CPU_OUTPUT_CHANGED = "CPU_OUTPUT_CHANGED"
# preflight states (exit 0)
CPU_FRESH = "CPU_FRESH"                              # no CPU output yet: run every CPU step
CPU_BOUND_REUSE = "CPU_BOUND_REUSE"                  # only outputs bound to the current receipts/identity exist
CELL_SEALED_CURRENT = "CELL_SEALED_CURRENT"          # a current seal: CPU steps are skipped, the seal is kept


class AdmissionError(RuntimeError):
    def __init__(self, code: str, detail: str = "") -> None:
        super().__init__(f"{code}{': ' + detail if detail else ''}")
        self.code = code
        self.detail = detail


class Admission(NamedTuple):
    admitted: bool
    reason: str


def sha256_file(path: str | os.PathLike, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def _sha256_json(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def load_s03():
    """The s03 module itself (loaded from its file, as test_prelim.py loads s00), so admission uses s03's own
    required(), make_identity(), input_identity(), microbatch() and StageStore."""
    spec = importlib.util.spec_from_file_location("prelim_s03_for_admission", S03_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@dataclass
class Context:
    cfg: dict
    s03: Any
    paths: dict
    inputs: dict
    _mb: dict = field(default_factory=dict)

    def microbatch(self, cell: str):
        if cell not in self._mb:
            self._mb[cell] = self.s03.microbatch(self.cfg, cell, self.paths["ckpt"])
        return self._mb[cell]


def build_context(s03_config: str | os.PathLike, s03=None) -> Context:
    """Load the config s03 ran with and s03's input identity (C0 receipt check). Raises AdmissionError."""
    from .common import load_config
    try:
        cfg = load_config(s03_config)
    except (OSError, ValueError) as exc:
        raise AdmissionError("S03_CONFIG_UNREADABLE") from exc
    s03 = s03 or load_s03()
    p = {k: Path(v) for k, v in cfg["paths"].items()}
    try:
        inputs = s03.input_identity(p)
    except (OSError, RuntimeError, ValueError, KeyError) as exc:
        raise AdmissionError("C0_INPUTS_NOT_VERIFIED", "C0 receipt missing or reused inputs differ") from exc
    return Context(cfg, s03, p, inputs)


def cell_dir(ctx: Context, cell: str) -> Path:
    return ctx.paths["artifacts"] / cell


def fold_dirs(ctx: Context, cell: str, fold: int) -> tuple[Path, Path]:
    return cell_dir(ctx, cell) / f"fold{fold}", ctx.paths["ckpt"] / cell / f"fold{fold}"


def admit_fold(ctx: Context, cell: str, fold: int) -> Admission:
    if cell not in CELLS:
        return Admission(False, UNKNOWN_CELL)
    if not isinstance(fold, int) or isinstance(fold, bool) or fold not in FOLDS:
        return Admission(False, BAD_FOLD)
    s03 = ctx.s03
    try:
        mb, accum, choice_sha = ctx.microbatch(cell)
    except (OSError, RuntimeError, ValueError, KeyError):
        return Admission(False, MICROBATCH_RECORD)
    out, ck = fold_dirs(ctx, cell, fold)
    ident = s03.make_identity(ctx.cfg, cell, str(fold), mb, accum, choice_sha, ctx.inputs, None)
    store = s03.StageStore(out, ident)
    if not store.receipt("complete").is_file():
        return Admission(False, NO_RECEIPT)
    try:
        ok = store.done("complete", s03.required("complete", out, ck, cell, False))
    except RuntimeError:
        return Admission(False, IDENTITY_MISMATCH)
    except (OSError, ValueError):
        return Admission(False, RECEIPT_INVALID)
    return Admission(True, ADMITTED) if ok else Admission(False, RECEIPT_INVALID)


def admit_cell(ctx: Context, cell: str, folds=FOLDS) -> dict:
    """Per-fold admission of the requested folds (an explicit inventory, never directory discovery)."""
    res = {}
    for f in folds:
        a = admit_fold(ctx, cell, f)
        rec = {"admitted": a.admitted, "reason": a.reason}
        if a.admitted:
            rec["receipt_sha256"] = sha256_file(fold_dirs(ctx, cell, f)[0] / "stage_complete.json")
        res[f] = rec
    return {"cell": cell, "admitted": all(r["admitted"] for r in res.values()) and bool(res), "folds": res}


# ------------------------------------------------------------------------------------------- cohort copies (N3)
def verify_cohort_copies(ctx: Context, cell: str) -> dict:
    """SHA-256 of each consumed <cell>/cohort table, each equal to the digest the passed C0 receipt records for the
    original (ctx.inputs, verified by s03.input_identity). Raises AdmissionError."""
    got = {}
    for key, name in COHORT_FILES.items():
        q = cell_dir(ctx, cell) / COHORT / name
        if not q.is_file():
            raise AdmissionError(COHORT_COPY_MISSING, key)
        got[key] = sha256_file(q)
        if got[key] != ctx.inputs.get(key):
            raise AdmissionError(COHORT_COPY_MISMATCH, key)
    return got


# --------------------------------------------------------------------------------------- CPU identity (N2)
def cpu_identity(ctx: Context, cell: str) -> dict:
    """The CPU recipe and inputs of a cell's C3 steps beyond the fold receipts. Raises AdmissionError."""
    cd = cell_dir(ctx, cell)
    try:
        raw = (cd / CELL_CONFIG).read_bytes()
        cp = yaml.safe_load(raw)["paths"]
        if (Path(cp["artifacts"]).resolve() != cd.resolve()
                or Path(cp["results"]).resolve() != (cd / RAW_RESULTS).resolve()):
            raise AdmissionError(CPU_CONFIG_MISMATCH, "cell config paths differ from the cell directory")
        code = [*CPU_STEP_FILES, *sorted(p.relative_to(REPO).as_posix() for p in (PILOT / "cxr_pilot").glob("*.py"))]
        return {"schema": CPU_IDENTITY_SCHEMA, "cell": cell,
                "cell_config_sha256": hashlib.sha256(raw).hexdigest(),
                "s03_config_sha256": ctx.cfg["_config_sha256"], "c0_receipt_sha256": ctx.inputs["c0_receipt"],
                "cohort_sha256": {k: ctx.inputs[k] for k in COHORT_FILES},
                "registry_sha256": sha256_file(cp["registry"]),
                "release_train_manifest_sha256": sha256_file(Path(cp["release_json"]).parent / EXTRACT_MANIFEST),
                "chexmask_subset_sha256": sha256_file(Path(cp["cache"]) / CHEXMASK_SUBSET),
                "code_sha256": {f: sha256_file(REPO / f) for f in code}}
    except AdmissionError:
        raise
    except (OSError, ValueError, KeyError, TypeError, yaml.YAMLError) as exc:
        raise AdmissionError(CPU_IDENTITY_UNREADABLE) from exc


def cpu_receipt_path(fold_dir: Path, stage: str) -> Path:
    return fold_dir / f"C3_CPU_{stage}.json"


def stage_outputs(fold_dir: Path, stage: str) -> dict[str, Path]:
    """Every non-directory entry of the stage's fold directory, keyed by its path relative to the fold directory."""
    d = fold_dir / CPU_STAGES[stage]
    if not d.is_dir():
        return {}
    return {q.relative_to(fold_dir).as_posix(): q for q in sorted(d.rglob("*")) if not q.is_dir()}


def _hash_outputs(outs: dict[str, Path], stage: str, fold: int) -> dict[str, str]:
    have = {Path(rel).name for rel in outs if rel.count("/") == 1}
    if any(n not in have for n in CPU_STAGE_REQUIRED[stage]):
        raise AdmissionError(CPU_OUTPUT_MISSING, f"fold {fold} {stage}")
    try:
        return {rel: sha256_file(q) for rel, q in outs.items()}
    except OSError as exc:
        raise AdmissionError(CPU_OUTPUT_CHANGED, f"fold {fold} {stage}") from exc


def verify_cpu_receipt(ctx: Context, cell: str, fold: int, stage: str, upstream_sha: str, ident_sha: str) -> str:
    """Check <cell>/fold<k>/C3_CPU_<stage>.json against the fold's current complete receipt, the current CPU identity
    and the current files of the stage directory; return the receipt's SHA-256. Raises AdmissionError."""
    fd = fold_dirs(ctx, cell, fold)[0]
    rp = cpu_receipt_path(fd, stage)
    where = f"fold {fold} {stage}"
    if not rp.is_file():
        raise AdmissionError(CPU_RECEIPT_MISSING, where)
    try:
        rec = json.loads(rp.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise AdmissionError(CPU_RECEIPT_INVALID, where) from exc
    if (not isinstance(rec, dict) or rec.get("schema") != CPU_RECEIPT_SCHEMA or rec.get("cell") != cell
            or rec.get("fold") != fold or rec.get("stage") != stage):
        raise AdmissionError(CPU_RECEIPT_INVALID, where)
    if rec.get("upstream_complete_receipt_sha256") != upstream_sha:
        raise AdmissionError(CPU_UPSTREAM_STALE, where)
    if stage == "s06":
        s05 = cpu_receipt_path(fd, "s05")
        if not s05.is_file() or rec.get("s05_receipt_sha256") != sha256_file(s05):
            raise AdmissionError(CPU_UPSTREAM_STALE, where)
    if rec.get("cpu_identity_sha256") != ident_sha:
        raise AdmissionError(CPU_IDENTITY_STALE, where)
    if rec.get("outputs_sha256") != _hash_outputs(stage_outputs(fd, stage), stage, fold):
        raise AdmissionError(CPU_OUTPUT_CHANGED, where)
    return sha256_file(rp)


def _write_new(path: Path, obj: dict, exists_code: str) -> None:
    """Create ``path`` with the JSON of ``obj``; an existing file is never replaced (fsync'd temp file, then a hard
    link, which fails when the target exists)."""
    if path.exists():
        raise AdmissionError(exists_code)
    data = (json.dumps(obj, indent=2, sort_keys=True) + "\n").encode("utf-8")
    tmp = path.with_name(f"{path.name}.tmp{os.getpid()}")
    try:
        with open(tmp, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        try:
            os.link(tmp, path)
        except FileExistsError as exc:
            raise AdmissionError(exists_code) from exc
        except OSError:                                   # no hard links on this filesystem: exclusive create
            try:
                with open(path, "xb") as fh:
                    fh.write(data)
                    fh.flush()
                    os.fsync(fh.fileno())
            except FileExistsError as exc:
                raise AdmissionError(exists_code) from exc
    finally:
        tmp.unlink(missing_ok=True)


def _admitted_with_cohort(ctx: Context, cell: str, folds) -> dict:
    adm = check_cell(ctx, cell, folds, need_seal=False)
    if not adm["admitted"]:
        raise AdmissionError(adm["reason"])
    return adm


def preflight(ctx: Context, cell: str) -> str:
    """Before any CPU step of a per-cell run: every fold admitted, the cohort copies C0-bound, no stale seal and no
    existing CPU output or receipt that is not bound to the current fold receipt and CPU identity. Returns
    CPU_FRESH, CPU_BOUND_REUSE or CELL_SEALED_CURRENT; raises AdmissionError (nothing is changed)."""
    adm = _admitted_with_cohort(ctx, cell, FOLDS)
    if (cell_dir(ctx, cell) / SEAL).exists():
        res = check_cell(ctx, cell, FOLDS, need_seal=True)
        if res["admitted"]:
            return CELL_SEALED_CURRENT
        raise AdmissionError(STALE_SEAL_PRESENT, res.get("detail") or res["reason"])
    ident_sha = _sha256_json(cpu_identity(ctx, cell))
    found = False
    for f in FOLDS:
        fd = fold_dirs(ctx, cell, f)[0]
        for stage in CPU_STAGES:
            if stage_outputs(fd, stage) or cpu_receipt_path(fd, stage).exists():
                found = True
                verify_cpu_receipt(ctx, cell, f, stage, adm["folds"][f]["receipt_sha256"], ident_sha)
    return CPU_BOUND_REUSE if found else CPU_FRESH


def bind_stage(ctx: Context, cell: str, stage: str, folds=FOLDS) -> dict:
    """After ``stage`` (s05 or s06) exited 0 for the cell: write each fold's create-only CPU receipt binding the fold's
    current complete receipt, the CPU identity and every file of the stage directory. An existing receipt must verify
    and is left as it is. Returns {fold: receipt sha256}. Raises AdmissionError."""
    if stage not in CPU_STAGES:
        raise AdmissionError("BAD_CPU_STAGE")
    adm = _admitted_with_cohort(ctx, cell, folds)
    if (cell_dir(ctx, cell) / SEAL).exists():
        raise AdmissionError(SEAL_PRESENT)
    ident = cpu_identity(ctx, cell)
    ident_sha = _sha256_json(ident)
    done = {}
    for f in folds:
        fd = fold_dirs(ctx, cell, f)[0]
        up = adm["folds"][f]["receipt_sha256"]
        rp = cpu_receipt_path(fd, stage)
        if rp.exists():
            done[f] = verify_cpu_receipt(ctx, cell, f, stage, up, ident_sha)
            continue
        rec = {"schema": CPU_RECEIPT_SCHEMA, "cell": cell, "fold": f, "stage": stage,
               "upstream_complete_receipt_sha256": up, "cpu_identity_sha256": ident_sha, "cpu_identity": ident,
               "outputs_sha256": _hash_outputs(stage_outputs(fd, stage), stage, f)}
        if stage == "s06":
            rec["s05_receipt_sha256"] = verify_cpu_receipt(ctx, cell, f, "s05", up, ident_sha)
        _write_new(rp, rec, CPU_RECEIPT_PRESENT)
        done[f] = sha256_file(rp)
    return done


def _seal_payload(ctx: Context, cell: str, adm: dict) -> dict:
    cd = cell_dir(ctx, cell)
    ident = cpu_identity(ctx, cell)
    ident_sha = _sha256_json(ident)
    cohort = verify_cohort_copies(ctx, cell)
    receipts, fold_files, raw = {}, {}, {}
    for f in adm["folds"]:
        for stage in CPU_STAGES:
            receipts[f"fold{f}/{cpu_receipt_path(Path(), stage).name}"] = verify_cpu_receipt(
                ctx, cell, f, stage, adm["folds"][f]["receipt_sha256"], ident_sha)
        for rel in FOLD_CPU_FILES:
            p = cd / f"fold{f}" / rel
            if not p.is_file():
                raise AdmissionError("CPU_OUTPUT_MISSING", f"fold {f} {rel}")
            fold_files[f"fold{f}/{rel}"] = sha256_file(p)
    for name in RAW_RESULT_FILES:
        p = cd / RAW_RESULTS / name
        if not p.is_file():
            raise AdmissionError("RAW_RESULT_MISSING", name)
        raw[name] = sha256_file(p)
    return {"schema": SEAL_SCHEMA, "cell": cell, "folds": sorted(adm["folds"]),
            "fold_receipts_sha256": {str(f): r["receipt_sha256"] for f, r in adm["folds"].items()},
            "cpu_identity": ident, "cpu_identity_sha256": ident_sha, "cohort_copies_sha256": cohort,
            "cpu_receipts_sha256": receipts, "fold_cpu_outputs_sha256": fold_files, "raw_results_sha256": raw}


def seal_cell(ctx: Context, cell: str, folds=FOLDS) -> dict:
    """Write <cell>/C3_CELL_SEAL.json after the cell's CPU steps (create-only: an existing seal, stale or not, is never
    overwritten); every requested fold must be admitted and every CPU stage receipt current."""
    path = cell_dir(ctx, cell) / SEAL
    if path.exists():
        raise AdmissionError(SEAL_PRESENT)
    adm = _admitted_with_cohort(ctx, cell, folds)
    seal = _seal_payload(ctx, cell, adm)
    _write_new(path, seal, SEAL_PRESENT)
    return seal


def check_cell(ctx: Context, cell: str, folds=FOLDS, need_seal: bool = True) -> dict:
    """Admission of one requested cell (s12, s13, s15, wrapper): every fold admitted, the consumed cohort copies equal
    to the C0-bound digests and (by default) a current seal."""
    adm = admit_cell(ctx, cell, folds)
    if not adm["admitted"]:
        adm["reason"] = FOLD_NOT_ADMITTED
        return adm
    try:
        adm["cohort_copies_sha256"] = verify_cohort_copies(ctx, cell)
    except AdmissionError as exc:
        return {**adm, "admitted": False, "reason": exc.code, "detail": exc.detail}
    if not need_seal:
        adm["reason"] = ADMITTED
        return adm
    path = cell_dir(ctx, cell) / SEAL
    if not path.is_file():
        return {**adm, "admitted": False, "reason": NO_SEAL}
    try:
        seal = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {**adm, "admitted": False, "reason": SEAL_INVALID}
    if not isinstance(seal, dict) or seal.get("schema") != SEAL_SCHEMA or seal.get("cell") != cell:
        return {**adm, "admitted": False, "reason": SEAL_INVALID}
    try:
        now = _seal_payload(ctx, cell, adm)
    except AdmissionError as exc:
        return {**adm, "admitted": False, "reason": SEAL_STALE, "detail": exc.code}
    if any(seal.get(k) != now[k] for k in now):
        return {**adm, "admitted": False, "reason": SEAL_STALE}
    adm["reason"] = ADMITTED
    return adm


def require_cells(ctx: Context, cells, need_seal: bool = True) -> dict:
    """check_cell for every requested cell; raises AdmissionError naming the codes when any is not admitted."""
    if not cells or len(set(cells)) != len(cells) or any(c not in CELLS for c in cells):
        raise AdmissionError("BAD_CELL_SCOPE")
    res = {c: check_cell(ctx, c, FOLDS, need_seal) for c in cells}
    bad = {c: r["reason"] for c, r in res.items() if not r["admitted"]}
    if bad:
        err = AdmissionError("CELLS_NOT_ADMITTED", json.dumps(bad, sort_keys=True))
        err.inventory = res
        raise err
    return res


def main(argv: list[str] | None = None) -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=("admit", "preflight", "bind", "seal", "check"))
    ap.add_argument("--s03-config", required=True)
    ap.add_argument("--cell", required=True, choices=CELLS)
    ap.add_argument("--stage", choices=tuple(CPU_STAGES), help="bind only: the CPU stage that has just run")
    a = ap.parse_args(argv)
    if (a.action == "bind") != (a.stage is not None):
        ap.error("--stage is required with bind and only with bind")
    try:
        ctx = build_context(a.s03_config)
        if a.action == "preflight":
            print(preflight(ctx, a.cell))                # the state is the only stdout line
            return 0
        if a.action == "bind":
            bind_stage(ctx, a.cell, a.stage)
            print(f"{a.cell}: {a.stage} outputs bound", file=sys.stderr)
            return 0
        if a.action == "seal":
            seal_cell(ctx, a.cell)
            print(f"{a.cell}: sealed")
            return 0
        res = check_cell(ctx, a.cell, FOLDS, need_seal=a.action == "check")
    except AdmissionError as exc:
        print(f"ERROR {exc.code} {type(exc).__name__}{' ' + exc.detail if exc.detail else ''}", file=sys.stderr)
        return 2
    for f, r in res["folds"].items():
        print(f"{a.cell} fold {f}: {r['reason']}")
    if not res["admitted"]:
        print(f"ERROR {res.get('reason', FOLD_NOT_ADMITTED)} {a.cell}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
