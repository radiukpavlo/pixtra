"""The pre-first-fit admission of the A.8 figure-selection record (design plan A.8 "once, before the first fit (the
smoke fit included)"; review R-M1a) and the fit start records that bind it into every fit's run provenance.

* **Admission witness** ``<artifacts>/sealing/FIGURE_ADMISSION.json`` (``admit``, run once by
  ``isic/steps/figure_admission.py`` after the train cache and the label-free validation audit, BEFORE any fit step):
  it refuses unless NO trace of a fit-step run exists (the smoke and study trees of ``<artifacts>`` and ``<ckpt>``, a
  memory-probe choice or log, a fit start record); it validates the actual record (:mod:`isic2017.figures`, against
  the verified train Part 2 / Part 3 bytes and the verified train cache index), copies its bytes exclusively to
  ``FIGURE_SELECTION_RECORD.admitted.json`` and then writes the witness exclusively (never replaced, never backdated)
  with the current UTC time in microseconds, the record's SHA-256, the source identities, the train cache receipt and
  the list of the fit-trace paths found absent. The witness time is the clock at admission; nothing in it is
  self-declared by the producer.
* **Fit start records** ``<artifacts>/sealing/fit_starts/<utc>_<kind>_<cell>_<fit>_<pid>.json`` (``write_start``,
  by the reviewed wrapper ``isic/steps/fit_start.py`` through which every Slurm fit job runs ``steps/fit.py``): before
  each memory probe, smoke fit and study fit (and each requeued rerun) the wrapper verifies the witness and the
  admitted record bytes and writes one exclusive start record binding the witness's and the record's SHA-256, later
  than the witness. ``fit.py`` and ``train.py`` are unchanged (their bytes are in every fit identity).
* **Validation-pass check** (``check_starts``): every start record binds the current witness and is later than it;
  at least one smoke start exists and each of the 24 seed-1 study fits has a start record. The validation pass binds
  the witness, the admitted record and the seed-1, smoke and memory-probe start records into the freeze receipt; the
  start records of seeds 2 and 3 (PI FINAL 20261119-1526) are returned apart and go only into the freeze receipt's
  sensitivity block. Every start record names its seed (1 for the memory probe and the smoke fit).

Exploratory, not pre-registered.
"""
from __future__ import annotations

import datetime as _dt
import json
import os
from pathlib import Path
from typing import Any

import pandas as pd

from . import cache as C
from . import figures as FG
from .common import code_sha256, file_sha256
from .sealing import SealStop, exclusive_write_bytes, exclusive_write_json


def seal_dir(cfg: dict) -> Path:
    """``<artifacts>/sealing`` (the folder of the opening records), resolved here from the config."""
    return Path(cfg["paths"]["artifacts"]) / "sealing"

WITNESS_SCHEMA = "isic2017.figure_admission/1"
START_SCHEMA = "isic2017.fit_start/1"
WITNESS_NAME = "FIGURE_ADMISSION.json"
RECORD_NAME = "FIGURE_SELECTION_RECORD.admitted.json"
STARTS = "fit_starts"
KINDS = ("memprobe", "smoke", "study")
US_FORMAT = "%Y-%m-%dT%H:%M:%S.%fZ"
LABEL = "exploratory, not pre-registered"
CODE_FILES = ["isic/isic2017/fit_admission.py", "isic/isic2017/figures.py", "isic/steps/figure_admission.py",
              "isic/steps/fit_start.py"]
SLURM_VARS = ("SLURM_JOB_ID", "SLURM_ARRAY_JOB_ID", "SLURM_ARRAY_TASK_ID", "SLURM_RESTART_COUNT",
              "CUDA_VISIBLE_DEVICES", "ISIC_PACK_SLOT")
SEEDS = (1, 2, 3)                # PI FINAL 20261119-1526 decision 2; seed 1 is the primary run


class AdmissionStop(RuntimeError):
    """The figure record is not admitted (late, invalid, missing) or a fit start would not be bound to it."""


def utc_us() -> str:
    return _dt.datetime.now(_dt.UTC).strftime(US_FORMAT)


def parse_us(s: Any) -> _dt.datetime:
    try:
        return _dt.datetime.strptime(str(s), US_FORMAT).replace(tzinfo=_dt.UTC)
    except ValueError:
        raise AdmissionStop(f"not a UTC time YYYY-MM-DDTHH:MM:SS.ffffffZ: {s!r}") from None


def fit_traces(cfg: dict) -> tuple[list[str], list[str]]:
    """(the paths checked, those that exist): any of them shows that a fit step (memory probe, smoke or study fit)
    has run or started."""
    art, ck = Path(cfg["paths"]["artifacts"]), Path(cfg["paths"]["ckpt"])
    checked = [art / "smoke", ck / "smoke", *(art / c for c in C.CELLS), *(ck / c for c in C.CELLS),
               ck / "memprobe.log", seal_dir(cfg) / STARTS]
    found = [p for p in checked if p.exists()]
    found += sorted(ck.glob("microbatch_choice_*.json")) if ck.is_dir() else []
    return [str(p) for p in checked] + [str(ck / "microbatch_choice_*.json")], [str(p) for p in found]


def _train_diagnosis(cfg: dict) -> tuple[dict[str, str], str]:
    cache = Path(cfg["paths"]["cache"])
    ident = C.verify_cache(cache, "train")
    idx = pd.read_parquet(cache / "train_index.parquet")
    return dict(zip(idx["image_id"].astype(str), idx["diagnosis"].astype(str), strict=True)), ident["receipt_sha256"]


def check_record(cfg: dict, record_path: str | Path | None) -> tuple[bytes, dict, dict, str]:
    """The full validation of the record against the verified train sources and train cache index. Returns (raw
    bytes, record, summary, train cache receipt SHA-256). Raises FG.FigureRecordError."""
    diag, train_receipt = _train_diagnosis(cfg)
    sources = FG.load_train_sources(cfg, cfg["paths"]["raw"])
    raw, rec, summary = FG.check_record(record_path, cfg["analysis"]["figures"], sources, diag)
    return raw, rec, summary, train_receipt


def admit(cfg: dict, record_path: str | Path) -> dict:
    """Validates the record and writes the admission witness, BEFORE any fit step (module docstring)."""
    sd = seal_dir(cfg)
    if (sd / WITNESS_NAME).exists() or (sd / RECORD_NAME).exists():
        raise AdmissionStop(f"{WITNESS_NAME} exists: the figure record is admitted once and never replaced")
    checked, found = fit_traces(cfg)
    if found:
        raise AdmissionStop(f"a fit step has already run or started ({', '.join(Path(f).name for f in found)}): the "
                            "A.8 record must be admitted before the first fit (the smoke fit and the memory probe "
                            "included); a later admission is refused and a record is never backdated")
    try:
        raw, rec, summary, train_receipt = check_record(cfg, record_path)
    except FG.FigureRecordError as exc:
        raise AdmissionStop(f"the figure-selection record is not admitted: {exc}") from None
    now = utc_us()
    if FG.parse_utc(rec["created_utc"]) > parse_us(now):
        raise AdmissionStop(f"the record's created_utc {rec['created_utc']} is later than the admission ({now})")
    _, checked_again = fit_traces(cfg)
    if checked_again:
        raise AdmissionStop("a fit step started during the admission; nothing is admitted")
    copy = sd / RECORD_NAME
    exclusive_write_bytes(copy, raw)
    record_sha = file_sha256(copy)
    body = {"schema": WITNESS_SCHEMA, "utc": now, "run_id": cfg["run_id"], "config_sha256": cfg["_config_sha256"],
            "figure_record_sha256": record_sha, "figure_record": str(copy), "figure_record_schema": rec["schema"],
            "figure_record_created_utc": rec["created_utc"], "sources": rec["sources"], "strata": summary,
            "train_cache_receipt_sha256": train_receipt, "fit_traces_checked": checked, "fit_traces_found": [],
            "code_sha256": code_sha256(CODE_FILES),
            "rule": "admitted before any fit-step run (memory probe, smoke fit, study fits); never backdated",
            "label": LABEL}
    sha = exclusive_write_json(sd / WITNESS_NAME, body)
    return {"witness_sha256": sha, "witness": str(sd / WITNESS_NAME), "figure_record_sha256": record_sha,
            "utc": now, "strata": summary}


def verify_witness(cfg: dict) -> dict:
    """The witness exists, has its schema, binds the current config, and the admitted record copy re-hashes to it.
    Returns its SHA-256, time and the record's SHA-256 and path. Raises AdmissionStop."""
    sd = seal_dir(cfg)
    f = sd / WITNESS_NAME
    if not f.is_file():
        raise AdmissionStop(f"{WITNESS_NAME} is missing: admit the A.8 figure-selection record "
                            "(isic/steps/figure_admission.py) before any fit step, the smoke fit included")
    raw = f.read_bytes()
    try:
        w = json.loads(raw)
    except ValueError:
        raise AdmissionStop(f"{WITNESS_NAME} is not valid JSON") from None
    if w.get("schema") != WITNESS_SCHEMA or w.get("figure_record_schema") != FG.SCHEMA:
        raise AdmissionStop(f"{WITNESS_NAME} has another schema")
    if w.get("config_sha256") != cfg["_config_sha256"]:
        raise AdmissionStop(f"{WITNESS_NAME} binds another config")
    copy = sd / RECORD_NAME
    if not copy.is_file() or file_sha256(copy) != w.get("figure_record_sha256"):
        raise AdmissionStop(f"{RECORD_NAME} differs from the admission witness")
    parse_us(w.get("utc"))
    return {"witness_sha256": file_sha256(f), "witness": str(f), "utc": w["utc"],
            "figure_record_sha256": w["figure_record_sha256"], "figure_record": str(copy), "body": w}


def write_start(cfg: dict, witness: dict, kind: str, cell: str, fit: str | None, argv: list[str],
                seed: int = 1) -> tuple[Path, str]:
    """One exclusive fit start record, later than the witness and binding it (module docstring)."""
    if kind not in KINDS:
        raise AdmissionStop(f"unknown fit kind {kind!r}")
    if seed not in SEEDS or (kind != "study" and seed != 1):
        raise AdmissionStop(f"seed {seed!r} is not admitted for a {kind} start (seeds {list(SEEDS)}; probe and smoke: 1)")
    now = utc_us()
    if parse_us(now) <= parse_us(witness["utc"]):
        raise AdmissionStop(f"the clock ({now}) is not later than the admission witness ({witness['utc']})")
    stamp = now.replace("-", "").replace(":", "").replace(".", "")
    tag = "" if seed == 1 else f"_seed{seed}"
    path = seal_dir(cfg) / STARTS / f"{stamp}_{kind}_{cell}_{fit or 'none'}{tag}_{os.getpid()}.json"
    body = {"schema": START_SCHEMA, "utc": now, "kind": kind, "cell": cell, "fit": fit, "seed": seed,
            "argv": list(argv),
            "witness_sha256": witness["witness_sha256"], "figure_record_sha256": witness["figure_record_sha256"],
            "slurm": {k: os.environ.get(k) for k in SLURM_VARS}, "label": LABEL}
    try:
        return path, exclusive_write_json(path, body)
    except SealStop as exc:
        raise AdmissionStop(str(exc)) from None


def check_starts(cfg: dict, witness: dict, study_keys: set[str]) -> dict:
    """Every fit start record binds this witness and its record and is later than the witness; at least one smoke
    start exists; every study fit key (``cell/fit``, seed 1) has a start record. Returns the summary, the files bound
    (seed 1, smoke, memory probe) and, apart, the start records of seeds 2-3 (``sensitivity_files``) and their keys
    (``sensitivity_started``: ``seed<n>`` -> ``cell/fit``), which never enter the primary bound set."""
    d = seal_dir(cfg) / STARTS
    files = sorted(d.glob("*.json")) if d.is_dir() else []
    w_time = parse_us(witness["utc"])
    smoke, covered, bound, first = 0, set(), {}, None
    sens_files: dict[str, str] = {}
    sens_started: dict[str, list[str]] = {f"seed{s}": [] for s in SEEDS[1:]}
    for f in files:
        try:
            r = json.loads(f.read_bytes())
        except ValueError:
            raise AdmissionStop(f"{f.name} is not valid JSON") from None
        if r.get("schema") != START_SCHEMA or r.get("kind") not in KINDS:
            raise AdmissionStop(f"{f.name}: not a fit start record")
        seed = r.get("seed")
        if type(seed) is not int or seed not in SEEDS or (r["kind"] != "study" and seed != 1):
            raise AdmissionStop(f"{f.name}: no admitted seed ({seed!r})")
        if (r.get("witness_sha256") != witness["witness_sha256"]
                or r.get("figure_record_sha256") != witness["figure_record_sha256"]):
            raise AdmissionStop(f"{f.name}: the fit started under another figure admission")
        t = parse_us(r.get("utc"))
        if t <= w_time:
            raise AdmissionStop(f"{f.name}: a fit started ({r['utc']}) before the figure admission ({witness['utc']})")
        if seed != 1:                                     # a sensitivity start: reported apart, never bound
            sens_files[str(f)] = file_sha256(f)
            sens_started[f"seed{seed}"].append(f"{r.get('cell')}/{r.get('fit')}")
            continue
        first = t if first is None or t < first else first
        smoke += r["kind"] == "smoke"
        if r["kind"] == "study":
            covered.add(f"{r.get('cell')}/{r.get('fit')}")
        bound[str(f)] = file_sha256(f)
    if not smoke:
        raise AdmissionStop("no smoke-fit start record: the smoke fit must run through the reviewed wrapper after the "
                            "figure admission")
    missing = sorted(set(study_keys) - covered)
    if missing:
        raise AdmissionStop(f"study fits without a start record bound to the figure admission: {missing[:6]}")
    return {"n_start_records": len(files) - len(sens_files), "n_smoke_starts": smoke,
            "n_study_fits_covered": len(set(study_keys)), "first_start_utc": first.strftime(US_FORMAT),
            "witness_utc": witness["utc"], "bound_files": bound, "sensitivity_files": sens_files,
            "sensitivity_started": {k: sorted(set(v)) for k, v in sens_started.items()}}
