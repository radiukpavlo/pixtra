"""Release-folder verifier (integrator rulings X1/X2, 134220Z).

A release folder holds copies of allowlisted aggregate JSON files at their run-root paths, plus ``RELEASE.json``::

    {"schema": "results_pipeline.release/1",
     "study": "cxr_prelim" | "isic2017",
     "point": "c3agg" | "c5_primary" | "c5_ensemble" | "ops" | "prelim_inputs"  (CXR)  |  "test_opening"  (ISIC),
     "seed": null (CXR) | 1 (ISIC: the seed-1 test opening, carrying seeds 2-3; PI FINAL 1642 B),
     "synthetic": false,
     "created_utc": "2026-11-21T10:00:00Z",
     "release_rule": "<the rule and file that allows the read>",
     "pass_note": "requests/<YYYYMMDD-HHMMSSZ>_<name>.md (sha256 <64 hex>)",   # Claude main's pass note
     "files": [{"path": "results/factorial.json", "bytes": 1234, "sha256": "<64 hex>"}, ...]}

Everything is refused unless it verifies: an unknown or non-JSON path (the never-list: ``*.npy``, ``*.npz``,
``*.parquet``, ``*.csv``, logs and every per-image file fail the allowlist), a file not listed, a symbolic link or
junction, a size or hash mismatch, a contract failure, a synthetic file in a real release, a missing file the point
requires, or a broken binding. ISIC: a STARTED record without COMPLETED; ``results_sha256`` or ``started_sha256``
not equal to the copied bytes; train-analysis outputs not exactly the four cells plus factorial.json, or not equal to
their receipt; any producer-written hash among the copied files that differs (the train-analysis receipt, figure
selection record and validation cache receipt named by VALIDATION_PASS_STARTED; the test cache receipt named by
TEST_RESULTS and TEST_OPENING_COMPLETED; the train cache receipt named by the cross-split audit; the freeze receipt
and analysis decisions on both STARTED records). CXR: a C5 receipt whose mode is not its file name's, whose frozen
rulebook hashes or result file list do not match, a certification or ensemble file not equal to the hash its C5
receipt names, an ensemble file naming another primary certification, or a certification that names another
allocation receipt or frozen rulebook than the copied one (review 20261119-140755Z H1, H2). The CXR ``ops`` point
holds exactly OPS_SUMMARY.json; the CXR ``prelim_inputs`` point holds exactly cohort_summary.json, C0_RECEIPT.json
and prelim01.yaml (the one YAML file, safe-loaded), and its C0 receipt must say passed and bind the other two by hash
(integrator 171742Z, 172311Z, 173526Z, 173654Z).
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from . import additions as AD
from . import contracts as K
from .common import (
    CELLS,
    CXR,
    ISIC,
    STUDIES,
    RefuseError,
    parse_json_bytes,
    resolve,
    sha256_bytes,
)

SCHEMA = "results_pipeline.release/1"
MANIFEST = "RELEASE.json"
MANIFEST_KEYS = {"schema", "study", "point", "seed", "synthetic", "created_utc", "release_rule", "pass_note", "files"}
# + the PI FINAL 1655 addition points (additions.py; integrator ruling 151100Z Q1)
POINTS = {CXR: ("c3agg", "c5_primary", "c5_ensemble", "ops", "prelim_inputs", *AD.POINTS[CXR]),
          ISIC: ("test_opening", *AD.POINTS[ISIC])}
# integrator 171742Z / 172311Z (`ops`) and 173526Z / 173654Z (`prelim_inputs`): points whose files are exactly their
# required files; the three prelim-input files are refused in every other point
OPS_FILE = "OPS_SUMMARY.json"
COHORT_SUMMARY, C0_RECEIPT, PRELIM_CONFIG = "cohort_summary.json", "C0_RECEIPT.json", "prelim01.yaml"
PRELIM_FILES = (COHORT_SUMMARY, C0_RECEIPT, PRELIM_CONFIG)
REQUIRED = {
    "ops": (OPS_FILE,),
    "prelim_inputs": PRELIM_FILES,
    # PI FINAL 0736 decision 4: the per-cell s09 reported copy carries the eligible-only block (eligible_cxr.py)
    "c3agg": ("results/factorial.json", "results/grid_vs_gradcam.json",
              *(f"results/{c}/review_checks.json" for c in CELLS)),
    "c5_primary": ("vsel/inference/INFERENCE_RECEIPT.json", "vsel/allocation_receipt.json"),
    "c5_ensemble": ("vsel/inference/ENSEMBLE_RECEIPT.json",),
    "test_opening": ("results/test_opening/TEST_RESULTS.json",
                     "artifacts/sealing/TEST_OPENING_STARTED.json", "artifacts/sealing/TEST_OPENING_COMPLETED.json",
                     "results/validation_pass/VALIDATION_PASS_RESULTS.json",
                     "artifacts/sealing/VALIDATION_PASS_STARTED.json",
                     "artifacts/sealing/VALIDATION_PASS_COMPLETED.json",
                     "results/train_analysis/ANALYZE_TRAIN_RECEIPT.json"),
}
EXACT_POINTS = ("ops", "prelim_inputs")
_SAFE = re.compile(r"[A-Za-z0-9_.-]+(/[A-Za-z0-9_.-]+)*")
_HEX = re.compile(r"[0-9a-f]{64}")


@dataclass(frozen=True)
class FileRec:
    relpath: str
    kind: str
    groups: dict[str, str]
    sha256: str
    data: Any


@dataclass
class Release:
    root: Path
    study: str
    point: str
    seed: int | None
    synthetic: bool
    manifest_sha256: str
    files: dict[str, FileRec] = field(default_factory=dict)


def _refuse(root: Path, msg: str) -> RefuseError:
    return RefuseError(f"release {root.name}: {msg}")


def _is_link(p: Path) -> bool:
    return p.is_symlink() or os.path.isjunction(p)


def _clean(relpath: Any) -> bool:
    return (isinstance(relpath, str) and _SAFE.fullmatch(relpath) is not None
            and all(part not in (".", "..") for part in relpath.split("/")) and relpath.endswith(".json"))


def _parse_yaml(data: bytes) -> Any:
    """The prelim config (prelim01.yaml): UTF-8, safe loader only (no Python objects), one document. PyYAML is a
    pinned project dependency (pyproject.toml, uv.lock)."""
    try:
        return yaml.safe_load(data.decode("utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError(str(exc).splitlines()[0]) from None


_SYNTH_TEXT_KEYS = ("label", "scope", "source")


def _flag_synthetic(doc: Any) -> bool:
    """A ``"synthetic": true`` flag, or "synthetic" in any case inside a label, scope or source text, at any depth
    (review M4)."""
    if isinstance(doc, dict):
        if doc.get("synthetic") is True:
            return True
        if any(isinstance(doc.get(k), str) and "synthetic" in doc[k].lower() for k in _SYNTH_TEXT_KEYS):
            return True
        return any(_flag_synthetic(v) for v in doc.values())
    if isinstance(doc, list):
        return any(_flag_synthetic(v) for v in doc)
    return False


def load_release(root: str | os.PathLike, *, allow_synthetic: bool = False) -> Release:
    root = Path(root)
    if _is_link(root) or not root.is_dir():
        raise RefuseError(f"release {root}: not a plain directory")
    mpath = root / MANIFEST
    if _is_link(mpath) or not mpath.is_file():
        raise _refuse(root, f"no {MANIFEST}")
    mbytes = mpath.read_bytes()
    try:
        man = parse_json_bytes(mbytes, allow_nan=False)
    except (UnicodeDecodeError, ValueError) as exc:
        raise _refuse(root, f"{MANIFEST} is not valid JSON ({exc})") from None
    if not isinstance(man, dict) or set(man) != MANIFEST_KEYS:
        raise _refuse(root, f"{MANIFEST} keys must be exactly {sorted(MANIFEST_KEYS)}")
    if man["schema"] != SCHEMA:
        raise _refuse(root, f"schema {man['schema']!r} != {SCHEMA!r}")
    study, point, seed, synthetic = man["study"], man["point"], man["seed"], man["synthetic"]
    if study not in STUDIES:
        raise _refuse(root, f"unknown study {study!r}")
    if point not in POINTS[study]:
        raise _refuse(root, f"point {point!r} is not a release point of {study}")
    if study == CXR and seed is not None:
        raise _refuse(root, "a CXR release has no seed")
    if study == ISIC and (not isinstance(seed, int) or isinstance(seed, bool) or seed != 1):
        # PI FINAL 20261119-1642 B: seeds 2-3 arrive INSIDE the single seed-1 openings, so the one ISIC release is the
        # seed-1 test opening and carries the seed 2-3 sensitivity files with it
        raise _refuse(root, "an ISIC release is the seed-1 test opening (seed 1); seeds 2-3 travel inside it")
    if not isinstance(synthetic, bool):
        raise _refuse(root, "synthetic must be true or false")
    if synthetic and not allow_synthetic:
        raise _refuse(root, "a synthetic release is refused outside tests (allow_synthetic)")
    for key in ("created_utc", "release_rule", "pass_note"):
        if not isinstance(man[key], str) or not man[key].strip():
            raise _refuse(root, f"{key} must be a non-empty string")
    if not isinstance(man["files"], list) or not man["files"]:
        raise _refuse(root, "files must be a non-empty list")

    rel = Release(root, study, point, seed, synthetic, sha256_bytes(mbytes))
    listed: dict[str, dict] = {}
    folded: set[str] = set()
    for ent in man["files"]:
        if not isinstance(ent, dict) or set(ent) != {"path", "bytes", "sha256"}:
            raise _refuse(root, "each files entry has exactly path, bytes and sha256")
        rp = ent["path"]
        yaml_ok = study == CXR and point == "prelim_inputs" and rp == PRELIM_CONFIG     # the one YAML file
        if not (_clean(rp) or AD.is_figure_file(study, point, rp) or yaml_ok):  # ruling Q3: the two case-figure files
            raise _refuse(root, f"path {rp!r} is not a clean relative .json path")
        if study == CXR and point in EXACT_POINTS and rp not in REQUIRED[point]:
            raise _refuse(root, f"path {rp!r} is not on the {study} {point} allowlist ({list(REQUIRED[point])})")
        if study == CXR and rp in PRELIM_FILES and point != "prelim_inputs":
            raise _refuse(root, f"path {rp!r} belongs only to the {study} prelim_inputs point")
        # case-insensitive file systems (Windows) would read one file under two names (review L2)
        if rp.lower() in folded or rp.lower() == MANIFEST.lower():
            raise _refuse(root, f"path {rp!r} listed twice (ignoring case) or reserved")
        folded.add(rp.lower())
        if not isinstance(ent["sha256"], str) or not _HEX.fullmatch(ent["sha256"]):
            raise _refuse(root, f"{rp}: sha256 must be 64 lowercase hex characters")
        if not isinstance(ent["bytes"], int) or isinstance(ent["bytes"], bool) or ent["bytes"] < 0:
            raise _refuse(root, f"{rp}: bytes must be a non-negative integer")
        if AD.is_addition(study, point):
            if not AD.path_allowed(study, point, rp):
                raise _refuse(root, f"path {rp!r} is not on the {study} {point} allowlist")
        elif K.kind_of(study, rp) is None:
            raise _refuse(root, f"path {rp!r} is not on the {study} allowlist")
        listed[rp] = ent
    # PI FINAL 0938 (Claude main 151043Z section 2): the cut-off binds EVERY results release, the four existing
    # points included; only a NOT_RUN declaration (which reports a miss) is exempt
    if not AD.is_declaration_release(study, point, set(listed)):
        problem = AD.cutoff_problem(man["created_utc"], man["pass_note"])
        if problem:
            raise _refuse(root, problem)
    # integrator 182207Z: new_fits cites FINAL 1655 item 3 (the plan sha256 and both row commits) in release_rule,
    # checked from the manifest before any listed file is read
    problem = AD.release_rule_problem(study, point, man["release_rule"], set(listed))
    if problem:
        raise _refuse(root, problem)

    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        d = Path(dirpath)
        for name in [*dirnames, *filenames]:
            p = d / name
            if _is_link(p):
                raise _refuse(root, f"link or junction {p.relative_to(root).as_posix()}")
        for name in filenames:
            rp = (d / name).relative_to(root).as_posix()
            if rp != MANIFEST and rp not in listed:
                raise _refuse(root, f"file {rp!r} is present but not listed")

    for rp, ent in sorted(listed.items()):
        p = root / rp
        if not p.is_file():
            raise _refuse(root, f"listed file {rp!r} is missing")
        data = p.read_bytes()
        if len(data) != ent["bytes"] or sha256_bytes(data) != ent["sha256"]:
            raise _refuse(root, f"{rp}: size or SHA-256 differs from {MANIFEST}")
        if AD.is_figure_file(study, point, rp):                 # never decoded or rendered; bound by its hash only
            rel.files[rp] = FileRec(rp, f"{study}.{point}.figure", {}, ent["sha256"], None)
            continue
        try:
            doc = _parse_yaml(data) if rp.endswith(".yaml") else parse_json_bytes(data)
        except (UnicodeDecodeError, ValueError) as exc:
            raise _refuse(root, f"{rp}: not valid {'YAML' if rp.endswith('.yaml') else 'JSON'} ({exc})") from None
        if _flag_synthetic(doc) and not synthetic:
            raise _refuse(root, f"{rp}: a synthetic file in a release marked synthetic false")
        if AD.is_addition(study, point):
            rel.files[rp] = FileRec(rp, f"{study}.{point}", {}, ent["sha256"], doc)
            continue
        kind, groups = K.kind_of(study, rp)  # type: ignore[misc]
        problems = K.check(kind, groups, doc, study)
        if problems:
            raise _refuse(root, f"{rp} ({kind.name}): " + "; ".join(problems))
        rel.files[rp] = FileRec(rp, kind.name, groups, ent["sha256"], doc)

    if AD.is_addition(study, point):
        try:
            AD.check_release(study, point, {rp: (f.sha256, f.data) for rp, f in rel.files.items()},
                             release_rule=man["release_rule"])
        except RefuseError as exc:
            raise _refuse(root, str(exc)) from None
        return rel
    missing = [rp for rp in REQUIRED[point] if rp not in rel.files]
    if missing:
        raise _refuse(root, f"point {point} requires {missing}")
    try:
        check_bindings(study, rel.files)
    except RefuseError as exc:
        raise _refuse(root, str(exc)) from None
    return rel


# ------------------------------------------------------------------------------------------------ bindings
def check_bindings(study: str, files: dict[str, FileRec]) -> None:
    """Hash bindings among the files present (run per release and again on the union of a study's releases)."""
    (_isic_bindings if study == ISIC else _cxr_bindings)(files)


def _isic_bindings(files: dict[str, FileRec]) -> None:
    for name, res in (("TEST_OPENING", "results/test_opening/TEST_RESULTS.json"),
                      ("VALIDATION_PASS", "results/validation_pass/VALIDATION_PASS_RESULTS.json")):
        st = files.get(f"artifacts/sealing/{name}_STARTED.json")
        co = files.get(f"artifacts/sealing/{name}_COMPLETED.json")
        if st is not None and co is None:
            raise RefuseError(f"{name}: a STARTED record without COMPLETED is never a release")
        if res in files and co is None:
            raise RefuseError(f"{res} without {name}_COMPLETED.json")
        if co is not None:
            if st is None:
                raise RefuseError(f"{name}: COMPLETED without its STARTED record")
            if co.data.get("started_sha256") != st.sha256:
                raise RefuseError(f"{name}_COMPLETED started_sha256 does not bind the copied STARTED record")
            if res not in files or co.data.get("results_sha256") != files[res].sha256:
                raise RefuseError(f"{name}_COMPLETED results_sha256 does not bind the copied {res}")
    tr, to = files.get("results/test_opening/TEST_RESULTS.json"), files.get(
        "artifacts/sealing/TEST_OPENING_COMPLETED.json")
    vo = files.get("artifacts/sealing/VALIDATION_PASS_COMPLETED.json")
    if tr is not None and to is not None and tr.data.get("freeze_receipt_sha256") != to.data.get(
            "freeze_receipt_sha256"):
        raise RefuseError("TEST_RESULTS and TEST_OPENING_COMPLETED name different freeze receipts")
    if to is not None and vo is not None and to.data.get("freeze_receipt_sha256") != vo.data.get(
            "freeze_receipt_sha256"):
        raise RefuseError("the test opening and the validation pass name different freeze receipts")
    rec = files.get("results/train_analysis/ANALYZE_TRAIN_RECEIPT.json")
    ta = {rp: f for rp, f in files.items() if rp.startswith("results/train_analysis/") and f is not rec}
    if ta and rec is None:
        raise RefuseError("train-analysis files without ANALYZE_TRAIN_RECEIPT.json")
    if rec is not None:
        outputs = rec.data.get("outputs")
        if not isinstance(outputs, dict):
            raise RefuseError("ANALYZE_TRAIN_RECEIPT outputs is not an object")
        # review H1.7: the producer's receipt covers exactly the four cells plus factorial.json (analyze_train.py:169)
        want = {f"{c}.json" for c in CELLS} | {"factorial.json"}
        if set(outputs) != want:
            raise RefuseError(f"ANALYZE_TRAIN_RECEIPT outputs are {sorted(outputs)}, not {sorted(want)}")
        cells = rec.data.get("cells")
        if not isinstance(cells, list) or len(cells) != len(CELLS) or set(cells) != set(CELLS):
            raise RefuseError(f"ANALYZE_TRAIN_RECEIPT cells {cells!r} are not the four cells {list(CELLS)}")
        for rp, f in ta.items():
            if outputs.get(rp.rsplit("/", 1)[1]) != f.sha256:
                raise RefuseError(f"{rp} differs from the hash in ANALYZE_TRAIN_RECEIPT outputs")
        for name in outputs:
            if f"results/train_analysis/{name}" not in files:
                raise RefuseError(f"ANALYZE_TRAIN_RECEIPT names {name}, which is not in the release")
    _isic_hash_bindings(files, rec)
    _isic_sensitivity_bindings(files, rec)
    decisions = {f.data.get("analysis_decisions_sha256") for f in files.values()
                 if f.kind in ("isic.train_cell", "isic.analyze_train_receipt", "isic.validation_pass",
                               "isic.test_results", "isic.seed_train_cell", "isic.seed_sensitivity_receipt",
                               "isic.validation_sensitivity", "isic.test_sensitivity")
                 or (f.kind == "isic.opening_record" and f.groups.get("record") == "STARTED")}
    if len(decisions) > 1:
        raise RefuseError("the ISIC result files bind different analysis-decision payloads")


def _bind(files: dict[str, FileRec], holder: str, key: str, target: str, *, required: bool) -> None:
    """``holder``'s ``key`` must equal the file-bytes SHA-256 of the copied ``target`` (review H1). Checked whenever
    both are present; ``required`` makes a present holder need its target."""
    h = files.get(holder)
    if h is None:
        return
    t = files.get(target)
    if t is None:
        if required:
            raise RefuseError(f"{holder} names {key}, but {target} is not in the release")
        return
    if h.data.get(key) != t.sha256:
        raise RefuseError(f"{holder} {key} does not bind the copied {target}")


SEED_DIR = "results/seed_sensitivity/"
SEED_RECEIPT = SEED_DIR + "SEED_SENSITIVITY_RECEIPT.json"
VAL_SENS = "results/validation_pass/SENSITIVITY_SEEDS_RESULTS.json"
TEST_SENS = "results/test_opening/TEST_SENSITIVITY_SEEDS.json"


def _completed_binds(files: dict[str, FileRec], completed: str, target: str) -> None:
    """A COMPLETED record that names ``sensitivity_results_sha256`` needs that file, byte-equal; a copied sensitivity
    file needs a COMPLETED record that names it (validation_pass.py:598-600, test_opening.py:450-453 at d32998dd)."""
    co, t = files.get(completed), files.get(target)
    named = None if co is None else co.data.get("sensitivity_results_sha256")
    if t is not None and named is None:
        raise RefuseError(f"{target} is copied, but {completed} does not name it (sensitivity_results_sha256)")
    if named is not None and (t is None or named != t.sha256):
        raise RefuseError(f"{completed} sensitivity_results_sha256 does not bind the copied {target}")


def _isic_sensitivity_bindings(files: dict[str, FileRec], rec: FileRec | None) -> None:
    """Seeds 2-3 (PI FINAL 1642 B, sensitivity only) travel inside the seed-1 release: every sensitivity file is bound
    to that release's seed-1 files, so no seed 2-3 number can come from another opening or freeze."""
    vc, tc = "artifacts/sealing/VALIDATION_PASS_COMPLETED.json", "artifacts/sealing/TEST_OPENING_COMPLETED.json"
    _completed_binds(files, vc, VAL_SENS)
    _completed_binds(files, tc, TEST_SENS)
    for rp in (VAL_SENS, TEST_SENS):
        ps = files[rp].data.get("primary_seed") if rp in files else 1
        if type(ps) is not int or ps != 1:                  # fix-check N1: a JSON true is not seed 1
            raise RefuseError(f"{rp} primary_seed is not 1")
    ts = files.get(TEST_SENS)
    if ts is not None:
        # integrator 233940Z: the sensitivity file must name the release's seed-1 freeze receipt and the sensitivity
        # freeze that both COMPLETED records name
        for other in ("results/test_opening/TEST_RESULTS.json", tc):
            if other in files and ts.data.get("freeze_receipt_sha256") != files[other].data.get(
                    "freeze_receipt_sha256"):
                raise RefuseError(f"{TEST_SENS} names another freeze receipt than {other}")
        for other in (tc, vc):
            if other in files and ts.data.get("sensitivity_freeze_sha256") != files[other].data.get(
                    "sensitivity_freeze_sha256"):
                raise RefuseError(f"{TEST_SENS} names another sensitivity freeze than {other}")
    if vc in files and tc in files and files[tc].data.get("sensitivity_freeze_sha256") is not None and \
            files[tc].data.get("sensitivity_freeze_sha256") != files[vc].data.get("sensitivity_freeze_sha256"):
        raise RefuseError("the test opening and the validation pass name different sensitivity freezes")
    # the train side of seeds 2-3 (analyze_seeds.py:150-205): its receipt binds every per-seed output and the seed-1
    # train-analysis receipt; each per-seed cell file names its seed
    sr = files.get(SEED_RECEIPT)
    seed_files = {rp: f for rp, f in files.items() if rp.startswith(SEED_DIR) and f is not sr}
    if seed_files and sr is None:
        raise RefuseError("seed-sensitivity files without SEED_SENSITIVITY_RECEIPT.json")
    for rp, f in seed_files.items():
        if "seed" in f.groups and f.data.get("seed") != int(f.groups["seed"]):
            raise RefuseError(f"{rp} names seed {f.data.get('seed')!r}, not the seed of its path")
    if sr is not None:
        outputs = sr.data.get("outputs")
        if not isinstance(outputs, dict):
            raise RefuseError("SEED_SENSITIVITY_RECEIPT outputs is not an object")
        for rp, f in seed_files.items():
            if outputs.get(rp[len(SEED_DIR):]) != f.sha256:
                raise RefuseError(f"{rp} differs from the hash in SEED_SENSITIVITY_RECEIPT outputs")
        for name in outputs:
            if SEED_DIR + name not in files:
                raise RefuseError(f"SEED_SENSITIVITY_RECEIPT names {name}, which is not in the release")
        if rec is None or sr.data.get("primary", {}).get("analyze_train_receipt_sha256") != rec.sha256:
            raise RefuseError("SEED_SENSITIVITY_RECEIPT does not bind the copied seed-1 ANALYZE_TRAIN_RECEIPT")
        if sr.data.get("config_sha256") != rec.data.get("config_sha256"):
            raise RefuseError("SEED_SENSITIVITY_RECEIPT names another config than the seed-1 train analysis")


def _isic_hash_bindings(files: dict[str, FileRec], rec: FileRec | None) -> None:
    """The producer-written cross-file hashes (validation_pass.py:288-293, test_opening.py:281-284 and 318-327,
    cache.py:423 at 6539f1d); every one is the SHA-256 of the file bytes."""
    vs, ts, tc = ("artifacts/sealing/VALIDATION_PASS_STARTED.json", "artifacts/sealing/TEST_OPENING_STARTED.json",
                  "artifacts/sealing/TEST_OPENING_COMPLETED.json")
    tr = "results/test_opening/TEST_RESULTS.json"
    _bind(files, vs, "analyze_train_receipt_sha256", "results/train_analysis/ANALYZE_TRAIN_RECEIPT.json",
          required=True)
    _bind(files, vs, "figure_selection_record_sha256", "artifacts/frozen/FIGURE_SELECTION_RECORD.json",
          required=False)
    _bind(files, vs, "validation_cache_receipt_sha256", "cache/CACHE_RECEIPT_validation.json", required=False)
    _bind(files, tr, "test_cache_receipt_sha256", "cache/CACHE_RECEIPT_test.json", required=False)
    _bind(files, tc, "test_cache_receipt_sha256", "cache/CACHE_RECEIPT_test.json", required=False)
    _bind(files, "cache/CROSS_SPLIT_AUDIT_validation.json", "train_cache_receipt_sha256",
          "cache/CACHE_RECEIPT_train.json", required=False)
    pairs = ((tr, tc, "test_cache_receipt_sha256"), (ts, tc, "freeze_receipt_sha256"))
    for a, b, key in pairs:
        fa, fb = files.get(a), files.get(b)
        if fa is not None and fb is not None and (fa.data.get(key) is None or fa.data.get(key) != fb.data.get(key)):
            raise RefuseError(f"{a} and {b} name different (or no) {key}")
    if rec is not None:
        want = rec.data.get("analysis_decisions_sha256")
        for st in (vs, ts):
            if st in files and files[st].data.get("analysis_decisions_sha256") != want:
                raise RefuseError(f"{st} analysis_decisions_sha256 differs from the train-analysis receipt")


def _prelim_bindings(files: dict[str, FileRec]) -> None:
    """Integrator 173526Z and 173654Z: the C0 receipt passed, and it binds the copied cohort summary
    (``/recorded/tracked_summary_sha256``, s00_prelim_verify.py:72) and the copied config (``/config_sha256``,
    s00_prelim_verify.py:120); a summary or config without the receipt is refused."""
    c0 = files.get(C0_RECEIPT)
    if c0 is None:
        stray = [rp for rp in (COHORT_SUMMARY, PRELIM_CONFIG) if rp in files]
        if stray:
            raise RefuseError(f"{stray} without {C0_RECEIPT}")
        return
    if c0.data.get("passed") is not True:
        raise RefuseError(f"{C0_RECEIPT} /passed is not true")
    for ptr, target in (("/recorded/tracked_summary_sha256", COHORT_SUMMARY), ("/config_sha256", PRELIM_CONFIG)):
        found, val = resolve(c0.data, ptr)
        if target not in files or not found or val != files[target].sha256:
            raise RefuseError(f"{C0_RECEIPT} {ptr} does not bind the copied {target}")


def _cxr_bindings(files: dict[str, FileRec]) -> None:
    _prelim_bindings(files)
    alloc = files.get("vsel/allocation_receipt.json")
    for mode, suffix, key in (("INFERENCE", ".json", "certification_sha256"),
                              ("ENSEMBLE", ".ensemble.json", "ensemble_sha256")):
        rc = files.get(f"vsel/inference/{mode}_RECEIPT.json")
        named = {rp for rp, f in files.items()
                 if f.kind == ("cxr.rules_valsel" if mode == "INFERENCE" else "cxr.rules_valsel_ensemble")}
        if rc is None:
            if named:
                raise RefuseError(f"certification files without {mode}_RECEIPT.json: {sorted(named)}")
            continue
        if alloc is not None and rc.data.get("allocation_receipt_sha256") != alloc.sha256:
            raise RefuseError(f"{mode}_RECEIPT names another allocation receipt than the copied one")
        want_mode = "primary" if mode == "INFERENCE" else "ensemble"          # prelim_infer.py:430 (review H2.2)
        if rc.data.get("mode") != want_mode:
            raise RefuseError(f"{mode}_RECEIPT mode {rc.data.get('mode')!r} is not {want_mode!r}")
        cells = rc.data.get("cells")
        if not isinstance(cells, dict):
            raise RefuseError(f"{mode}_RECEIPT cells is not an object")
        # review H2.3 (prelim_infer.py:367-371 and 431-434): one frozen-rulebook hash per receipt cell, each equal to
        # the copied rulebook; files.results lists exactly the result files of the DONE cells
        fr = rc.data.get("frozen_rules_sha256")
        if not isinstance(fr, dict) or set(fr) != set(cells):
            raise RefuseError(f"{mode}_RECEIPT frozen_rules_sha256 does not name exactly its cells")
        for cell, h in sorted(fr.items()):
            frozen = files.get(f"{cell}/g3/PRELIM_FROZEN_RULES_{cell}.json")
            if frozen is not None and h != frozen.sha256:
                raise RefuseError(f"{mode}_RECEIPT frozen_rules_sha256 of {cell} is not the copied rulebook")
        done = sorted(f"rules_valsel_{c}{suffix}" for c, e in cells.items()
                      if isinstance(e, dict) and e.get("status") == "DONE")
        listed = rc.data.get("files", {}).get("results") if isinstance(rc.data.get("files"), dict) else None
        if not isinstance(listed, list) or sorted(map(str, listed)) != done:
            raise RefuseError(f"{mode}_RECEIPT files.results {listed!r} is not the DONE cells' files {done}")
        for cell, entry in sorted(cells.items()):
            rp = f"results/g3/rules_valsel_{cell}{suffix}"
            status = entry.get("status") if isinstance(entry, dict) else None
            if status == "DONE":
                if rp not in files or entry.get(key) != files[rp].sha256:
                    raise RefuseError(f"{rp} missing or not the bytes its {mode}_RECEIPT names")
            elif status == "NOT_RUN":
                if rp in files:
                    raise RefuseError(f"{rp} present for a cell its receipt marks NOT_RUN")
            else:
                raise RefuseError(f"{mode}_RECEIPT cell {cell}: status {status!r}")
        stray = named - {f"results/g3/rules_valsel_{c}{suffix}" for c, e in cells.items()
                         if isinstance(e, dict) and e.get("status") == "DONE"}
        if stray:
            raise RefuseError(f"certification files not named DONE by {mode}_RECEIPT: {sorted(stray)}")
    for rp, f in files.items():
        if f.kind not in ("cxr.rules_valsel", "cxr.rules_valsel_ensemble"):
            continue
        if alloc is not None and f.data.get("allocation_receipt_sha256") != alloc.sha256:
            raise RefuseError(f"{rp} names another allocation receipt than the copied one")
        cell = f.groups["cell"]
        frozen = files.get(f"{cell}/g3/PRELIM_FROZEN_RULES_{cell}.json")
        if frozen is not None and f.data.get("frozen_rules_sha256") != frozen.sha256:
            raise RefuseError(f"{rp} names another frozen rulebook than the copied one")
        if f.kind == "cxr.rules_valsel_ensemble":                             # review H2.1 (prelim_infer.py:422)
            prim = files.get(f"results/g3/rules_valsel_{cell}.json")
            if prim is not None and f.data.get("primary_certification_sha256") != prim.sha256:
                raise RefuseError(f"{rp} names another primary certification than the copied one")
