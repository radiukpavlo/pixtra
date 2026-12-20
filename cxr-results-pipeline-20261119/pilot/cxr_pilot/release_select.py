"""C4 of the preliminary 2x2 run: allocation, select extract and select canvases (G3 design R5 section 3; PI FINALs
20261118-1227 item 1, -1330 items 2-3, -1409).

Order (design 3.2), after the preconditions of 3.1 are re-verified from the command file:

1. **Allocation:** the child of ``prelim_valalloc`` (src kernel) returns the select patient IDs and the digests, or
   one code; any non-zero code stops C4.
2. **Select extract:** the master rows of the select patients only, columns StudyID, ImageID, PatientID, split,
   written to ``master_select.csv``. No grounded-report record or projection row is decoded again or written.
3. **Select canvases:** ``contained_png``, the src image classification (the kernel's reading, so a select study the
   kernel excluded is a QC exclusion), then ``imaging.decode`` and ``imaging.to_canvas``. A select study the kernel
   admitted but the pilot canvas path refuses stops C4 (the two readers must agree).

Outputs go to ``<out>/.partial`` and are renamed into ``<out>`` (the receipt last): ``master_select.csv``,
``select_patients.json``, ``canvas_512.npy``, ``canvas_512_index.parquet``, ``MANIFEST.json`` and
``allocation_receipt.json``. Every count is select-side; 455 is the public constant from the command file. No key,
file name or log line names the other half; every JSON passes ``prelim_schema.validate_result``.

Every stop raises ``C4Stop`` with a fixed code and a message without a path, an identifier or a value.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import re
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PILOT = Path(__file__).resolve().parents[1]
REPO = PILOT.parent
COMMAND_SCHEMA = "prelim01.g3_c4_command/1"
RECEIPT_SCHEMA = "prelim01.allocation_receipt/1"
COMMAND_KEYS = ("schema", "code_commit", "policy", "pi_answer_final", "amendment", "hashed_inputs", "frozen_rules",
                "producers", "kernel", "binding_sha256", "registry_sha256", "splits_yaml_sha256", "n_validation_public",
                "paths")
REQUIRED_ROLES = ("osf_registration", "freeze1_record", "c0_receipt", "release_train_manifest")
# This run's answer set: PI FINAL 20261118-1409 (Q-G3-7 A; Q-G3-8 (a)-(d) A). The generic identifiers and the
# 32-combination check stay in the src kernel for future, separately authorized runs; C4 of this run admits only this.
PI_FINAL_1409_SHA256 = "0acf31c6c04df5caa16eaea3329cdf29158bda1ac676b50297356a182bbd41df"
RUN_POLICY = {"confirmatory": "reuse/1", "whitelist": "empty_unfrozen/1", "qc_failed": "remove/1",
              "zero_eligible": "indeterminate/1", "id_frame": "refuse/1", "frame_source": "ihdr_digest/1"}
PATH_KEYS = ("master_table", "release_json", "images", "train_cohort", "out")
CELLS = ("cnxt_grid", "cnxt_gap", "rn50_grid", "rn50_gap")
PARTIAL = ".partial"
OUT_FILES = ("master_select.csv", "select_patients.json", "canvas_512.npy", "canvas_512_index.parquet", "MANIFEST.json")
RECEIPT = "allocation_receipt.json"
RECEIPT_LINE = "C4_RECEIPT_SHA256 "      # stdout line read by the G3 launcher's c4 finish
SAMPLE_PREFIX = "padchest_gr/"
HEX64 = re.compile(r"[0-9a-f]{64}")
CANVAS = 512


class C4Stop(RuntimeError):
    """Fail-closed stop of C4 with a fixed code; the message never holds a path, an identifier or a value."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


def _sha(path: str | os.PathLike) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def _hex(v: Any) -> bool:
    return isinstance(v, str) and bool(HEX64.fullmatch(v))


def _pinned(entry: Any, code: str) -> Path:
    """A {"path", "sha256"} entry whose file re-hashes equal; else C4Stop(code)."""
    if not isinstance(entry, dict) or not isinstance(entry.get("path"), str) or not _hex(entry.get("sha256")):
        raise C4Stop(code)
    p = Path(entry["path"])
    if p.is_symlink() or not p.is_file() or _sha(p) != entry["sha256"]:
        raise C4Stop(code)
    return p


# ----------------------------------------------------------------------------------------------- preconditions (3.1)
def load_command(path: str | os.PathLike) -> dict[str, Any]:
    try:
        cmd = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError):
        raise C4Stop("COMMAND_UNREADABLE") from None
    if (not isinstance(cmd, dict) or set(cmd) != set(COMMAND_KEYS) or cmd["schema"] != COMMAND_SCHEMA
            or not isinstance(cmd["paths"], dict) or set(cmd["paths"]) != set(PATH_KEYS)
            or not isinstance(cmd["hashed_inputs"], list) or not isinstance(cmd["frozen_rules"], dict)
            or not cmd["frozen_rules"] or not set(cmd["frozen_rules"]) <= set(CELLS)
            or not isinstance(cmd["producers"], dict) or set(cmd["producers"]) != set(cmd["frozen_rules"])
            or type(cmd["n_validation_public"]) is not int or cmd["n_validation_public"] != 455
            or not isinstance(cmd["code_commit"], str) or not re.fullmatch(r"[0-9a-f]{40}", cmd["code_commit"])):
        raise C4Stop("COMMAND_SCHEMA")
    return cmd


def verify_preconditions(cmd: dict[str, Any], repo: Path = REPO, code_probe=None,
                         producer_probe=None) -> dict[str, Any]:
    """Design 3.1 admission, before any reader runs. Refuses (C4Stop) unless:

    * the policy block is exactly this run's FINAL 1409 set (``RUN_POLICY``) and the pinned PI answer FINAL is that
      FINAL's bytes (``PI_FINAL_1409_SHA256``);
    * the executing clone is ``code_commit`` with a clean tree (``git status --porcelain --ignored`` empty);
    * the amendment row is an entered main commit with a review naming it and ``Verdict: APPROVE``;
    * every hashed input re-hashes (OSF registration, Freeze 1 record, C0 receipt, train-only manifest);
    * every frozen rule file satisfies the typed 4.5 contract with load parity bound to every admitted payload
      (``prelim_g3_stage.validate_frozen``), and was frozen under this command's OSF, Freeze 1 and amendment
      evidence;
    * each frozen file's producer (``code``: C3r commit, s16 and stage sha256) equals the command's ``producers`` pin
      for that cell, the pinned commit is the executing HEAD or its ancestor, and both hashes equal the blobs at that
      commit (``prelim_g3_stage.verify_producer_identity``; Codex fix-check 2, 143000Z); the pin also names the
      sha256 of the cell's host-side C3r launch record (format only here; the launcher binds the pin to that record
      before C4 starts; Codex fix-check 3, 152000Z (e));
    * the kernel blobs, binding, registry and configs/splits.yaml match, and the binding agrees with the policy;
    * the C0 train cohort reference is given and is a file.
    """
    from cxr_audit.data import validation_allocation as va
    from cxr_audit.data.split_policy import load_split_policy

    from . import prelim_g3_stage as G
    from .prelim_valalloc import BINDING_REL, REGISTRY_REL, kernel_identity

    if cmd["policy"] != RUN_POLICY:
        raise C4Stop("POLICY_NOT_FINAL_1409")
    try:
        policy = va.policy_from_config(cmd["policy"])
    except va.AllocationRefusal:
        raise C4Stop("POLICY") from None
    if not isinstance(cmd["pi_answer_final"], dict) or cmd["pi_answer_final"].get("sha256") != PI_FINAL_1409_SHA256:
        raise C4Stop("PI_ANSWER_FINAL")
    _pinned(cmd["pi_answer_final"], "PI_ANSWER_FINAL")
    try:
        G.verify_code_identity(repo, cmd["code_commit"], **({"probe": code_probe} if code_probe else {}))
        amendment = G.validate_amendment(cmd["amendment"])
        roles = G.verify_hashed(cmd["hashed_inputs"], REQUIRED_ROLES)
        checked = {cell: G.validate_frozen(entry, cell, repo) for cell, entry in sorted(cmd["frozen_rules"].items())}
        producers = {cell: G.verify_producer_identity(body["code"], cmd["producers"][cell], repo,
                                                      **({"probe": producer_probe} if producer_probe else {}))
                     for cell, (_sha, body) in checked.items()}
    except G.StageStop as exc:
        raise C4Stop(exc.code) from None
    expected = {"osf_registration": roles["osf_registration"], "freeze1_record": roles["freeze1_record"],
                "amendment": amendment}
    if any(body["admission"] != expected for _sha, body in checked.values()):
        raise C4Stop("FROZEN_ADMISSION_DIFFERS")       # the rules were frozen under this C4's admission evidence
    frozen = {cell: sha for cell, (sha, _body) in checked.items()}
    tc = cmd["paths"]["train_cohort"]
    if not isinstance(tc, str) or not Path(tc).is_file() or Path(tc).is_symlink():
        raise C4Stop("TRAIN_COHORT_REQUIRED")
    blobs, ksha = kernel_identity(repo)
    kern = cmd["kernel"]
    if not isinstance(kern, dict) or kern.get("blobs") != blobs or kern.get("kernel_sha256") != ksha:
        raise C4Stop("KERNEL_IDENTITY")
    if (_sha(repo / BINDING_REL) != cmd["binding_sha256"] or _sha(repo / REGISTRY_REL) != cmd["registry_sha256"]):
        raise C4Stop("BINDING_REGISTRY")
    try:
        split_sha = load_split_policy().sha256
    except ValueError:
        raise C4Stop("SPLITS") from None
    if split_sha != cmd["splits_yaml_sha256"]:
        raise C4Stop("SPLITS")
    binding = json.loads((repo / BINDING_REL).read_text(encoding="utf-8"))
    try:
        va.check_binding_policy(policy, binding)
    except va.AllocationRefusal:
        raise C4Stop("BINDING_POLICY") from None
    return {"policy": policy, "frozen_rules_sha256": frozen, "kernel_blobs": blobs, "kernel_sha256": ksha,
            "pi_answer_final_sha256": cmd["pi_answer_final"]["sha256"], "amendment": amendment, "hashed_roles": roles,
            "producers": producers}


# ----------------------------------------------------------------------------------------------- select extract (3.2)
def select_master(master: Path, select_ids: list[str], select_rows: list[int]) -> pd.DataFrame:
    """The master rows (StudyID, ImageID, PatientID, split) of the select patients only.

    The child returns the 0-based data-row positions of the select patients' master rows (narrow protocol
    extension, ``prelim_valalloc``), so this parent pass reads only the ``split`` column of every row (to count the
    rows; no identifier) and then the four columns of exactly those rows; no other patient's or study's identifier is
    parsed in the parent (design 2.6, Codex review 130000Z M1)."""
    from .release_trainonly import _read_rows

    wanted = {p[len(SAMPLE_PREFIX):] for p in select_ids}
    n_total = len(pd.read_csv(master, dtype=str, keep_default_na=False, usecols=["split"]))
    if (not select_rows or select_rows != sorted(set(select_rows)) or select_rows[0] < 0
            or select_rows[-1] >= n_total):
        raise C4Stop("SELECT_ROWS")
    cols = ["StudyID", "ImageID", "PatientID", "split"]
    rows = _read_rows(master, list(select_rows), n_total, usecols=cols)[cols]
    if len(rows) != len(select_rows) or (rows["split"] != "validation").any() or set(rows["PatientID"]) != wanted:
        raise C4Stop("SELECT_PATIENTS")
    per = rows.groupby("StudyID").agg(images=("ImageID", "nunique"), patients=("PatientID", "nunique"))
    if (per["images"] != 1).any() or (per["patients"] != 1).any():
        raise C4Stop("SELECT_IDENTITY")
    return rows.reset_index(drop=True)


def select_canvases(studies: pd.DataFrame, images: Path, policy, mm_path: Path) -> tuple[pd.DataFrame, dict]:
    """Canvases of the kernel-eligible select studies (sorted by sample_id) into ``mm_path``; the index of every
    select study with its eligible flag and canvas row (-1 when excluded)."""
    from cxr_audit.data import validation_allocation as va

    from .imaging import decode, to_canvas
    from .prelim_rebuild import contained_png

    first = studies.drop_duplicates("StudyID").copy()
    first["sample_id"] = SAMPLE_PREFIX + first["ImageID"]
    first["patient_id"] = SAMPLE_PREFIX + first["PatientID"]
    first = first.sort_values("sample_id").reset_index(drop=True)
    if first["sample_id"].duplicated().any():
        raise C4Stop("SELECT_IDENTITY")
    paths = []
    for name in first["ImageID"]:
        try:
            p = contained_png(images, name)
        except OSError:
            raise C4Stop("SELECT_IMAGE_PATH") from None
        if not p.is_file():
            raise C4Stop("SELECT_IMAGE_PATH")
        paths.append(p)
    eligible = []
    for p in paths:
        data = p.read_bytes()
        frame = None
        if policy.frame_source == "ihdr_digest/1":
            ihdr = va.parse_ihdr(data)
            frame = ihdr if ihdr is not None else va.UNREADABLE_HEADER
        try:
            disposition = va.qc_disposition(va.classify_image(data, frame), policy)
        except va.AllocationRefusal:
            raise C4Stop("KERNEL_PILOT_DISAGREE") from None
        if disposition == "masked":
            raise C4Stop("KERNEL_PILOT_DISAGREE")      # src_mask/1 studies have no canvas contract here
        eligible.append(disposition == "eligible")
    n_ok = int(sum(eligible))
    mm = np.lib.format.open_memmap(mm_path, mode="w+", dtype=np.float32, shape=(n_ok, CANVAS, CANVAS))
    rows, k = [], 0
    try:
        for p, ok in zip(paths, eligible, strict=True):
            if not ok:
                rows.append(-1)
                continue
            try:
                canvas, _info = to_canvas(decode(p), CANVAS, (0.5, 99.5))
            except (ValueError, OSError):
                raise C4Stop("KERNEL_PILOT_DISAGREE") from None
            if not np.isfinite(canvas).all():
                raise C4Stop("CANVAS_NONFINITE")
            mm[k] = canvas
            rows.append(k)
            k += 1
        mm.flush()
    finally:
        if getattr(mm, "_mmap", None) is not None:        # Windows: release the file before rename or cleanup
            mm._mmap.close()
        del mm
    index = pd.DataFrame({"sample_id": first["sample_id"], "patient_id": first["patient_id"],
                          "study_id": first["StudyID"], "eligible": eligible, "canvas_row": rows})
    counts = {"n_select_patients": int(first["patient_id"].nunique()), "n_select_studies": len(first),
              "n_select_images": len(first), "n_qc_excluded_select": int(len(first) - n_ok)}
    return index, counts


# ----------------------------------------------------------------------------------------------- the stage
def _write_json(path: Path, obj: Any) -> None:
    from .prelim_schema import validate_result

    validate_result(obj)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=True) + "\n", encoding="utf-8", newline="\n")


def run_c4(command_path: str | os.PathLike, repo: Path = REPO, python: str | None = None,
           now: str | None = None, code_probe=None, producer_probe=None) -> dict[str, Any]:
    """C4 end to end; returns the allocation receipt. Writes only under the command file's ``paths.out``."""
    from .prelim_valalloc import run_allocation

    cmd = load_command(command_path)
    ident = verify_preconditions(cmd, repo, code_probe, producer_probe)
    paths = {k: (Path(v) if isinstance(v, str) else v) for k, v in cmd["paths"].items()}
    out = paths["out"]
    if out.is_symlink() or not out.is_dir() or any(out.iterdir()):
        raise C4Stop("OUT_NOT_EMPTY")
    child_cfg = {"repo": str(repo), "master_table": str(paths["master_table"]), "release_json": str(paths["release_json"]),
                 "images": str(paths["images"]), "policy": ident["policy"].to_dict(),
                 "n_validation_public": cmd["n_validation_public"], "kernel_sha256": ident["kernel_sha256"],
                 "binding_sha256": cmd["binding_sha256"], "registry_sha256": cmd["registry_sha256"],
                 "train_cohort": str(paths["train_cohort"])}
    code, result = run_allocation(child_cfg, python=python)
    if code != 0 or result is None:
        raise C4Stop(f"ALLOCATION_EXIT_{code}")
    stage = out / PARTIAL
    stage.mkdir()
    try:
        sel = select_master(paths["master_table"], result["select"], result["select_rows"])
        sel.to_csv(stage / "master_select.csv", index=False, lineterminator="\n")
        _write_json(stage / "select_patients.json", {"schema": "prelim01.select_patients/1",
                                                     "partition": "validation_select",
                                                     "select_patient_ids": result["select"]})
        index, counts = select_canvases(sel, paths["images"], ident["policy"], stage / "canvas_512.npy")
        index.to_parquet(stage / "canvas_512_index.parquet", index=False)
        from .prelim_rebuild import canvas_payload

        arr = np.load(stage / "canvas_512.npy", mmap_mode="r")
        try:
            payload = canvas_payload(arr)
        finally:
            if getattr(arr, "_mmap", None) is not None:
                arr._mmap.close()
            del arr
        if not (payload["finite"] and (counts["n_select_studies"] == counts["n_qc_excluded_select"]
                                       or payload["in_unit_range"])):
            raise C4Stop("CANVAS_PAYLOAD")
        files = {name: _sha(stage / name) for name in OUT_FILES if name != "MANIFEST.json"}
        _write_json(stage / "MANIFEST.json", {"schema": "prelim01.vsel_manifest/1", "files": files,
                                              "canvas_payload_sha256": payload["sha256"]})
        receipt = {
            "schema": RECEIPT_SCHEMA, "label": "preliminary, single seed, development-stage",
            "read_utc": now or _dt.datetime.now(_dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "commit": cmd["code_commit"], "kernel_sha256": ident["kernel_sha256"], "kernel_blobs": ident["kernel_blobs"],
            "registry_sha256": cmd["registry_sha256"], "splits_yaml_sha256": cmd["splits_yaml_sha256"],
            "binding_sha256": cmd["binding_sha256"], "policy": ident["policy"].to_dict(),
            "pi_answer_final_sha256": ident["pi_answer_final_sha256"],
            "frozen_rules_sha256": ident["frozen_rules_sha256"], "producers": ident["producers"],
            "amendment": ident["amendment"],
            "allocation_digest": result["allocation_digest"], "select_digest": result["select_digest"],
            "image_receipts_sha256": result["image_receipts_sha256"],
            "n_validation_studies_public": cmd["n_validation_public"], **counts,
            "canvas_payload_sha256": payload["sha256"], "manifest_sha256": _sha(stage / "MANIFEST.json"),
        }
        _write_json(stage / RECEIPT, receipt)
        for name in OUT_FILES:
            os.replace(stage / name, out / name)
        os.replace(stage / RECEIPT, out / RECEIPT)        # the receipt last
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    stage.rmdir()
    return receipt


def main(argv: list[str] | None = None) -> int:
    """``python -B -m cxr_pilot.release_select <command.json>``: exit 0 with the receipt's select-side counts on
    stdout, or exit 2 with only the stop code."""
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        print("C4_STOP USAGE")
        return 2
    try:
        receipt = run_c4(argv[0])
    except C4Stop as exc:
        print(f"C4_STOP {exc.code}")
        return 2
    keys = ("n_select_patients", "n_select_studies", "n_select_images", "n_qc_excluded_select")
    print(json.dumps({k: receipt[k] for k in keys}, sort_keys=True))
    # the receipt digest for the launcher's C4 post-run record (the C5 command pins it; G3 launcher, R5 7.1)
    cmd = json.loads(Path(argv[0]).read_text(encoding="utf-8"))
    print(RECEIPT_LINE + _sha(Path(cmd["paths"]["out"]) / RECEIPT))
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(REPO / "src"))
    raise SystemExit(main())
