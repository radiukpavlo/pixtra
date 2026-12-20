"""C4 allocation child of the preliminary 2x2 run (G3 design R5 2.1, 2.6; PI FINALs 20261118-1227 item 1, -1330,
-1409).

Pilot glue only: it supplies the readers (master-table passes through ``release_trainonly._read_rows``, the fixed
release paths, ``prelim_rebuild.contained_png`` and file bytes) and runs the src kernel
``cxr_audit.data.validation_allocation`` in a CHILD process. Pilot imports src; src never imports pilot.

The child boundary (design 2.6):

* the parent starts ``python -I -B -c <BOOT> <config JSON>`` with stdin closed, stderr to DEVNULL and stdout a pipe;
  ``-I`` drops the working directory from ``sys.path``, so BOOT puts the runner clone's ``pilot`` and ``src`` folders
  (the G3 commit that ``kernel_sha256`` binds) first on ``sys.path`` and calls :func:`child_main`;
* inside the child every intermediate object is function-local; the child writes no file and emits no log;
* on success it prints exactly one JSON line ``{"select": [...], "allocation_digest": ..., "select_digest": ...,
  "image_receipts_sha256": ..., "select_rows": [...]}`` and exits 0. ``select_rows`` (the 0-based master data-row
  positions of the select patients' rows) is a narrow extension of design 2.6's four keys (Codex review 130000Z M1):
  it moves the PatientID-to-row reduction into the child, so the parent's select extract never parses another
  patient's identifier. Row positions were chosen over select StudyIDs because locating StudyIDs would still need
  a parent pass over every row's StudyID; positions need only the ``split`` column (to count rows) in the parent; on failure it prints nothing and exits with one fixed code 10-20;
  every exception is caught at the top (``except BaseException``) and mapped to its code; no message crosses;
* the parent (:func:`run_allocation`) sees only the exit code and, on success, that one line.

The child configuration holds paths, the literal policy block, the public validation study count and the expected
hashes; it holds no data. Nothing here imports torch.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

PILOT = Path(__file__).resolve().parents[1]
REPO = PILOT.parent
CONFIG_KEYS = ("repo", "master_table", "release_json", "images", "policy", "n_validation_public", "kernel_sha256",
               "binding_sha256", "registry_sha256", "train_cohort")
OUTPUT_KEYS = ("select", "allocation_digest", "select_digest", "image_receipts_sha256", "select_rows")
BINDING_REL = "configs/source_bindings/padchest_gr.json"
REGISTRY_REL = "registry/semantic_registry.yaml"
BOOT = ("import sys,json;c=json.loads(sys.argv[1]);r=c['repo'];sys.path[:0]=[r+'/pilot',r+'/src'];"
        "from cxr_pilot.prelim_valalloc import child_main;raise SystemExit(child_main(sys.argv[1:]))")
HEX64 = re.compile(r"[0-9a-f]{64}")
CHILD_CODES = frozenset(range(10, 21))


class ValAllocError(RuntimeError):
    """Parent-side failure with a fixed code; the message holds no path, identifier or value."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


def file_sha256(path: str | os.PathLike) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def kernel_blobs(repo: str | os.PathLike) -> dict[str, str]:
    """sha256 of the bytes of the two kernel modules and the vector file (design 2.1 hash binding)."""
    from cxr_audit.data.validation_allocation import KERNEL_FILES

    return {rel: file_sha256(Path(repo) / rel) for rel in KERNEL_FILES}


def kernel_identity(repo: str | os.PathLike) -> tuple[dict[str, str], str]:
    from cxr_audit.data.validation_allocation import kernel_sha256

    blobs = kernel_blobs(repo)
    return blobs, kernel_sha256(blobs)


# ----------------------------------------------------------------------------------------------- readers (child)
class ValidationReaders:
    """The design 2.1 reader Protocol over the fixed release files. Only the requested columns are parsed; pass 2
    reads the rows of the requested splits only (``skiprows`` over every other row)."""

    def __init__(self, master_table: Path, release_json: Path, images: Path) -> None:
        self.master_table, self.release_json, self.images = Path(master_table), Path(release_json), Path(images)

    def master_rows(self, columns, splits):
        import pandas as pd

        from cxr_pilot import release_trainonly as RT

        header = RT._header(self.master_table)
        if len(set(header)) != len(header) or any(c not in header for c in (*columns, "StudyID", "split")):
            raise ValueError("master columns")
        if splits is None:
            df = pd.read_csv(self.master_table, dtype=str, keep_default_na=False, usecols=list(columns))
        else:
            keys = pd.read_csv(self.master_table, dtype=str, keep_default_na=False, usecols=["StudyID", "split"])
            pos = [int(i) for i in keys.index[keys["split"].isin(list(splits))]]
            df = RT._read_rows(self.master_table, pos, len(keys), usecols=list(columns))
            if (len(df) != len(pos) or df["StudyID"].tolist() != keys["StudyID"].iloc[pos].tolist()
                    or df["split"].tolist() != keys["split"].iloc[pos].tolist()):
                raise ValueError("master pass mismatch")
            del keys
        return list(df[list(columns)].itertuples(index=False, name=None))

    def select_rows(self, select_ids) -> list[int]:
        """Child side of the narrow protocol extension (review M1): the 0-based data-row positions of the master rows
        whose patient is selected. PatientID is read for validation rows only, inside the child, and reduced at once
        to positions; only select positions leave."""
        import pandas as pd

        from cxr_pilot import release_trainonly as RT

        wanted = {p[len("padchest_gr/"):] for p in select_ids}
        keys = pd.read_csv(self.master_table, dtype=str, keep_default_na=False, usecols=["split"])
        val_pos = [int(i) for i in keys.index[keys["split"] == "validation"]]
        pid = RT._read_rows(self.master_table, val_pos, len(keys), usecols=["PatientID"])["PatientID"].tolist()
        if len(pid) != len(val_pos):
            raise ValueError("select rows")
        rows = [pos for pos, p in zip(val_pos, pid, strict=True) if p in wanted]
        del pid, val_pos
        return rows

    def record_bytes(self, keep_study_ids):
        from cxr_audit.data.validation_record_scan import scan_records

        with open(self.release_json, "rb") as fh:
            for _sid, raw in scan_records(fh, lambda s: s in keep_study_ids):
                yield raw

    def image_path(self, image_id):
        from cxr_pilot.prelim_rebuild import contained_png

        path = contained_png(self.images, image_id)
        if not path.is_file():
            raise FileNotFoundError("image")
        return path

    def image_bytes(self, path):
        return Path(path).read_bytes()


def _train_reference(path: str | None) -> frozenset:
    """The C0 cohort's train patient set (``patient_id``, namespaced), the overlap reference (design 3.1)."""
    if path is None:
        return frozenset()
    import pandas as pd

    ids = pd.read_parquet(path, columns=["patient_id"])["patient_id"]
    if ids.isna().any() or not all(isinstance(p, str) and p.startswith("padchest_gr/") for p in ids):
        raise ValueError("reference")
    return frozenset(ids.tolist())


def _child_run(cfg: dict[str, Any]) -> dict[str, Any]:
    from cxr_audit.data import validation_allocation as va
    from cxr_audit.semantics.registry import load_registry

    if not isinstance(cfg, dict) or set(cfg) != set(CONFIG_KEYS):
        raise va.AllocationRefusal(10)
    repo = Path(cfg["repo"])
    with va._step(10):
        policy = va.policy_from_config(cfg["policy"])
        binding_path, registry_path = repo / BINDING_REL, repo / REGISTRY_REL
        binding_raw = binding_path.read_bytes()
        binding_sha, registry_sha = hashlib.sha256(binding_raw).hexdigest(), file_sha256(registry_path)
        _blobs, kernel_sha = kernel_identity(repo)
        if (binding_sha, registry_sha, kernel_sha) != (cfg["binding_sha256"], cfg["registry_sha256"],
                                                       cfg["kernel_sha256"]):
            raise ValueError("identity")
        binding = json.loads(binding_raw.decode("utf-8"))
        registry = load_registry(path=registry_path)
        reference = _train_reference(cfg["train_cohort"])
        ctx = va.AllocationContext(binding=binding, binding_sha256=binding_sha, registry=registry,
                                   registry_sha256=registry_sha, kernel_sha256=kernel_sha,
                                   n_validation_public=cfg["n_validation_public"], train_patients_reference=reference)
        readers = ValidationReaders(Path(cfg["master_table"]), Path(cfg["release_json"]), Path(cfg["images"]))
    result = va.allocate(readers, policy, ctx)
    with va._step(11):
        rows = readers.select_rows(result.select_patient_ids)
        if not rows:
            raise ValueError("select rows")
    return {"select": list(result.select_patient_ids), "allocation_digest": result.allocation_digest,
            "select_digest": result.select_digest, "image_receipts_sha256": result.image_receipts_sha256,
            "select_rows": rows}


def child_main(argv: list[str]) -> int:
    """The child entry: one JSON line and 0, or nothing and one fixed code 10-20."""
    try:
        sys.stderr = open(os.devnull, "w")  # noqa: SIM115 - the child's whole life; nothing may reach stderr
        import warnings

        warnings.simplefilter("ignore")
        if len(argv) != 1:
            return 10
        from cxr_audit.data.validation_allocation import AllocationRefusal

        try:
            out = _child_run(json.loads(argv[0]))
        except AllocationRefusal as exc:
            return exc.code if exc.code in CHILD_CODES else 10
        line = json.dumps(out, sort_keys=True, separators=(",", ":"))
    except BaseException:  # noqa: BLE001 - the boundary: only a fixed code leaves the child
        return 10
    sys.stdout.write(line + "\n")
    sys.stdout.flush()
    return 0


# ----------------------------------------------------------------------------------------------- parent
def child_argv(cfg: dict[str, Any], python: str | None = None) -> list[str]:
    return [python or sys.executable, "-I", "-B", "-c", BOOT, json.dumps(cfg, sort_keys=True)]


def run_allocation(cfg: dict[str, Any], python: str | None = None, timeout: float | None = None
                   ) -> tuple[int, dict[str, Any] | None]:
    """Run the child; return (exit code, parsed output or None). On exit 0 the output must be exactly one JSON line
    with the four keys, a sorted non-empty unique namespaced select list and well-formed digests, else
    ``ValAllocError("CHILD_PROTOCOL")``. A non-zero code returns (code, None); the parent logs only the code."""
    if set(cfg) != set(CONFIG_KEYS):
        raise ValAllocError("CHILD_CONFIG")
    proc = subprocess.run(child_argv(cfg, python), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                          stderr=subprocess.DEVNULL, check=False, timeout=timeout)
    if proc.returncode != 0:
        if proc.stdout:
            raise ValAllocError("CHILD_PROTOCOL")
        return proc.returncode, None
    lines = proc.stdout.split(b"\n")
    if len(lines) != 2 or lines[1] != b"":
        raise ValAllocError("CHILD_PROTOCOL")
    try:
        out = json.loads(lines[0].decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        raise ValAllocError("CHILD_PROTOCOL") from None
    skipped = cfg["policy"].get("frame_source") == "skipped/1"
    sel = out.get("select") if isinstance(out, dict) else None
    if (not isinstance(out, dict) or set(out) != set(OUTPUT_KEYS) or not isinstance(sel, list) or not sel
            or any(not isinstance(p, str) or not p.startswith("padchest_gr/") or p == "padchest_gr/" for p in sel)
            or sel != sorted(set(sel))
            or not isinstance(out.get("select_rows"), list) or not out["select_rows"]
            or any(type(r) is not int or r < 0 for r in out["select_rows"])
            or out["select_rows"] != sorted(set(out["select_rows"]))
            or not all(isinstance(out[k], str) and HEX64.fullmatch(out[k]) for k in ("allocation_digest", "select_digest"))
            or not (out["image_receipts_sha256"] == "none" if skipped
                    else isinstance(out["image_receipts_sha256"], str) and HEX64.fullmatch(out["image_receipts_sha256"]))):
        raise ValAllocError("CHILD_PROTOCOL")
    return 0, out
