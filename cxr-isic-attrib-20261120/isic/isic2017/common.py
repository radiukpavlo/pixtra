"""Shared utilities of the ISIC study, PORTED from the pilot (integrator decision O1, 20261119-073245Z: never import
pilot/; each ported function names its source at commit 6a0dbecf and has its own tests in isic/tests).

Exploratory, not pre-registered.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import logging
import os
import platform
import sys
from pathlib import Path
from typing import Any

import yaml

ISIC = Path(__file__).resolve().parents[1]          # the isic/ folder
REPO = ISIC.parent
STAGE_SCHEMA = "isic2017.stage/1"
_HEX = set("0123456789abcdef")


# Ported from pilot/cxr_pilot/common.py load_config (6a0dbecf); no default path.
def load_config(path: str | os.PathLike) -> dict:
    p = Path(path)
    with p.open(encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    cfg["_config_path"] = str(p)
    cfg["_config_sha256"] = file_sha256(p)
    return cfg


# Ported from pilot/cxr_pilot/common.py hash_ids / sha256_text (6a0dbecf).
def hash_ids(ids) -> str:
    """Ordered-identifier hash: SHA-256 of the newline-joined identifiers."""
    return hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()


# Ported from pilot/cxr_pilot/common.py now_utc (6a0dbecf).
def now_utc() -> str:
    return _dt.datetime.now(_dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


# Ported from pilot/cxr_pilot/common.py get_logger (6a0dbecf).
def get_logger(name: str, logfile: str | os.PathLike | None = None) -> logging.Logger:
    log = logging.getLogger(name)
    if log.handlers:
        return log
    log.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s", "%Y-%m-%dT%H:%M:%S")
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    log.addHandler(sh)
    if logfile:
        Path(logfile).parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(logfile, encoding="utf-8")
        fh.setFormatter(fmt)
        log.addHandler(fh)
    return log


# Ported from pilot/cxr_pilot/common.py environment (6a0dbecf); same keys.
def environment() -> dict[str, Any]:
    env: dict[str, Any] = {"python": sys.version.split()[0], "platform": platform.platform()}
    for mod in ("numpy", "scipy", "pandas", "pyarrow", "sklearn", "torch", "torchvision", "PIL"):
        try:
            m = __import__(mod)
            env[mod] = getattr(m, "__version__", "?")
        except ImportError:
            env[mod] = None
    try:
        import torch
        if torch.cuda.is_available():
            env["cuda_device"] = torch.cuda.get_device_name(0)
            env["cuda"] = torch.version.cuda
            env["cudnn"] = torch.backends.cudnn.version()
    except (ImportError, RuntimeError) as exc:
        env["cuda_error"] = repr(exc)
    for k in ("CUDA_VISIBLE_DEVICES", "CUBLAS_WORKSPACE_CONFIG", "OMP_NUM_THREADS", "PYTHONHASHSEED",
              "SLURM_JOB_ID", "SLURM_ARRAY_TASK_ID", "SLURM_RESTART_COUNT"):
        env[k] = os.environ.get(k)
    return env


# Ported from pilot/cxr_pilot/prelim.py file_sha256 (6a0dbecf).
def file_sha256(path: str | os.PathLike, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


# Ported from pilot/cxr_pilot/prelim.py _fsync_dir (6a0dbecf).
def _fsync_dir(path: Path) -> None:
    try:
        fd = os.open(str(path), os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


# Ported from pilot/cxr_pilot/prelim.py atomic_write_bytes (6a0dbecf).
def atomic_write_bytes(path: str | os.PathLike, data: bytes) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)
    _fsync_dir(path.parent)


def _json_default(o: Any) -> Any:
    """Ported from pilot/cxr_pilot/common.py _json_default (6a0dbecf): numpy scalars and arrays, non-finite -> null."""
    import numpy as np
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"not JSON serialisable: {type(o)}")


def _finite(o: Any) -> Any:
    """Recursively replace non-finite floats (Python or numpy) by None, so JSON never holds NaN or Infinity."""
    import math
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, dict):
        return {k: _finite(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_finite(v) for v in o]
    return o


# Ported from pilot/cxr_pilot/prelim.py atomic_write_json (6a0dbecf), with the numpy-aware default above and
# non-finite floats written as null.
def atomic_write_json(path: str | os.PathLike, obj: Any) -> None:
    text = json.dumps(_finite(obj), indent=2, sort_keys=True, default=_json_default, allow_nan=False)
    atomic_write_bytes(path, (text + "\n").encode("utf-8"))


# Ported from pilot/cxr_pilot/prelim.py atomic_save_npy (6a0dbecf).
def atomic_save_npy(path: str | os.PathLike, arr) -> None:
    import numpy as np
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as fh:
        np.save(fh, arr)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)
    _fsync_dir(path.parent)


# Ported from pilot/cxr_pilot/prelim.py atomic_torch_save (6a0dbecf).
def atomic_torch_save(obj: Any, path: str | os.PathLike) -> None:
    import torch
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as fh:
        torch.save(obj, fh)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)
    _fsync_dir(path.parent)


# Ported from pilot/cxr_pilot/prelim.py canvas_payload_sha256 (6a0dbecf).
def array_payload_sha256(mm, chunk: int = 64) -> str:
    """SHA-256 of an array's payload (all rows in order, C-contiguous bytes; the .npy header is excluded)."""
    import numpy as np
    h = hashlib.sha256()
    for i in range(0, mm.shape[0], chunk):
        h.update(np.ascontiguousarray(mm[i:i + chunk]).tobytes())
    return h.hexdigest()


class StageStore:
    """Ported from pilot/cxr_pilot/prelim.py StageStore (6a0dbecf), schema renamed to ``isic2017.stage/1``.

    A stage's outputs are written (each atomically), then its receipt ``stage_<name>.json`` is published LAST with every
    member's SHA-256 and the run identity. A stage counts as complete only when its receipt exists, has the schema and
    the stage name, carries the same identity, lists EXACTLY the required members (64-hex digests), and every member
    re-hashes equal; otherwise the stage is recomputed. A receipt under another identity raises."""

    def __init__(self, root: str | os.PathLike, identity: dict) -> None:
        self.root = Path(root)
        self.identity = json.loads(json.dumps(identity, sort_keys=True, default=_json_default))

    def receipt(self, name: str) -> Path:
        return self.root / f"stage_{name}.json"

    def key(self, member: str | os.PathLike) -> str:
        p = Path(member)
        return p.name if p.parent == self.root else str(p)

    def done(self, name: str, required: list[str | os.PathLike]) -> bool:
        if not required:
            raise ValueError("a stage needs a non-empty required member list")
        f = self.receipt(name)
        if not f.exists():
            return False
        try:
            rec = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False
        if not isinstance(rec, dict) or rec.get("schema") != STAGE_SCHEMA or rec.get("stage") != name:
            return False
        if rec.get("identity") != self.identity:
            raise RuntimeError(f"{f.name}: written under another run identity; refusing to reuse or overwrite it")
        members = rec.get("members")
        if not isinstance(members, dict) or set(members) != {self.key(m) for m in required}:
            return False
        for member, digest in members.items():
            if not (isinstance(digest, str) and len(digest) == 64 and set(digest) <= _HEX):
                return False
            p = Path(member) if os.path.isabs(member) else self.root / member
            if not p.is_file() or file_sha256(p) != digest:
                return False
        return True

    def commit(self, name: str, members: list[str | os.PathLike], extra: dict | None = None) -> dict:
        if not members:
            raise ValueError("a stage needs at least one member")
        digests = {self.key(m): file_sha256(m) for m in members}
        rec = {"schema": STAGE_SCHEMA, "stage": name, "identity": self.identity, "members": digests, **(extra or {})}
        atomic_write_json(self.receipt(name), rec)
        return rec


def code_sha256(files: list[str]) -> dict[str, str]:
    """SHA-256 of each named repository file (relative paths), bound into run identities."""
    return {f: file_sha256(REPO / f) for f in files}
