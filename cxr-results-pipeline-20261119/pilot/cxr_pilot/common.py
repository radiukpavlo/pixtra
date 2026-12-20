"""Shared utilities for the pilot: configuration, hashing, manifests, logging and the partition firewall."""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import logging
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any, Iterable

import yaml

REPO = Path(__file__).resolve().parents[2]
PILOT = REPO / "pilot"
DEFAULT_CONFIG = PILOT / "configs" / "pilot01.yaml"

SEALED_SPLITS = ("validation", "test")


def load_config(path: str | os.PathLike | None = None) -> dict:
    p = Path(path) if path else DEFAULT_CONFIG
    with p.open(encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    cfg["_config_path"] = str(p)
    cfg["_config_sha256"] = sha256_file(p)
    return cfg


def paths(cfg: dict) -> dict[str, Path]:
    return {k: Path(v) for k, v in cfg["paths"].items()}


def ensure_dirs(cfg: dict) -> dict[str, Path]:
    p = paths(cfg)
    for key in ("cache", "artifacts", "results"):
        p[key].mkdir(parents=True, exist_ok=True)
    return p


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: str | os.PathLike, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def hash_ids(ids: Iterable[str]) -> str:
    """Ordered-identifier hash (SPECIFICATION.md 7.1): SHA-256 of the newline-joined identifiers."""
    return sha256_text("\n".join(ids))


def rank_key(salt: str, *parts: str) -> str:
    return sha256_text(salt + "|".join(parts))


def code_digest() -> dict[str, str]:
    """SHA-256 of every pilot source file, so an uncommitted run is still traceable."""
    files = sorted(list((PILOT / "cxr_pilot").glob("*.py")) + list((PILOT / "steps").glob("*.py"))
                   + list((PILOT / "configs").glob("*.yaml")))
    return {str(f.relative_to(REPO)).replace("\\", "/"): sha256_file(f) for f in files}


def git_state() -> dict[str, Any]:
    def run(*args: str) -> str:
        try:
            return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True, timeout=30).stdout.strip()
        except Exception as exc:  # pragma: no cover - git absent
            return f"unavailable: {exc}"
    return {"commit": run("rev-parse", "HEAD"), "dirty": bool(run("status", "--porcelain"))}


def environment() -> dict[str, Any]:
    env: dict[str, Any] = {"python": sys.version.split()[0], "platform": platform.platform()}
    for mod in ("numpy", "scipy", "pandas", "pyarrow", "sklearn", "torch", "torchvision", "PIL"):
        try:
            m = __import__(mod)
            env[mod] = getattr(m, "__version__", "?")
        except Exception:
            env[mod] = None
    try:
        import torch
        if torch.cuda.is_available():
            env["cuda_device"] = torch.cuda.get_device_name(0)
            env["cuda"] = torch.version.cuda
            env["cudnn"] = torch.backends.cudnn.version()
    except Exception:
        pass
    for k in ("CUDA_VISIBLE_DEVICES", "CUBLAS_WORKSPACE_CONFIG", "OMP_NUM_THREADS", "PYTHONHASHSEED",
              "PYTORCH_CUDA_ALLOC_CONF"):
        env[k] = os.environ.get(k)
    return env


def now_utc() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def write_json(path: str | os.PathLike, obj: Any) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, sort_keys=False, default=_json_default, ensure_ascii=False)
        fh.write("\n")
    tmp.replace(p)


def read_json(path: str | os.PathLike) -> Any:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _json_default(o: Any) -> Any:
    try:
        import numpy as np
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return None if not np.isfinite(o) else float(o)
        if isinstance(o, np.bool_):
            return bool(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
    except Exception:
        pass
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"not JSON serialisable: {type(o)}")


def write_manifest(path: str | os.PathLike, cfg: dict, step: str, inputs: dict[str, str],
                   outputs: dict[str, str], extra: dict | None = None) -> None:
    """Run manifest: step, config hash, code digest, git state, environment, input and output hashes."""
    write_json(path, {
        "run_id": cfg["run_id"], "step": step, "finished_utc": now_utc(),
        "config": cfg["_config_path"], "config_sha256": cfg["_config_sha256"],
        "git": git_state(), "code_sha256": code_digest(), "environment": environment(),
        "inputs": inputs, "outputs": outputs, **(extra or {}),
    })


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


def assert_train_only(splits: Iterable[str]) -> None:
    """Partition firewall: the pilot may only ever hold official `train` rows."""
    bad = sorted(set(splits) - {"train"})
    if bad:
        raise RuntimeError(f"sealed partition rows reached the pilot: {bad}")
