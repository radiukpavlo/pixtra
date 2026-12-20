#!/usr/bin/env python3
"""Code transfer without a push (MeluXina plan 3.1; open question M1 proposes this subset).

``pack`` (on the PC, in the lane's clone): ``git archive`` of one commit restricted to the paths the ISIC study needs
(``isic/``, ``src/cxr_audit/``, ``configs/v4/``, ``pyproject.toml``, ``uv.lock``, ``.python-version``; no pilot/, no
data, no protocol records) into ``isic-code-<commit12>.tar``, plus ``<tar>.manifest.json`` with the commit, the path
list and every member's SHA-256. The working tree must be clean and HEAD must equal the commit.

``unpack`` (on MeluXina): extract the tar into ``<dest>/<commit>`` (which must not exist), refusing unsafe member names,
then re-hash every file against the manifest; any difference, missing or extra file stops. Exploratory study tooling.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import tarfile
from pathlib import Path

PATHS = ("isic", "src/cxr_audit", "configs/v4", "pyproject.toml", "uv.lock", ".python-version")
SCHEMA = "isic2017.code_archive/1"


class ArchiveStop(RuntimeError):
    pass


def _git(repo: Path, *args: str) -> str:
    r = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=False)
    if r.returncode != 0:
        raise ArchiveStop(f"git {args[0]} failed: {r.stderr.strip()[:200]}")
    return r.stdout


def _members(tf: tarfile.TarFile) -> dict[str, str]:
    out = {}
    for m in tf.getmembers():
        if m.name.startswith("/") or ".." in Path(m.name).parts or m.issym() or m.islnk():
            raise ArchiveStop(f"unsafe member {m.name!r}")
        if m.isfile():
            out[m.name] = hashlib.sha256(tf.extractfile(m).read()).hexdigest()
    return out


def pack(repo: str | Path, commit: str, out_dir: str | Path, paths: tuple[str, ...] = PATHS) -> Path:
    repo = Path(repo)
    full = _git(repo, "rev-parse", "--verify", f"{commit}^{{commit}}").strip()
    if _git(repo, "rev-parse", "HEAD").strip() != full:
        raise ArchiveStop("HEAD is not the commit to pack")
    if _git(repo, "status", "--porcelain", "--untracked-files=no").strip():
        raise ArchiveStop("the working tree has tracked changes")
    for p in paths:
        if not _git(repo, "ls-tree", "--name-only", full, "--", p).strip():
            raise ArchiveStop(f"{p} is not in the commit")
    out = Path(out_dir) / f"isic-code-{full[:12]}.tar"
    if out.exists():
        raise ArchiveStop(f"{out.name} exists")
    out.parent.mkdir(parents=True, exist_ok=True)
    _git(repo, "archive", "--format=tar", f"--output={out}", full, "--", *paths)
    with tarfile.open(out) as tf:
        members = _members(tf)
    manifest = {"schema": SCHEMA, "commit": full, "paths": list(paths), "members": members,
                "tar_sha256": hashlib.sha256(out.read_bytes()).hexdigest()}
    Path(str(out) + ".manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n",
                                                 encoding="utf-8", newline="\n")
    return out


def unpack(tar: str | Path, manifest: str | Path, dest_root: str | Path) -> Path:
    man = json.loads(Path(manifest).read_text(encoding="utf-8"))
    if man.get("schema") != SCHEMA:
        raise ArchiveStop("not a code-archive manifest")
    if hashlib.sha256(Path(tar).read_bytes()).hexdigest() != man["tar_sha256"]:
        raise ArchiveStop("the tar differs from its manifest")
    dest = Path(dest_root) / man["commit"]
    if dest.exists():
        raise ArchiveStop(f"{dest} exists")
    with tarfile.open(tar) as tf:
        if _members(tf) != man["members"]:
            raise ArchiveStop("the tar members differ from the manifest")
        dest.mkdir(parents=True)
        tf.extractall(dest, filter="data")
    found = {str(p.relative_to(dest)).replace("\\", "/"): hashlib.sha256(p.read_bytes()).hexdigest()
             for p in dest.rglob("*") if p.is_file()}
    if found != man["members"]:
        raise ArchiveStop("the unpacked files differ from the manifest")
    (dest / "CODE_COMMIT").write_text(man["commit"] + "\n", encoding="utf-8", newline="\n")
    return dest


ALLOWED_EXTRA = (".venv/", "CODE_COMMIT")


def verify_tree(code_dir: str | Path, manifest: str | Path) -> str:
    """Before every job: each manifest member is present with its SHA-256; files beyond the manifest are allowed
    only under ``.venv/``, in ``__pycache__`` folders or as ``CODE_COMMIT``. Returns the commit."""
    man = json.loads(Path(manifest).read_text(encoding="utf-8"))
    d = Path(code_dir)
    if man.get("schema") != SCHEMA or (d / "CODE_COMMIT").read_text(encoding="utf-8").strip() != man["commit"]:
        raise ArchiveStop("the code folder does not belong to this manifest")
    for name, digest in man["members"].items():
        f = d / name
        if not f.is_file() or hashlib.sha256(f.read_bytes()).hexdigest() != digest:
            raise ArchiveStop(f"{name} differs from the manifest")
    for p in d.rglob("*"):
        rel = str(p.relative_to(d)).replace("\\", "/")
        if p.is_file() and rel not in man["members"] and not rel.startswith(ALLOWED_EXTRA)                 and "__pycache__" not in Path(rel).parts:
            raise ArchiveStop(f"unexpected file {rel}")
    return man["commit"]

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p1 = sub.add_parser("pack")
    p1.add_argument("--repo", required=True)
    p1.add_argument("--commit", required=True)
    p1.add_argument("--out", required=True)
    p2 = sub.add_parser("unpack")
    p2.add_argument("--tar", required=True)
    p2.add_argument("--manifest", required=True)
    p2.add_argument("--dest", required=True)
    p3 = sub.add_parser("verify")
    p3.add_argument("--code-dir", required=True)
    p3.add_argument("--manifest", required=True)
    a = ap.parse_args(argv)
    try:
        if a.cmd == "pack":
            print(pack(a.repo, a.commit, a.out))
        elif a.cmd == "unpack":
            print(unpack(a.tar, a.manifest, a.dest))
        else:
            print(f"CODE_OK {verify_tree(a.code_dir, a.manifest)}")
    except ArchiveStop as exc:
        print(f"ARCHIVE_STOP {exc}")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
