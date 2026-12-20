#!/usr/bin/env python3
"""E01, container half: the connectivity checks that can run inside a container (docs/STRESS_TEST_AGENTS_PROMPT.md, S5).

Phases (each a separate `docker compose run --rm cxr ...`, so "read" runs in a new container):
  write  GPU UUID (NVML), configs/runtime.env values, mount points, Git state, OS facts; writes a random token to
         /workspace/data/stress/<run_id>/persist.txt (data volume) and a marker to
         /archive/stress/<run_id>/from_container.txt (bind of __PIXTRA_DRIVE_ROOT_82179DA17054__\\cxr-archive); reads from_host.txt if the
         host runner wrote it. Result: E01_container_write.json (holds the token, in the artifacts volume).
  read   the same checks, then verifies persist.txt: same token as the write phase, written by another container.
         Result: E01_container.json, which folds in the write phase.
  all    both in one container (cross-container persistence is then not demonstrated). Result: E01_container.json.

The host half (S0's runner) compares the GPU UUID with `nvidia-smi -L`, the Git commit with Windows Git, checks
__PIXTRA_DRIVE_ROOT_82179DA17054__\\cxr-archive\\stress\\<run_id>\\from_container.txt, published ports and the Resource Saver wake-up latency.
"""
from __future__ import annotations

import json
import os
import platform
import secrets
import socket
import subprocess
from pathlib import Path

from common import REPO, Result, git_state, parse_args, scratch, utc_now, wanted

MOUNTS = ("/workspace", "/workspace/data", "/workspace/artifacts", "/cache")   # verify_environment.REQUIRED_MOUNTS


def nvml_gpu() -> dict:
    try:
        import pynvml
        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        return {"uuid": pynvml.nvmlDeviceGetUUID(handle), "name": pynvml.nvmlDeviceGetName(handle),
                "driver": pynvml.nvmlSystemGetDriverVersion(), "count": pynvml.nvmlDeviceGetCount()}
    except Exception as exc:  # noqa: BLE001 - recorded, not raised
        return {"error": f"{type(exc).__name__}: {exc}"}


def nvidia_smi_list() -> str | None:
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=30, check=False)
        return (out.stdout or out.stderr).strip()
    except (OSError, subprocess.TimeoutExpired) as exc:
        return f"unavailable: {exc}"


def runtime_env() -> dict:
    """Every KEY=VALUE line of configs/runtime.env must be present in the container with the same value."""
    expected = {}
    for line in (REPO / "configs/runtime.env").read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            expected[key.strip()] = value.strip()
    mismatched = {k: {"file": v, "container": os.environ.get(k)} for k, v in expected.items() if os.environ.get(k) != v}
    return {"n_variables": len(expected), "mismatched": mismatched}


def os_release() -> dict:
    facts = {}
    try:
        for line in Path("/etc/os-release").read_text(encoding="utf-8").splitlines():
            if "=" in line:
                key, value = line.split("=", 1)
                facts[key] = value.strip('"')
    except OSError as exc:
        facts["error"] = str(exc)
    return {k: facts.get(k) for k in ("PRETTY_NAME", "ID", "VERSION_ID", "error") if k in facts}


def common_checks(r: Result) -> dict:
    """Checks shared by every phase; returns the facts the host half compares."""
    gpu = r.metric("gpu_nvml", nvml_gpu())
    r.metric("nvidia_smi_L", nvidia_smi_list())
    r.check("gpu_uuid_read_via_nvml", str(gpu.get("uuid", "")).startswith("GPU-"), "==", True)
    env = r.metric("runtime_env", runtime_env())
    r.check("runtime_env_mismatches", len(env["mismatched"]), "==", 0)
    mounts = r.metric("mounts", {p: os.path.ismount(p) for p in MOUNTS} | {"/archive": os.path.ismount("/archive")})
    for path in MOUNTS:
        r.check(f"mount_point:{path}", mounts[path], "==", True)
    git = r.metric("git", git_state())
    r.check("git_commit_readable", bool(git.get("commit")), "==", True)
    r.metric("os_release", os_release())
    r.metric("uname_r", platform.release())
    r.metric("hostname", socket.gethostname())
    return {"gpu_uuid": gpu.get("uuid"), "git_commit": git.get("commit"), "git_dirty": git.get("dirty")}


def write_markers(r: Result, run_id: str) -> str:
    """The persistence token (data volume) and the Windows-visibility marker (archive bind)."""
    token = secrets.token_hex(16)
    record = {"token": token, "hostname": socket.gethostname(), "utc": utc_now()}
    persist = scratch("data", run_id) / "persist.txt"
    persist.write_text(json.dumps(record) + "\n", encoding="utf-8")
    marker = scratch("archive", run_id) / "from_container.txt"
    marker.write_text(f"written by container {record['hostname']} at {record['utc']} token {token}\n", encoding="utf-8")
    r.metric("persist_file", str(persist))
    r.metric("archive_marker", {"container_path": str(marker),
                                "windows_path": f"__PIXTRA_DRIVE_ROOT_82179DA17054__\\cxr-archive\\stress\\{run_id}\\from_container.txt",
                                "content": marker.read_text(encoding="utf-8").strip()})
    r.check("archive_marker_read_back", token in marker.read_text(encoding="utf-8"), "==", True)
    r.metric("token", token)
    return token


def read_host_marker(r: Result, run_id: str) -> None:
    path = Path("/archive/stress") / run_id / "from_host.txt"
    if path.exists():
        content = path.read_text(encoding="utf-8-sig").strip()
        r.metric("from_host", {"present": True, "content": content[:500]})
        r.check("from_host_readable", bool(content), "==", True)
    else:
        r.metric("from_host", {"present": False})
        r.note(f"{path} absent: the host runner writes it before this phase to test Windows -> container visibility.")


def main() -> int:
    def add(p):
        p.add_argument("--phase", choices=("write", "read", "all"), default="all")
    args = parse_args(__doc__.splitlines()[0], add)
    test_id = "E01_container_write" if args.phase == "write" else "E01_container"
    if not wanted(args, "E01") and not wanted(args, test_id):
        return 0
    with Result(args, test_id, "S5", {"phase": args.phase}) as r:
        facts = common_checks(r)
        read_host_marker(r, args.run_id)
        if args.phase in ("write", "all"):
            facts["token"] = write_markers(r, args.run_id)
        if args.phase in ("read", "all"):
            persist = scratch("data", args.run_id) / "persist.txt"
            stored = json.loads(persist.read_text(encoding="utf-8")) if persist.exists() else {}
            r.metric("persist_record", stored)
            if args.phase == "read":
                prior = {}
                try:
                    prior = json.loads((Path(args.out) / "E01_container_write.json").read_text(encoding="utf-8"))
                except (OSError, ValueError) as exc:
                    r.error(f"write-phase result unreadable: {exc}")
                r.metric("write_phase", {"verdict": prior.get("verdict"), "started_utc": prior.get("started_utc"),
                                         "criteria_failed": [k for k, c in prior.get("criteria", {}).items()
                                                             if not c.get("pass")]})
                r.check("persist_token_matches_write_phase", stored.get("token"), "==",
                        prior.get("metrics", {}).get("token", "missing"))
                r.check("persist_written_by_another_container", stored.get("hostname") != socket.gethostname(),
                        "==", True)
                r.check("write_phase_passed", prior.get("verdict"), "==", "PASS")
            else:
                r.check("persist_token_matches", stored.get("token"), "==", facts.get("token"))
                r.note("phase=all: persistence checked within one container only; use write then read for E01.")
        print("[E01] host comparison facts: " + json.dumps(facts), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
