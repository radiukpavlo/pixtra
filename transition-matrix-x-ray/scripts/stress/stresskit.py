#!/usr/bin/env python3
"""Helpers for the CPU, data and library-matrix modules of the stress suite (cpu_*.py, io_bench.py, formats.py,
libs_matrix.py). common.py stays the suite-wide contract; this module only adds what those modules share.

Child processes: a module that must isolate a crash-prone case calls child_call(__file__, args, NAME, timeout).
That re-runs the same script as `--child NAME` under common.run (timeout, exit code, stream tails); the child
runs registry[NAME](args) and writes its JSON result to the file named by $STRESS_CHILD_RESULT.
"""
from __future__ import annotations

import argparse
import functools
import json
import os
import shlex
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import common

# common.Result records common.git_state() in every JSON file. Over the E: bind mount one `git status` takes about
# 0.8 s, and about 12 s on the first call in a container (it refreshes .git/index). The repository does not change
# while a module runs, so the first answer is reused for the life of the process (reported to S0).
common.git_state = functools.cache(common.git_state)

SEGFAULT_CODES = (-11, 139)   # SIGSEGV seen directly (-11) or through a shell (128 + 11)
OOM_CODES = (-9, 137)         # SIGKILL, typically the kernel's OOM killer, directly or through a shell


def short(text: object, limit: int = 240) -> str:
    """One-line, bounded message for JSON records."""
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


def add_child_flag(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--child", default="", help=argparse.SUPPRESS)


def child_entry(args: argparse.Namespace, registry: dict[str, Callable[[argparse.Namespace], dict]]) -> bool:
    """In a child process (--child NAME): run registry[NAME](args), store its JSON result, return True."""
    if not args.child:
        return False
    result = registry[args.child](args)
    text = json.dumps(result, default=str)
    target = os.environ.get("STRESS_CHILD_RESULT")
    if target:
        Path(target).write_text(text + "\n", encoding="utf-8")
    print(text[-1500:], flush=True)   # a readable tail; the file holds the complete record
    return True


def last_json(text: str) -> dict | None:
    for line in reversed(text.strip().splitlines()):
        if line.startswith("{"):
            try:
                return json.loads(line)
            except ValueError:
                return None
    return None


def child_call(script: str, args: argparse.Namespace, name: str, timeout_s: float,
               extra: list[str] | None = None) -> dict:
    """Run `script --child NAME` in a fresh interpreter under common.run (rule 10: timeout, exit code, no segfault)."""
    result_file = common.scratch("cache", args.run_id) / "child" / f"{Path(script).stem}_{name}_{os.getpid()}.json"
    result_file.parent.mkdir(parents=True, exist_ok=True)
    result_file.unlink(missing_ok=True)
    cmd = [sys.executable, script, "--out", args.out, "--run-id", args.run_id, "--child", name, *(extra or [])]
    if args.smoke:
        cmd.append("--smoke")
    res = common.run(cmd, timeout_s, env={"STRESS_CHILD_RESULT": str(result_file)})
    try:
        res["result"] = json.loads(result_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        res["result"] = last_json(res["stdout_tail"])
    result_file.unlink(missing_ok=True)
    res["segfault"] = res["returncode"] in SEGFAULT_CODES
    return res


def sh(script: str, timeout_s: float) -> dict:
    """A bash pipeline under common.run, with pipefail so a failing stage fails the whole command."""
    return common.run(["bash", "-c", "set -o pipefail; " + script], timeout_s)


def q(path: object) -> str:
    return shlex.quote(str(path))


def perf_check(r: common.Result, args: argparse.Namespace, name: str, value: Any, op: str, threshold: Any) -> None:
    """Performance thresholds apply to full runs only: smoke sizes on a shared machine make timings meaningless."""
    if args.smoke:
        r.data["metrics"].setdefault("perf_criteria_not_evaluated_in_smoke", {})[name] = {
            "value": value, "op": op, "threshold": threshold}
    else:
        r.check(name, value, op, threshold)


def blas_pools() -> list[dict]:
    """Compact threadpoolctl.threadpool_info(): API, library, version and threads per pool."""
    from threadpoolctl import threadpool_info
    keys = ("user_api", "internal_api", "prefix", "version", "num_threads", "threading_layer", "architecture")
    return [{k: pool.get(k) for k in keys if k in pool} for pool in threadpool_info()]


def memory_state() -> dict:
    """`free -g` rows (as the prompt asks) plus exact byte counts from psutil."""
    import psutil
    state: dict[str, Any] = {}
    proc = subprocess.run(["free", "-g"], capture_output=True, text=True, check=False)
    for line in proc.stdout.splitlines():
        cols = line.split()
        if cols and cols[0] in ("Mem:", "Swap:"):
            state[f"free_g_{cols[0][:-1].lower()}"] = {"total": int(cols[1]), "used": int(cols[2]), "free": int(cols[3])}
    vm, swap = psutil.virtual_memory(), psutil.swap_memory()
    state["mem_used_gib"] = round(vm.used / 2**30, 2)
    state["mem_available_gib"] = round(vm.available / 2**30, 2)
    state["swap_used_gib"] = round(swap.used / 2**30, 2)
    return state


def cgroup_memory_events() -> dict:
    """The container cgroup's memory.events counters (oom, oom_kill, ...), or {} where unavailable."""
    try:
        text = Path("/sys/fs/cgroup/memory.events").read_text(encoding="utf-8")
    except OSError:
        return {}
    return {k: int(v) for k, v in (line.split() for line in text.splitlines() if line.strip())}


def shm_used_bytes() -> int:
    stat = os.statvfs("/dev/shm")
    return (stat.f_blocks - stat.f_bfree) * stat.f_frsize


def drop_file_cache(path: Path) -> bool:
    """Ask the kernel to drop one file's page cache (posix_fadvise DONTNEED via GNU dd); advisory only."""
    proc = subprocess.run(["dd", f"if={path}", "iflag=nocache", "count=0", "status=none"],
                          capture_output=True, text=True, check=False)
    return proc.returncode == 0


def free_gib(path: Path) -> float:
    stat = os.statvfs(path)
    return round(stat.f_bavail * stat.f_frsize / 2**30, 2)
