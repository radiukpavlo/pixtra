"""Synthetic stub runs of isic/scripts/first_login_readonly.sh (review 095604Z M1): the site commands are stubs on
PATH, the project folders are temporary; no network, no site. Exploratory, not pre-registered."""
from __future__ import annotations

import subprocess
from pathlib import Path

import pytest
from test_isic2017_inc2 import _usable_bash

ISIC = Path(__file__).resolve().parents[1]
SCRIPT = ISIC / "scripts" / "first_login_readonly.sh"

# Each stub prints a little output and exits with STUB_<NAME>_RC (default 0); STUB_<NAME>_LINES makes it long.
_STUB = """#!/bin/bash
n=$(basename "$0" | tr 'a-z' 'A-Z')
rc_var="STUB_${n}_RC"; lines_var="STUB_${n}_LINES"
lines=${!lines_var:-0}
case "$n" in
    SCONTROL) printf 'PreemptMode = REQUEUE\\nJobRequeue = 1\\nPartitionName=gpu\\nMaxTime=2-00:00:00\\n' ;;
    CURL) printf '200' ;;
    *) echo "$n stub output" ;;
esac
i=0; while [ "$i" -lt "$lines" ]; do echo "line $i of a long output"; i=$((i + 1)); done
exit "${!rc_var:-0}"
"""


def _run(tmp_path: Path, make_dirs: bool = True, **env: str) -> subprocess.CompletedProcess:
    bash = _usable_bash()
    stubs = tmp_path / "stubs"
    stubs.mkdir(exist_ok=True)
    for name in ("sinfo", "scontrol", "sacctmgr", "sacct", "curl"):
        (stubs / name).write_bytes(_STUB.encode())
    for d in ("home/__PIXTRA_HPC_ACCOUNT_965B93152EC6__", "scratch/__PIXTRA_HPC_ACCOUNT_965B93152EC6__") if make_dirs else ():
        (tmp_path / "project" / d).mkdir(parents=True, exist_ok=True)
    exports = " ".join(f'{k}="{v}"' for k, v in env.items())
    script = ('to_posix() { if command -v cygpath >/dev/null 2>&1; then cygpath -u "$1"; else echo "$1"; fi; }; '
              'chmod +x "$1"/* 2>/dev/null; export PATH="$(to_posix "$1"):$PATH"; '
              'export ISIC_PROJECT_BASE="$(to_posix "$2")"; ' + (f"export {exports}; " if exports else "")
              + 'exec bash "$3"')
    return subprocess.run([bash, "-c", script, "x", stubs.as_posix(), (tmp_path / "project").as_posix(),
                           SCRIPT.as_posix()], capture_output=True, text=True, check=False, timeout=300)


def _last(r: subprocess.CompletedProcess) -> str:
    return r.stdout.strip().splitlines()[-1]


def test_all_required_checks_pass_with_stubs(tmp_path):
    r = _run(tmp_path)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    assert _last(r).startswith("FIRST_LOGIN_READONLY_PASS")


def test_long_output_does_not_fail_a_check(tmp_path):
    r = _run(tmp_path, STUB_SINFO_LINES="5000", STUB_SCONTROL_LINES="5000")
    assert r.returncode == 0 and _last(r).startswith("FIRST_LOGIN_READONLY_PASS"), r.stdout[-2000:]
    assert "line 4999 of a long output" not in r.stdout                  # trimmed for display only


@pytest.mark.parametrize(("env", "label"), [
    ({"STUB_SACCTMGR_RC": "1"}, "associations"),                         # a failing required command
    ({"STUB_SCONTROL_RC": "1"}, "scheduler settings"),                   # a producer failing under grep
    ({"STUB_CURL_RC": "6"}, "https https://pypi.org/simple/"),           # curl's own exit code
    ({"STUB_SACCT_RC": "1"}, "accounting"),
])
def test_a_failed_required_check_gives_incomplete_and_nonzero(tmp_path, env, label):
    r = _run(tmp_path, **env)
    assert r.returncode == 1, r.stdout[-2000:]
    last = _last(r)
    assert last.startswith("FIRST_LOGIN_READONLY_INCOMPLETE") and label in last, last
    assert "FIRST_LOGIN_READONLY_PASS" not in r.stdout


def test_missing_project_path_is_a_failure(tmp_path):
    r = _run(tmp_path)
    assert r.returncode == 0
    (tmp_path / "project" / "scratch" / "__PIXTRA_HPC_ACCOUNT_965B93152EC6__").rmdir()
    r = _run(tmp_path, make_dirs=False)
    assert r.returncode == 1 and "project paths" in _last(r)
