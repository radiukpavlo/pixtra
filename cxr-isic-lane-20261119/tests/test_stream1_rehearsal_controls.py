"""Binding B3 commit 2b' (requests/20261112-073500Z and -080400Z): the launcher V9.3 and runner V10 self-controls,
run from the repository layout.

Each control file installs process-global fences (socket and resolver entry points, a subprocess allowlist, a
`modal` None sentinel), so each runs in its own interpreter (`-X utf8 -I -B`), never inside this pytest process.
The sealed V9.1 and V9 control files stay byte-exact as historical evidence; a SUPERSEDED note in each sealed folder
points here.
- tests/rehearsal_controls/rehearsal_launcher_controls.py: the launcher from src/ (IMAGE_ID bound, image_mismatch,
  WORKER_SDK_IDENTITY bound to "1.6.1" by Step E, blob_host in the collected record). FAKE SDK; no modal.
- tests/rehearsal_controls/modal_client_runner_controls.py: the runner V10 from scripts/host (the /state checks that
  need no Docker: a FAKE docker callable). It is a Windows host tool and its RealFinalControls read the real
  requests folder, so it runs on the Windows host only and is skipped elsewhere.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

CONTROLS = Path(__file__).resolve().parent / "rehearsal_controls"
REPO = CONTROLS.parents[1]
TIMEOUT_S = 900


def _run_controls(name: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-X", "utf8", "-I", "-B", str(CONTROLS / name), "-v"], cwd=REPO,
                          capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=TIMEOUT_S,
                          check=False)


def _assert_passed(done: subprocess.CompletedProcess) -> None:
    tail = (done.stdout[-4000:] + "\n---- stderr ----\n" + done.stderr[-8000:])
    assert done.returncode == 0, tail
    assert "\nOK" in done.stderr, tail   # unittest's summary line: OK, or OK (skipped=N)


def test_the_launcher_controls_pass_from_the_repository_layout():
    _assert_passed(_run_controls("rehearsal_launcher_controls.py"))


@pytest.mark.skipif(sys.platform != "win32", reason="the runner is a Windows host tool; run it on the host Python")
def test_the_runner_v10_controls_pass_from_the_repository_layout():
    _assert_passed(_run_controls("modal_client_runner_controls.py"))


def test_the_control_copies_are_not_collected_by_pytest():
    assert sorted(p.name for p in CONTROLS.glob("*.py")) == ["modal_client_runner_controls.py",
                                                            "rehearsal_launcher_controls.py"]
    assert not any(p.name.startswith("test_") or p.name.endswith("_test.py") for p in CONTROLS.iterdir())
