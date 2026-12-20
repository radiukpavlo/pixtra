"""Offline self-controls for the Modal client runner V10, run from the repository layout (binding B3 commit 2b').

Commit 2b' (requests/20261112-073500Z and -080400Z): this is a copy of the sealed V9 file
scripts/host/modal_client_runner_source_v9_20261111t1820z/modal_client_runner_selfcontrols.py (107189 B,
b898fa03...6ac7), which stays byte-exact as historical evidence. Changes from that file:
- It loads the runner V10 (commit 5) and its in-container script from
  scripts/host/modal_client_runner_source_v10_20261112t0800z, found from the repository root.
- V10 /state (PI FINAL 0930 Q21 = A): every fake manifest names state_host_dir, a temp state folder OUTSIDE the
  fixture folder (which holds the token file's parent) with modal_ledger.csv and the pinned configs/v4/cloud.yaml
  bytes. The argv control expects the fifth mount. FakeDocker answers `volume inspect` for the volumes it is given.
- StateControls (new): the bind and volume modes, the layout, link, repository, overlap and --state-dir refusals
  (all before any docker command, or before the launch for a missing volume), and the after-run ledger reading.
- The sealed V9 draft manifest has no state_host_dir, so V10 refuses it by schema.
- B4 commit 9 (Codex binding review finding 3): FakeDocker's default container record carries fake state_ledger
  readings; the volume control requires them as state.before/after (ledger_bytes, ledger_sha256), a missing or
  untrusted reading is never a pass, the end-to-end volume run records the actual hashes of a stand-in /state
  ledger, and ContainerControls check the read-only ledger_reading (its /state is a temp folder).
- B4 commit 10 (Codex binding review finding 4): a repeated --state-dir, the --state-dir=VALUE form and argparse
  abbreviations refuse before any docker command; a launcher-shaped default parser shows why.
tests/test_stream1_rehearsal_controls.py runs this file in its own interpreter, because its fences are
process-global; it runs on the Windows host only (a host tool; RealFinalControls read the real requests folder).

The sealed V9 description follows.
FAKE values only: a fake token, fake action manifests, fake PI FINAL files in a temp folder
(the real requests folder is only READ, for the negative controls), a fake gate, a fake
download and a FAKE docker runner (a Python callable; no docker binary is run). No Modal, no
SDK, no real token or credential file, no DPAPI.

V2-F8: the fences are installed at the top of this file, BEFORE any subject is loaded:
every socket constructor and resolver, os.system and os.popen raise, and subprocess.Popen
only starts the approved fake children ([this Python, -S, -P, -B, -m, cxr_fake.ok|leak]).
Each fake child installs its own socket fence before doing anything else.
V5-3: the parent fences one list (NET_NAMES: constructors, forward and reverse resolvers and
network entry points) on BOTH socket and _socket, and every child fences the same list.
V5-2: a child starts only as the ONE admitted invocation (_admitted_child): the exact
environment and search path, the admitted working folder and the approved fake tree by bytes.
V5-1: FinalizationControls fail the record publication AFTER bytes were written.
V6-1 (V5 fix-check V5-1): the admission baseline is a private, read-only copy; the block gets
a separate caller-owned dict, and the launch uses the baseline's search path, so an in-place
change to the yielded dict refuses. V6-2 (V5-2): the bootstrap reads through the closing
pathlib.Path.read_bytes, and its mutation control requires no ResourceWarning.
V7 (reviewer 2 finding 1): NET_NAMES includes the SocketType constructor alias; the parent
fences it with _FencedSocket on socket and _socket, every child fences it, and both fence
controls require it.
V8 (reviewer 2 fix-check finding 1): the original socket and _socket entry points are recorded
and the socket and shell fences are installed right after importing socket, _socket, os and
subprocess, BEFORE unittest, unittest.mock (asyncio, ssl) or any other module; the subprocess
allowlist follows the stdlib imports (asyncio subclasses subprocess.Popen at import). A control
scans sys.modules for any retained original entry point.
V9 (Q-V8-1 = B; Codex fix-check 6 and reviewer 2 fix-check on V8, finding 1): the subprocess
allowlist is a CLASS, _PopenAllowlist(subprocess.Popen), installed with the early fences BEFORE
unittest, unittest.mock or asyncio, so asyncio.windows_utils.Popen inherits it. Its __init__
runs every admission check before the real base initializer, which only the named owned
primitive _real_launch reaches. Controls prove the asyncio route refuses (and admits only the
approved child) and scan sys.modules for the real Popen or an unchecked subclass of it.

Run from the repository root with the pinned host Python 3.13 (or through tests/test_stream1_rehearsal_controls.py):
    python -X utf8 -I -B tests/rehearsal_controls/modal_client_runner_controls.py -v
"""

from __future__ import annotations

import sys

sys.dont_write_bytecode = True  # never add __pycache__ to the pinned folders
# V8 (reviewer 2 fix-check finding 1): ONLY these four modules are imported before the socket and
# shell fences, so every module imported later (asyncio and ssl through unittest.mock included;
# ssl runs `from socket import socket, create_connection`) binds the fenced objects.
# V9 (Q-V8-1 = B): the class-based process fence is installed there too, so asyncio's
# `class Popen(subprocess.Popen)` subclasses the allowlist, not the real Popen.

import _socket
import os
import socket
import subprocess

_REAL_POPEN = subprocess.Popen

# ---------- V2-F8: fences, before any subject is loaded (V8: before any other import) ----------


class _FencedSocket:
    def __init__(self, *_a, **_k):
        raise AssertionError("network use in offline controls (socket fenced)")


def _fenced(*_a, **_k):
    raise AssertionError("network, shell or real docker use in offline controls")


# V5-3: ONE list of the socket constructor, resolver (forward and reverse) and network entry
# points. The parent fences it on BOTH socket and _socket here, before any subject loads, and
# every fake child fences the same list (CHILD_FENCE is built from this tuple).
# V7: "SocketType" is the same C socket type as "socket" (a constructor alias), so it is fenced too.
NET_NAMES = ("socket", "SocketType", "create_connection", "create_server", "getaddrinfo", "getnameinfo",
             "gethostbyname", "gethostbyname_ex", "gethostbyaddr", "getfqdn", "socketpair",
             "fromfd", "fromshare")
# V8: the ORIGINAL entry-point objects, recorded before the fence replaces them; FenceControls
# requires that no loaded module other than socket and _socket keeps any of them.
_ORIGINAL_ENTRIES = tuple((m.__name__, n, getattr(m, n)) for m in (socket, _socket) for n in NET_NAMES
                          if hasattr(m, n))
for _mod in (socket, _socket):
    for _name in NET_NAMES:
        if hasattr(_mod, _name):
            setattr(_mod, _name, _FencedSocket if _name in ("socket", "SocketType") else _fenced)
os.system = _fenced
os.popen = _fenced


class _PopenAllowlist(_REAL_POPEN):
    """V9 (Q-V8-1 = B): THE parent process fence, a CLASS installed as subprocess.Popen right
    here, with the socket and shell fences and BEFORE unittest, unittest.mock or asyncio is
    imported. Every Popen subclass defined later therefore inherits it, including
    asyncio.windows_utils.Popen, through which the Windows Proactor loop starts every asyncio
    subprocess. __init__ runs ALL admission checks (_admit_popen: argv, options, private
    environment, fake tree, cwd) BEFORE the real base initializer, which it reaches only through
    the named owned primitive _real_launch. A refused instance never ran the base initializer
    (Popen.__del__ returns at once for it)."""

    def __init__(self, args, *a, **k):
        launch_env = _admit_popen(args, a, k)   # raises AssertionError: nothing real is reached
        _real_launch(self, args, **dict(k, env=launch_env))  # V6-1: the baseline, not the caller's dict


def _real_launch(proc, args, **kwargs):
    """V9: the harness's OWN, deliberately named real-launch primitive: the real Popen
    initializer (_REAL_POPEN.__init__). Only _PopenAllowlist.__init__ calls it, after every
    check; the controls replace it with a spy to prove where the real boundary is."""
    _REAL_POPEN.__init__(proc, args, **kwargs)


subprocess.Popen = _PopenAllowlist
# V8: which of these were already imported when the socket fence went in (all must be False)
LOADED_BEFORE_FENCE = {m: m in sys.modules for m in ("unittest", "unittest.mock", "asyncio", "ssl")}

import argparse
import builtins
import contextlib
import gc
import hashlib
import importlib.util
import inspect
import io
import json
import signal
import tempfile
import unittest
import warnings
from pathlib import Path
from types import MappingProxyType
from unittest import mock

try:
    import _winapi
except ImportError:  # not Windows: the junction controls skip
    _winapi = None

REPO = Path(__file__).resolve().parents[2]   # 2b': the repository root
HERE = REPO / "scripts" / "host" / "modal_client_runner_source_v10_20261112t0800z"   # the runner under control
SEALED_V9 = REPO / "scripts" / "host" / "modal_client_runner_source_v9_20261111t1820z"
CLOUD_YAML = REPO / "configs" / "v4" / "cloud.yaml"   # the pinned configuration the state folder must hold
# V5-2: environment names that change Python's import or search path; a controlled base
# environment carries none of them (the container script adds PYTHONPATH and
# PYTHONDONTWRITEBYTECODE itself).
IMPORT_ENV = frozenset({"PYTHONHOME", "PYTHONPATH", "PYTHONSTARTUP", "PYTHONUSERBASE",
                        "PYTHONPLATLIBDIR", "PYTHONEXECUTABLE", "PYTHONSAFEPATH",
                        "PYTHONNOUSERSITE", "PYTHONCASEOK", "PYTHONPYCACHEPREFIX",
                        "PYTHONINSPECT", "PYTHONDONTWRITEBYTECODE"})
APPROVED_CHILD_MODULES = frozenset({"cxr_fake.ok", "cxr_fake.leak", "cxr_fake.probe"})
APPROVED_POPEN_OPTIONS = frozenset({"stdin", "stdout", "stderr", "env", "cwd"})
_ADMISSION: dict = {}


def _admit_popen(args, a: tuple, k: dict) -> dict:
    """V4-R3: the central subprocess allowlist validates the COMPLETE invocation: the exact
    argv list of an approved fake child, no positional options, and exactly the keyword
    options the container script passes (stdin /dev/null, stdout and stderr open binary
    files, an env dict, a cwd). executable, shell and every other option refuse.
    V5-2: the invocation must also be the ONE admitted child (_check_admitted).
    V9: the checks of the former _popen_allowlist function, unchanged; _PopenAllowlist.__init__
    calls them and receives the launch environment (the admitted baseline)."""
    if a or not isinstance(args, list) or not all(isinstance(x, str) for x in args):
        raise AssertionError("unapproved subprocess form in offline controls")
    if (len(args) != 6 or args[:5] != [sys.executable, "-S", "-P", "-B", "-m"]
            or args[5] not in APPROVED_CHILD_MODULES):
        raise AssertionError("unapproved subprocess in offline controls")
    if set(k) != APPROVED_POPEN_OPTIONS:
        raise AssertionError("unapproved subprocess options in offline controls")
    if (k["stdin"] != subprocess.DEVNULL or not isinstance(k["env"], dict) or k["cwd"] is None
            or not all(isinstance(k[s], io.BufferedWriter) for s in ("stdout", "stderr"))):
        raise AssertionError("unapproved subprocess option values in offline controls")
    return _check_admitted(k["env"], k["cwd"])


def _check_admitted(env: dict, cwd) -> dict:
    """V5-2: binds the child to the admitted code and import environment. The env must EQUAL
    the admitted one (base + the container script's PYTHONPATH, PYTHONDONTWRITEBYTECODE and
    the FAKE token keys), so no other PYTHONPATH, search-path or import setting is possible;
    the cwd must be the admitted one; the search path must hold exactly the approved fake
    tree (by bytes) and an empty target, so no other module can answer `-m cxr_fake.<x>` and
    nothing can shadow the stdlib before CHILD_FENCE runs.
    V6-1 (V5-1): the comparison baseline is the PRIVATE read-only admission copy, which no
    caller holds; the search path checked here is the baseline's own PYTHONPATH, which must
    be exactly the admitted snapshot and target; the tree and target checks read those
    paths. Returns a fresh copy of the baseline: the launch uses it, never the caller's dict."""
    adm = _ADMISSION.get("current")
    if adm is None:
        raise AssertionError("no admitted fake child for this subprocess")
    baseline = adm["env"]
    if not isinstance(env, dict) or env != dict(baseline):
        raise AssertionError("child environment differs from the admitted one")
    parts = baseline.get("PYTHONPATH", "").split(os.pathsep)
    if parts != [adm["snap_src"].as_posix(), adm["target"]]:
        raise AssertionError("the search path is not the admitted snapshot and target")
    if Path(cwd).resolve() != adm["cwd"].resolve():
        raise AssertionError("child working folder differs from the admitted one")
    snap = Path(parts[0])
    tree = {p.relative_to(snap).as_posix(): p.read_bytes()
            for p in sorted(snap.rglob("*")) if p.is_file()}
    if tree != FAKE_TREE:
        raise AssertionError("the admitted snapshot is not the approved fake tree")
    if any(Path(parts[1]).iterdir()):
        raise AssertionError("the target on the child search path is not empty")
    return dict(baseline)


def _controlled_base_env() -> dict:
    """V5-2: the host environment without MODAL_* and without any import/search-path name."""
    return {k: v for k, v in os.environ.items()
            if not k.upper().startswith("MODAL_") and k.upper() not in IMPORT_ENV}


@contextlib.contextmanager
def _admitted_child(snap_src: Path, target: str, cwd: Path, base_env: dict):
    """V5-2: admits ONE fake child invocation for this block: the snapshot src, the target,
    the working folder and the exact environment the container script builds from base_env.
    V6-1 (V5-1): the admission keeps a PRIVATE copy behind a read-only view; the block gets a
    separate caller-owned dict, so changing it in place cannot change the baseline."""
    if any(k.upper() in IMPORT_ENV for k in base_env):
        raise AssertionError("the base environment carries an import or search-path setting")
    built = dict(base_env, PYTHONPATH=os.pathsep.join((Path(snap_src).as_posix(), str(target))),
                 PYTHONDONTWRITEBYTECODE="1")
    built["MODAL_TOKEN_ID"], built["MODAL_TOKEN_SECRET"] = FAKE_ID, FAKE_SECRET
    _ADMISSION["current"] = MappingProxyType({
        "env": MappingProxyType(dict(built)), "cwd": Path(cwd), "snap_src": Path(snap_src),
        "target": str(target)})
    try:
        yield dict(built)
    finally:
        _ADMISSION.pop("current", None)


# V9 (Q-V8-1 = B): the socket, shell AND process fences are all installed above, before any
# other import; the class-based allowlist replaced the V8 post-import function.
FENCED_BEFORE_SUBJECTS = {"socket": all(getattr(m, n) is _FencedSocket for m in (socket, _socket)
                                        for n in ("socket", "SocketType")),
                          "resolvers": all(getattr(m, n) in (_fenced, _FencedSocket)
                                           for m in (socket, _socket) for n in NET_NAMES
                                           if hasattr(m, n)),
                          "popen": subprocess.Popen is _PopenAllowlist,
                          "system": os.system is _fenced,
                          "subjects_loaded": "modal_client_runner" in sys.modules}
_REAL_SPEC_FROM_FILE = importlib.util.spec_from_file_location


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


runner = _load("modal_client_runner", HERE / "modal_client_runner.py")
th, drv4, act = runner.load_modules()
th.default_stdin_runner = _fenced
drv4.default_runner = _fenced
drv4.default_free_bytes = _fenced
ic = _load("modal_client_incontainer", HERE / "incontainer" / "modal_client_incontainer.py")

FAKE_ID = "ak-FAKEfake0000000000TEST1"          # FAKE: not a Modal token
FAKE_SECRET = "as-FAKEfake0000000000TEST2"      # FAKE: not a Modal token
FAKE_TOKEN = th.ModalToken(FAKE_ID, FAKE_SECRET)
NEEDLES = th.shared.needles((FAKE_ID, FAKE_SECRET))
FAKE_PI_NAME = "20261111-0000_PI_fake_controls_only_FINAL.md"
FABRICATED_NAME = "20261111-0001_PI_fabricated_offline_control_never_real_FINAL.md"
REAL_1332 = ("20261111-1332_PI_after_resets_standin_stays_integrator_codex_quota_for_reviews_"
             "all_streams_parallel_now_gonogo_21Nov_low_findings_followup_FINAL.md")
REAL_1255 = ("20261111-1255_PI_modal_client_install_at_each_run_token_method_prepare_now_"
             "codex2_12_more_reviews_24_total_read_13Nov_FINAL.md")
REAL_PI_DIR = Path("__PIXTRA_DRIVE_ROOT_EA2A06B54E7E__/GitHub/cxr-coordination/requests")
DRAFT_NAME = "action_manifest.DRAFT_rehearsal_v9.NONLOADABLE.json"
FAKE_CID = hashlib.sha256(b"FAKE container id").hexdigest()
EXPECTED_VERBS_PASS = ["image", "ps", "run", "inspect", "logs", "inspect", "rm"]
# V4-R3: every fake child starts with this fence, BEFORE its body: all socket constructors,
# resolvers and network entry points (socket and _socket), every subprocess/shell/exec/spawn
# entry point (subprocess, os, _winapi.CreateProcess, _posixsubprocess.fork_exec).
CHILD_FENCE = b"""import os
import socket
import subprocess

import _socket


def _no(*_a, **_k):
    raise OSError('fenced in fake child')


for _mod in (socket, _socket):
    for _n in @NET_NAMES@:
        if hasattr(_mod, _n):
            setattr(_mod, _n, _no)
for _n in ('Popen', 'run', 'call', 'check_call', 'check_output', 'getoutput',
           'getstatusoutput'):
    setattr(subprocess, _n, _no)
for _n in ('system', 'popen', 'startfile', 'fork', 'forkpty', 'execv', 'execve', 'execl',
           'execle', 'execlp', 'execlpe', 'execvp', 'execvpe', 'spawnv', 'spawnve', 'spawnl',
           'spawnle', 'spawnlp', 'spawnlpe', 'spawnvp', 'spawnvpe', 'posix_spawn',
           'posix_spawnp'):
    if hasattr(os, _n):
        setattr(os, _n, _no)
try:
    import _winapi
    _winapi.CreateProcess = _no
except ImportError:
    pass
try:
    import _posixsubprocess
    _posixsubprocess.fork_exec = _no
except ImportError:
    pass
""".replace(b"@NET_NAMES@", repr(NET_NAMES).encode("ascii"))
# V4-R3: the probe child calls an entry point ONLY after proving it is the fence itself, so a
# missing fence is reported (UNFENCED) and never reaches a real resolver or process call.
PROBE_BODY = b"""
_T = [(_l, _m, n) for _l, _m in (('socket', socket), ('_socket', _socket)) for n in @NET_NAMES@]
_T += [('subprocess', subprocess, n) for n in ('Popen', 'run', 'call', 'check_call',
       'check_output', 'getoutput', 'getstatusoutput')]
_T += [('os', os, n) for n in ('system', 'popen', 'startfile', 'execv', 'spawnv',
       'posix_spawn', 'fork')]
try:
    import _winapi as _w
    _T.append(('_winapi', _w, 'CreateProcess'))
except ImportError:
    pass
for _label, _mod, _n in _T:
    _obj = getattr(_mod, _n, None)
    if _obj is None:
        print('absent', _label, _n)
    elif _obj is not _no:
        print('UNFENCED', _label, _n)
    else:
        try:
            _obj('fake.invalid')
        except OSError:
            print('blocked', _label, _n)
        else:
            print('NOT_BLOCKED', _label, _n)
""".replace(b"@NET_NAMES@", repr(NET_NAMES).encode("ascii"))


def _has_needle(data) -> bool:
    if isinstance(data, str):
        data = data.encode("utf-8", errors="backslashreplace")
    return any(n in data for n in NEEDLES)


def _files_rows(root: Path) -> list[dict]:
    rows = []
    for p in sorted(root.rglob("*")):
        if p.is_file():
            raw = p.read_bytes()
            rows.append({"path": p.relative_to(root).as_posix(), "bytes": len(raw),
                         "sha256": hashlib.sha256(raw).hexdigest()})
    return rows


# V5-2: the ONE approved fake tree, by bytes; an admitted child's search path holds exactly it.
FAKE_TREE = {
    "cxr_fake/__init__.py": b"",
    "cxr_fake/entry.py": CHILD_FENCE + b"print('fake entry')\n",
    "cxr_fake/leak.py": CHILD_FENCE + b"import os\nprint('secret', os.environ.get('MODAL_TOKEN_SECRET'))\n",
    "cxr_fake/ok.py": CHILD_FENCE + b"print('fake ok')\n",
    "cxr_fake/probe.py": CHILD_FENCE + PROBE_BODY,
}


def _write_fake_src(src: Path) -> None:
    (src / "cxr_fake").mkdir(parents=True)
    for rel, raw in FAKE_TREE.items():
        (src / rel).write_bytes(raw)


def _junction(link: Path, target: Path) -> bool:
    """A Windows directory junction, if this Python can make one."""
    if _winapi is None or not hasattr(_winapi, "CreateJunction"):
        return False
    try:
        _winapi.CreateJunction(str(target), str(link))
    except OSError:
        return False
    return True


class Fixture:
    """A fake, self-contained world in a temp folder."""

    def __init__(self, tmp: Path, state_parent: Path):
        self.tmp = tmp
        self.src = tmp / "layout" / "src"
        _write_fake_src(self.src)
        # 2b' (V10): the state folder lies outside `tmp`, which holds the token file's parent (an overlap refuses).
        self.state = state_parent / "state"
        self.state.mkdir()
        (self.state / runner.STATE_LEDGER).write_bytes(b"FAKE ledger (controls only)\n")
        (self.state / runner.STATE_CONFIG).write_bytes(CLOUD_YAML.read_bytes())
        self.manifest = {
            "kind": act.KIND, "version": 1, "status": "FINAL", "action_id": "fake_action",
            "source_root": str(self.src), "argv": ["-m", "cxr_fake.entry", "--fake"],
            "files": _files_rows(self.src), "pass_rc": [0], "action_timeout_s": 60,
            "spend_cap_literal": {"fake_cap": "0.0 (FAKE)"}, "state_host_dir": str(self.state),
            "notes": "FAKE controls only"}
        self.manifest_path = tmp / "action_manifest.json"
        self.pi = tmp / "pi"
        self.pi.mkdir()
        self.dl = tmp / "dl"
        (self.dl / "wheels").mkdir(parents=True)
        (self.dl / "wheels" / "fakepkg-0.0.0-py3-none-any.whl").write_bytes(b"F")
        self.wheel_manifest = tmp / "FAKE_MANIFEST.json"
        self.rows = [{"name": "fakepkg", "version": "0.0.0",
                      "filename": "fakepkg-0.0.0-py3-none-any.whl", "size": 1,
                      "sha256": "0" * 64}]
        self.token_file = tmp / "never_read_token.bin"   # never created or read
        self.out = tmp / "out"
        self.gate_path = tmp / "gate.json"
        self.gate_network = "none"
        self.write()

    def manifest_sha(self) -> str:
        return hashlib.sha256(self.manifest_path.read_bytes()).hexdigest()

    def write(self, gate_overrides: dict | None = None, final_lines: list[str] | None = None,
              newline: str = "\n"):
        """Manifest, a FAKE PI FINAL in the temp PI folder (by default with the authority
        line for this manifest and network) and a gate naming it."""
        raw = json.dumps(self.manifest).encode()
        self.manifest_path.write_bytes(raw)
        sha = hashlib.sha256(raw).hexdigest()
        line = runner.authority_line(self.manifest["action_id"], sha, self.gate_network)
        lines = (final_lines if final_lines is not None
                 else ["FAKE PI FINAL text for offline controls only", "", line])
        (self.pi / FAKE_PI_NAME).write_bytes((newline.join(lines) + newline).encode())
        pi_sha = hashlib.sha256((self.pi / FAKE_PI_NAME).read_bytes()).hexdigest()
        gate = {"kind": runner.GATE_KIND, "version": 1, "pi_final": FAKE_PI_NAME,
                "pi_final_sha256": pi_sha, "approves": "rehearsal",
                "network": self.gate_network, "action_id": self.manifest["action_id"],
                "action_manifest_sha256": sha}
        gate.update(gate_overrides or {})
        self.gate_path.write_bytes(json.dumps(gate).encode())


class FakeV4:
    """Stands in for the reviewed V4 install steps inside the end-to-end fake container."""

    def __init__(self, tmp: Path):
        self.HOME = tmp / "home"
        self.TARGET = tmp / "target"
        self.EMPTY_CWD = tmp / "emptycwd"
        self.REQUIREMENTS = None
        self.CANDIDATE_INTERPRETERS = (sys.executable,)
        self.EXPECTED_MODAL = "1.6.1"
        self.IMPORT_CODE = "FAKE import check"

    def scrub_env(self, environ):
        """As the reviewed V4 scrub (no MODAL_*, no PYTHONPATH), and no import setting (V5-2)."""
        return {k: v for k, v in environ.items()
                if not k.upper().startswith("MODAL_") and k.upper() not in IMPORT_ENV}, []

    def select_interpreter(self, _candidates, _version_of):
        return sys.executable, ["FAKE"]

    def select_installer(self, _py, _probe):
        return "FAKE_installer", ["FAKE"]

    def install_argv(self, _installer, _py):
        return ["FAKE_install", str(self.REQUIREMENTS)]

    def run(self, argv, _env, _timeout=900, cwd=None):
        if argv[0] == "FAKE_install":
            self.TARGET.mkdir(parents=True)
            return {"argv": argv, "rc": 0, "stdout": "", "stderr": ""}
        return {"argv": argv, "rc": 0, "cwd": str(cwd),
                "stdout": f"1.6.1\n{self.TARGET.as_posix()}/modal/__init__.py\n", "stderr": ""}

    def under_target(self, line):
        return line.startswith(self.TARGET.as_posix() + "/")


FAKE_READINGS = {"before": {"bytes": 28, "sha256": "a" * 64},    # B4 commit 9: FAKE ledger readings
                 "after": {"bytes": 69, "sha256": "b" * 64}}


class FakeDocker:
    """Answers each docker verb; a `run` simulates the container's writes to /out and docker's
    --cidfile write. `raise_on` maps a verb to an exception raised at its first call."""

    def __init__(self, run_rc=0, inner="PASSED", inner_exit=0, inner_bytes=None, inner_obj=None,
                 run_raises=None, timeout=False, run_stdout=b"", logs_stderr=b"",
                 inspect_stderr=b"", image=None, ps_out=b"", ps_rc=0, leak=None,
                 stream_bytes=None, write_cid=True, label_override=None, raise_on=None,
                 container=None, volumes=(), state_ledger=FAKE_READINGS):
        self.__dict__.update(locals())
        del self.__dict__["self"]
        self.raise_on = dict(raise_on or {})
        self.calls: list[tuple[list[str], int, bytes]] = []
        self.label = None

    def verbs(self) -> list[str]:
        return [c[0][1] for c in self.calls]

    def runs(self) -> list:
        return [c for c in self.calls if c[0][1] == "run"]

    def _run(self, argv, stdin):
        self.label = argv[argv.index("--label") + 1].split("=", 1)[1]
        if self.write_cid:
            Path(argv[argv.index("--cidfile") + 1]).write_text(FAKE_CID + "\n")
        if self.run_raises is not None:
            raise self.run_raises
        mount = next(a for a in argv if a.endswith(",target=/out"))
        out_mount = Path(mount.split(",")[1][len("source="):])
        if self.container is not None:
            self.run_rc, stdout = self.container(argv, stdin, out_mount)
            return {"rc": self.run_rc, "stdout": stdout, "stderr": b"", "timeout": False,
                    "capture": {"stdout": "complete", "stderr": "complete"}}
        record = out_mount / "token_incontainer_record.json"
        if self.inner_bytes is not None:
            record.write_bytes(self.inner_bytes)
        elif self.inner_obj is not None:
            record.write_text(json.dumps(self.inner_obj))
        elif self.inner is not None:
            body = {"result": self.inner, "exit_code": self.inner_exit,
                    "action": {"rc": 0, "stream_guard_hits": []}}
            if self.state_ledger is not None:
                body["state_ledger"] = self.state_ledger
            record.write_text(json.dumps(body))
        for s, data in (self.stream_bytes or {}).items():
            (out_mount / f"action.{s}.bin").write_bytes(data)
        if self.leak is not None:  # a write that bypassed the guard (detection only)
            (out_mount / "leak.txt").write_bytes(self.leak)
        if self.timeout:
            return {"rc": None, "stdout": b"partial", "stderr": None, "timeout": True,
                    "capture": {"stdout": "partial_timeout_bytes",
                                "stderr": "unavailable_timeout"}}
        return {"rc": self.run_rc, "stdout": self.run_stdout, "stderr": b"",
                "timeout": False, "capture": {"stdout": "complete", "stderr": "complete"}}

    def __call__(self, argv, timeout, stdin):
        self.calls.append((list(argv), timeout, bytes(stdin)))
        verb = argv[1]
        if verb in self.raise_on:
            raise self.raise_on.pop(verb)
        if verb == "image":
            return {"rc": 0, "stdout": (self.image or drv4.IMAGE_ID).encode() + b"\n",
                    "stderr": b""}
        if verb == "ps":
            return {"rc": self.ps_rc, "stdout": self.ps_out, "stderr": b""}
        if verb == "volume":   # 2b' (V10): `volume inspect --format {{.Name}} NAME` for the volumes given
            known = argv[-1] in self.volumes
            return {"rc": 0 if known else 1, "stdout": (argv[-1] + "\n").encode() if known else b"",
                    "stderr": b"" if known else b"FAKE: no such volume"}
        if verb == "run":
            return self._run(argv, stdin)
        if verb == "inspect":
            if argv[-1] != FAKE_CID:
                return {"rc": 1, "stdout": b"", "stderr": b"FAKE: no such object"}
            code = self.run_rc if (self.run_raises is None and not self.timeout) else 137
            label = self.label_override or self.label
            return {"rc": 0, "stdout": f"{FAKE_CID} {label} {code} false false".encode(),
                    "stderr": self.inspect_stderr}
        if verb == "logs":
            return {"rc": 0, "stdout": b"client incontainer result PASSED exit 0\n",
                    "stderr": self.logs_stderr}
        return {"rc": 0, "stdout": b"", "stderr": b""}  # kill, rm


class Base(unittest.TestCase):
    """Positive gates use a temp PI folder: runner.PI_FINAL_DIR is patched for the test only."""

    patch_pi_dir = True

    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self._sd = tempfile.TemporaryDirectory()   # 2b': the V10 state folder's own temp parent
        self.addCleanup(self._sd.cleanup)
        self.fx = Fixture(Path(self._td.name), Path(self._sd.name))
        if self.patch_pi_dir:
            p = mock.patch.object(runner, "PI_FINAL_DIR", self.fx.pi)
            p.start()
            self.addCleanup(p.stop)

    def go(self, docker, gate=True, free=200 * 2**30, verify=None, load_token=None):
        def free_bytes():
            if isinstance(free, BaseException):
                raise free
            return free
        rec: dict = {}
        code, rec = runner.run_action(
            self.fx.manifest_path, self.fx.dl, self.fx.wheel_manifest, self.fx.token_file,
            self.fx.out, self.fx.gate_path if gate else None, runner=docker,
            free_bytes=free_bytes,
            verify_download=verify or (lambda d, m: [dict(r) for r in self.fx.rows]),
            load_token=load_token or (lambda p: FAKE_TOKEN), modules=(th, drv4, act), rec=rec)
        return code, rec

    def assert_refused_before_launch(self, code, rec, docker, out_created=False):
        self.assertEqual(code, runner.EXIT_REFUSED, rec.get("refused"))
        self.assertTrue(rec.get("refused"))
        self.assertEqual(docker.runs(), [])
        self.assertEqual(rec.get("launches"), 0)
        self.assertEqual(self.fx.out.exists(), out_created)

    def record(self):
        return (self.fx.out / "DRIVER_RECORD.json").read_bytes()

    def assert_never_by_name(self, docker, rec):
        """V2-F3: after the launch, every docker command targets the cidfile ID only."""
        for argv, _t, _s in docker.calls:
            if argv[1] in ("kill", "rm", "inspect", "logs"):
                self.assertEqual(argv[-1], FAKE_CID)
                self.assertNotIn(rec["container_name"], argv)


class ArgvControls(Base):
    STATE_MOUNT = "type=bind,source=__PIXTRA_DRIVE_ROOT_82179DA17054__/fake/state,target=/state"   # 2b' (V10): the fifth mount

    def _argv(self, network, label="ab" * 16, req="b" * 64, state=STATE_MOUNT):
        w, o, s = Path("__PIXTRA_DRIVE_ROOT_82179DA17054__/fake/wheels"), Path("__PIXTRA_DRIVE_ROOT_82179DA17054__/fake/out/container_out"), self.fx.src
        cid = Path("__PIXTRA_DRIVE_ROOT_82179DA17054__/fake/out/container.cid")
        argv = runner.build_runner_argv(drv4, act, "docker", "n1", w, o, s, network, "a" * 64,
                                        req, label, cid, state)
        return argv, w, o, s, cid

    def test_exact_argv_network_none(self):
        argv, w, o, s, cid = self._argv("none")
        self.assertEqual(argv, [
            "docker", "run", "-i", "--cidfile", str(cid), "--label", "cxr_invocation=" + "ab" * 16,
            "--name", "n1", "--pull", "never", "--network", "none",
            "--read-only", "--cpus", "2", "--memory", "4g", "--memory-swap", "4g",
            "--tmpfs", "/tmp:rw,exec,nosuid,nodev,size=1g", "-e", "CUDA_VISIBLE_DEVICES=",
            "--mount", f"type=bind,source={w},target=/wheels,readonly",
            "--mount", f"type=bind,source={runner.SCRIPT_DIR},target=/script,readonly",
            "--mount", f"type=bind,source={o},target=/out",
            "--mount", f"type=bind,source={s},target=/src,readonly",
            "--mount", self.STATE_MOUNT,
            "--entrypoint", "/opt/venv/bin/python", drv4.IMAGE_ID, "-I",
            "-c", runner.bootstrap_code(), "a" * 64, "b" * 64])
        self.assertEqual(sum(a == "--mount" for a in argv), 5)
        self.assertFalse(any(_has_needle(a) for a in argv))
        self.assertFalse(any(a.upper().startswith("MODAL_") for a in argv))

    def test_bridge_changes_only_the_network_value(self):
        none = self._argv("none")[0]
        bridge = self._argv("bridge")[0]
        diff = [i for i, (x, y) in enumerate(zip(none, bridge, strict=True)) if x != y]
        self.assertEqual(diff, [none.index("--network") + 1])
        self.assertEqual(bridge[diff[0]], "bridge")

    def test_other_network_label_and_pin_values_refused(self):
        for kw in ({"network": "host"}, {"network": ""}, {"network": "container:x"},
                   {"network": "None"}, {"network": "none", "label": "x" * 32},
                   {"network": "none", "label": "ab"}, {"network": "none", "req": "B" * 64},
                   {"network": "none", "state": "type=bind,source=__PIXTRA_DRIVE_ROOT_82179DA17054__/fake/state,target=/other"},
                   {"network": "none", "state": "type=bind,source=__PIXTRA_DRIVE_ROOT_82179DA17054__/a,b,target=/state"},
                   {"network": "none", "state": ""}):
            with self.subTest(kw=kw), self.assertRaises(runner.RunnerError):
                self._argv(**kw)

    def test_pass_run_uses_the_built_argv_with_network_none(self):
        d = FakeDocker()
        code, rec = self.go(d)
        self.assertEqual(code, runner.EXIT_PASS, rec)
        run_argv = d.runs()[0][0]
        self.assertEqual(run_argv, rec["run_argv"])
        self.assertEqual(run_argv[run_argv.index("--network") + 1], "none")
        self.assertIn("-i", run_argv)


class BootstrapControls(Base):
    """V2-F2: the container executes only bytes the bootstrap read once and verified."""

    def test_bootstrap_is_one_plain_line_with_every_pin(self):
        code = runner.bootstrap_code()
        for bad in ('"', "\\", "\n", "\r"):
            self.assertNotIn(bad, code)
        for n, s in runner.SCRIPT_PINS.items():
            self.assertIn(f"'{n}':'{s}'", code)
        # V6-2: each file is read once, in one comprehension, through the closing read_bytes
        self.assertEqual(code.count(".read_bytes()"), 1)
        self.assertNotIn("open(", code)
        self.assertIn("'SCRIPT_BYTES':B", code)
        compile(code, "<bootstrap>", "exec")  # syntax only; never executed as the container

    def test_bootstrap_refuses_a_mutated_script_before_running_anything(self):
        copy = self.fx.tmp / "script_copy"
        copy.mkdir()
        for n in runner.SCRIPT_PINS:
            (copy / n).write_bytes((runner.SCRIPT_DIR / n).read_bytes())
        with open(copy / "modal_client_action.py", "ab") as fh:
            fh.write(b"# mutated after the host pin check\n")
        code = runner.bootstrap_code().replace("pathlib.Path('/script/'+n",
                                               f"pathlib.Path('{copy.as_posix()}/'+n")
        self.assertIn(copy.as_posix(), code)
        buf = io.StringIO()
        with warnings.catch_warnings(record=True) as seen:  # V6-2: no unclosed-file warning
            warnings.simplefilter("always", ResourceWarning)
            with contextlib.redirect_stdout(buf), self.assertRaises(SystemExit) as cm:
                exec(compile(code, "<bootstrap>", "exec"), {"__name__": "bootstrap_control"})  # noqa: S102 -- test-only bootstrap control
            gc.collect()
        self.assertEqual(cm.exception.code, 2)
        self.assertIn("script pin mismatch", buf.getvalue())
        self.assertEqual([str(w.message) for w in seen if issubclass(w.category, ResourceWarning)], [])

    def test_module_bytes_mismatch_refuses(self):
        with mock.patch.dict(ic.__dict__, {"SCRIPT_BYTES": {"modal_client_action.py": b"x=1\n"}}), \
                self.assertRaises(RuntimeError) as cm:
            ic._module("tampered", "modal_client_action.py")
        self.assertIn("pin mismatch", str(cm.exception))

    def test_module_loads_from_given_bytes_not_from_disk(self):
        raw = (runner.SCRIPT_DIR / "modal_client_action.py").read_bytes()
        with mock.patch.dict(ic.__dict__, {"SCRIPT_BYTES": {"modal_client_action.py": raw}}), \
                mock.patch.object(ic, "HERE", self.fx.tmp / "absent"):
            mod = ic._module("from_bytes", "modal_client_action.py")
        self.assertEqual(mod.KIND, act.KIND)


class GateControls(Base):
    def test_no_gate_file_refuses_before_any_docker_command(self):
        d = FakeDocker()
        code, rec = self.go(d, gate=False)
        self.assert_refused_before_launch(code, rec, d)
        self.assertEqual(d.calls, [])
        self.assertEqual(rec["network"], "none")
        self.assertIn("no PI gate file", rec["refused"])

    def test_gate_refusals(self):
        cases = {
            "kind": {"kind": "OTHER"}, "version_bool": {"version": True},
            "extra_key": {"extra": 1}, "pi_path": {"pi_final": "../" + FAKE_PI_NAME},
            "pi_absent": {"pi_final": "20261111-0001_PI_absent_FINAL.md"},
            "pi_sha": {"pi_final_sha256": "1" * 64}, "network": {"network": "host"},
            "approves": {"approves": "everything"},
            "manifest_sha": {"action_manifest_sha256": "2" * 64},
            "action_id": {"action_id": "other_action"}}
        for label, override in cases.items():
            with self.subTest(label):
                self.fx.write(override)
                d = FakeDocker()
                code, rec = self.go(d)
                self.assert_refused_before_launch(code, rec, d)
                self.assertEqual(d.calls, [])
                self.assertTrue(rec["refused"].startswith("gate:"), rec["refused"])

    def test_missing_and_duplicate_key_gate_files(self):
        self.fx.gate_path.unlink()
        d = FakeDocker()
        code, rec = self.go(d)
        self.assert_refused_before_launch(code, rec, d)
        self.fx.gate_path.write_bytes(b'{"kind": "a", "kind": "b"}')
        code, rec = self.go(FakeDocker())
        self.assertEqual(code, runner.EXIT_REFUSED)
        self.assertIn("duplicate", rec["refused"])

    def test_gate_values_are_recorded(self):
        self.fx.gate_network = "bridge"
        self.fx.write()
        d = FakeDocker()
        code, rec = self.go(d)
        self.assertEqual(code, runner.EXIT_PASS, rec)
        self.assertEqual(rec["network"], "bridge")
        self.assertEqual(rec["gate"]["pi_final"], FAKE_PI_NAME)
        self.assertEqual(rec["gate"]["authority_line"], "present")
        self.assertEqual(rec["gate"]["gate_sha256"],
                         hashlib.sha256(self.fx.gate_path.read_bytes()).hexdigest())
        argv = d.runs()[0][0]
        self.assertEqual(argv[argv.index("--network") + 1], "bridge")
        self.assertEqual(rec["spend_cap_literal"], {"fake_cap": "0.0 (FAKE)"})
        self.assertFalse(rec["spend_cap_set_by_runner"])


class AuthorityLineControls(Base):
    """V2-F1 in the temp PI folder: a correct hash is not enough; the exact line must bind."""

    def _refused(self, needle="authority line"):
        d = FakeDocker()
        code, rec = self.go(d)
        self.assert_refused_before_launch(code, rec, d)
        self.assertEqual(d.calls, [])
        self.assertIn(needle, rec["refused"])
        return rec

    def test_final_without_the_line_refused(self):
        self.fx.write(final_lines=["FAKE PI FINAL with a correct hash but no authority line"])
        self._refused()

    def test_line_for_another_action_manifest_or_network_refused(self):
        sha = hashlib.sha256(json.dumps(self.fx.manifest).encode()).hexdigest()
        for line in (runner.authority_line("other_action", sha, "none"),
                     runner.authority_line("fake_action", "3" * 64, "none"),
                     runner.authority_line("fake_action", sha, "bridge")):
            with self.subTest(line=line[:60]):
                self.fx.write(final_lines=["FAKE", line])
                self._refused()

    def test_bridge_gate_with_a_none_line_refused(self):
        sha = hashlib.sha256(json.dumps(self.fx.manifest).encode()).hexdigest()
        self.fx.gate_network = "bridge"
        self.fx.write(final_lines=["FAKE", runner.authority_line("fake_action", sha, "none")])
        self._refused()

    def test_line_with_markup_or_inside_text_refused(self):
        sha = hashlib.sha256(json.dumps(self.fx.manifest).encode()).hexdigest()
        line = runner.authority_line("fake_action", sha, "none")
        for text in ("- " + line, "`" + line + "`", "see: " + line, line + " (draft)"):
            with self.subTest(text=text[:12]):
                self.fx.write(final_lines=["FAKE", text])
                self._refused()

    def test_crlf_final_with_the_exact_line_accepted(self):
        self.fx.write(newline="\r\n")
        code, rec = self.go(FakeDocker())
        self.assertEqual(code, runner.EXIT_PASS, rec)

    def test_hard_linked_final_refused(self):
        os.link(self.fx.pi / FAKE_PI_NAME, self.fx.tmp / "hardlink_alias.md")
        self._refused("plain single-link")

    def test_cli_has_no_pi_final_dir_option(self):
        self.assertNotIn("pi_final_dir", inspect.signature(runner.run_action).parameters)
        err = io.StringIO()
        with contextlib.redirect_stderr(err), self.assertRaises(SystemExit) as cm:
            runner.main(["--action-manifest", "a", "--download-dir", "d", "--wheel-manifest",
                         "m", "--token-file", "t", "--out", "o", "--pi-final-dir", "x"])
        self.assertEqual(cm.exception.code, 2)
        self.assertIn("--pi-final-dir", err.getvalue())


class RealFinalControls(Base):
    """V2-F1 against the REAL requests folder (read only; nothing is written there)."""

    patch_pi_dir = False

    def setUp(self):
        super().setUp()
        self.assertEqual(runner.PI_FINAL_DIR, REAL_PI_DIR)

    def _gate_for(self, name: str, sha: str):
        self.fx.write({"pi_final": name, "pi_final_sha256": sha})

    def test_real_source_only_final_1332_has_no_authority_line(self):
        sha = hashlib.sha256((REAL_PI_DIR / REAL_1332).read_bytes()).hexdigest()
        self._gate_for(REAL_1332, sha)
        d = FakeDocker()
        code, rec = self.go(d)
        self.assert_refused_before_launch(code, rec, d)
        self.assertIn("no exact authority line", rec["refused"])

    def test_unrelated_real_final_with_correct_hash_refused(self):
        sha = hashlib.sha256((REAL_PI_DIR / REAL_1255).read_bytes()).hexdigest()
        self._gate_for(REAL_1255, sha)
        d = FakeDocker()
        code, rec = self.go(d)
        self.assert_refused_before_launch(code, rec, d)
        self.assertIn("no exact authority line", rec["refused"])

    def test_fabricated_final_outside_the_folder_refused(self):
        self.assertFalse((REAL_PI_DIR / FABRICATED_NAME).exists())
        sha = hashlib.sha256(json.dumps(self.fx.manifest).encode()).hexdigest()
        fabricated = self.fx.tmp / FABRICATED_NAME  # FINAL-shaped, correct line, wrong folder
        fabricated.write_bytes((runner.authority_line("fake_action", sha, "none") + "\n").encode())
        self._gate_for(FABRICATED_NAME, hashlib.sha256(fabricated.read_bytes()).hexdigest())
        d = FakeDocker()
        code, rec = self.go(d)
        self.assert_refused_before_launch(code, rec, d)
        self.assertTrue(rec["refused"].startswith("gate:"), rec["refused"])
        self.assertFalse((REAL_PI_DIR / FABRICATED_NAME).exists())


class ManifestControls(Base):
    def _expect_refused(self, mutate, needle):
        mutate()
        self.fx.write()
        d = FakeDocker()
        code, rec = self.go(d)
        self.assert_refused_before_launch(code, rec, d)
        self.assertEqual(d.calls, [])
        self.assertIn(needle, rec["refused"])

    def test_draft_status_refused(self):
        self._expect_refused(lambda: self.fx.manifest.update(status="DRAFT"), "not FINAL")

    def test_extra_file_refused(self):
        self._expect_refused(lambda: (self.fx.src / "cxr_fake" / "extra.py").write_bytes(b"x"),
                             "1 extra")

    def test_missing_file_refused(self):
        self._expect_refused(lambda: (self.fx.src / "cxr_fake" / "__init__.py").unlink(),
                             "1 missing")

    def test_changed_file_same_size_refused(self):
        self._expect_refused(
            lambda: (self.fx.src / "cxr_fake" / "ok.py").write_bytes(
                CHILD_FENCE + b"print('FAKE ok')\n"),
            "source file changed")

    def test_forbidden_folder_in_tree_refused(self):
        def mutate():
            (self.fx.src / "data").mkdir()
            (self.fx.src / "data" / "x.py").write_bytes(b"")
        self._expect_refused(mutate, "forbidden name")

    def test_hard_linked_source_file_refused(self):
        """V2-F4: a second link outside the tree would alias a listed file."""
        self._expect_refused(
            lambda: os.link(self.fx.src / "cxr_fake" / "ok.py", self.fx.tmp / "alias_ok.py"),
            "hard-linked file")

    def test_junction_in_the_source_root_ancestry_refused(self):
        """V2-F4: the root is reached through a junction (an ancestor), checked before Docker."""
        alias = self.fx.tmp / "alias_layout"
        if not _junction(alias, self.fx.tmp / "layout"):
            self.skipTest("this Python cannot create a junction")
        self._expect_refused(
            lambda: self.fx.manifest.update(source_root=str(alias / "src")),
            "link or reparse point in the ancestry")

    def test_token_file_reached_through_an_alias_is_inside(self):
        """V2-F4: abspath containment alone misses a junction alias; the resolved one does not."""
        alias = self.fx.tmp / "alias_src"
        if not _junction(alias, self.fx.src):
            self.skipTest("this Python cannot create a junction")
        self.fx.token_file = alias / "token.bin"
        self.assertFalse(Path(os.path.abspath(self.fx.token_file)).is_relative_to(self.fx.src))
        d = FakeDocker()
        code, rec = self.go(d)
        self.assert_refused_before_launch(code, rec, d)
        self.assertEqual(d.calls, [])
        self.assertIn("token file lies inside", rec["refused"])

    def test_argv_forms_refused(self):
        for argv, needle in ((["-c", "print(1)"], "must start with"),
                             (["-m", "cxr_fake.absent"], "not a file of the tree"),
                             (["/src/cxr_fake/absent.py"], "not a file of the tree"),
                             (["-m", "cxr_fake.entry", "MODAL_TOKEN_ID=x"], "MODAL_"),
                             (["-m", "cxr_fake.entry", "a\x00b"], "bad argument")):
            with self.subTest(argv=argv):
                self._expect_refused(lambda a=argv: self.fx.manifest.update(argv=a), needle)

    def test_schema_refusals(self):
        for key, value, needle in (("source_root", "relative/src", "not absolute"),
                                   ("pass_rc", [True], "bad pass_rc"),
                                   ("action_timeout_s", 99999, "bad action_timeout_s"),
                                   ("spend_cap_literal", {"cap": 1}, "spend_cap_literal"),
                                   ("state_host_dir", "relative/state", "not absolute"),   # 2b' (V10)
                                   ("state_host_dir", "", "bad state_host_dir"),
                                   ("state_host_dir", "__PIXTRA_DRIVE_ROOT_82179DA17054__/a,b", "bad state_host_dir"),
                                   ("state_host_dir", None, "bad state_host_dir"),
                                   ("state_host_dir", "volume:cxr_state_BAD", "bad state volume name"),
                                   ("state_host_dir", "volume:other_state", "bad state volume name")):
            with self.subTest(key=key):
                saved = self.fx.manifest[key]
                self._expect_refused(lambda k=key, v=value: self.fx.manifest.update({k: v}),
                                     needle)
                self.fx.manifest[key] = saved
        self._expect_refused(lambda: self.fx.manifest.update(unknown=1), "manifest schema")

    def test_token_material_in_action_refused_before_launch(self):
        self.fx.manifest["argv"] = ["-m", "cxr_fake.entry", FAKE_ID]
        self.fx.write()
        d = FakeDocker()
        code, rec = self.go(d)
        self.assert_refused_before_launch(code, rec, d)
        self.assertIn("token material in the action", rec["refused"])

    def test_the_sealed_v9_draft_manifest_is_refused_by_the_v10_schema(self):
        """2b': the sealed V9 draft names no state_host_dir, so V10 refuses it by schema; with a state folder
        added it is structurally valid but still never runnable (a DRAFT)."""
        raw = (SEALED_V9 / DRAFT_NAME).read_bytes()
        with self.assertRaises(act.ActionError) as cm:
            act.validate_manifest(act.parse_json(raw))
        self.assertIn("manifest schema", str(cm.exception))
        with self.assertRaises(act.ActionError) as cm:
            runner.load_manifest(act, SEALED_V9 / DRAFT_NAME)
        self.assertIn("manifest schema", str(cm.exception))
        obj = dict(json.loads(raw), state_host_dir=str(self.fx.state))
        self.assertEqual(act.validate_manifest(obj)["status"], "DRAFT")
        path = self.fx.tmp / "draft_v10.json"
        path.write_bytes(json.dumps(obj).encode())
        with self.assertRaises(act.ActionError) as cm:
            runner.load_manifest(act, path)
        self.assertIn("not FINAL", str(cm.exception))


class _LedgerWritingDocker(FakeDocker):
    """2b' (V10): a fake `docker run` that appends a row to the bind state ledger, as the launcher in the container
    would, and optionally leaves an unexpected entry in the state folder."""

    def __init__(self, state: Path, extra: bool = False, **kw):
        super().__init__(**kw)
        self.state, self.extra = state, extra

    def _run(self, argv, stdin):
        with (self.state / runner.STATE_LEDGER).open("ab") as fh:
            fh.write(b"FAKE row written by the fake container\n")
        if self.extra:
            (self.state / "unexpected.txt").write_bytes(b"x")
        return super()._run(argv, stdin)


class StateControls(Base):
    """2b' (V10, PI FINAL 0930 Q21 = A): the manifest's state_host_dir. A bind folder is checked before any docker
    command (a plain ancestry, a real directory, inside no repository, overlapping no other folder, and the exact
    layout with the pinned cloud.yaml), mounted read-write at /state as the fifth mount, and read again after the
    run. A volume must exist (`docker volume inspect`) before the launch; no command removes it."""

    def _refused(self, needle, mutate=None, docker=None):
        if mutate is not None:
            mutate()
        self.fx.write()
        d = docker or FakeDocker()
        code, rec = self.go(d)
        self.assert_refused_before_launch(code, rec, d)
        self.assertIn(needle, rec["refused"])
        return d, rec

    def test_bind_state_is_mounted_and_read_before_and_after(self):
        d = FakeDocker()
        code, rec = self.go(d)
        self.assertEqual(code, runner.EXIT_PASS, rec)
        self.assertEqual(d.verbs(), EXPECTED_VERBS_PASS)   # no volume command in bind mode
        self.assertEqual(rec["runner_version"], "V10")
        state = rec["state"]
        mount = f"type=bind,source={self.fx.state},target=/state"
        self.assertEqual((state["mode"], state["path"], state["mount"]), ("bind", str(self.fx.state), mount))
        run_argv = d.runs()[0][0]
        i = run_argv.index(mount)
        self.assertEqual(run_argv[i - 1], "--mount")
        self.assertTrue(run_argv[i - 2].endswith(",target=/src,readonly"))
        self.assertEqual(sum(a == "--mount" for a in run_argv), 5)
        cfg = hashlib.sha256(CLOUD_YAML.read_bytes()).hexdigest()
        self.assertEqual(cfg, runner.STATE_CONFIG_SHA256)
        for side in ("before", "after"):
            self.assertEqual(state[side]["config_sha256"], cfg)
            self.assertEqual((state[side]["runs"], state[side]["run_files"]), ([], 0))
        self.assertEqual(state["before"]["ledger_sha256"], state["after"]["ledger_sha256"])

    def test_the_ledger_written_during_the_run_is_read_after_it(self):
        d = _LedgerWritingDocker(self.fx.state)
        code, rec = self.go(d)
        self.assertEqual(code, runner.EXIT_PASS, rec)
        before, after = rec["state"]["before"], rec["state"]["after"]
        self.assertNotEqual(before["ledger_sha256"], after["ledger_sha256"])
        self.assertEqual(after["ledger_sha256"],
                         hashlib.sha256((self.fx.state / runner.STATE_LEDGER).read_bytes()).hexdigest())

    def test_a_broken_layout_after_the_run_is_never_a_pass(self):
        d = _LedgerWritingDocker(self.fx.state, extra=True)
        code, rec = self.go(d)
        self.assertEqual(code, runner.EXIT_INTERNAL, rec)
        self.assertEqual(rec["state"]["after"], {"error": "RunnerError"})

    def test_run_folders_and_hard_links_are_allowed(self):
        fit = self.fx.state / "fakerun1" / "fit1"
        fit.mkdir(parents=True)
        (fit / "00_reserved.json").write_bytes(b"{}")
        os.link(fit / "00_reserved.json", fit / "witness.json")   # the launcher's witness links are hard links
        d = FakeDocker()
        code, rec = self.go(d)
        self.assertEqual(code, runner.EXIT_PASS, rec)
        before = rec["state"]["before"]
        self.assertEqual((before["runs"], before["run_files"]), (["fakerun1"], 2))

    def test_layout_refusals_before_any_docker_command(self):
        cases = (
            ("lacks the ledger or cloud.yaml", lambda s: (s / runner.STATE_LEDGER).unlink()),
            ("lacks the ledger or cloud.yaml", lambda s: (s / runner.STATE_CONFIG).unlink()),
            ("not the pinned configuration",
             lambda s: (s / runner.STATE_CONFIG).write_bytes(CLOUD_YAML.read_bytes() + b"# FAKE\n")),
            ("unexpected entry", lambda s: (s / (runner.STATE_LEDGER + ".lock")).write_bytes(b"")),
            ("unexpected entry", lambda s: (s / "notes.txt").write_bytes(b"x")),
            ("unexpected entry", lambda s: (s / ".hidden").mkdir()),
            ("not a regular file", lambda s: ((s / runner.STATE_LEDGER).unlink(), (s / runner.STATE_LEDGER).mkdir())),
        )
        for needle, mutate in cases:
            with self.subTest(needle=needle):
                self.setUp()
                d, _rec = self._refused(needle, mutate=lambda m=mutate: m(self.fx.state))
                self.assertEqual(d.calls, [])

    def test_too_many_files_refuses(self):
        run = self.fx.state / "fakerun1"
        run.mkdir()
        for n in range(3):
            (run / f"{n}.json").write_bytes(b"{}")
        with mock.patch.object(runner, "STATE_MAX_FILES", 2):
            d, _rec = self._refused("too many files")
        self.assertEqual(d.calls, [])

    def test_a_link_or_junction_in_the_state_folder_refuses(self):
        run = self.fx.state / "fakerun1"
        run.mkdir()
        target = Path(self._sd.name) / "elsewhere"
        target.mkdir()
        if not _junction(run / "alias", target):
            try:
                (run / "alias").symlink_to(target, target_is_directory=True)
            except OSError:
                self.skipTest("this Python can create neither a junction nor a directory symlink")
        d, _rec = self._refused("link or reparse point in the state folder")
        self.assertEqual(d.calls, [])

    def test_a_state_folder_reached_through_an_alias_refuses(self):
        alias = Path(self._sd.name) / "alias_state"
        if not _junction(alias, self.fx.state):
            self.skipTest("this Python cannot create a junction")
        d, _rec = self._refused("link or reparse point in the ancestry",
                                mutate=lambda: self.fx.manifest.update(state_host_dir=str(alias)))
        self.assertEqual(d.calls, [])

    def test_a_missing_or_non_directory_state_path_refuses(self):
        plain = Path(self._sd.name) / "plain_file"
        plain.write_bytes(b"x")
        for path, needle in ((plain, "not a directory"), (Path(self._sd.name) / "absent", "cannot be read")):
            with self.subTest(needle=needle):
                d, _rec = self._refused(needle, mutate=lambda p=path: self.fx.manifest.update(state_host_dir=str(p)))
                self.assertEqual(d.calls, [])

    def test_a_state_folder_inside_a_repository_refuses(self):
        d, _rec = self._refused("inside a repository", mutate=lambda: (self.fx.state / ".git").mkdir())
        self.assertEqual(d.calls, [])

    def test_a_state_folder_overlapping_another_folder_refuses(self):
        for path in (self.fx.dl, self.fx.tmp, self.fx.src.parent, self.fx.pi):
            with self.subTest(path=path.name):
                d, _rec = self._refused("overlaps",
                                        mutate=lambda p=path: self.fx.manifest.update(state_host_dir=str(p)))
                self.assertEqual(d.calls, [])

    def test_the_action_state_dir_must_be_the_state_mount(self):
        for argv in (["-m", "cxr_fake.entry", "--state-dir", "/elsewhere"],
                     ["-m", "cxr_fake.entry", "--state-dir"],
                     ["-m", "cxr_fake.entry", "--state-dir", "/state/sub"]):
            with self.subTest(argv=argv):
                d, _rec = self._refused("--state-dir is not /state",
                                        mutate=lambda a=argv: self.fx.manifest.update(argv=a))
                self.assertEqual(d.calls, [])
        self.fx.manifest["argv"] = ["-m", "cxr_fake.entry", "--state-dir", "/state"]
        self.fx.write()
        code, rec = self.go(FakeDocker())
        self.assertEqual(code, runner.EXIT_PASS, rec)

    # B4 commit 10 (Codex binding review finding 4): forms whose EFFECTIVE value argparse could take elsewhere.
    STATE_DIR_FORMS = (
        ("appears more than once", ["--state-dir", "/state", "--state-dir", "/state"]),
        ("appears more than once", ["--state-dir", "/state", "--state-dir", "/elsewhere"]),
        ("appears more than once", ["--state-dir", "/elsewhere", "--state-dir", "/state"]),
        ("--state-dir=VALUE form", ["--state-dir=/elsewhere"]),
        ("--state-dir=VALUE form", ["--state-dir=/state"]),
        ("--state-dir=VALUE form", ["--state-dir", "/state", "--state-dir=/elsewhere"]),
        ("abbreviates --state-dir", ["--state-dir", "/state", "--state", "/elsewhere"]),
        ("abbreviates --state-dir", ["--state-dir", "/state", "--st", "/elsewhere"]),
        ("abbreviates --state-dir", ["--state-dir", "/state", "--s", "/elsewhere"]),
        ("abbreviates --state-dir", ["--state-dir", "/state", "--state-di", "/elsewhere"]),
        ("abbreviates --state-dir", ["--state-dir", "/state", "--sta=/elsewhere"]),
        ("abbreviates --state-dir", ["--state", "/elsewhere"]),
    )

    def test_a_repeated_equals_or_abbreviated_state_dir_refuses_before_docker(self):
        for needle, tail in self.STATE_DIR_FORMS:
            with self.subTest(argv=tail):
                self.setUp()
                d, _rec = self._refused(needle, mutate=lambda t=tail: self.fx.manifest.update(
                    argv=["-m", "cxr_fake.entry", "fit", *t]))
                self.assertEqual(d.calls, [])

    def test_the_launcher_shaped_parser_would_take_another_value_from_each_refused_form(self):
        """Why the forms refuse: a parser shaped like the launcher's (a default ArgumentParser, so allow_abbrev is
        True) reads /elsewhere from every refused form that names it, and the exact form alone gives /state."""
        ap = argparse.ArgumentParser(add_help=False)
        self.assertIs(ap.allow_abbrev, True)
        ap.add_argument("op", choices=("fit", "close"))
        ap.add_argument("--state-dir")
        ap.add_argument("--measure-worker-sdk", action="store_true")
        for _needle, tail in self.STATE_DIR_FORMS:
            if tail[-1].endswith("/elsewhere"):   # argparse keeps the LAST value given
                with self.subTest(argv=tail):
                    self.assertEqual(ap.parse_args(["fit", *tail]).state_dir, "/elsewhere")
        self.assertEqual(ap.parse_args(["fit", "--state-dir", "/state"]).state_dir, "/state")
        self.assertIsNone(runner.check_state_dir_argv(["-m", "x", "fit", "--state-dir", "/state"]))
        self.assertIsNone(runner.check_state_dir_argv(["-m", "x", "fit", "-s", "--measure-worker-sdk"]))

    def test_a_volume_must_exist_before_the_launch(self):
        d, _rec = self._refused(
            "state volume does not exist",
            mutate=lambda: self.fx.manifest.update(state_host_dir="volume:cxr_state_fake"))
        self.assertEqual(d.verbs(), ["image", "ps", "volume"])
        self.assertEqual(d.calls[-1][0][1:], ["volume", "inspect", "--format", "{{.Name}}", "cxr_state_fake"])

    def test_an_existing_volume_is_mounted_and_never_removed(self):
        self.fx.manifest["state_host_dir"] = "volume:cxr_state_fake"
        self.fx.write()
        d = FakeDocker(volumes=("cxr_state_fake",))
        code, rec = self.go(d)
        self.assertEqual(code, runner.EXIT_PASS, rec)
        self.assertEqual(d.verbs(), ["image", "ps", "volume", *EXPECTED_VERBS_PASS[2:]])
        mount = "type=volume,source=cxr_state_fake,target=/state"
        self.assertEqual(rec["state"], {
            "mode": "volume", "volume": "cxr_state_fake", "mount": mount, "readings": "incontainer",
            "before": {"ledger_bytes": 28, "ledger_sha256": "a" * 64},    # B4 commit 9: the container's readings
            "after": {"ledger_bytes": 69, "ledger_sha256": "b" * 64}})
        self.assertIn(mount, d.runs()[0][0])
        self.assertEqual([c[0][1:3] for c in d.calls if c[0][1] == "volume"], [["volume", "inspect"]])

    def _volume_run(self, **kw):
        self.fx.manifest["state_host_dir"] = "volume:cxr_state_fake"
        self.fx.write()
        d = FakeDocker(volumes=("cxr_state_fake",), **kw)
        return self.go(d)

    def test_a_volume_run_without_the_ledger_readings_is_never_a_pass(self):
        """B4 commit 9: a container record without state_ledger (the required negative case)."""
        code, rec = self._volume_run(state_ledger=None)
        self.assertEqual(code, runner.EXIT_INTERNAL, rec)
        self.assertEqual(rec["state"]["readings"], "missing_or_untrusted")
        self.assertNotIn("before", rec["state"])
        self.assertNotIn("after", rec["state"])
        self.assertEqual(rec["incontainer_record"], "read")

    def test_an_untrusted_ledger_reading_is_never_a_pass(self):
        good = {"bytes": 1, "sha256": "c" * 64}
        cases = (
            {"before": good},
            {"after": good},
            {"before": good, "after": {"error": "FileNotFoundError"}},
            {"before": {"error": "not_a_regular_file"}, "after": good},
            {"before": good, "after": good, "extra": good},
            {"before": good, "after": {"bytes": True, "sha256": "c" * 64}},
            {"before": good, "after": {"bytes": -1, "sha256": "c" * 64}},
            {"before": good, "after": {"bytes": runner.STATE_LEDGER_MAX_BYTES + 1, "sha256": "c" * 64}},
            {"before": good, "after": {"bytes": "1", "sha256": "c" * 64}},
            {"before": good, "after": {"bytes": 1, "sha256": "C" * 64}},
            {"before": good, "after": {"bytes": 1, "sha256": "c" * 63}},
            {"before": good, "after": {"bytes": 1, "sha256": "c" * 64, "text": "x"}},
            {"before": good, "after": None},
            [good, good],
            "readings",
        )
        for readings in cases:
            with self.subTest(readings=readings):
                self.setUp()
                code, rec = self._volume_run(state_ledger=readings)
                self.assertEqual(code, runner.EXIT_INTERNAL, rec)
                self.assertEqual(rec["state"]["readings"], "missing_or_untrusted")

    def test_a_failed_volume_run_keeps_its_failure_code(self):
        code, rec = self._volume_run(state_ledger=None, inner="ACTION_FAILED", inner_exit=2, run_rc=2)
        self.assertEqual(code, runner.EXIT_FAIL, rec)
        self.assertEqual(rec["state"]["readings"], "missing_or_untrusted")

    def test_bind_mode_reads_the_same_two_fields_itself(self):
        """B4 commit 9: the bind mode's state_tree supplies ledger_bytes and ledger_sha256 before and after; the
        container's readings are not needed there."""
        code, rec = self.go(FakeDocker(state_ledger=None))
        self.assertEqual(code, runner.EXIT_PASS, rec)
        raw = (self.fx.state / runner.STATE_LEDGER).read_bytes()
        for side in ("before", "after"):
            self.assertEqual((rec["state"][side]["ledger_bytes"], rec["state"][side]["ledger_sha256"]),
                             (len(raw), hashlib.sha256(raw).hexdigest()))
        self.assertNotIn("readings", rec["state"])


class PreconditionControls(Base):
    def test_seal_refusal(self):
        def bad(d, m):
            raise drv4.common.SealError("FAKE seal failure")
        d = FakeDocker()
        code, rec = self.go(d, verify=bad)
        self.assert_refused_before_launch(code, rec, d)
        self.assertEqual(d.calls, [])

    def test_image_ps_floor_and_token_refusals(self):
        def no_token(p):
            raise th.TokenError("token file missing")
        cases = (({"image": "sha256:" + "f" * 64}, {}, False),
                 ({"ps_out": b"abc123\n"}, {}, False),
                 ({"ps_rc": 1}, {}, False),
                 ({}, {"load_token": no_token}, False),
                 ({}, {"free": 1024}, True),
                 ({}, {"free": OSError("FAKE disk")}, True),
                 ({}, {"free": True}, True))
        for dkw, gkw, created in cases:
            with self.subTest(dkw=dkw, gkw=list(gkw)):
                if self.fx.out.exists():
                    for p in sorted(self.fx.out.rglob("*"), reverse=True):
                        p.rmdir() if p.is_dir() else p.unlink()
                    self.fx.out.rmdir()
                d = FakeDocker(**dkw)
                code, rec = self.go(d, **gkw)
                self.assert_refused_before_launch(code, rec, d, out_created=created)
                if created:
                    body = json.loads(self.record())
                    self.assertEqual(body["result"], "REFUSED")

    def test_token_file_inside_source_tree_refused(self):
        self.fx.token_file = self.fx.src / "token.bin"
        d = FakeDocker()
        code, rec = self.go(d)
        self.assert_refused_before_launch(code, rec, d)
        self.assertIn("token file lies inside", rec["refused"])

    def test_existing_out_refused_and_untouched(self):
        self.fx.out.mkdir()
        d = FakeDocker()
        code, _rec = self.go(d)
        self.assertEqual(code, runner.EXIT_REFUSED)
        self.assertEqual(list(self.fx.out.iterdir()), [])


class LifecycleControls(Base):
    def test_pass_one_launch_payload_on_stdin_only(self):
        d = FakeDocker()
        code, rec = self.go(d)
        self.assertEqual(code, runner.EXIT_PASS, rec)
        self.assertEqual(d.verbs(), EXPECTED_VERBS_PASS)
        self.assertEqual(d.calls[-1][0][1:], ["rm", FAKE_CID])
        self.assert_never_by_name(d, rec)
        (argv, _t, stdin), = d.runs()
        self.assertEqual(stdin, th.shared.payload_bytes(FAKE_ID, FAKE_SECRET))
        for a, _t2, s in d.calls:
            self.assertFalse(any(_has_needle(x) for x in a))
            if a[1] != "run":
                self.assertEqual(s, b"")
        cout = self.fx.out / "container_out"
        self.assertEqual(argv[-2], hashlib.sha256((cout / "action.json").read_bytes()).hexdigest())
        self.assertEqual(argv[-1], hashlib.sha256(
            (cout / "requirements.hashes.txt").read_bytes()).hexdigest())
        self.assertEqual(rec["launches"], 1)
        self.assertEqual(rec["ownership"], "confirmed")
        body = json.loads(self.record())
        self.assertEqual(body["result"], "PASSED")
        self.assertEqual(body["inner"], {"result": "PASSED", "exit_code": 0, "action_rc": 0,
                                         "stream_guard_hits": 0})
        self.assertFalse(body["token_guard"]["failed_closed"])

    def test_name_and_label_are_unpredictable(self):
        d = FakeDocker()
        _code, rec = self.go(d)
        self.assertRegex(rec["container_name"], r"modal_client_[0-9]{8}T[0-9]{6}Z_[0-9a-f]{16}")
        argv = d.runs()[0][0]
        label = argv[argv.index("--label") + 1]
        self.assertRegex(label, r"cxr_invocation=[0-9a-f]{32}")
        self.assertNotIn(label.split("=")[1], rec["container_name"])
        self.assertEqual(Path(argv[argv.index("--cidfile") + 1]).parent, self.fx.out.resolve())

    def test_name_collision_no_cidfile_no_destructive_command(self):
        """V2-F3: docker refuses the run (125) and writes no cidfile: nothing is inspected,
        killed or removed, so a pre-existing container of any name is never touched."""
        d = FakeDocker(run_rc=125, write_cid=False, inner=None)
        code, rec = self.go(d)
        self.assertEqual(code, runner.EXIT_INTERNAL)
        self.assertEqual(d.verbs(), ["image", "ps", "run"])
        self.assertEqual(rec["ownership"], "unknown_no_cidfile")
        self.assertFalse(rec["removed"])

    def test_owner_label_mismatch_no_kill_no_rm(self):
        d = FakeDocker(label_override="0" * 32)
        code, rec = self.go(d)
        self.assertEqual(code, runner.EXIT_INTERNAL)
        self.assertNotIn("kill", d.verbs())
        self.assertNotIn("rm", d.verbs())
        self.assertEqual(rec["ownership"], "not_confirmed")
        self.assertEqual(rec["ownership_refused"], ["kill", "rm"])
        self.assertFalse(rec["removed"])

    def test_missing_container_record_fails(self):
        d = FakeDocker(inner=None)
        code, rec = self.go(d)
        self.assertEqual(code, runner.EXIT_INTERNAL)
        self.assertEqual(rec["incontainer_record"], "missing")
        self.assertEqual(len(d.runs()), 1)
        self.assertEqual(d.verbs()[-4:], ["inspect", "logs", "inspect", "rm"])

    def test_unreadable_or_withheld_container_record_fails(self):
        for body, state in ((th.shared.WITHHELD, "withheld"), (b"[1, 2]", "unreadable"),
                            (b"\xff\xfe", "unreadable")):
            with self.subTest(body=body[:12]):
                self.setUp()
                code, rec = self.go(FakeDocker(inner_bytes=body))
                self.assertEqual(code, runner.EXIT_INTERNAL)
                self.assertEqual(rec["incontainer_record"], state)

    def test_inner_failure_with_rc0_is_not_a_pass(self):
        code, _rec = self.go(FakeDocker(inner="ACTION_FAILED", inner_exit=2))
        self.assertEqual(code, runner.EXIT_FAIL)

    def test_nonzero_client_result_forces_cleanup(self):
        d = FakeDocker(run_rc=2, inner="ACTION_FAILED", inner_exit=2)
        code, rec = self.go(d)
        self.assertEqual(code, runner.EXIT_FAIL)
        self.assertEqual(d.calls[-1][0][1:], ["rm", "-f", FAKE_CID])
        self.assertTrue(rec["forced_cleanup"])
        self.assertEqual(len(d.runs()), 1)

    def test_stop_exit_maps_to_5(self):
        code, _rec = self.go(FakeDocker(run_rc=5, inner="STOP", inner_exit=5))
        self.assertEqual(code, runner.EXIT_STOP)

    def test_launch_exception_cleans_up_once_no_retry(self):
        d = FakeDocker(run_raises=RuntimeError("FAKE launch failure"))
        code, rec = self.go(d)
        self.assertEqual(code, runner.EXIT_INTERNAL)
        self.assertEqual(d.verbs(), ["image", "ps", "run", "inspect", "kill", "inspect", "logs",
                                     "inspect", "rm"])
        self.assertEqual(d.calls[-1][0][1:], ["rm", "-f", FAKE_CID])
        self.assert_never_by_name(d, rec)
        self.assertEqual(rec["launch_exception"], "RuntimeError")
        self.assertEqual(rec["launches"], 1)

    def test_timeout_kills_and_fails(self):
        d = FakeDocker(timeout=True)
        code, rec = self.go(d)
        self.assertEqual(code, runner.EXIT_INTERNAL)
        self.assertIn("kill", d.verbs())
        self.assertEqual(len(d.runs()), 1)
        self.assertTrue(rec["run_timeout"])


class MalformedRecordControls(Base):
    """V2-F7: a well-formed JSON object with wrong field types is never a pass and never
    bypasses finalization."""

    def test_wrong_field_types_give_4_and_a_record(self):
        good = {"result": "PASSED", "exit_code": 0, "action": {"rc": 0, "stream_guard_hits": []}}
        cases = {"result_list": {"result": []}, "result_dict": {"result": {}},
                 "result_unknown": {"result": "DONE"}, "exit_str": {"exit_code": "0"},
                 "exit_bool": {"exit_code": False}, "action_list": {"action": []},
                 "rc_bool": {"action": {"rc": True}},
                 "hits_str": {"action": {"rc": 0, "stream_guard_hits": "stdout"}},
                 "hits_items": {"action": {"rc": 0, "stream_guard_hits": [1]}}}
        for label, change in cases.items():
            with self.subTest(label):
                self.setUp()
                d = FakeDocker(inner_obj=dict(good, **change))
                code, rec = self.go(d)
                self.assertEqual(code, runner.EXIT_INTERNAL)
                self.assertTrue(rec["incontainer_record"].startswith("malformed: "))
                self.assertEqual(json.loads(self.record())["result"], "INTERNAL")
                self.assertEqual(d.verbs()[-1], "rm")

    def test_unexpected_error_is_finalized(self):
        d = FakeDocker()
        with mock.patch.object(runner, "_read_inner", side_effect=TypeError("FAKE")):
            code, rec = self.go(d)
        self.assertEqual(code, runner.EXIT_INTERNAL)
        self.assertEqual(rec["internal_error"], "TypeError")
        self.assertEqual(json.loads(self.record())["internal_error"], "TypeError")


class InterruptControls(Base):
    """V2-F6: an interrupt never skips cleanup, finalization or the exit code."""

    def _interrupted(self, verb, **kw):
        d = FakeDocker(raise_on={verb: KeyboardInterrupt()}, **kw)
        code, rec = self.go(d)
        self.assertTrue(rec["interrupted"])
        self.assertIn("rm", d.verbs())
        self.assertTrue(json.loads(self.record())["interrupted"])
        return code, rec, d

    def test_interrupt_at_inspect_logs_or_rm_still_removes_and_exits_4(self):
        for verb in ("inspect", "logs", "rm"):
            with self.subTest(verb=verb):
                self.setUp()
                code, rec, d = self._interrupted(verb)
                self.assertEqual(code, runner.EXIT_INTERNAL)
                self.assertEqual(d.verbs().count("run"), 1)
                self.assertEqual(rec["removed"], verb != "rm")

    def test_interrupt_and_guard_hit_gives_6(self):
        code, rec, _d = self._interrupted("logs", run_stdout=b"x " + FAKE_ID.encode())
        self.assertEqual(code, runner.EXIT_TOKEN_GUARD)
        self.assertIn("run_stdout", rec["token_guard"]["hits"])

    def test_interrupt_during_launch_returns_4_after_cleanup(self):
        d = FakeDocker(run_raises=KeyboardInterrupt())
        code, rec = self.go(d)
        self.assertEqual(code, runner.EXIT_INTERNAL)
        self.assertEqual(rec["run_capture"]["stdout"], "none_launch_interrupted")
        self.assertEqual(d.verbs()[-1], "rm")
        self.assertTrue(json.loads(self.record())["interrupted"])

    def test_main_returns_the_code_after_an_interrupt(self):
        d = FakeDocker(run_raises=KeyboardInterrupt())
        buf = io.StringIO()
        with mock.patch.object(runner, "load_modules", return_value=(th, drv4, act)), \
                mock.patch.object(th, "default_stdin_runner", d), \
                mock.patch.object(th, "load_token_file", lambda p: FAKE_TOKEN), \
                mock.patch.object(drv4, "default_free_bytes", lambda: 200 * 2**30), \
                mock.patch.object(drv4.common, "verify_download",
                                  lambda dd, m: [dict(r) for r in self.fx.rows]), \
                contextlib.redirect_stdout(buf):
            code = runner.main(["--action-manifest", str(self.fx.manifest_path),
                                "--download-dir", str(self.fx.dl),
                                "--wheel-manifest", str(self.fx.wheel_manifest),
                                "--token-file", str(self.fx.token_file),
                                "--out", str(self.fx.out), "--gate-file", str(self.fx.gate_path)])
        self.assertEqual(code, runner.EXIT_INTERNAL)
        self.assertIn("runner exit 4", buf.getvalue())


class GuardControls(Base):
    def _spy(self, module):
        seen: list[tuple[str, bytes]] = []
        real = module._write_new

        def spy(path, data):
            seen.append((str(path), bytes(data)))
            return real(path, data)
        p = mock.patch.object(module, "_write_new", spy)
        p.start()
        self.addCleanup(p.stop)
        return seen

    def test_canary_never_reaches_a_host_write_boundary(self):
        """PREVENTION: every host write passes the guard before _write_new."""
        seen = self._spy(th.shared)
        d = FakeDocker(run_stdout=b"x " + FAKE_ID.encode() + b" y",
                       logs_stderr=FAKE_SECRET.encode("utf-16-le"),
                       inspect_stderr=FAKE_ID.encode().hex().encode())
        code, rec = self.go(d)
        self.assertEqual(code, runner.EXIT_TOKEN_GUARD)
        names = [Path(p).name for p, _ in seen]
        for expected in ("requirements.hashes.txt", "action.json", "docker_run_client.stdout.txt",
                         "docker_logs.stderr.txt", runner.RECORD_STAGING):
            self.assertIn(expected, names)
        self.assertFalse(any(_has_needle(data) for _, data in seen))
        self.assertEqual(self.record(), th.shared.MARKER)  # the record itself carried a hit
        self.assertIn("run_stdout", rec["token_guard"]["hits"])
        self.assertIn("logs_stderr", rec["token_guard"]["hits"])
        self.assertIn("driver_record", rec["token_guard"]["hits"])

    def test_container_out_leak_is_detection_only(self):
        """DETECTION ONLY: the fake container wrote the leak itself, so it was on disk
        before the scan; the scan overwrites it (not a secure erase) and fails closed."""
        d = FakeDocker(leak=b"FAKE leak " + FAKE_SECRET.encode())
        code, _rec = self.go(d)
        self.assertEqual(code, runner.EXIT_TOKEN_GUARD)
        self.assertEqual((self.fx.out / "container_out" / "leak.txt").read_bytes(),
                         th.shared.MARKER)

    def test_container_guard_signals_give_6(self):
        """V2-F5: each container-side guard signal becomes a host guard hit (exit 6)."""
        cases = {
            "record_marker": ({"inner_bytes": th.shared.MARKER}, "container_record_guard"),
            "result_guard_hit": ({"run_rc": 2, "inner_obj": {
                "result": "GUARD_HIT", "exit_code": 2,
                "action": {"rc": 0, "stream_guard_hits": ["stdout"]}}}, "container_guard_hit"),
            "stream_hits_only": ({"run_rc": 2, "inner_obj": {
                "result": "ACTION_FAILED", "exit_code": 2,
                "action": {"rc": 1, "stream_guard_hits": ["stderr"]}}}, "container_guard_hit"),
            "stream_file_marker": ({"stream_bytes": {"stdout": th.shared.MARKER}},
                                   "container_action_stdout_guard")}
        for label, (kw, hit) in cases.items():
            with self.subTest(label):
                self.setUp()
                code, rec = self.go(FakeDocker(**kw))
                self.assertEqual(code, runner.EXIT_TOKEN_GUARD)
                self.assertIn(hit, rec["token_guard"]["hits"])
                self.assertTrue(rec["token_guard"]["failed_closed"])


class EndToEndControls(Base):
    """The REAL container script runs inside the fake `docker run` (host temp folders stand
    in for /out, /src and /tmp; the reviewed V4 install steps are replaced by FakeV4; the
    action child is a real, approved, fenced fake child)."""

    def container(self, mutate_after_snapshot=False, child=None):
        fx = self.fx
        ctmp = fx.tmp / "ctmp"
        fake_v4 = FakeV4(ctmp)
        real_snapshot = ic.act.snapshot_tree
        child = child or ic.run_action_child

        def snapshot_then_mutate(root, files, dest):
            real_snapshot(root, files, dest)
            if mutate_after_snapshot:  # the host changes /src after the in-container check
                (fx.src / "cxr_fake" / "ok.py").write_bytes(
                    CHILD_FENCE + b"print('MUTATED after the snapshot')\n")

        def simulate(argv, stdin, out_mount):
            buf = io.StringIO()
            with contextlib.ExitStack() as stack:
                for target, attr, value in (
                        (ic, "OUT", out_mount), (ic, "SRC", fx.src), (ic, "SNAP", ctmp / "snap"),
                        (ic, "STATE", fx.state),   # B4 commit 9: the stand-in /state (bind folder or volume)
                        (ic, "ACTION_CWD", ctmp / "actioncwd"),
                        (ic, "CAPTURE_DIR", ctmp / "actioncap"),
                        (ic, "_module", lambda _n, _f: fake_v4),
                        (ic, "run_action_child", child),
                        (ic.act, "snapshot_tree", snapshot_then_mutate)):
                    stack.enter_context(mock.patch.object(target, attr, value))
                stack.enter_context(contextlib.redirect_stdout(buf))
                stack.enter_context(_admitted_child(
                    ctmp / "snap" / "src", fake_v4.TARGET.as_posix(), ctmp / "actioncwd",
                    fake_v4.scrub_env(dict(os.environ))[0]))
                code = ic.main([argv[-2], argv[-1]], stdin=io.BytesIO(stdin))
            return code, buf.getvalue().encode()
        return simulate

    def _go_e2e(self, module, volume=False, **kw):
        self.fx.manifest["argv"] = ["-m", module]
        if volume:   # B4 commit 9: the fixture's state folder stands in for the named volume's /state
            self.fx.manifest["state_host_dir"] = "volume:cxr_state_fake"
        self.fx.write()
        d = FakeDocker(container=self.container(**kw), volumes=("cxr_state_fake",) if volume else ())
        code, rec = self.go(d)
        return code, rec, self.fx.out / "container_out"

    def test_clean_action_passes_end_to_end(self):
        code, rec, cout = self._go_e2e("cxr_fake.ok")
        self.assertEqual(code, runner.EXIT_PASS, rec)
        self.assertEqual(rec["inner"]["result"], "PASSED")
        self.assertTrue((cout / "action.stdout.bin").read_bytes().startswith(b"fake ok"))
        inner = json.loads((cout / ic.RECORD_NAME).read_bytes())
        raw = (self.fx.state / runner.STATE_LEDGER).read_bytes()
        reading = {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
        self.assertEqual(inner["state_ledger"], {"before": reading, "after": reading})

    def test_a_volume_run_records_the_container_ledger_hashes_end_to_end(self):
        """B4 commit 9: the REAL container script reads the stand-in /state ledger read-only before and after the
        child; the runner records the actual size and SHA-256 under the bind mode's field names."""
        raw = (self.fx.state / runner.STATE_LEDGER).read_bytes()
        code, rec, _cout = self._go_e2e("cxr_fake.ok", volume=True)
        self.assertEqual(code, runner.EXIT_PASS, rec)
        expected = {"ledger_bytes": len(raw), "ledger_sha256": hashlib.sha256(raw).hexdigest()}
        self.assertEqual(rec["state"]["readings"], "incontainer")
        self.assertEqual((rec["state"]["before"], rec["state"]["after"]), (expected, expected))
        self.assertEqual((self.fx.state / runner.STATE_LEDGER).read_bytes(), raw)   # read-only: unchanged

    def test_the_after_reading_is_taken_however_the_child_ends(self):
        """B4 commit 9: the REAL step 5 with a child that changes the ledger (as a launcher's held stop would)
        and then raises: the container record still carries the after reading of the changed ledger."""
        ledger = self.fx.state / runner.STATE_LEDGER
        first, changed = ledger.read_bytes(), b"FAKE ledger after a held stop (controls only)\n"

        def raising_child(*_args):
            ledger.write_bytes(changed)
            raise RuntimeError("FAKE child fault")

        code, rec, cout = self._go_e2e("cxr_fake.ok", volume=True, child=raising_child)
        self.assertEqual(code, runner.EXIT_FAIL, rec)
        inner = json.loads((cout / ic.RECORD_NAME).read_bytes())
        self.assertEqual((inner["result"], inner["error"]), ("ERROR", "RuntimeError"))
        self.assertEqual(inner["state_ledger"]["before"]["sha256"], hashlib.sha256(first).hexdigest())
        self.assertEqual(inner["state_ledger"]["after"]["sha256"], hashlib.sha256(changed).hexdigest())
        self.assertEqual(rec["state"]["after"]["ledger_sha256"], hashlib.sha256(changed).hexdigest())

    def test_host_mutation_after_the_snapshot_cannot_reach_the_action(self):
        """V2-F2: /src changes between the in-container verification and the run; the action
        still runs the verified bytes from the invocation-owned snapshot."""
        code, rec, cout = self._go_e2e("cxr_fake.ok", mutate_after_snapshot=True)
        self.assertIn(b"MUTATED", (self.fx.src / "cxr_fake" / "ok.py").read_bytes())
        self.assertEqual(code, runner.EXIT_PASS, rec)
        out = (cout / "action.stdout.bin").read_bytes()
        self.assertTrue(out.startswith(b"fake ok"))
        self.assertNotIn(b"MUTATED", out)

    def test_child_leak_is_withheld_in_the_container_and_gives_6_on_the_host(self):
        """V2-F5 end to end: the container guard hit propagates to the host exit code."""
        seen = GuardControls._spy(self, th.shared)
        code, rec, cout = self._go_e2e("cxr_fake.leak")
        self.assertEqual(code, runner.EXIT_TOKEN_GUARD)
        self.assertEqual((cout / "action.stdout.bin").read_bytes(), th.shared.MARKER)
        self.assertIn("container_guard_hit", rec["token_guard"]["hits"])
        self.assertFalse(any(_has_needle(data) for _, data in seen))
        self.assertFalse(_has_needle((cout / ic.RECORD_NAME).read_bytes()))


class ContainerControls(unittest.TestCase):
    """The container script on the host, with temp folders standing in for /out, /src
    and /tmp. Install steps are not driven here (they are the reviewed V4 steps)."""

    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.tmp = Path(td.name)
        self.out, self.src = self.tmp / "out", self.tmp / "src"
        self.out.mkdir()
        _write_fake_src(self.src)
        self.state = self.tmp / "state"   # B4 commit 9: a temp stand-in for /state, never the host's /state
        self.state.mkdir()
        for attr, value in (("OUT", self.out), ("SRC", self.src), ("SNAP", self.tmp / "snap"),
                            ("STATE", self.state),
                            ("ACTION_CWD", self.tmp / "actioncwd"),
                            ("CAPTURE_DIR", self.tmp / "actioncap")):
            p = mock.patch.object(ic, attr, value)
            p.start()
            self.addCleanup(p.stop)
        self.seen: list[bytes] = []
        real = ic.shared._write_new

        def spy(path, data):
            self.seen.append(bytes(data))
            return real(path, data)
        p = mock.patch.object(ic.shared, "_write_new", spy)
        p.start()
        self.addCleanup(p.stop)
        self.req = b"fakepkg==0.0.0 --hash=sha256:" + b"0" * 64 + b"\n"
        (self.out / "requirements.hashes.txt").write_bytes(self.req)
        self.req_sha = hashlib.sha256(self.req).hexdigest()

    def payload(self) -> io.BytesIO:
        return io.BytesIO(ic.shared.payload_bytes(FAKE_ID, FAKE_SECRET))

    def action(self, argv) -> tuple[dict, str]:
        man = {"kind": act.KIND, "version": 1, "action_id": "fake_action", "argv": argv,
               "files": _files_rows(self.src), "pass_rc": [0], "action_timeout_s": 60}
        raw = act.container_action_bytes(man)
        (self.out / "action.json").write_bytes(raw)
        return act.validate_container_action(json.loads(raw)), hashlib.sha256(raw).hexdigest()

    def inner(self) -> dict:
        return json.loads((self.out / ic.RECORD_NAME).read_bytes())

    def test_the_ledger_reading_is_read_only_and_keeps_size_and_hash_alone(self):
        """B4 commit 9: ledger_reading on a regular file, and its fixed refusals; the file is never changed."""
        ledger = self.state / ic.STATE_LEDGER_NAME
        self.assertEqual(ic.ledger_reading(), {"error": "FileNotFoundError"})
        raw = b"FAKE ledger row (controls only)\n"
        ledger.write_bytes(raw)
        before = os.stat(ledger)
        self.assertEqual(ic.ledger_reading(), {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()})
        after = os.stat(ledger)
        self.assertEqual((after.st_size, after.st_mtime_ns), (before.st_size, before.st_mtime_ns))
        self.assertEqual(ledger.read_bytes(), raw)
        with mock.patch.object(ic, "STATE_LEDGER_MAX_BYTES", len(raw) - 1):
            self.assertEqual(ic.ledger_reading(), {"error": "over_the_bound"})
        ledger.unlink()
        ledger.mkdir()
        self.assertEqual(ic.ledger_reading(), {"error": "not_a_regular_file"})

    def test_payload_refused_record_written_guarded(self):
        code = ic.main(["a" * 64, self.req_sha], stdin=io.BytesIO(b"not a payload"))
        self.assertEqual(code, ic.EXIT_FAIL)
        self.assertEqual(self.inner()["result"], "PAYLOAD_REFUSED")

    def test_action_hash_mismatch_refused(self):
        self.action(["-m", "cxr_fake.ok"])
        code = ic.main(["b" * 64, self.req_sha], stdin=self.payload())
        self.assertEqual(code, ic.EXIT_FAIL)
        self.assertEqual(self.inner()["result"], "ACTION_REFUSED")
        self.assertFalse(any(_has_needle(d) for d in self.seen))

    def test_requirements_hash_mismatch_refused(self):
        _spec, sha = self.action(["-m", "cxr_fake.ok"])
        code = ic.main([sha, "c" * 64], stdin=self.payload())
        self.assertEqual(code, ic.EXIT_FAIL)
        self.assertIn("requirements file hash", self.inner()["action_check"])

    def test_tree_mismatch_refused(self):
        _spec, sha = self.action(["-m", "cxr_fake.ok"])
        (self.src / "cxr_fake" / "extra.py").write_bytes(b"")
        code = ic.main([sha, self.req_sha], stdin=self.payload())
        self.assertEqual(code, ic.EXIT_FAIL)
        self.assertIn("1 extra", self.inner()["action_check"])

    def test_changed_before_the_snapshot_refused(self):
        _spec, sha = self.action(["-m", "cxr_fake.ok"])
        (self.src / "cxr_fake" / "ok.py").write_bytes(CHILD_FENCE + b"print('FAKE ok')\n")
        code = ic.main([sha, self.req_sha], stdin=self.payload())
        self.assertEqual(code, ic.EXIT_FAIL)
        self.assertIn("source file changed", self.inner()["action_check"])

    def test_record_canary_is_withheld(self):
        rec = {"kind": "X", "result": "PASSED", "x": FAKE_SECRET.encode("utf-16-le")}
        with mock.patch.object(ic, "run_steps", return_value=(rec, 0, NEEDLES)):
            code = ic.main(["a" * 64, self.req_sha], stdin=self.payload())
        self.assertEqual(code, ic.EXIT_FAIL)
        self.assertEqual((self.out / ic.RECORD_NAME).read_bytes(), ic.shared.MARKER)
        self.assertFalse(any(_has_needle(d) for d in self.seen))

    def _child(self, module, mutate_after_snapshot=False):
        spec, _sha = self.action(["-m", module])
        ic.SNAP.mkdir()
        act.snapshot_tree(self.src, spec["files"], ic.SNAP / "src")
        if mutate_after_snapshot:
            (self.src / "cxr_fake" / "ok.py").write_bytes(CHILD_FENCE + b"print('MUTATED')\n")
        base = _controlled_base_env()
        target = self.tmp / "target"
        target.mkdir()
        with _admitted_child(ic.SNAP / "src", str(target), ic.ACTION_CWD, base):
            return ic.run_action_child(sys.executable, base, FAKE_ID, FAKE_SECRET, spec, NEEDLES,
                                       str(target))

    def test_action_stream_canary_never_reaches_the_boundary(self):
        res = self._child("cxr_fake.leak")
        self.assertEqual(res["rc"], 0)
        self.assertEqual(res["stream_guard_hits"], ["stdout"])
        self.assertEqual((self.out / "action.stdout.bin").read_bytes(), ic.shared.MARKER)
        self.assertFalse(any(_has_needle(d) for d in self.seen))
        self.assertFalse([k for k in os.environ if k.upper().startswith("MODAL_")])
        self.assertFalse(any(_has_needle(a) for a in res["argv"]))

    def test_clean_action_streams_written(self):
        res = self._child("cxr_fake.ok")
        self.assertEqual(res["rc"], 0)
        self.assertEqual(res["stream_guard_hits"], [])
        self.assertTrue((self.out / "action.stdout.bin").read_bytes().startswith(b"fake ok"))
        self.assertEqual(res["argv"][1:4], ["-S", "-P", "-B"])

    def test_mutation_after_the_snapshot_does_not_reach_the_child(self):
        res = self._child("cxr_fake.ok", mutate_after_snapshot=True)
        self.assertEqual(res["rc"], 0)
        out = (self.out / "action.stdout.bin").read_bytes()
        self.assertTrue(out.startswith(b"fake ok"))
        self.assertNotIn(b"MUTATED", out)

    def test_src_script_path_maps_to_the_snapshot(self):
        mapped = ic.snapshot_argv(["/src/cxr_fake/ok.py", "--x"])
        self.assertEqual(mapped, [f"{(ic.SNAP / 'src').as_posix()}/cxr_fake/ok.py", "--x"])
        self.assertEqual(ic.snapshot_argv(["-m", "cxr_fake.ok"]), ["-m", "cxr_fake.ok"])


def _unchecked_popen(mod_name: str, attr: str, value) -> bool:
    """V9: True for the real Popen held anywhere but the named owned holder (this module's
    _REAL_POPEN), or for any class whose MRO holds the real Popen without _PopenAllowlist.
    The MRO is read only from real classes (never through issubclass on arbitrary objects)."""
    if value is _REAL_POPEN:
        return (mod_name, attr) != (__name__, "_REAL_POPEN")
    mro = getattr(value, "__mro__", None) if isinstance(value, type) else None
    return type(mro) is tuple and any(c is _REAL_POPEN for c in mro) and not any(c is _PopenAllowlist for c in mro)


class FenceControls(unittest.TestCase):
    """V2-F8: the fences were in place before the subjects loaded, and they hold."""

    def test_fences_installed_before_subject_loading(self):
        self.assertEqual(FENCED_BEFORE_SUBJECTS, {"socket": True, "resolvers": True, "popen": True,
                                                  "system": True, "subjects_loaded": False})
        self.assertIs(ic.subprocess.Popen, _PopenAllowlist)

    def test_unapproved_subprocess_refused(self):
        for argv in ([sys.executable, "-c", "pass"],
                     [sys.executable, "-S", "-P", "-B", "-m", "cxr_fake.entry"],
                     ["docker", "ps"], "docker ps"):
            with self.subTest(argv=argv), self.assertRaises(AssertionError):
                subprocess.run(argv, check=False)

    def test_datagram_and_stream_sockets_refused(self):
        for kind in (socket.SOCK_DGRAM, socket.SOCK_STREAM):
            with self.subTest(kind=kind), self.assertRaises(AssertionError):
                socket.socket(socket.AF_INET, kind)
        with self.assertRaises(AssertionError):
            socket.getaddrinfo("example.invalid", 443)

    def test_shell_entry_points_refused(self):
        with self.assertRaises(AssertionError):
            os.system("echo x")
        with self.assertRaises(AssertionError):
            os.popen("echo x")

    def test_fake_children_start_with_the_fence(self):
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "src"
            _write_fake_src(src)
            for name in ("ok.py", "leak.py", "entry.py", "probe.py"):
                with self.subTest(name=name):
                    raw = (src / "cxr_fake" / name).read_bytes()
                    self.assertTrue(raw.startswith(CHILD_FENCE))

    def test_parent_network_and_resolver_entry_points_are_fenced(self):
        """V5-3: every NET_NAMES entry point on socket and _socket (reverse DNS getnameinfo,
        gethostbyaddr and getfqdn included) is FIRST proved to be the fence, and only then
        called, so a missing patch fails before any real resolver could be reached."""
        seen = []
        for mod in (socket, _socket):
            for name in NET_NAMES:
                if not hasattr(mod, name):
                    continue
                with self.subTest(f"{mod.__name__}.{name}"):
                    entry = getattr(mod, name)
                    self.assertIn(entry, (_fenced, _FencedSocket))
                    with self.assertRaises(AssertionError):
                        entry(("192.0.2.1", 443), 0)
                    seen.append(f"{mod.__name__}.{name}")
        for name in ("socket.getnameinfo", "_socket.getnameinfo", "socket.gethostbyaddr",
                     "_socket.gethostbyaddr", "socket.getfqdn", "_socket.socket",
                     "socket.SocketType", "_socket.SocketType"):  # V7: the constructor alias
            self.assertIn(name, seen)

    def test_parent_and_child_fence_the_same_list(self):
        names = repr(NET_NAMES).encode("ascii")
        self.assertIn(b"for _n in " + names + b":", CHILD_FENCE)
        self.assertIn(b"for n in " + names + b"]", PROBE_BODY)
        self.assertNotIn(b"@NET_NAMES@", CHILD_FENCE + PROBE_BODY)

    def test_no_loaded_module_keeps_an_original_entry_point(self):
        """V8 (reviewer 2 fix-check finding 1): every module in sys.modules other than socket and
        _socket is scanned, and none may hold an attribute that IS a recorded original socket or
        _socket entry point. Fails on V7: there `from unittest import mock` imported asyncio and
        ssl before the fence, so ssl.socket and ssl.create_connection were the originals."""
        self.assertEqual(LOADED_BEFORE_FENCE, {"unittest": False, "unittest.mock": False,
                                               "asyncio": False, "ssl": False})
        recorded = {f"{m}.{n}" for m, n, _obj in _ORIGINAL_ENTRIES}
        for name in ("socket.socket", "socket.SocketType", "socket.create_connection", "_socket.socket"):
            self.assertIn(name, recorded)
        # identity, never equality: _ORIGINAL_ENTRIES keeps every original alive, so its id is stable
        original_ids = {id(obj) for _m, _n, obj in _ORIGINAL_ENTRIES}
        scanned = [(mod_name, attrs) for mod_name, attrs in
                   ((n, getattr(m, "__dict__", None)) for n, m in list(sys.modules.items()))
                   if mod_name not in ("socket", "_socket") and isinstance(attrs, dict)]
        copies = [f"{mod_name}.{attr}" for mod_name, attrs in scanned for attr, value in list(attrs.items())
                  if id(value) in original_ids]
        self.assertEqual(copies, [])
        self.assertGreater(len(scanned), 100)
        ssl_mod = sys.modules["ssl"]   # loaded through unittest.mock -> asyncio, AFTER the fence
        self.assertIs(ssl_mod.socket, _FencedSocket)
        self.assertIs(ssl_mod.create_connection, _fenced)

    def test_no_loaded_module_keeps_the_real_popen_or_an_unchecked_subclass(self):
        """V9 (Q-V8-1 = B): every module in sys.modules is scanned. No attribute may BE the real
        Popen, except the named owned holder of this module (_REAL_POPEN, used only by
        _real_launch), and no attribute may be a class whose MRO holds the real Popen without
        _PopenAllowlist. Fails on V8: asyncio.windows_utils.Popen subclassed the REAL Popen
        there (unittest.mock imported asyncio before the function allowlist was installed)."""
        self.assertIs(subprocess.Popen, _PopenAllowlist)
        self.assertIs(FENCED_BEFORE_SUBJECTS["popen"], True)
        scanned = [(mod_name, attrs) for mod_name, attrs in
                   ((n, getattr(m, "__dict__", None)) for n, m in list(sys.modules.items()))
                   if isinstance(attrs, dict)]
        found = [f"{mod_name}.{attr}" for mod_name, attrs in scanned for attr, value in list(attrs.items())
                 if _unchecked_popen(mod_name, attr, value)]
        self.assertEqual(found, [])
        self.assertGreater(len(scanned), 100)
        self.assertIs(sys.modules[__name__].__dict__.get("_REAL_POPEN"), _REAL_POPEN)  # the one exemption
        if sys.platform == "win32":
            self.assertIn("asyncio.windows_utils", dict(scanned))

    def test_asyncio_windows_popen_inherits_the_allowlist_and_refuses(self):
        """V9 (Q-V8-1 = B): asyncio.windows_utils.Popen, through which the Windows Proactor loop
        starts every asyncio subprocess (create_subprocess_exec/_shell, loop.subprocess_exec/
        _shell), is PROVED to inherit _PopenAllowlist before it is called. The owned primitive
        is a spy throughout, so even a missing check could not start a process. Unapproved
        arguments, in the transport's own call form too, refuse before the real boundary.
        Fails on V8 at the MRO precondition, before any call."""
        if sys.platform != "win32":
            self.skipTest("asyncio.windows_utils exists only on Windows")
        wu = sys.modules["asyncio.windows_utils"]
        mro = wu.Popen.__mro__
        self.assertIn(_PopenAllowlist, mro)
        self.assertLess(mro.index(_PopenAllowlist), mro.index(_REAL_POPEN))
        self.assertIs(sys.modules["asyncio.windows_events"].windows_utils, wu)  # the transport's Popen
        reached = []

        def spy(*_a, **_k):
            reached.append(True)
            raise RuntimeError("the real process boundary was reached")
        probe = [sys.executable, "-c", "pass"]
        approved = [sys.executable, "-S", "-P", "-B", "-m", "cxr_fake.ok"]
        with tempfile.TemporaryDirectory() as td, mock.patch.dict(globals(), {"_real_launch": spy}):
            tmp = Path(td)
            with open(tmp / "o.bin", "xb") as fo, open(tmp / "e.bin", "xb") as fe:
                cases = {
                    "plain": lambda: wu.Popen(probe),
                    "transport_form": lambda: wu.Popen(probe, shell=False, stdin=None, stdout=None,
                                                       stderr=None, bufsize=0),
                    "shell_string": lambda: wu.Popen("docker ps", shell=True, stdin=None, stdout=None,
                                                     stderr=None, bufsize=0),
                    "approved_argv_not_admitted": lambda: wu.Popen(approved, stdin=subprocess.DEVNULL,
                                                                   stdout=fo, stderr=fe, env={}, cwd=tmp)}
                for label, call in cases.items():
                    with self.subTest(label), self.assertRaises(AssertionError):
                        call()
            self.assertEqual((tmp / "o.bin").read_bytes(), b"")
        self.assertEqual(reached, [])

    def test_asyncio_windows_popen_admits_only_the_admitted_child_via_the_owned_primitive(self):
        """V9: the positive path, so a blanket denial cannot pass. The admitted fake child,
        started through asyncio.windows_utils.Popen, passes every check and reaches the owned
        primitive (a spy here) with the private baseline environment. The real primitive
        itself starts approved children in test_child_resolvers_and_process_boundaries_are_fenced.
        Fails on V8 at the MRO precondition, before any call."""
        if sys.platform != "win32":
            self.skipTest("asyncio.windows_utils exists only on Windows")
        wu = sys.modules["asyncio.windows_utils"]
        self.assertIn(_PopenAllowlist, wu.Popen.__mro__)
        reached = []

        def spy(proc, args, **k):
            reached.append((type(proc), list(args), k["env"]))
            raise RuntimeError("the real process boundary was reached")
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            snap, target, cwd = tmp / "snap" / "src", tmp / "target", tmp / "cwd"
            _write_fake_src(snap)
            target.mkdir()
            cwd.mkdir()
            argv = [sys.executable, "-S", "-P", "-B", "-m", "cxr_fake.ok"]
            with _admitted_child(snap, str(target), cwd, _controlled_base_env()) as env, \
                    open(tmp / "o.bin", "xb") as fo, open(tmp / "e.bin", "xb") as fe, \
                    mock.patch.dict(globals(), {"_real_launch": spy}):
                baseline = dict(_ADMISSION["current"]["env"])
                with self.assertRaises(RuntimeError):
                    wu.Popen(argv, stdin=subprocess.DEVNULL, stdout=fo, stderr=fe, env=env, cwd=cwd)
        self.assertEqual(reached, [(wu.Popen, argv, baseline)])

    def test_child_invocation_is_bound_to_the_admitted_code_and_environment(self):
        """V5-2: the same approved `-m cxr_fake.ok` spelling with any other environment
        (another PYTHONPATH tree, an import setting, an added, dropped or changed name),
        another working folder, changed module bytes or a shadowing file on the search path
        refuses BEFORE the real process boundary."""
        reached = []

        def real_popen(*_a, **_k):
            reached.append(True)
            raise RuntimeError("the real process boundary was reached")
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            snap, other, target, cwd = tmp / "snap" / "src", tmp / "other", tmp / "target", tmp / "cwd"
            _write_fake_src(snap)
            _write_fake_src(other)
            (other / "cxr_fake" / "ok.py").write_bytes(b"print('FAKE other tree, no fence')\n")
            target.mkdir()
            cwd.mkdir()
            argv = [sys.executable, "-S", "-P", "-B", "-m", "cxr_fake.ok"]
            with _admitted_child(snap, str(target), cwd, _controlled_base_env()) as env, \
                    open(tmp / "o.bin", "xb") as fo, open(tmp / "e.bin", "xb") as fe, \
                    mock.patch.dict(globals(), {"_real_launch": real_popen}):  # V9: the owned primitive
                _check_admitted(dict(env), cwd)  # the admitted invocation itself passes
                no_bytecode = {k: v for k, v in env.items() if k != "PYTHONDONTWRITEBYTECODE"}
                cases = {
                    "pythonpath_other_tree": (dict(env, PYTHONPATH=os.pathsep.join(
                        (other.as_posix(), str(target)))), cwd),
                    "pythonpath_prepended": (dict(env, PYTHONPATH=other.as_posix() + os.pathsep
                                                  + env["PYTHONPATH"]), cwd),
                    "pythonhome": (dict(env, PYTHONHOME=str(other)), cwd),
                    "pythonuserbase": (dict(env, PYTHONUSERBASE=str(other)), cwd),
                    "pythonstartup": (dict(env, PYTHONSTARTUP=str(other / "cxr_fake" / "ok.py")),
                                      cwd),
                    "added_name": (dict(env, FAKE_EXTRA="1"), cwd),
                    "dropped_name": (no_bytecode, cwd),
                    "changed_token": (dict(env, MODAL_TOKEN_ID="ak-FAKEother000000000TEST3"), cwd),
                    "other_cwd": (dict(env), other)}
                for label, (case_env, case_cwd) in cases.items():
                    with self.subTest(label), self.assertRaises(AssertionError):
                        subprocess.run(argv, check=False, stdin=subprocess.DEVNULL, stdout=fo,
                                       stderr=fe, env=case_env, cwd=case_cwd)
                ok = snap / "cxr_fake" / "ok.py"
                ok.write_bytes(FAKE_TREE["cxr_fake/ok.py"] + b"print('FAKE changed')\n")
                with self.subTest("changed_module_bytes"), self.assertRaises(AssertionError):
                    subprocess.run(argv, check=False, stdin=subprocess.DEVNULL, stdout=fo,
                                   stderr=fe, env=dict(env), cwd=cwd)
                ok.write_bytes(FAKE_TREE["cxr_fake/ok.py"])
                (target / "socket.py").write_bytes(b"")
                with self.subTest("shadow_on_the_search_path"), self.assertRaises(AssertionError):
                    subprocess.run(argv, check=False, stdin=subprocess.DEVNULL, stdout=fo,
                                   stderr=fe, env=dict(env), cwd=cwd)
            self.assertEqual(reached, [])
            self.assertEqual((tmp / "o.bin").read_bytes(), b"")
        with self.assertRaises(AssertionError):  # no admission at all
            _check_admitted({}, tmp)

    def test_in_place_change_to_the_yielded_environment_cannot_move_the_admission(self):
        """V6-1 (V5-1): the yielded env is a caller-owned copy. Changed IN PLACE after admission
        (PYTHONPATH to another tree or prepended, an added import setting), the same approved
        argv with that dict, and with a copy of it, refuses BEFORE the real process boundary;
        the private baseline is unchanged and read-only; the admitted launch receives the
        baseline, not the caller's dict."""
        reached = []

        def real_popen(*_a, **k):
            reached.append(k["env"])
            raise RuntimeError("the real process boundary was reached")
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            snap, other, target, cwd = tmp / "snap" / "src", tmp / "other", tmp / "target", tmp / "cwd"
            _write_fake_src(snap)
            _write_fake_src(other)
            (other / "cxr_fake" / "ok.py").write_bytes(b"print('FAKE other tree, no fence')\n")
            target.mkdir()
            cwd.mkdir()
            argv = [sys.executable, "-S", "-P", "-B", "-m", "cxr_fake.ok"]
            with _admitted_child(snap, str(target), cwd, _controlled_base_env()) as env, \
                    open(tmp / "o.bin", "xb") as fo, open(tmp / "e.bin", "xb") as fe, \
                    mock.patch.dict(globals(), {"_real_launch": real_popen}):  # V9: the owned primitive
                admitted = _ADMISSION["current"]["env"]
                baseline = dict(admitted)
                self.assertEqual(env, baseline)
                self.assertIsNot(env, admitted)
                mutations = {
                    "pythonpath_other_tree": ("PYTHONPATH", os.pathsep.join((other.as_posix(), str(target)))),
                    "pythonpath_prepended": ("PYTHONPATH", other.as_posix() + os.pathsep + env["PYTHONPATH"]),
                    "pythonhome_added": ("PYTHONHOME", str(other))}
                for label, (name, value) in mutations.items():
                    saved = dict(env)
                    env[name] = value  # in place, on the yielded dict itself
                    for form, case_env in (("same_dict", env), ("copy", dict(env))):
                        with self.subTest(label, form=form), self.assertRaises(AssertionError):
                            subprocess.run(argv, check=False, stdin=subprocess.DEVNULL, stdout=fo,
                                           stderr=fe, env=case_env, cwd=cwd)
                    self.assertEqual(dict(_ADMISSION["current"]["env"]), baseline)
                    env.clear()
                    env.update(saved)
                self.assertEqual(reached, [])
                with self.assertRaises(TypeError):  # the baseline is read-only
                    admitted["PYTHONPATH"] = other.as_posix()
                with self.assertRaises(RuntimeError):  # the restored admitted launch reaches the spy
                    subprocess.run(argv, check=False, stdin=subprocess.DEVNULL, stdout=fo,
                                   stderr=fe, env=env, cwd=cwd)
            self.assertEqual(reached, [baseline])
            self.assertIsNot(reached[0], env)
            self.assertEqual((tmp / "o.bin").read_bytes(), b"")

    def test_popen_execution_changing_options_refused(self):
        """V4-R3: an approved argv with any execution-changing or unapproved option never
        reaches the real Popen."""
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            argv = [sys.executable, "-S", "-P", "-B", "-m", "cxr_fake.ok"]
            with open(tmp / "o.bin", "xb") as fo, open(tmp / "e.bin", "xb") as fe:
                base = {"stdin": subprocess.DEVNULL, "stdout": fo, "stderr": fe, "env": {},
                        "cwd": tmp}
                cases = {"executable": dict(base, executable=sys.executable),
                         "shell": dict(base, shell=True),
                         "creationflags": dict(base, creationflags=0),
                         "startupinfo": dict(base, startupinfo=None),
                         "close_fds": dict(base, close_fds=False),
                         "preexec_fn": dict(base, preexec_fn=None),
                         "text": dict(base, text=True),
                         "stdin_none": dict(base, stdin=None),
                         "stdout_pipe": dict(base, stdout=subprocess.PIPE),
                         "env_none": dict(base, env=None),
                         "missing_cwd": {k: v for k, v in base.items() if k != "cwd"}}
                for label, kw in cases.items():
                    with self.subTest(label), self.assertRaises(AssertionError):
                        subprocess.run(argv, check=False, **kw)
                calls = (("positional_bufsize", lambda: subprocess.Popen(argv, 0, **base)),
                         ("tuple_argv", lambda: subprocess.Popen(tuple(argv), **base)),
                         ("string_argv", lambda: subprocess.Popen(" ".join(argv), **base)))
                for label, call in calls:
                    with self.subTest(label), self.assertRaises(AssertionError):
                        call()
            self.assertEqual((tmp / "o.bin").read_bytes(), b"")

    def test_child_resolvers_and_process_boundaries_are_fenced(self):
        """V4-R3: inside an approved fake child, every resolver/network and process/shell
        entry point is the fence BEFORE the body runs. The probe calls an entry point only
        after proving it IS the fence, so no real DNS or process call can happen."""
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            src, out, snap = tmp / "src", tmp / "out", tmp / "snap"
            _write_fake_src(src)
            out.mkdir()
            man = {"kind": act.KIND, "version": 1, "action_id": "fake_action",
                   "argv": ["-m", "cxr_fake.probe"], "files": _files_rows(src), "pass_rc": [0],
                   "action_timeout_s": 60}
            spec = act.validate_container_action(json.loads(act.container_action_bytes(man)))
            with contextlib.ExitStack() as stack:
                for attr, value in (("OUT", out), ("SNAP", snap), ("ACTION_CWD", tmp / "cwd"),
                                    ("CAPTURE_DIR", tmp / "cap")):
                    stack.enter_context(mock.patch.object(ic, attr, value))
                snap.mkdir()
                act.snapshot_tree(src, spec["files"], snap / "src")
                (tmp / "target").mkdir()
                base = _controlled_base_env()
                stack.enter_context(_admitted_child(snap / "src", str(tmp / "target"), tmp / "cwd",
                                                    base))
                res = ic.run_action_child(sys.executable, base, FAKE_ID, FAKE_SECRET, spec,
                                          NEEDLES, str(tmp / "target"))
            lines = (out / "action.stdout.bin").read_bytes().decode("utf-8").splitlines()
        self.assertEqual(res["rc"], 0, lines)
        self.assertEqual([ln for ln in lines if ln.startswith(("UNFENCED", "NOT_BLOCKED"))], [])
        required = ["blocked socket socket", "blocked socket create_connection",
                    "blocked socket getaddrinfo", "blocked socket getnameinfo",
                    "blocked socket gethostbyname", "blocked socket gethostbyname_ex",
                    "blocked socket gethostbyaddr", "blocked socket getfqdn",
                    "blocked _socket socket", "blocked _socket getaddrinfo",
                    "blocked _socket getnameinfo", "blocked _socket gethostbyname",
                    "blocked _socket gethostbyname_ex", "blocked _socket gethostbyaddr",
                    "blocked socket SocketType", "blocked _socket SocketType",  # V7
                    "blocked subprocess Popen", "blocked subprocess run",
                    "blocked os system", "blocked os popen"]
        if _winapi is not None:
            required.append("blocked _winapi CreateProcess")
        for line in required:
            self.assertIn(line, lines)


# The reviewed prefixes, read only: each HostCustodyControls setUp copies from these.
ORIGINAL_HOST_DIRS = {a: getattr(runner, a) for a in ("TOKEN_V2_DIR", "V4_DIR", "SCRIPT_DIR")}


class HostCustodyControls(unittest.TestCase):
    """V4-R1: the host closure executes only from the bytes that were verified. Temp copies
    of the five closure files stand in for the reviewed prefixes (never touched)."""

    MUTATION = b"\nimport builtins\nbuiltins.CXR_R1_MUTATED_RAN = True\n"

    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.addCleanup(builtins.__dict__.pop, "CXR_R1_MUTATED_RAN", None)
        tmp = Path(td.name)
        self.dirs = {"TOKEN_V2_DIR": tmp / runner.TOKEN_V2_DIR.name,
                     "V4_DIR": tmp / runner.V4_DIR.name,
                     "SCRIPT_DIR": tmp / "v4prefix" / "incontainer"}
        self.files = {"token_host": ("TOKEN_V2_DIR", "modal_token_host.py"),
                      "token_shared": ("TOKEN_V2_DIR", "incontainer/modal_token_shared.py"),
                      "v4_driver": ("V4_DIR", "public30_offline_import_driver.py"),
                      "v4_common": ("V4_DIR", "public30_common.py"),
                      "action": ("SCRIPT_DIR", "modal_client_action.py")}
        copies = [*self.files.values(), *(("SCRIPT_DIR", n) for n in runner.SCRIPT_PINS)]
        for attr, rel in copies:
            dst = self.dirs[attr] / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            if not dst.exists():
                dst.write_bytes((ORIGINAL_HOST_DIRS[attr] / rel).read_bytes())
        for attr, value in self.dirs.items():
            p = mock.patch.object(runner, attr, value)
            p.start()
            self.addCleanup(p.stop)

    def path(self, label: str) -> Path:
        attr, rel = self.files[label]
        return self.dirs[attr] / rel

    def mutate(self, label: str) -> None:
        with open(self.path(label), "ab") as fh:
            fh.write(self.MUTATION)

    def assert_custody(self, mods) -> None:
        th_, drv4_, act_ = mods
        for mod in (th_, th_.shared, drv4_, drv4_.common, act_):
            self.assertIsInstance(mod.__loader__, runner._CustodyLoader)
        self.assertIs(importlib.util.spec_from_file_location, _REAL_SPEC_FROM_FILE)

    def test_closure_executes_from_custody(self):
        self.assert_custody(runner.load_modules())
        self.assertEqual(len(runner.host_closure()), 5)

    def test_mutation_between_verification_and_execution(self):
        """Each closure file, including the transitive siblings (token shared, V4 common),
        is replaced after verification: the mutated code never runs. It either loads the
        original verified bytes, or the composed V4 pin check refuses."""
        expected = {"token_host": "original", "token_shared": "original",
                    "v4_driver": "refused", "v4_common": "refused", "action": "original"}
        for label, outcome in expected.items():
            with self.subTest(label):
                self.setUp()
                try:
                    mods = runner.load_modules(after_verify=lambda lab=label: self.mutate(lab))
                except RuntimeError as exc:
                    self.assertEqual(outcome, "refused", str(exc))
                    self.assertIn("pin mismatch", str(exc))
                else:
                    self.assertEqual(outcome, "original")
                    self.assert_custody(mods)
                self.assertIn(self.MUTATION, self.path(label).read_bytes())
                self.assertFalse(hasattr(builtins, "CXR_R1_MUTATED_RAN"))
                self.assertIs(importlib.util.spec_from_file_location, _REAL_SPEC_FROM_FILE)

    def test_mutation_before_verification_refuses(self):
        for label in self.files:
            with self.subTest(label):
                self.setUp()
                self.mutate(label)
                with self.assertRaises(runner.RunnerError):
                    runner.load_modules()
                self.assertFalse(hasattr(builtins, "CXR_R1_MUTATED_RAN"))

    def test_unadmitted_module_path_refuses(self):
        executed: list = []
        with runner._custody_imports({}, executed), self.assertRaises(runner.RunnerError):
            importlib.util.spec_from_file_location("other", self.path("action"))
        self.assertEqual(executed, [])
        self.assertIs(importlib.util.spec_from_file_location, _REAL_SPEC_FROM_FILE)

    def test_main_refuses_a_composed_pin_mismatch_before_any_gate(self):
        buf = io.StringIO()
        with mock.patch.object(runner, "load_modules",
                               side_effect=RuntimeError("pin mismatch: V4 FAKE")), \
                mock.patch.object(runner, "run_action") as ra, contextlib.redirect_stdout(buf):
            code = runner.main(["--action-manifest", "a", "--download-dir", "d",
                                "--wheel-manifest", "m", "--token-file", "t", "--out", "o"])
        self.assertEqual(code, runner.EXIT_REFUSED)
        ra.assert_not_called()


def _interrupt_now() -> None:
    """Calls the SIGINT handler installed at this moment, as a real Ctrl-C would."""
    handler = signal.getsignal(signal.SIGINT)
    if handler is signal.default_int_handler or not callable(handler):
        raise AssertionError("no deferral handler is installed here")
    handler(signal.SIGINT, None)


class FinalizationControls(Base):
    """V4-R2: the returned code, the in-memory record and the published record agree."""

    def assert_agree(self, code, rec):
        body = self.record()
        self.assertEqual(rec["exit_code"], code)
        if body in (th.shared.MARKER, th.shared.WITHHELD):
            self.assertEqual(code, runner.EXIT_TOKEN_GUARD)
            return None
        saved = json.loads(body)
        self.assertEqual(saved["exit_code"], code)
        self.assertEqual(saved["result"], rec["result"])
        self.assertEqual(saved["interrupted"], rec["interrupted"])
        return saved

    def test_interrupt_during_the_container_out_scan(self):
        real = th.Redactor.scan_tree

        def scan(self_, root, label):
            found = real(self_, root, label)
            _interrupt_now()
            return found
        with mock.patch.object(th.Redactor, "scan_tree", scan):
            code, rec = self.go(FakeDocker())
        self.assertEqual(code, runner.EXIT_INTERNAL)
        saved = self.assert_agree(code, rec)
        self.assertEqual((saved["result"], saved["interrupted"]), ("INTERNAL", True))

    def test_interrupt_during_serialization_refreezes(self):
        real = th.Redactor.record_body
        calls = {"n": 0}

        def body(self_, obj):
            calls["n"] += 1
            if calls["n"] == 1:
                _interrupt_now()
            return real(self_, obj)
        with mock.patch.object(th.Redactor, "record_body", body):
            code, rec = self.go(FakeDocker())
        self.assertEqual(code, runner.EXIT_INTERNAL)
        self.assertEqual(calls["n"], 2)
        saved = self.assert_agree(code, rec)
        self.assertEqual((saved["result"], saved["interrupted"]), ("INTERNAL", True))

    def test_interrupt_during_the_record_write_cannot_change_the_outcome(self):
        real = th.shared._write_new

        def write(path, data):
            if Path(path).name == runner.RECORD_STAGING:
                _interrupt_now()
            return real(path, data)
        with mock.patch.object(th.shared, "_write_new", write):
            code, rec = self.go(FakeDocker())
        self.assertEqual(code, runner.EXIT_PASS)
        saved = self.assert_agree(code, rec)
        self.assertEqual((saved["result"], saved["interrupted"]), ("PASSED", False))

    def test_token_free_container_guard_signal_is_6_everywhere(self):
        code, rec = self.go(FakeDocker(inner_bytes=th.shared.MARKER))
        self.assertEqual(code, runner.EXIT_TOKEN_GUARD)
        saved = self.assert_agree(code, rec)
        self.assertEqual(saved["result"], "FAILED_CLOSED_TOKEN_GUARD")
        self.assertTrue(saved["token_guard"]["failed_closed"])

    def test_guard_and_interrupt_during_scan_is_6_everywhere(self):
        real = th.Redactor.scan_tree

        def scan(self_, root, label):
            found = real(self_, root, label)
            _interrupt_now()
            return found
        with mock.patch.object(th.Redactor, "scan_tree", scan):
            code, rec = self.go(FakeDocker(inner_bytes=th.shared.MARKER))
        self.assertEqual(code, runner.EXIT_TOKEN_GUARD)
        saved = self.assert_agree(code, rec)
        self.assertEqual((saved["result"], saved["interrupted"]),
                         ("FAILED_CLOSED_TOKEN_GUARD", True))

    def test_record_write_failure_is_never_a_pass(self):
        real = th.shared._write_new

        def write(path, data):
            if Path(path).name == runner.RECORD_STAGING:
                raise OSError("FAKE write failure")
            return real(path, data)
        buf = io.StringIO()
        with mock.patch.object(th.shared, "_write_new", write), contextlib.redirect_stdout(buf):
            code, rec = self.go(FakeDocker())
        self.assert_unpublished_failure(code, rec)

    def assert_unpublished_failure(self, code, rec):
        """V5-1: no admissible record exists, and the code and the in-memory record agree on a
        failure; a leftover staging name would never be a record (it is removed when possible)."""
        self.assertEqual(code, runner.EXIT_INTERNAL)
        self.assertEqual((rec["exit_code"], rec["result"]), (runner.EXIT_INTERNAL, "INTERNAL"))
        self.assertTrue(rec["record_write_failed"])
        self.assertFalse((self.fx.out / runner.RECORD_NAME).exists())
        self.assertFalse((self.fx.out / runner.RECORD_STAGING).exists())

    def test_failures_after_the_bytes_were_written_publish_no_record(self):
        """V5-1: the write boundary fails AFTER bytes became visible (half the body in write;
        the whole body before a flush error; the whole body after close), or the sync fails
        after the bytes are on disk: no final-named record exists, and code and memory agree."""
        real = th.shared._write_new

        def failing(stage):
            def write(path, data):
                if Path(path).name != runner.RECORD_STAGING:
                    return real(path, data)
                with open(path, "xb") as fh:
                    fh.write(data[: len(data) // 2] if stage == "write" else data)
                    if stage == "flush":
                        fh.flush()
                        raise OSError("FAKE flush failure after the whole body was written")
                if stage == "write":
                    raise OSError("FAKE write failure after half the body was written")
                raise OSError("FAKE close failure after the whole body was written")
            return write
        for stage in ("write", "flush", "close"):
            with self.subTest(stage):
                self.setUp()
                buf = io.StringIO()
                with mock.patch.object(th.shared, "_write_new", failing(stage)), \
                        contextlib.redirect_stdout(buf):
                    code, rec = self.go(FakeDocker())
                self.assert_unpublished_failure(code, rec)
        real_sync = runner._sync_file

        def sync_then_fail(path):
            real_sync(path)
            raise OSError("FAKE fsync failure after the bytes reached the disk")
        self.setUp()
        buf = io.StringIO()
        with mock.patch.object(runner, "_sync_file", sync_then_fail), contextlib.redirect_stdout(buf):
            code, rec = self.go(FakeDocker())
        self.assert_unpublished_failure(code, rec)

    def test_a_refused_commit_publishes_no_record(self):
        buf = io.StringIO()
        with mock.patch.object(runner, "_commit_record",
                               side_effect=OSError("FAKE rename refused")), \
                contextlib.redirect_stdout(buf):
            code, rec = self.go(FakeDocker())
        self.assert_unpublished_failure(code, rec)

    def test_an_error_after_the_commit_cannot_change_the_outcome(self):
        """V5-1: the rename happened, then an error was reported: the committed PASSED record,
        the returned code and the in-memory record still agree (0)."""
        real = runner._commit_record

        def commit_then_fail(staging, final_path):
            real(staging, final_path)
            raise OSError("FAKE error reported after the rename")
        buf = io.StringIO()
        with mock.patch.object(runner, "_commit_record", commit_then_fail), \
                contextlib.redirect_stdout(buf):
            code, rec = self.go(FakeDocker())
        self.assertEqual(code, runner.EXIT_PASS)
        saved = self.assert_agree(code, rec)
        self.assertEqual(saved["result"], "PASSED")
        self.assertNotIn("record_write_failed", rec)
        self.assertFalse((self.fx.out / runner.RECORD_STAGING).exists())
        self.assertIn("record committed", buf.getvalue())

    def test_the_commit_is_exclusive(self):
        with tempfile.TemporaryDirectory() as td:
            staging, final_path = Path(td) / runner.RECORD_STAGING, Path(td) / runner.RECORD_NAME
            staging.write_bytes(b"FAKE staged")
            final_path.write_bytes(b"FAKE existing")
            with self.assertRaises(FileExistsError):
                runner._commit_record(staging, final_path)
            self.assertEqual(final_path.read_bytes(), b"FAKE existing")
            self.assertFalse(runner._committed(staging, final_path))


if __name__ == "__main__":
    unittest.main()
