"""Binding B4 commit 7 (reviewer 2 review 20261112-083800Z, findings 1 and 2; requests/20261112-084600Z): the A5
state tools' named-volume fallback.

Finding 1: seed and export run ONE `docker volume inspect <name>` before any container. Anything but exactly the
named volume refuses `state_volume_not_found`, with no stage, no export folder and no container.
Finding 2: an export without both cloud.yaml and modal_ledger.csv fails, both in the container (before the listing
is written) and on the host (verify_export).

Fakes only: a fake V4 driver whose runner answers the inspect and whose drive is a stand-in. No Docker, no volume,
no network and no data. The modules are loaded by path; importing them only defines constants and functions."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
V10 = REPO / "scripts" / "host" / "modal_client_runner_source_v10_20261112t0800z"
CLOUD_YAML = REPO / "configs" / "v4" / "cloud.yaml"
VOLUME = "cxr_state_b4test"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


st = _load("state_tools_b4_under_test", V10 / "state_tools.py")
ic = _load("state_tools_incontainer_b4_under_test", V10 / "state_incontainer" / "state_tools_incontainer.py")


class _FakeDriver:
    """Stands in for the V4 driver: ``default_runner`` answers the inspect; ``drive`` records that a container
    would have been launched and returns a refusal-before-launch code, so no post-check runs."""

    def __init__(self, answer):
        self.answer = answer
        self.inspects: list[list[str]] = []
        self.drives = 0

    def build_run_argv(self, *_args, **_kwargs):
        return ["docker", "run", "--entrypoint", "x"]

    def default_runner(self, argv, timeout):
        self.inspects.append(list(argv))
        if isinstance(self.answer, BaseException):
            raise self.answer
        return self.answer

    def drive(self, *_args, rec=None, **_kwargs):
        self.drives += 1
        return st.EXIT_REFUSED, {"exit_code": st.EXIT_REFUSED}

    def write_record(self, *_args):
        pass


def _args(tmp_path: Path, mode: str) -> argparse.Namespace:
    seed = tmp_path / "seed"
    seed.mkdir()
    (seed / "cloud.yaml").write_bytes(CLOUD_YAML.read_bytes())
    (seed / "modal_ledger.csv").write_bytes(b"FAKE ledger (tests only)\n")
    return argparse.Namespace(mode=mode, volume=VOLUME, qual_dir=None, seed_dir=seed if mode == "seed" else None,
                              export_dir=tmp_path / "export" if mode == "export" else None,
                              download_dir=tmp_path / "dl", manifest=tmp_path / "manifest.json",
                              stage_dir=tmp_path / "stage", out=tmp_path / "out")


def _ok(name: str = VOLUME) -> dict:
    return {"rc": 0, "stdout": json.dumps([{"Name": name, "Driver": "local"}]), "stderr": ""}


INSPECT_FAILURES = {
    "no_such_volume": {"rc": 1, "stdout": "[]", "stderr": "Error: No such volume"},
    "empty_array": {"rc": 0, "stdout": "[]", "stderr": ""},
    "two_objects": {"rc": 0, "stdout": json.dumps([{"Name": VOLUME}, {"Name": VOLUME}]), "stderr": ""},
    "other_name": _ok("cxr_state_other"),
    "not_json": {"rc": 0, "stdout": "cxr_state_b4test\n", "stderr": ""},
    "not_an_object": {"rc": 0, "stdout": json.dumps([VOLUME]), "stderr": ""},
    "timeout": {"rc": None, "stdout": "", "stderr": "", "timeout": True},
    "launch_error": OSError("FAKE: docker not found"),
}


@pytest.mark.parametrize("mode", ["seed", "export"])
@pytest.mark.parametrize("case", sorted(INSPECT_FAILURES))
def test_a_volume_docker_cannot_inspect_refuses_before_any_container(monkeypatch, tmp_path, mode, case):
    driver = _FakeDriver(INSPECT_FAILURES[case])
    monkeypatch.setattr(st, "load_v4_driver", lambda: driver)
    a = _args(tmp_path, mode)
    code, rec = st.run(a)
    assert code == st.EXIT_REFUSED
    assert st.VOLUME_NOT_FOUND in rec["refused"]
    assert driver.inspects == [["docker", "volume", "inspect", VOLUME]]
    assert driver.drives == 0                                   # no docker run
    assert not a.stage_dir.exists()
    assert a.export_dir is None or not a.export_dir.exists()


@pytest.mark.parametrize("mode", ["seed", "export"])
def test_an_existing_volume_reaches_the_one_container_with_its_volume_mount(monkeypatch, tmp_path, mode):
    driver = _FakeDriver(_ok())
    monkeypatch.setattr(st, "load_v4_driver", lambda: driver)
    code, rec = st.run(_args(tmp_path, mode))
    assert rec["volume_inspect"] == {"argv": ["docker", "volume", "inspect", VOLUME], "rc": 0, "name": VOLUME}
    assert driver.inspects == [["docker", "volume", "inspect", VOLUME]]
    assert driver.drives == 1
    assert f"type=volume,source={VOLUME},target=/state" in rec["state_mounts"][1]
    assert code == st.EXIT_REFUSED                               # the stand-in drive's own code


def test_qualify_mode_runs_no_inspect(monkeypatch, tmp_path):
    driver = _FakeDriver(AssertionError("qualify must not inspect a volume"))
    monkeypatch.setattr(st, "load_v4_driver", lambda: driver)
    a = argparse.Namespace(mode="qualify", volume=None, qual_dir=tmp_path / "qual", seed_dir=None, export_dir=None,
                           download_dir=tmp_path / "dl", manifest=tmp_path / "manifest.json",
                           stage_dir=tmp_path / "stage", out=tmp_path / "out")
    st.run(a)
    assert driver.inspects == []
    assert driver.drives == 1


def test_the_docstring_still_says_no_volume_is_created():
    assert "no volume is ever created, removed or pruned here" in " ".join(st.__doc__.split())
    source = (V10 / "state_tools.py").read_text(encoding="utf-8")
    assert "volume create" not in source.replace("`docker volume create`", "")


# ---- finding 2: the export needs both state files ----

def _container(monkeypatch, tmp_path: Path, files: dict[str, bytes]) -> tuple[Path, Path]:
    state, export_dir, out = tmp_path / "state", tmp_path / "export", tmp_path / "out"
    for folder in (state, export_dir, out):
        folder.mkdir()
    for rel, raw in files.items():
        (state / rel).parent.mkdir(parents=True, exist_ok=True)
        (state / rel).write_bytes(raw)
    for attr, value in (("STATE", state), ("EXPORT", export_dir), ("LISTING", out / "STATE_EXPORT_LISTING.tsv")):
        monkeypatch.setattr(ic, attr, value)
    return export_dir, out / "STATE_EXPORT_LISTING.tsv"


BOTH = {"cloud.yaml": b"FAKE cloud\n", "modal_ledger.csv": b"FAKE ledger\n", "run1/fit1/00_reserved.json": b"{}"}


@pytest.mark.parametrize("missing", ["modal_ledger.csv", "cloud.yaml", "both", "nested"])
def test_an_export_without_both_state_files_fails_in_the_container(monkeypatch, tmp_path, missing):
    if missing == "both":
        files = {"run1/fit1/00_reserved.json": b"{}"}
    elif missing == "nested":          # present only below the top of the volume
        files = {"run1/cloud.yaml": b"x", "run1/modal_ledger.csv": b"y"}
    else:
        files = {k: v for k, v in BOTH.items() if k != missing}
    _export_dir, listing = _container(monkeypatch, tmp_path, files)
    record: dict = {}
    assert ic.export(record) == ic.EXIT_FAIL
    assert record["result"] == "FAILED"
    assert "lacks cloud.yaml or modal_ledger.csv" in record["refused"]
    assert not listing.exists()                                  # no listing is written


def test_an_empty_volume_fails_in_the_container(monkeypatch, tmp_path):
    _export_dir, listing = _container(monkeypatch, tmp_path, {})
    record: dict = {}
    assert ic.export(record) == ic.EXIT_FAIL
    assert not listing.exists()


def test_a_complete_export_passes_in_the_container_and_on_the_host(monkeypatch, tmp_path):
    export_dir, listing = _container(monkeypatch, tmp_path, BOTH)
    record: dict = {}
    assert ic.export(record) == ic.EXIT_PASS
    assert record["exported_files"] == len(BOTH)
    result = st.verify_export(export_dir, listing)
    assert (result["files"], result["readback"]) == (len(BOTH), "PASS")


def _host_export(tmp_path: Path, files: dict[str, bytes]) -> tuple[Path, Path]:
    """An export folder and its sealed listing, written in the in-container listing form."""
    export_dir = tmp_path / "export"
    export_dir.mkdir()
    rows = []
    for rel, raw in files.items():
        (export_dir / rel).parent.mkdir(parents=True, exist_ok=True)
        (export_dir / rel).write_bytes(raw)
        rows.append(f"{rel}\t{len(raw)}\t{hashlib.sha256(raw).hexdigest()}\n")
    body = "".join(sorted(rows))
    listing = tmp_path / "STATE_EXPORT_LISTING.tsv"
    listing.write_text(body + f"END\t{len(rows)}\t{hashlib.sha256(body.encode('utf-8')).hexdigest()}\n",
                       encoding="utf-8", newline="\n")
    return export_dir, listing


@pytest.mark.parametrize("missing", ["modal_ledger.csv", "cloud.yaml"])
def test_an_export_without_a_state_file_fails_on_the_host(tmp_path, missing):
    export_dir, listing = _host_export(tmp_path, {k: v for k, v in BOTH.items() if k != missing})
    with pytest.raises(st.ToolError, match=f"lacks {missing}"):
        st.verify_export(export_dir, listing)


def test_an_empty_listed_export_fails_on_the_host(tmp_path):
    export_dir, listing = _host_export(tmp_path, {})
    with pytest.raises(st.ToolError, match="lacks"):
        st.verify_export(export_dir, listing)
