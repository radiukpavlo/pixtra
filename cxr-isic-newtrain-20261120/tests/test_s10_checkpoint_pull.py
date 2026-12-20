"""S10 checkpoint pull (``cxr_audit.cloud.checkpoint_pull``): offline, synthetic, through a fake Volume transport only.

The pre-S10 synthetic run root of ``test_s10_checkpoints`` is built once. Each test's pre-pull fixture moves its
``checkpoints/`` folders into an in-memory fake Volume keyed ``<run_id>/<fit_id>/<name>``, lists their records in a
closed wave results file and writes the fixture's pre-pull marker (no fits) with the fixture writer, as a fixture
builder does; after that, only the module's own advertised steps touch the run root (pull, ``finalize_synthetic_pull``,
then the existing S10 interfaces), and the finalized root must equal the original fixture byte for byte. The staging
filesystem's capacity is a deterministic substitute in every nominal test, so no test depends on the host's or the
container's free space (a 1 GiB ``/tmp`` is enough). No ``modal`` import (it is blocked in ``sys.modules`` and spied
on where a test reaches the SDK boundary), no network, no Modal, no real data. A pull, a finalization and a recovery
run only on the descriptor branch (the Linux client container); there the ``world`` tests run, and elsewhere they skip
while the fallback-refusal test runs on every platform (V4, fix-check finding 1).
"""
from __future__ import annotations

import builtins
import errno
import io
import json
import os
import shutil
import stat
import sys
from pathlib import Path

import pytest
from conftest import require_module
from test_s10_checkpoints import CELLS, FIXTURE_SEED, N_FITS, RUN, SEEDS, _build

from cxr_audit.cloud.wave_journal import RESULTS_SCHEMA
from cxr_audit.config import load_v4
from cxr_audit.provenance.hashing import sha256_bytes
from cxr_audit.stageio import synthetic
from cxr_audit.stageio.layout import Layout

cp = require_module("cxr_audit.cloud.checkpoint_pull")
ck = require_module("cxr_audit.stageio.checkpoints")

CHUNK = 64
AMPLE = (2**41, 2**40)
FILES = ("best_weights.pt", "best_weights.pt.sha256", "fit_record.json")
LINUX = sys.platform.startswith("linux")
# A descriptor-branch test skips only off Linux; on Linux it runs (and fails if the branch is lost), see
# test_the_descriptor_branch_is_never_lost_on_linux.
FD_ONLY = pytest.mark.skipif(not cp._USE_FD and not LINUX,
                             reason="descriptor-relative operations only (the Linux client container)")
LINUX_ONLY = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="renameat2(RENAME_NOREPLACE) is Linux")


class PowerCutError(BaseException):
    """A crash stand-in: it passes every ``except Exception`` handler, as a power cut would stop them all."""


class FakeVolume:
    """An in-memory Volume behind ``VolumeTransport``. Listed sizes may be overridden and extra entries added; a read
    may run a hook before its first chunk, fail before it, yield a non-byte chunk first, or drop after one chunk."""

    def __init__(self, files: dict[str, bytes]):
        self.files = dict(files)
        self.sizes: dict[str, int] = {}
        self.extra: list[cp.RemoteEntry] = []
        self.reads: list[str] = []
        self.on_read: dict[str, object] = {}
        self.drop: str | None = None
        self.fail_first: str | None = None
        self.not_bytes: str | None = None

    def listdir(self, path: str) -> list[cp.RemoteEntry]:
        prefix = path + "/"
        out = [cp.RemoteEntry(p, "file", self.sizes.get(p, len(b))) for p, b in sorted(self.files.items())
               if p.startswith(prefix) and "/" not in p[len(prefix):]]
        out += [e for e in self.extra if e.path.startswith(prefix) or e.path.startswith("/" + prefix)
                or e.path.startswith("elsewhere/")]
        if not out:
            raise FileNotFoundError(path)
        return out

    def read(self, path: str):
        self.reads.append(path)
        if path in self.on_read:
            self.on_read[path]()
        if path == self.fail_first:
            raise ConnectionError("fake stream refused before any byte")
        if path == self.not_bytes:
            yield "not bytes"
        data = self.files[path]
        for i in range(0, len(data), CHUNK):
            if self.drop == path and i > 0:
                raise ConnectionError("fake stream dropped")
            yield data[i:i + CHUNK]


def _snapshot(root: Path) -> dict[str, bytes]:
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


def _ample(_d) -> tuple[int, int]:
    return AMPLE


@pytest.fixture(scope="module")
def template(tmp_path_factory):
    root = tmp_path_factory.mktemp("s10pull") / "run"
    _build(root, (load_v4("study_v4"), load_v4("finetune"), load_v4("pretraining")), CELLS, SEEDS)
    return root


@pytest.fixture()
def world(template, tmp_path, monkeypatch):
    """The pre-pull world on the descriptor branch; skipped where it is not available."""

    if not cp._USE_FD and not LINUX:
        pytest.skip("a pull runs only on the descriptor branch (the Linux client container)")
    return _world(template, tmp_path, monkeypatch)


@pytest.fixture()
def anyworld(template, tmp_path, monkeypatch):
    """The same pre-pull world on any platform (for the fallback refusal)."""

    return _world(template, tmp_path, monkeypatch)


def _world(template, tmp_path, monkeypatch):
    """The pre-pull run root, the fake Volume holding its fits, the results file, and the original state. The
    staging capacity is a deterministic, sufficient substitute (review finding 6)."""

    monkeypatch.setenv(synthetic.ENV, "1")
    monkeypatch.setattr(cp, "_capacity", _ample)
    root = tmp_path / "run"
    shutil.copytree(template, root)
    original = _snapshot(root)
    files, records = {}, []
    for folder in sorted((root / "checkpoints").iterdir()):
        for f in sorted(folder.iterdir()):
            files[f"{RUN}/{folder.name}/{f.name}"] = f.read_bytes()
        records.append(json.loads((folder / "fit_record.json").read_text(encoding="utf-8")))
    shutil.rmtree(root / "checkpoints")
    synthetic.write_marker(Layout(root), seed=FIXTURE_SEED, cells=[], seeds=[], freeze2=synthetic.FREEZE2_DEFERRED)
    results = _results(tmp_path / "waves" / "results.json", records)
    return {"root": root, "volume": FakeVolume(files), "results": results, "original": original,
            "fits": sorted(r["fit_id"] for r in records), "records": records}


def _results(path: Path, records, **change) -> Path:
    doc = {"schema": RESULTS_SCHEMA, "wave_id": "synthetic-wave-pull", "stage": "S07", "run_id": RUN,
           "status": {r["fit_id"]: "completed" for r in records}, "results": records, "final": True, **change}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def _pull(w, **kw):
    kw.setdefault("transport", w["volume"])
    return cp.pull_checkpoints(w["root"], RUN, [w["results"]], **kw)


def _outcome(root: Path) -> dict:
    (folder,) = sorted((root / cp.PULL_DIR).iterdir())
    return json.loads((folder / "outcome.json").read_text(encoding="utf-8"))


def _without_pulls(root: Path) -> dict[str, bytes]:
    return {k: v for k, v in _snapshot(root).items() if not k.startswith(cp.PULL_DIR)}


def test_a_pull_restores_every_fit_through_the_advertised_synthetic_handoff(world):
    root, volume = world["root"], world["volume"]
    before_volume = dict(volume.files)
    out = _pull(world)
    assert out["status"] == "completed" and out["promoted"] == world["fits"] and len(out["fits"]) == N_FITS
    assert out["deletes"] == "nothing" and out["handover"]["real_run_holds"] == []
    assert out["handover"]["synthetic_lifecycle"] == cp.PENDING_SYNTHETIC_FINALIZATION
    assert out["handover"]["next"][0].startswith("finalize_synthetic_pull(")
    assert "synthetic=True" in out["handover"]["next"][1]
    assert out["preflight"]["capacity"]["path"] == f"{cp.PULL_DIR}/{out['pull_id']}/staging"
    assert volume.files == before_volume and sorted(volume.reads) == sorted(before_volume)
    old_marker = (root / synthetic.MARKER).read_bytes()
    record = cp.finalize_synthetic_pull(root, out["pull_id"], cells=CELLS, seeds=SEEDS)
    assert record["fit_ids"] == world["fits"]
    assert _without_pulls(root) == world["original"]                       # the finalized root is the fixture
    pulled = sorted(Path(k).name for k in _snapshot(root) if k.startswith(cp.PULL_DIR))
    key = cp.sha256_json({"cells": CELLS, "seeds": SEEDS})[:16]
    prepare, saved = f"finalize-{key}.json", f"finalize-{key}-marker-before.json"
    assert pulled == [saved, prepare, "finalized.json", "intent.json", "outcome.json",
                      cp.PROBE_RECORD]                                     # the designed durable set (V7: + probe)
    folder = root / cp.PULL_DIR / out["pull_id"]
    owner = json.loads((folder / cp.PROBE_RECORD).read_text(encoding="utf-8"))
    assert owner["schema"] == cp.PROBE_SCHEMA and owner["pull_id"] == out["pull_id"]
    assert owner["name"] == out["preflight"]["probe"]["name"] and owner["ident"] == out["preflight"]["probe"]["ident"]
    new_marker = (root / synthetic.MARKER).read_bytes()
    assert (folder / saved).read_bytes() == old_marker                     # the old marker, for a retry or restore
    prep = json.loads((folder / prepare).read_text(encoding="utf-8"))      # the preparation: both marker hashes
    assert prep["schema"] == cp.PREPARE_SCHEMA and prep["key"] == key and prep["fit_ids"] == world["fits"]
    assert prep["marker_before_sha256"] == sha256_bytes(old_marker)
    assert prep["marker_after_sha256"] == sha256_bytes(new_marker)
    assert record["schema"] == cp.FINALIZED_SCHEMA and record["prepare"] == prepare   # the receipt names it
    assert (record["marker_before_sha256"], record["marker_after_sha256"]) == (prep["marker_before_sha256"],
                                                                               prep["marker_after_sha256"])
    assert json.loads((folder / cp.FINALIZED).read_text(encoding="utf-8")) == record
    receipt = ck.confirm_local_pull(root, world["fits"], synthetic=True)
    assert {f: e["files"] for f, e in receipt["fits"].items()} == {f: e["files"] for f, e in out["fits"].items()}
    with pytest.raises(ck.S10Error, match="already exist"):               # never pulled twice
        _pull(world)


def test_the_finalized_root_passes_the_s10_verify_step(world):
    try:
        import cxr_audit.models.factory  # noqa: F401
    except ImportError as exc:
        pytest.skip(f"train.fit_spec.check_selection needs cxr_audit.models.factory ({exc})")
    out = _pull(world)
    cp.finalize_synthetic_pull(world["root"], out["pull_id"], cells=CELLS, seeds=SEEDS)
    result = ck.checkpoint_pull(run_root=str(world["root"]), step="verify")
    assert result["fits"] == N_FITS and result["synthetic"] is True


def test_subset_pulls_follow_the_synthetic_lifecycle(world):
    root = world["root"]
    s06 = sorted(r["fit_id"] for r in world["records"] if r["stage"] == "S06")
    rest = [f for f in world["fits"] if f not in s06]
    first = _pull(world, fit_ids=s06)
    assert first["promoted"] == s06
    with pytest.raises(ck.S10Error, match="finalize_synthetic_pull"):     # a pending root takes no further pull
        _pull(world, fit_ids=rest)
    with pytest.raises(ck.S10Error, match="synthetic truth"):             # nor any S10 step
        ck.confirm_local_pull(root, s06, synthetic=True)
    marker = (root / synthetic.MARKER).read_bytes()
    with pytest.raises(ck.S10Error, match="do not complete the fixture scope"):
        cp.finalize_synthetic_pull(root, first["pull_id"], cells=CELLS, seeds=SEEDS)
    assert (root / synthetic.MARKER).read_bytes() == marker               # restored
    receipt = cp.finalize_synthetic_pull(root, first["pull_id"], cells=[], seeds=[])
    assert sorted(ck.confirm_local_pull(root, s06, synthetic=True)["fits"]) == s06
    assert cp.finalize_synthetic_pull(root, first["pull_id"], cells=[], seeds=[]) == receipt     # idempotent
    with pytest.raises(ck.S10Error, match="another scope"):
        cp.finalize_synthetic_pull(root, first["pull_id"], cells=CELLS, seeds=SEEDS)
    second = _pull(world, fit_ids=rest)
    cp.finalize_synthetic_pull(root, second["pull_id"], cells=CELLS, seeds=SEEDS)
    assert sorted(ck.confirm_local_pull(root, world["fits"], synthetic=True)["fits"]) == world["fits"]
    assert _without_pulls(root) == world["original"]


def test_the_descriptor_branch_is_never_lost_on_linux():
    """V5 (focused4 NONPASS): on Linux, the production platform, the descriptor branch must be detected; a lost
    capability is a red test here, never a silent skip elsewhere. Off Linux the refusal is expected."""

    assert isinstance(cp._USE_FD, bool) and cp._USE_FD is (not cp._FD_MISSING)
    if LINUX:
        assert cp._FD_MISSING == [] and cp._USE_FD is True


def test_the_path_fallback_refuses_every_writing_entry_before_any_read_or_write(anyworld, monkeypatch):
    """Fix-check finding 1: without descriptor-relative operations nothing is pulled, finalized or recovered."""

    monkeypatch.setattr(cp, "_USE_FD", False)
    root, volume = anyworld["root"], anyworld["volume"]
    before = _snapshot(root)
    pull_id = "20261111T000000Z-deadbeef"
    with pytest.raises(cp.PullFailure, match="containment_unsupported"):
        _pull(anyworld)
    with pytest.raises(cp.PullFailure, match="containment_unsupported"):
        cp.finalize_synthetic_pull(root, pull_id, cells=[], seeds=[])
    with pytest.raises(cp.PullFailure, match="containment_unsupported"):
        cp.recover_pull(root, pull_id)
    with pytest.raises(cp.PullFailure, match="containment_unsupported"):
        cp._Dir.open_root(root)
    assert _snapshot(root) == before and volume.reads == [] and not (root / "s10").exists()


def _records_dir(tmp_path: Path):
    root = tmp_path / "root"
    root.mkdir()
    top = cp._Dir.open_root(root)
    return root, top, top.child("records", create=True)


def _injected(*_args, **_kwargs) -> None:
    raise OSError(errno.EIO, "injected failure")


@FD_ONLY
def test_an_exclusive_record_is_published_through_a_safe_temporary_name(tmp_path):
    root, top, folder = _records_dir(tmp_path)
    try:
        folder.publish_json("intent.json", {"a": 1})
        with pytest.raises(FileExistsError):                              # exclusive: never replaced
            folder.publish_json("intent.json", {"a": 2})
    finally:
        top.close_all()
    assert [p.name for p in (root / "records").iterdir()] == ["intent.json"]    # no temporary left behind
    assert json.loads((root / "records" / "intent.json").read_text(encoding="utf-8")) == {"a": 1}
    assert top.leftovers == []
    for name in ("tmp-intent.json-0123abcd", "tmp-outcome.json-0123abcd", "tmp-finalized.json-0123abcd",
                 "s10-pull-probe-20261111T123700Z-0123abcd"):
        assert cp.NAME_RE.match(name) and not ck.FIT_ID_RE.match(name)


@FD_ONLY
@pytest.mark.parametrize("step", ["fsync", "link"])
def test_a_temporary_is_owned_from_its_creation_and_removed_on_a_pre_link_failure(tmp_path, monkeypatch, step):
    """Fix-check finding 5: a failure after the exclusive creation (here the file sync or the link) removes the owned
    temporary and keeps the original error."""

    root, top, folder = _records_dir(tmp_path)
    try:
        monkeypatch.setattr(os, step, _injected)
        with pytest.raises(OSError, match="injected failure"):
            folder.publish_json("intent.json", {"a": 1})
        monkeypatch.undo()
    finally:
        top.close_all()
    assert list((root / "records").iterdir()) == [] and top.leftovers == []


@FD_ONLY
def test_a_pre_existing_temporary_is_never_touched(tmp_path, monkeypatch):
    root, top, folder = _records_dir(tmp_path)
    other = root / "records" / "tmp-intent.json-0123abcd"
    other.write_bytes(b"another writer")
    monkeypatch.setattr(cp.secrets, "token_hex", lambda _n: "0123abcd")
    try:
        with pytest.raises(FileExistsError):
            folder.publish_json("intent.json", {"a": 1})
    finally:
        top.close_all()
    assert [p.name for p in (root / "records").iterdir()] == [other.name] and other.read_bytes() == b"another writer"


@FD_ONLY
def test_a_folder_replaced_before_the_link_receives_nothing_and_the_temporary_is_reported(tmp_path, monkeypatch):
    """The folder is swapped between validation and link: the link stays bound to the held folder, nothing is
    written through the replacement, and the temporary whose folder no longer validates is kept and reported."""

    root, top, folder = _records_dir(tmp_path)
    real_link = os.link

    def racing(src, dst, **kwargs) -> None:
        (root / "records").rename(root / "records.moved")
        (root / "records").mkdir()
        real_link(src, dst, **kwargs)

    monkeypatch.setattr(cp.secrets, "token_hex", lambda _n: "0123abcd")
    monkeypatch.setattr(os, "link", racing)
    try:
        folder.publish_json("intent.json", {"a": 1})
    finally:
        monkeypatch.undo()
        top.close_all()
    assert list((root / "records").iterdir()) == []
    moved = sorted(p.name for p in (root / "records.moved").iterdir())
    assert moved == ["intent.json", "tmp-intent.json-0123abcd"]
    assert len(top.leftovers) == 1 and "could not be revalidated" in top.leftovers[0]


@pytest.mark.parametrize("name, code", [("best_weights.pt", "hash_mismatch"),
                                        ("best_weights.pt.sha256", "sidecar_mismatch"),
                                        ("fit_record.json", "record_mismatch")])
def test_a_byte_mismatch_refuses_promotes_nothing_and_keeps_the_staged_evidence(world, name, code):
    fid = world["fits"][-1]
    key = f"{RUN}/{fid}/{name}"
    data = bytearray(world["volume"].files[key])
    data[-2] = ord("0") if data[-2] != ord("0") else ord("1")             # same length, other bytes
    world["volume"].files[key] = bytes(data)
    with pytest.raises(cp.PullFailure, match=code):
        _pull(world)
    out = _outcome(world["root"])
    assert out["status"] == "failed" and out["failure"]["code"] == code and out["failure"]["fit_id"] == fid
    assert out["promoted"] == [] and list((world["root"] / "checkpoints").iterdir()) == []
    staged = world["root"] / out["partial_evidence"] / fid / name
    assert staged.read_bytes() == bytes(data)


@pytest.mark.parametrize("kind, code", [("missing", "listing_missing"), ("no_fit", "listing_error"),
                                        ("extra", "listing_extra"), ("directory", "listing_extra"),
                                        ("not_file", "listing_not_file"), ("outside", "listing_path")])
def test_a_listing_other_than_exactly_the_three_files_refuses_before_any_write(world, kind, code):
    fid = world["fits"][0]
    volume, prefix = world["volume"], f"{RUN}/{fid}"
    if kind == "missing":
        del volume.files[f"{prefix}/best_weights.pt.sha256"]
    elif kind == "no_fit":
        for name in list(volume.files):
            if name.startswith(prefix + "/"):
                del volume.files[name]
    elif kind == "extra":
        volume.files[f"{prefix}/ckpt-3.pt"] = b"resume state"
    elif kind == "directory":
        volume.extra.append(cp.RemoteEntry(f"{prefix}/checkpoints", "directory", 0))
    elif kind == "not_file":
        del volume.files[f"{prefix}/fit_record.json"]
        volume.extra.append(cp.RemoteEntry(f"{prefix}/fit_record.json", "other", 10))
    else:
        volume.extra.append(cp.RemoteEntry("elsewhere/best_weights.pt", "file", 1))
    before = _snapshot(world["root"])
    with pytest.raises(cp.PullFailure, match=code):
        _pull(world)
    assert _snapshot(world["root"]) == before and volume.reads == []
    assert not (world["root"] / "s10").exists()


def test_an_oversize_listing_or_stream_refuses(world, monkeypatch):
    fid = world["fits"][0]
    monkeypatch.setitem(cp.MAX_FILE_BYTES, "fit_record.json", 64)
    before = _snapshot(world["root"])
    with pytest.raises(cp.PullFailure, match="oversize"):                  # the listed size is over the cap
        _pull(world)
    assert _snapshot(world["root"]) == before
    monkeypatch.setitem(cp.MAX_FILE_BYTES, "fit_record.json", 16 * 2**20)
    key = f"{RUN}/{fid}/best_weights.pt"
    world["volume"].sizes[key] = len(world["volume"].files[key]) - 3        # the stream runs past its listed size
    with pytest.raises(cp.PullFailure, match="oversize"):
        _pull(world)
    out = _outcome(world["root"])
    row = next(r for r in out["received"] if r["fit_id"] == fid and r["name"] == "best_weights.pt")
    assert out["failure"]["code"] == "oversize" and row["bytes"] == world["volume"].sizes[key] + 1
    assert list((world["root"] / "checkpoints").iterdir()) == []


@pytest.mark.parametrize("kind, code", [("short", "partial_transfer"), ("drop", "transport_error"),
                                        ("immediate", "transport_error"), ("not_bytes", "transport_error")])
def test_a_partial_transfer_is_recorded_with_the_digest_of_exactly_the_kept_bytes(world, kind, code):
    fid = world["fits"][1]
    key = f"{RUN}/{fid}/fit_record.json"
    volume = world["volume"]
    if kind == "short":
        volume.sizes[key] = len(volume.files[key]) + 5
    elif kind == "drop":
        volume.drop = key
    elif kind == "immediate":
        volume.fail_first = key
    else:
        volume.not_bytes = key
    with pytest.raises(cp.PullFailure, match=code):
        _pull(world)
    out = _outcome(world["root"])
    row = next(r for r in out["received"] if r["fit_id"] == fid and r["name"] == "fit_record.json")
    staged = world["root"] / out["partial_evidence"] / fid / "fit_record.json"
    assert out["failure"]["code"] == code and row["complete"] is False
    assert row["bytes"] == staged.stat().st_size and row["sha256"] == sha256_bytes(staged.read_bytes())
    if kind in ("immediate", "not_bytes"):                                 # review finding 8
        assert row["bytes"] == 0 and row["sha256"] == sha256_bytes(b"")
    assert list((world["root"] / "checkpoints").iterdir()) == []


def test_the_space_guard_measures_staging_at_its_exact_boundary(world, monkeypatch):
    fid = world["fits"][0]
    listed = sum(len(b) for k, b in world["volume"].files.items() if k.startswith(f"{RUN}/{fid}/"))
    need = listed + cp.FREE_MARGIN_BYTES
    assert cp.FREE_MARGIN_BYTES == 10 * 2**30
    monkeypatch.setattr(cp, "_capacity", lambda _d: (2 * need, need - 1))
    with pytest.raises(cp.PullFailure, match="insufficient_space"):
        _pull(world, fit_ids=[fid])
    out = _outcome(world["root"])
    assert out["preflight"]["capacity"] == {"path": f"{cp.PULL_DIR}/{out['pull_id']}/staging", "total": 2 * need,
                                            "free": need - 1, "listed": listed, "required": need, "root": "."}
    assert out["received"] == [] and world["volume"].reads == []
    monkeypatch.setattr(cp, "_capacity", lambda _d: (2 * need, need))
    assert _pull(world, fit_ids=[fid])["status"] == "completed"


def _capacities(staging_free: int, other_free: int, seen: list[str]):
    def capacity(d) -> tuple[int, int]:
        seen.append(d.rel)
        return 2**41, staging_free if d.rel.endswith("/staging") else other_free

    return capacity


def test_free_space_is_measured_on_the_staging_directory_not_the_root(world, monkeypatch):
    fid = world["fits"][0]
    seen: list[str] = []
    monkeypatch.setattr(cp, "_capacity", _capacities(0, 2**40, seen))       # staging full, everything else ample
    with pytest.raises(cp.PullFailure, match="insufficient_space"):
        _pull(world, fit_ids=[fid])
    monkeypatch.setattr(cp, "_capacity", _capacities(2**40, 0, seen))       # staging ample, everything else full
    assert _pull(world, fit_ids=[fid])["status"] == "completed"
    assert len(seen) == 2 and all(rel.endswith("/staging") for rel in seen)


def _raise_exdev(*_args) -> None:
    raise OSError(errno.EXDEV, "Invalid cross-device link")


@pytest.mark.parametrize("kind", ["device", "rename"])
def test_a_cross_device_destination_refuses_before_any_payload_read(world, monkeypatch, kind):
    if kind == "device":
        monkeypatch.setattr(cp, "_device", lambda d: 1 if d.rel == "checkpoints" else 2)
    else:
        monkeypatch.setattr(cp, "_rename_noreplace", _raise_exdev)
    with pytest.raises(cp.PullFailure, match="cross_device"):
        _pull(world)
    out = _outcome(world["root"])
    assert out["failure"]["code"] == "cross_device" and out["received"] == [] and world["volume"].reads == []
    assert list((world["root"] / "checkpoints").iterdir()) == []


def test_an_existing_destination_refuses_before_any_write(world):
    dest = world["root"] / "checkpoints" / world["fits"][3]
    dest.mkdir(parents=True)
    before = _snapshot(world["root"])
    with pytest.raises(ck.S10Error, match="never overwrites"):
        _pull(world)
    assert _snapshot(world["root"]) == before and list(dest.iterdir()) == []
    assert not (world["root"] / cp.PULL_DIR).exists()


@pytest.mark.parametrize("kind", ["empty", "nonempty"])
def test_a_destination_created_at_the_rename_boundary_is_never_replaced(world, monkeypatch, kind):
    """Fix-check finding 6: the destination appears after every guard, immediately before the rename primitive. V1's
    check-then-rename would pass its check and ``os.rename`` would replace the empty directory (see the primitive
    test below), so the empty case fails under V1 and passes only with the no-replace rename."""

    first, second = world["fits"][:2]
    target = world["root"] / "checkpoints" / second
    rename = cp._rename_noreplace
    made: dict[str, int] = {}

    def racing(src, name: str, dst, new: str) -> None:
        if dst.rel == "checkpoints" and new == second and not made:
            target.mkdir()
            if kind == "nonempty":
                (target / "other.txt").write_bytes(b"another writer")
            made["ino"] = target.stat().st_ino
        rename(src, name, dst, new)

    monkeypatch.setattr(cp, "_rename_noreplace", racing)
    with pytest.raises(cp.PullFailure, match="destination_exists"):
        _pull(world, fit_ids=[first, second])
    out = _outcome(world["root"])
    assert out["failure"]["fit_id"] == second and out["promoted"] == [first]
    assert target.stat().st_ino == made["ino"]                             # the same directory, untouched
    assert [p.name for p in target.iterdir()] == ([] if kind == "empty" else ["other.txt"])
    staged = world["root"] / out["partial_evidence"] / second
    assert sorted(p.name for p in staged.iterdir()) == sorted(FILES)
    for name in FILES:
        assert (staged / name).read_bytes() == world["volume"].files[f"{RUN}/{second}/{name}"]


def _v1_check_then_rename(src: Path, dst: Path, between) -> None:
    """V1's promotion (acccb9bb): an existence check, then ``os.rename``; for the regression demonstration only."""

    if dst.exists():
        raise FileExistsError(dst)
    between()
    os.rename(src, dst)


@LINUX_ONLY
def test_the_no_replace_primitive_keeps_an_existing_empty_directory_that_v1_replaced(tmp_path):
    root = tmp_path / "root"
    for side in ("a", "b", "c"):
        (root / side).mkdir(parents=True)
    for side in ("a", "c"):
        (root / side / "fit").mkdir()
        (root / side / "fit" / "best_weights.pt").write_bytes(b"staged fit")
    made: dict[str, int] = {}

    def appear() -> None:
        (root / "b" / "fit").mkdir()
        made["ino"] = (root / "b" / "fit").stat().st_ino

    _v1_check_then_rename(root / "c" / "fit", root / "b" / "fit", appear)  # V1: the empty destination is replaced
    assert (root / "b" / "fit").stat().st_ino != made["ino"] and not (root / "c" / "fit").exists()
    (root / "b" / "fit" / "best_weights.pt").unlink()
    (root / "b" / "fit").rmdir()
    appear()
    top = cp._Dir.open_root(root)
    try:
        with pytest.raises(FileExistsError):
            cp._rename_noreplace(top.child("a", create=False), "fit", top.child("b", create=False), "fit")
    finally:
        top.close_all()
    assert (root / "b" / "fit").stat().st_ino == made["ino"] and list((root / "b" / "fit").iterdir()) == []
    assert (root / "a" / "fit" / "best_weights.pt").read_bytes() == b"staged fit"


@pytest.mark.parametrize("kind", ["fit", "fit_link", "pull"])
def test_a_replaced_ancestor_during_a_transfer_refuses_without_writing_through_it(world, tmp_path, kind):
    fid, root = world["fits"][0], world["root"]
    outside = tmp_path / "outside"
    outside.mkdir()

    def replace() -> None:
        (pull,) = sorted((root / cp.PULL_DIR).iterdir())
        victim = pull if kind == "pull" else pull / "staging" / fid
        victim.rename(victim.with_name(victim.name + ".moved"))
        if kind == "fit_link":
            try:
                os.symlink(outside, victim, target_is_directory=True)
            except OSError:
                pytest.skip("symbolic links are not permitted here")
        else:
            victim.mkdir()

    world["volume"].on_read[f"{RUN}/{fid}/best_weights.pt"] = replace
    with pytest.raises(cp.PullFailure, match="ancestor_changed"):
        _pull(world)
    assert list(outside.iterdir()) == []
    pulls = root / cp.PULL_DIR
    if kind == "pull":
        assert list(pulls.rglob("outcome.json")) == []                    # never published through a replacement
        (replacement,) = [p for p in pulls.iterdir() if not p.name.endswith(".moved")]
        assert list(replacement.iterdir()) == []
    else:
        out = _outcome(root)
        assert out["failure"]["code"] == "ancestor_changed" and out["promoted"] == []
        if kind == "fit":
            assert list((pulls / out["pull_id"] / "staging" / fid).iterdir()) == []
    assert list((root / "checkpoints").iterdir()) == []


def test_every_barrier_precedes_the_completed_outcome(world, monkeypatch):
    events: list[str] = []
    sync, rename = cp._sync, cp._rename_noreplace

    def record_sync(d, why: str) -> None:
        events.append(why)
        sync(d, why)

    def record_rename(src, name: str, dst, new: str) -> None:
        rename(src, name, dst, new)
        events.append(f"rename:{new}")

    monkeypatch.setattr(cp, "_sync", record_sync)
    monkeypatch.setattr(cp, "_rename_noreplace", record_rename)
    first, second = world["fits"][:2]
    out = _pull(world, fit_ids=[first, second])
    published = events.index(f"published:{cp.PULL_DIR}/{out['pull_id']}/outcome.json")
    staged_all = [i for i, e in enumerate(events) if e.startswith("staged:")]
    assert events.index("probe-back-destination") < min(staged_all)
    for fid in (first, second):
        staged = [i for i, e in enumerate(events) if e.startswith(f"staged:{fid}/")]
        assert len(staged) == len(FILES)
        assert events.index(f"mkdir:{cp.PULL_DIR}/{out['pull_id']}/staging/{fid}") < min(staged)
        moved = events.index(f"rename:{fid}")
        assert max(staged) < moved < events.index(f"promoted-source:{fid}")
        assert events.index(f"promoted-source:{fid}") < events.index(f"promoted-destination:{fid}") < published


def test_a_failed_promotion_barrier_never_publishes_a_completed_outcome(world, monkeypatch):
    sync = cp._sync

    def failing(d, why: str) -> None:
        if why.startswith("promoted-destination:"):
            raise cp.PullFailure("durability_error", f"{why}: injected barrier failure")
        sync(d, why)

    monkeypatch.setattr(cp, "_sync", failing)
    fid = world["fits"][0]
    with pytest.raises(cp.PullFailure, match="durability_error"):
        _pull(world, fit_ids=[fid])
    out = _outcome(world["root"])
    assert out["status"] == "failed" and out["failure"]["code"] == "durability_error" and out["promoted"] == [fid]


def test_an_interrupted_pull_is_listed_by_the_next_one(world):
    first = world["fits"][0]
    folder = world["root"] / cp.PULL_DIR / "20261111T000000Z-deadbeef"
    folder.mkdir(parents=True)
    (folder / "intent.json").write_text("{}", encoding="utf-8")            # an intent without an outcome
    _pull(world, fit_ids=[first])
    intents = [json.loads(p.read_text(encoding="utf-8")) for p in (world["root"] / cp.PULL_DIR).glob("*/intent.json")]
    assert [i["earlier_open_pulls"] for i in intents if i] == [["20261111T000000Z-deadbeef"]]


def test_detector_and_w2b_fits_hold_and_freeze2_refuses(world):
    rec = dict(world["records"][0], fit_id="S09-detector-s17", stage="S09")
    results = _results(world["results"].with_name("detector.json"), [rec])
    with pytest.raises(ck.S10Hold) as held:
        cp.pull_checkpoints(world["root"], RUN, [results], transport=world["volume"])
    assert held.value.codes == (ck.PENDING_S10_DETECTOR,)
    rec = dict(world["records"][0], fit_id="S07-cnxt_grid-pt3-s17")
    results = _results(world["results"].with_name("w2b.json"), [rec])
    with pytest.raises(ck.S10Hold) as held:
        cp.pull_checkpoints(world["root"], RUN, [results], transport=world["volume"])
    assert held.value.codes == (ck.PENDING_W2B_SUPPLEMENTARY_MARKER,)
    not_final = _results(world["results"].with_name("open.json"), world["records"], final=False)
    with pytest.raises(ck.S10Error, match="is not a final"):
        cp.pull_checkpoints(world["root"], RUN, [not_final], transport=world["volume"])
    (world["root"] / "freeze").mkdir()
    (world["root"] / "freeze" / "encoders_inventory.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ck.S10Error, match="Freeze 2 has started"):
        _pull(world)


def test_a_synthetic_root_takes_only_a_fake_transport_and_no_gate(world):
    gate = cp.PullGate("x_PI_launch_FINAL.md", "0" * 64, RUN)
    with pytest.raises(ck.S10Error, match="takes no pull gate"):
        _pull(world, gate=gate)
    with pytest.raises(ck.S10Error, match="injected fake transport"):
        _pull(world, transport=None)
    with pytest.raises(ck.S10Error, match="only by open_modal_transport"):
        cp.ModalVolumeTransport(object())
    assert not (world["root"] / cp.PULL_DIR).exists()


def test_the_sdk_factory_runs_the_gate_itself_and_imports_nothing_without_it(monkeypatch, tmp_path):
    cloud = load_v4("cloud")
    final = tmp_path / "20261121-2000_PI_w1_w4_launch_FINAL.md"
    final.write_text(f"launch approved for run {RUN}\n", encoding="utf-8")
    digest = sha256_bytes(final.read_bytes())
    imported: list[str] = []
    real_import = builtins.__import__

    def spy(name, *args, **kwargs):
        if name.split(".")[0] == "modal":
            imported.append(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setitem(sys.modules, "modal", None)
    monkeypatch.setattr(builtins, "__import__", spy)
    forged = ({"final": final.name, "run_id": RUN},
              {"final": final.name, "final_sha256": digest, "run_id": RUN, "mode": "approved"})
    for gate in forged:                                                    # caller-made mappings authorize nothing
        with pytest.raises(ck.S10Error, match="must be a PullGate"):
            cp.open_modal_transport(cloud, gate, RUN)
    with pytest.raises(ck.S10Hold) as held:
        cp.open_modal_transport(cloud, None, RUN)
    assert held.value.codes == (cp.PENDING_PULL_GATE,)
    with pytest.raises(ck.S10Hold) as held:                                # well formed, but not approved
        cp.open_modal_transport(cloud, cp.PullGate(str(final), digest, RUN), RUN)
    assert held.value.codes == (cp.PENDING_PULL_GATE,)
    assert cp.APPROVED_PULL_FINALS == () and imported == []


@pytest.fixture()
def real(world, monkeypatch, tmp_path):
    """The same pre-pull root made real (no marker, no switch) with real-looking collected records; ``modal`` is
    blocked so that any SDK import fails loudly instead of reaching a network."""

    monkeypatch.delenv(synthetic.ENV, raising=False)
    (world["root"] / synthetic.MARKER).unlink()
    records = [{k: v for k, v in r.items() if k != "synthetic_fixture"} for r in world["records"]]
    world["results"] = _results(tmp_path / "waves" / "real.json", records)
    monkeypatch.setitem(sys.modules, "modal", None)
    return world


def test_a_real_pull_holds_without_an_approved_gate_before_any_write_or_import(real, tmp_path, monkeypatch):
    before = _snapshot(real["root"])
    with pytest.raises(ck.S10Hold) as held:
        _pull(real, transport=None)
    assert held.value.codes == (cp.PENDING_PULL_GATE,)
    final = tmp_path / "20261121-2000_PI_w1_w4_launch_FINAL.md"
    final.write_text(f"launch approved for run {RUN}\n", encoding="utf-8")
    digest = sha256_bytes(final.read_bytes())
    gate = cp.PullGate(str(final), digest, RUN)
    with pytest.raises(ck.S10Hold) as held:                                 # not in APPROVED_PULL_FINALS
        _pull(real, transport=None, gate=gate)
    assert held.value.codes == (cp.PENDING_PULL_GATE,) and cp.APPROVED_PULL_FINALS == ()
    monkeypatch.setattr(cp, "APPROVED_PULL_FINALS", ((final.name, digest),))
    with pytest.raises(ck.S10Error, match="approves run"):
        _pull(real, transport=None, gate=cp.PullGate(str(final), digest, "other-run"))
    with pytest.raises(ck.S10Error, match="only the Modal transport"):
        _pull(real, gate=gate)
    with pytest.raises(ck.S10Error, match="Modal client is not available"):  # the gate passed: only the SDK is left
        _pull(real, transport=None, gate=gate)
    final.write_text("launch approved for another run\n", encoding="utf-8")
    with pytest.raises(ck.S10Error, match="does not hash"):
        _pull(real, transport=None, gate=gate)
    assert _snapshot(real["root"]) == before and real["volume"].reads == []


# --- V4: barriers on every exit, the probe, finalization and recovery (fix-check findings 2, 3 and 4) -------------

def _barriers(monkeypatch, armed: list[str]) -> list[str]:
    """Record every barrier; a barrier whose reason is in ``armed`` fails once (then it is disarmed)."""

    events: list[str] = []
    sync = cp._sync

    def recorded(d, why: str) -> None:
        events.append(why)
        if why in armed:
            armed.remove(why)
            raise cp.PullFailure("durability_error", f"{why}: injected barrier failure")
        sync(d, why)

    monkeypatch.setattr(cp, "_sync", recorded)
    return events


def _finish(world) -> None:
    """A later complete pull of every remaining fit, its finalization and the S10 hand-over: the fixture again."""

    root = world["root"]
    present = {p.name for p in (root / "checkpoints").iterdir()} if (root / "checkpoints").is_dir() else set()
    out = _pull(world, fit_ids=[f for f in world["fits"] if f not in present])
    cp.finalize_synthetic_pull(root, out["pull_id"], cells=CELLS, seeds=SEEDS)
    assert sorted(p.name for p in (root / "checkpoints").iterdir()) == world["fits"]
    assert sorted(ck.confirm_local_pull(root, world["fits"], synthetic=True)["fits"]) == world["fits"]
    assert _without_pulls(root) == world["original"]


@pytest.mark.parametrize("kind", ["immediate", "drop", "oversize"])
def test_a_kept_partial_file_gets_its_barrier_before_the_failed_outcome(world, monkeypatch, kind):
    fid = world["fits"][1]
    key = f"{RUN}/{fid}/fit_record.json"
    volume = world["volume"]
    if kind == "immediate":
        volume.fail_first = key
    elif kind == "drop":
        volume.drop = key
    else:
        volume.sizes[key] = len(volume.files[key]) - 3
    events = _barriers(monkeypatch, [])
    with pytest.raises(cp.PullFailure, match="oversize" if kind == "oversize" else "transport_error"):
        _pull(world)
    out = _outcome(world["root"])
    row = next(r for r in out["received"] if r["fit_id"] == fid and r["name"] == "fit_record.json")
    assert row["barrier"] == "synced" and row["complete"] is False
    published = events.index(f"published:{cp.PULL_DIR}/{out['pull_id']}/outcome.json")
    assert events.index(f"retained:{fid}/fit_record.json") < published


def test_a_failed_retained_barrier_is_reported_and_the_stream_failure_stands(world, monkeypatch):
    fid = world["fits"][1]
    world["volume"].fail_first = f"{RUN}/{fid}/fit_record.json"
    _barriers(monkeypatch, [f"retained:{fid}/fit_record.json"])
    with pytest.raises(cp.PullFailure, match="transport_error"):
        _pull(world)
    out = _outcome(world["root"])
    row = next(r for r in out["received"] if r["fit_id"] == fid and r["name"] == "fit_record.json")
    assert out["failure"]["code"] == "transport_error" and row["barrier"].startswith("not synced:")


def test_a_retry_reissues_the_barrier_of_an_existing_ancestor(world, monkeypatch):
    armed = ["mkdir:s10"]
    events = _barriers(monkeypatch, armed)
    with pytest.raises(cp.PullFailure, match="durability_error"):
        _pull(world)
    assert (world["root"] / "s10").is_dir() and not (world["root"] / cp.PULL_DIR).exists()
    out = _pull(world)
    published = events.index(f"published:{cp.PULL_DIR}/{out['pull_id']}/outcome.json")
    assert events.index("existing:s10") < events.index(f"mkdir:{cp.PULL_DIR}") < published


@pytest.mark.parametrize("step", ["probe-source", "probe-destination", "return"])
def test_a_handled_probe_failure_leaves_nothing_in_checkpoints(world, monkeypatch, step):
    armed = [step] if step != "return" else []
    _barriers(monkeypatch, armed)
    rename = cp._rename_noreplace
    returning = [step == "return"]

    def failing(src, name: str, dst, new: str) -> None:
        if returning[0] and src.rel == "checkpoints" and name.startswith("s10-pull-probe-"):
            raise OSError(errno.EIO, "injected rename failure")
        rename(src, name, dst, new)

    monkeypatch.setattr(cp, "_rename_noreplace", failing)
    with pytest.raises(cp.PullFailure, match="promotion_error" if step == "return" else "durability_error"):
        _pull(world)
    out = _outcome(world["root"])
    probe = out["preflight"]["probe"]
    assert probe["name"] == f"s10-pull-probe-{out['pull_id']}" and len(probe["ident"]) == 2
    if step == "return":                                                   # it cannot move back: removed
        assert probe["at"] is None and probe["state"].startswith("removed after a failure")
    else:
        assert probe["at"] == f"{cp.PULL_DIR}/{out['pull_id']}/probe" and probe["state"] == "returned after a failure"
    assert list((world["root"] / "checkpoints").iterdir()) == [] and world["volume"].reads == []
    returning[0] = False
    _finish(world)


def test_a_stranded_probe_is_recorded_and_cleared_by_recover_pull(world, monkeypatch):
    root = world["root"]
    _barriers(monkeypatch, ["probe-destination"])
    rename, remove = cp._rename_noreplace, cp._remove_empty_owned
    stuck = [True]

    def failing_rename(src, name: str, dst, new: str) -> None:
        if stuck[0] and src.rel == "checkpoints" and name.startswith("s10-pull-probe-"):
            raise OSError(errno.EIO, "injected rename failure")
        rename(src, name, dst, new)

    def failing_remove(parent, name: str, ident) -> None:
        if stuck[0]:
            raise OSError(errno.EIO, "injected rmdir failure")
        remove(parent, name, ident)

    monkeypatch.setattr(cp, "_rename_noreplace", failing_rename)
    monkeypatch.setattr(cp, "_remove_empty_owned", failing_remove)
    with pytest.raises(cp.PullFailure, match="durability_error"):
        _pull(world)
    out = _outcome(root)
    probe = f"s10-pull-probe-{out['pull_id']}"
    assert out["preflight"]["probe"]["state"].startswith("STRANDED")
    assert [p.name for p in (root / "checkpoints").iterdir()] == [probe]
    stuck[0] = False
    record = cp.recover_pull(root, out["pull_id"])
    assert record["actions"] == [f"probe {probe}: returned after a failure"] and record["promoted"] == []
    assert list((root / "checkpoints").iterdir()) == []
    assert cp.recover_pull(root, out["pull_id"])["actions"] == []          # nothing left to recover
    _finish(world)


def _s06(world) -> tuple[list[str], list[str]]:
    s06 = sorted(r["fit_id"] for r in world["records"] if r["stage"] == "S06")
    return s06, [f for f in world["fits"] if f not in s06]


def test_a_partial_promotion_is_finalized_and_the_pull_continued(world, monkeypatch):
    """A later promotion fails after the S06 fits were promoted: the failed pull is finalized with the scope its
    promoted fits complete (none, none), and a further pull completes the fixture."""

    root = world["root"]
    s06, rest = _s06(world)
    rename = cp._rename_noreplace

    def failing(src, name: str, dst, new: str) -> None:
        if dst.rel == "checkpoints" and new == rest[0]:
            raise OSError(errno.EIO, "injected rename failure")
        rename(src, name, dst, new)

    monkeypatch.setattr(cp, "_rename_noreplace", failing)
    with pytest.raises(cp.PullFailure, match="promotion_error"):
        _pull(world)
    monkeypatch.setattr(cp, "_rename_noreplace", rename)
    out = _outcome(root)
    assert out["status"] == "failed" and out["promoted"] == s06
    with pytest.raises(ck.S10Error, match=r"\(finalize_synthetic_pull\)"):
        _pull(world, fit_ids=rest)
    receipt = cp.finalize_synthetic_pull(root, out["pull_id"], cells=[], seeds=[])
    assert receipt["outcome_status"] == "failed" and receipt["fit_ids"] == s06
    assert sorted(ck.confirm_local_pull(root, s06, synthetic=True)["fits"]) == s06
    _finish(world)


def test_an_interrupted_pull_is_recovered_finalized_and_continued(world, monkeypatch):
    root = world["root"]
    s06, rest = _s06(world)
    rename = cp._rename_noreplace

    def cut(src, name: str, dst, new: str) -> None:
        if dst.rel == "checkpoints" and new == rest[0]:
            raise PowerCutError
        rename(src, name, dst, new)

    monkeypatch.setattr(cp, "_rename_noreplace", cut)
    with pytest.raises(PowerCutError):
        _pull(world)
    monkeypatch.setattr(cp, "_rename_noreplace", rename)
    (folder,) = sorted((root / cp.PULL_DIR).iterdir())
    assert (folder / "intent.json").is_file() and not (folder / "outcome.json").exists()
    with pytest.raises(ck.S10Error, match=r"\(recover_pull\)"):
        _pull(world, fit_ids=rest)
    record = cp.recover_pull(root, folder.name)
    assert record["promoted"] == s06
    out = _outcome(root)
    assert out["failure"]["code"] == "interrupted" and out["promoted"] == s06 and out["recovered"] is True
    with pytest.raises(ck.S10Error, match=r"\(finalize_synthetic_pull\)"):
        _pull(world, fit_ids=rest)
    cp.finalize_synthetic_pull(root, folder.name, cells=[], seeds=[])
    _finish(world)


@pytest.mark.parametrize("fault", ["marker", "receipt"])
def test_an_interrupted_finalization_is_finished_by_a_retry(world, monkeypatch, fault):
    """The marker replacement (old marker kept) or the receipt (new marker, no receipt) fails; a retry recognizes the
    prepared state, finishes, and a further retry returns the same receipt."""

    root = world["root"]
    out = _pull(world)
    old = (root / synthetic.MARKER).read_bytes()
    target, call = (synthetic.MARKER, "replace") if fault == "marker" else (cp.FINALIZED, "link")
    real = getattr(os, call)
    armed = [True]

    def failing(src, dst, **kwargs) -> None:
        if armed[0] and dst == target:
            armed[0] = False
            raise OSError(errno.ENOSPC, "injected: no space left")
        real(src, dst, **kwargs)

    monkeypatch.setattr(os, call, failing)
    with pytest.raises(ck.S10Error, match="injected"):
        cp.finalize_synthetic_pull(root, out["pull_id"], cells=CELLS, seeds=SEEDS)
    monkeypatch.setattr(os, call, real)
    folder = root / cp.PULL_DIR / out["pull_id"]
    assert not (folder / cp.FINALIZED).exists()
    assert ((root / synthetic.MARKER).read_bytes() == old) is (fault == "marker")
    assert not [p.name for p in root.iterdir() if p.name.startswith("tmp-")]
    with pytest.raises(ck.S10Error, match=r"\(finalize_synthetic_pull\)"):
        _pull(world)
    receipt = cp.finalize_synthetic_pull(root, out["pull_id"], cells=CELLS, seeds=SEEDS)
    assert (folder / receipt["prepare"]).is_file()
    assert cp.finalize_synthetic_pull(root, out["pull_id"], cells=CELLS, seeds=SEEDS) == receipt
    assert _without_pulls(root) == world["original"]


def test_the_marker_bytes_are_exactly_the_fixture_writer_output(world):
    root = world["root"]
    written = (root / synthetic.MARKER).read_bytes()
    top = cp._Dir.open_root(root)
    try:
        fixtures = {rel: digest for rel, (digest, _) in cp._contained_fixtures(top).items()}
    finally:
        top.close_all()
    assert cp._marker_bytes(root, seed=FIXTURE_SEED, cells=[], seeds=[], fixtures=fixtures) == written


# --- V7: fix-check 2 findings 1, 3, 4, 5 and 6 ----------------------------------------------------------------------

def _scope_names(cells, seeds) -> tuple[str, str]:
    key = cp.sha256_json({"cells": list(cells), "seeds": list(seeds)})[:16]
    return f"finalize-{key}.json", f"finalize-{key}-marker-before.json"


@pytest.mark.parametrize("fault", ["error", "crash"])
def test_an_interruption_between_the_two_preparation_records_is_finished_by_a_retry(world, monkeypatch, fault):
    """Fix-check 2 finding 1: the old-marker copy is published, then the preparation's link fails (ENOSPC) or the
    process stops there. V6's retry published the same copy again (FileExistsError) on every attempt; V7 accepts the
    copy, which is exactly the current marker, reissues its barrier first and completes the preparation."""

    root = world["root"]
    out = _pull(world)
    pid = out["pull_id"]
    folder = root / cp.PULL_DIR / pid
    old = (root / synthetic.MARKER).read_bytes()
    prepare, saved = _scope_names(CELLS, SEEDS)
    real = os.link
    armed = [True]

    def failing(src, dst, **kwargs) -> None:
        if armed[0] and dst == prepare:
            armed[0] = False
            if fault == "crash":
                raise PowerCutError
            raise OSError(errno.ENOSPC, "injected: no space left")
        real(src, dst, **kwargs)

    monkeypatch.setattr(os, "link", failing)
    with pytest.raises(PowerCutError if fault == "crash" else ck.S10Error):
        cp.finalize_synthetic_pull(root, pid, cells=CELLS, seeds=SEEDS)
    monkeypatch.setattr(os, "link", real)
    assert (folder / saved).read_bytes() == old and not (folder / prepare).exists()     # the saved-only prefix
    assert (root / synthetic.MARKER).read_bytes() == old
    with pytest.raises(ck.S10Error, match=r"\(finalize_synthetic_pull\)"):
        _pull(world)
    events = _barriers(monkeypatch, [])
    receipt = cp.finalize_synthetic_pull(root, pid, cells=CELLS, seeds=SEEDS)
    reissued = events.index(f"existing:{cp.PULL_DIR}/{pid}/{saved}")
    assert reissued < events.index(f"published:{cp.PULL_DIR}/{pid}/{prepare}")
    assert receipt["prepare"] == prepare and (folder / saved).read_bytes() == old
    assert json.loads((folder / prepare).read_text(encoding="utf-8"))["marker_before_sha256"] == sha256_bytes(old)
    assert sorted(ck.confirm_local_pull(root, world["fits"], synthetic=True)["fits"]) == world["fits"]
    assert _without_pulls(root) == world["original"]


def test_a_conflicting_old_marker_copy_is_refused_and_kept(world):
    """Fix-check 2 finding 1: an old-marker copy that is not the current marker is never accepted or replaced."""

    root = world["root"]
    out = _pull(world)
    folder = root / cp.PULL_DIR / out["pull_id"]
    prepare, saved = _scope_names(CELLS, SEEDS)
    (folder / saved).write_bytes(b"{}\n")
    marker = (root / synthetic.MARKER).read_bytes()
    with pytest.raises(ck.S10Error, match="conflicting old-marker copy"):
        cp.finalize_synthetic_pull(root, out["pull_id"], cells=CELLS, seeds=SEEDS)
    assert (folder / saved).read_bytes() == b"{}\n" and not (folder / prepare).exists()
    assert (root / synthetic.MARKER).read_bytes() == marker


@pytest.mark.parametrize("fault", ["marker", "receipt"])
def test_a_barrier_lost_after_a_visible_finalization_step_is_reissued_by_the_retry(world, monkeypatch, fault):
    """Fix-check 2 finding 3 (1, 2): the marker replacement or the receipt link is visible but its barrier failed.
    V6's retry skipped the replacement, or returned the receipt, without any barrier; V7 reissues the marker's (and
    the receipt's) barriers before it publishes or accepts the receipt."""

    root = world["root"]
    out = _pull(world)
    pid = out["pull_id"]
    published = f"published:{cp.PULL_DIR}/{pid}/{cp.FINALIZED}"
    events = _barriers(monkeypatch, [f"replaced:{synthetic.MARKER}" if fault == "marker" else published])
    with pytest.raises(cp.PullFailure, match="durability_error"):
        cp.finalize_synthetic_pull(root, pid, cells=CELLS, seeds=SEEDS)
    assert (root / cp.PULL_DIR / pid / cp.FINALIZED).exists() is (fault == "receipt")
    start = len(events)
    receipt = cp.finalize_synthetic_pull(root, pid, cells=CELLS, seeds=SEEDS)
    retry = events[start:]
    if fault == "marker":
        assert retry.index(f"existing:{synthetic.MARKER}") < retry.index(published)
    else:
        assert published not in retry
        assert retry.index(f"existing:{synthetic.MARKER}") < retry.index(f"existing:{cp.PULL_DIR}/{pid}/{cp.FINALIZED}")
    assert cp.finalize_synthetic_pull(root, pid, cells=CELLS, seeds=SEEDS) == receipt
    assert _without_pulls(root) == world["original"]


def test_a_receipt_whose_barriers_cannot_pass_keeps_its_pull_pending(world, monkeypatch):
    """Fix-check 2 finding 3 (2): V6 treated the mere existence of finalized.json as finalized; V7's discovery
    reissues the receipt's barriers and keeps the pull pending while they cannot pass."""

    root = world["root"]
    s06, rest = _s06(world)
    out = _pull(world, fit_ids=s06)
    pid = out["pull_id"]
    _barriers(monkeypatch, [f"published:{cp.PULL_DIR}/{pid}/{cp.FINALIZED}",
                            f"existing:{cp.PULL_DIR}/{pid}/{cp.FINALIZED}"])
    with pytest.raises(cp.PullFailure, match="durability_error"):
        cp.finalize_synthetic_pull(root, pid, cells=[], seeds=[])
    assert (root / cp.PULL_DIR / pid / cp.FINALIZED).is_file()
    with pytest.raises(ck.S10Error, match=r"\(finalize_synthetic_pull\)"):    # its barrier failed again: pending
        _pull(world, fit_ids=rest)
    _finish(world)


@pytest.mark.parametrize("fault", ["failed", "crash"])
def test_a_lost_promotion_barrier_is_reissued_before_recovery_and_preparation(world, monkeypatch, fault):
    """Fix-check 2 finding 3 (3): a promotion rename is visible, but its barriers failed (a handled failure) or never
    ran (a crash). V6's recovery and finalizer only hashed those folders; V7 reissues the fit's, checkpoints/' and the
    staging folder's barriers before the recovered outcome and before the preparation."""

    root = world["root"]
    fid = _s06(world)[0][0]
    if fault == "failed":
        events = _barriers(monkeypatch, [f"promoted-destination:{fid}"])
        with pytest.raises(cp.PullFailure, match="durability_error"):
            _pull(world, fit_ids=_s06(world)[0])
    else:
        events = _barriers(monkeypatch, [])
        recorded = cp._sync
        armed = [True]

        def cut(d, why: str) -> None:
            if armed[0] and why == f"promoted-source:{fid}":
                armed[0] = False
                raise PowerCutError
            recorded(d, why)

        monkeypatch.setattr(cp, "_sync", cut)
        with pytest.raises(PowerCutError):
            _pull(world, fit_ids=_s06(world)[0])
    (folder,) = sorted((root / cp.PULL_DIR).iterdir())
    pid = folder.name
    if fault == "crash":
        start = len(events)
        assert cp.recover_pull(root, pid)["promoted"] == [fid]
        recovered = events[start:]
        published = recovered.index(f"published:{cp.PULL_DIR}/{pid}/outcome.json")
        assert recovered.index(f"existing:checkpoints/{fid}") < recovered.index("existing:checkpoints") < published
        assert recovered.index(f"existing:{cp.PULL_DIR}/{pid}/staging") < published
    assert _outcome(root)["promoted"] == [fid]
    start = len(events)
    cp.finalize_synthetic_pull(root, pid, cells=[], seeds=[])
    final = events[start:]
    prepared = final.index(f"published:{cp.PULL_DIR}/{pid}/{_scope_names([], [])[0]}")
    assert final.index(f"existing:checkpoints/{fid}") < final.index("existing:checkpoints") < prepared
    assert final.index(f"existing:{cp.PULL_DIR}/{pid}/staging") < prepared
    _finish(world)


def _cut_probe(monkeypatch, *, into: bool) -> None:
    """A power cut at the probe's move into checkpoints/ (``into``) or back out of it: an intent, no outcome."""

    rename = cp._rename_noreplace
    armed = [True]

    def cut(src, name: str, dst, new: str) -> None:
        moving_in = dst.rel == "checkpoints" and new.startswith("s10-pull-probe-")
        moving_out = src.rel == "checkpoints" and name.startswith("s10-pull-probe-")
        if armed[0] and (moving_in if into else moving_out):
            armed[0] = False
            raise PowerCutError
        rename(src, name, dst, new)

    monkeypatch.setattr(cp, "_rename_noreplace", cut)


def test_a_probe_stranded_by_a_crash_is_cleared_by_its_recorded_identity(world, monkeypatch):
    """Fix-check 2 finding 4: a power cut after the probe entered checkpoints/ leaves no outcome; recovery proves
    ownership from probe.json (published before the name was exposed), returns the probe and the pull continues."""

    root = world["root"]
    _cut_probe(monkeypatch, into=False)
    with pytest.raises(PowerCutError):
        _pull(world)
    (folder,) = sorted((root / cp.PULL_DIR).iterdir())
    probe = f"s10-pull-probe-{folder.name}"
    assert [p.name for p in (root / "checkpoints").iterdir()] == [probe] and not (folder / "outcome.json").exists()
    record = cp.recover_pull(root, folder.name)
    assert record["actions"][0] == f"probe {probe}: returned after a failure"
    assert list((root / "checkpoints").iterdir()) == [] and (folder / "probe").is_dir()
    _finish(world)


@pytest.mark.parametrize("kind", ["conflict", "conflict_and_rename_failure", "no_record"])
def test_a_same_name_entry_this_pull_never_owned_is_left_untouched(world, monkeypatch, kind):
    """Fix-check 2 finding 4: after a power cut at the probe's move INTO checkpoints/ (the real probe is still in
    staging), another writer's empty checkpoints/s10-pull-probe-<pull_id> appears. V6 inferred ownership from the name
    and emptiness and moved it (or removed it when the move failed); V7 compares it with probe.json's identity,
    records a hold and leaves it in place. Without probe.json there is no proof at all: the same hold."""

    root = world["root"]
    _cut_probe(monkeypatch, into=True)
    with pytest.raises(PowerCutError):
        _pull(world)
    (folder,) = sorted((root / cp.PULL_DIR).iterdir())
    if kind == "no_record":
        (folder / cp.PROBE_RECORD).unlink()
    other = root / "checkpoints" / f"s10-pull-probe-{folder.name}"
    other.mkdir()
    ino = other.stat().st_ino
    if kind == "conflict_and_rename_failure":
        def refuse(*_args) -> None:
            raise OSError(errno.EIO, "injected rename failure")

        monkeypatch.setattr(cp, "_rename_noreplace", refuse)
    with pytest.raises(cp.PullFailure, match="HOLD"):
        cp.recover_pull(root, folder.name)
    assert other.is_dir() and other.stat().st_ino == ino and list(other.iterdir()) == []
    holds = [json.loads(p.read_text(encoding="utf-8")) for p in folder.glob("recovery-*.json")]
    assert len(holds) == 1 and holds[0]["hold"].startswith(f"probe {other.name}: HOLD")
    assert not (folder / "outcome.json").exists()
    with pytest.raises(ck.S10Error, match=r"\(recover_pull\)"):
        _pull(world)


def _opened(monkeypatch) -> list[str]:
    """The real path of every file or directory actually opened from here on (``os.open`` and ``io.open``), read back
    through /proc/self/fd or resolved; a refused open is not an open."""

    seen: list[str] = []
    real_os_open, real_io_open = os.open, io.open

    def os_open(path, flags, mode=0o777, *, dir_fd=None):
        fd = real_os_open(path, flags, mode, dir_fd=dir_fd)
        seen.append(os.readlink(f"/proc/self/fd/{fd}"))
        return fd

    def io_open(file, *args, **kwargs):
        handle = real_io_open(file, *args, **kwargs)
        if not isinstance(file, int):
            seen.append(os.path.realpath(file))
        return handle

    monkeypatch.setattr(os, "open", os_open)
    monkeypatch.setattr(io, "open", io_open)
    monkeypatch.setattr(builtins, "open", io_open)
    return seen


def _outside(seen: list[str], outside: Path) -> list[str]:
    base = str(outside.resolve())
    return [p for p in seen if p == base or p.startswith(base + os.sep)]


@LINUX_ONLY
@pytest.mark.parametrize("kind", ["ancestor", "outcome_leaf", "intent_leaf"])
def test_pull_discovery_never_opens_a_record_outside_the_run_root(world, tmp_path, monkeypatch, kind):
    """Fix-check 2 finding 5: ``s10`` linked to an outside folder, or a pull record linked to an outside file. V6
    followed both and read the outside JSON before it refused; V7 discovers earlier pulls under held no-follow
    descriptors and refuses before anything outside the run root is opened."""

    root = world["root"]
    outside = tmp_path / "outside"
    elsewhere = outside / "pull" / "20261111T000000Z-0badf00d"
    elsewhere.mkdir(parents=True)
    finalizable = {"synthetic": True, "status": "completed", "promoted": ["x"]}
    (elsewhere / "outcome.json").write_text(json.dumps(finalizable), encoding="utf-8")
    (elsewhere / "intent.json").write_text(json.dumps({"synthetic": True}), encoding="utf-8")
    if kind == "ancestor":
        os.symlink(outside, root / "s10", target_is_directory=True)
    else:
        local = root / cp.PULL_DIR / elsewhere.name
        local.mkdir(parents=True)
        leaf = "outcome.json" if kind == "outcome_leaf" else "intent.json"
        os.symlink(elsewhere / leaf, local / leaf)
    seen = _opened(monkeypatch)
    with pytest.raises(ck.S10Error):
        _pull(world)
    assert _outside(seen, outside) == [] and world["volume"].reads == []


@LINUX_ONLY
def test_an_ancestor_replaced_during_finalizer_hashing_is_never_read_through(world, tmp_path, monkeypatch):
    """Fix-check 2 finding 5: right after the finalizer's containment check of the bound files (V6: ``contained``
    before each path hash; V7: the contained snapshot), a promoted fit folder is replaced by a link to an identical
    outside copy. V6 then hashed the outside files by path and finalized; V7 refuses before replacing the marker and
    opens nothing outside the run root."""

    root = world["root"]
    out = _pull(world)
    fid = out["promoted"][0]
    victim = root / "checkpoints" / fid
    outside = tmp_path / "outside"
    shutil.copytree(victim, outside / fid)                                 # prepared before any spy is installed
    marker = (root / synthetic.MARKER).read_bytes()
    swapped: list[bool] = []

    def swap() -> None:
        if not swapped:
            swapped.append(True)
            victim.rename(root / f"{fid}.moved")
            os.symlink(outside / fid, victim, target_is_directory=True)

    if hasattr(cp, "_contained_fixtures"):
        snapshot = cp._contained_fixtures

        def after_snapshot(root_dir):
            taken = snapshot(root_dir)
            swap()
            return taken

        monkeypatch.setattr(cp, "_contained_fixtures", after_snapshot)
    else:                                                                  # V6: between contained() and the hash
        checked = cp.contained

        def after_check(base, rel):
            path = checked(base, rel)
            if rel == f"checkpoints/{fid}/{FILES[2]}":
                swap()
            return path

        monkeypatch.setattr(cp, "contained", after_check)
    seen = _opened(monkeypatch)
    with pytest.raises(ck.S10Error):
        cp.finalize_synthetic_pull(root, out["pull_id"], cells=CELLS, seeds=SEEDS)
    assert swapped and _outside(seen, outside) == []
    assert (root / synthetic.MARKER).read_bytes() == marker


def test_the_contained_fixture_walk_finds_exactly_the_shared_fixture_files(world):
    """Fix-check 2 finding 5: the descriptor walk binds exactly what ``synthetic.fixture_files`` and the fixture
    markers name, with the marker's own hashes, on a finalized root."""

    root = world["root"]
    out = _pull(world)
    cp.finalize_synthetic_pull(root, out["pull_id"], cells=CELLS, seeds=SEEDS)
    top = cp._Dir.open_root(root)
    try:
        walked = cp._contained_fixtures(top)
    finally:
        top.close_all()
    deferred = synthetic.FREEZE2_DEFERRED
    shared = {*synthetic.fixture_files(root, freeze2=deferred), *synthetic.fixture_markers(deferred)}
    assert sorted(walked) == sorted(shared) and cp.FIXTURE_GLOBS_WALKED == tuple(synthetic.FIXTURE_GLOBS)
    marker = json.loads((root / synthetic.MARKER).read_text(encoding="utf-8"))
    assert {rel: digest for rel, (digest, _) in walked.items()} == marker["fixtures"]


def _staged_record(root: Path, fid: str) -> Path:
    (path,) = root.glob(f"{cp.PULL_DIR}/*/staging/{fid}/fit_record.json")
    return path


@LINUX_ONLY
def test_a_partial_local_write_records_exactly_the_bytes_kept(world, monkeypatch):
    """Fix-check 2 finding 6: a file-size limit (RLIMIT_FSIZE, SIGXFSZ ignored) lets the kernel keep only a prefix of
    the fit record while the stream itself succeeds. V6 buffered every piece in user space, counted it as kept and
    lost the tail at the final flush; V7 counts only what each write accepted and records the read-back file."""

    import resource
    import signal

    root = world["root"]
    fid = world["fits"][1]
    key = f"{RUN}/{fid}/fit_record.json"
    limit = 100
    soft, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
    retained = cp._retained_barrier

    def lower() -> None:
        resource.setrlimit(resource.RLIMIT_FSIZE, (limit, hard))

    def restore_first(d, why: str) -> str:
        resource.setrlimit(resource.RLIMIT_FSIZE, (soft, hard))
        return retained(d, why)

    world["volume"].on_read[key] = lower
    monkeypatch.setattr(cp, "_retained_barrier", restore_first)
    previous = signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
    try:
        with pytest.raises(cp.PullFailure):
            _pull(world)
    finally:
        resource.setrlimit(resource.RLIMIT_FSIZE, (soft, hard))
        signal.signal(signal.SIGXFSZ, previous)
    out = _outcome(root)
    row = next(r for r in out["received"] if r["fit_id"] == fid and r["name"] == "fit_record.json")
    kept = _staged_record(root, fid).read_bytes()
    assert 0 < len(kept) <= limit < len(world["volume"].files[key])
    assert row["complete"] is False and row["bytes"] == len(kept) and row["sha256"] == sha256_bytes(kept)
    assert out["failure"]["code"] == "durability_error" and out["failure"]["fit_id"] == fid
    assert row["accepted"]["bytes"] == len(kept) and "write" in row["local_error"]


def test_a_local_sync_failure_while_handling_a_stream_error_keeps_the_stream_error(world, monkeypatch):
    """Fix-check 2 finding 6: the stream drops, then the kept file's own sync fails. V6's sync exception replaced the
    transport error (recorded as unexpected_error); V7 keeps transport_error, records the local error separately and
    the read-back bytes."""

    root = world["root"]
    fid = world["fits"][1]
    world["volume"].drop = f"{RUN}/{fid}/fit_record.json"
    real = os.fsync

    def failing(fd: int) -> None:
        st = os.fstat(fd)
        staged = list(root.glob(f"{cp.PULL_DIR}/*/staging/{fid}/fit_record.json"))
        if stat.S_ISREG(st.st_mode) and staged and staged[0].stat().st_ino == st.st_ino:
            raise OSError(errno.EIO, "injected fsync failure")
        real(fd)

    monkeypatch.setattr(os, "fsync", failing)
    with pytest.raises(cp.PullFailure, match="transport_error"):
        _pull(world)
    out = _outcome(root)
    row = next(r for r in out["received"] if r["fit_id"] == fid and r["name"] == "fit_record.json")
    kept = _staged_record(root, fid).read_bytes()
    assert out["failure"]["code"] == "transport_error" and "fsync" in row["local_error"]
    assert row["bytes"] == len(kept) and row["sha256"] == sha256_bytes(kept) and row["accepted"]["bytes"] == len(kept)


# --- V8: the contained snapshot again after the post-replacement run_mode (V7 disclosure D1) ------------------------

def test_a_fixture_replaced_during_the_post_replacement_check_restores_the_old_marker(world, monkeypatch):
    """A bound fixture file (a promoted fit record) is replaced by a same-bytes copy, a new identity, while
    ``run_mode`` checks the new marker. V8 takes the contained snapshot again after that check: the old marker is
    restored, the finalization refuses and no receipt exists; a retry then finishes. V7 compared the snapshot only
    before the replacement, so the swap passed unnoticed and V7 published ``finalized.json`` without refusing: this
    test fails on V7 at the ``pytest.raises``."""

    root = world["root"]
    out = _pull(world)
    old = (root / synthetic.MARKER).read_bytes()
    target = root / "checkpoints" / world["fits"][0] / cp.FIT_RECORD
    real = ck.run_mode
    armed = [True]

    def swapping(run_root):
        mode = real(run_root)
        if armed[0]:
            armed[0] = False
            copy = target.with_name(target.name + ".swap")
            copy.write_bytes(target.read_bytes())
            os.replace(copy, target)
        return mode

    monkeypatch.setattr(ck, "run_mode", swapping)
    with pytest.raises(ck.S10Error, match="previous marker is restored"):
        cp.finalize_synthetic_pull(root, out["pull_id"], cells=CELLS, seeds=SEEDS)
    monkeypatch.setattr(ck, "run_mode", real)
    assert armed == [False]
    folder = root / cp.PULL_DIR / out["pull_id"]
    assert (root / synthetic.MARKER).read_bytes() == old and not (folder / cp.FINALIZED).exists()
    with pytest.raises(ck.S10Error, match=r"\(finalize_synthetic_pull\)"):
        _pull(world)
    receipt = cp.finalize_synthetic_pull(root, out["pull_id"], cells=CELLS, seeds=SEEDS)
    assert receipt["marker_before_sha256"] == sha256_bytes(old)
    assert _without_pulls(root) == world["original"]


# --- V9: an exception from that post-replacement snapshot also restores the old marker (fix-check 3 finding 1) ----

@pytest.mark.parametrize("fault", ["eio", "contract"])
def test_a_failing_post_replacement_snapshot_restores_the_old_marker(world, monkeypatch, fault):
    """The same boundary as the V8 test: during the post-replacement ``run_mode`` a promoted fit record is replaced by
    a same-bytes copy, and the following snapshot's first read of that record then fails once, with a local EIO
    (``OSError``) or a plain contract refusal (``S10Error``, not a ``PullFailure``). V9 restores the old marker and the
    failure propagates (the EIO as the wrapper's ``S10Error``); no receipt exists, and a retry finishes. V8 restored the
    marker only on a ``PullFailure``, so either fault left the new marker in place: this test fails on V8 at the
    old-marker assertion."""

    root = world["root"]
    out = _pull(world)
    old = (root / synthetic.MARKER).read_bytes()
    fid = world["fits"][0]
    target = root / "checkpoints" / fid / cp.FIT_RECORD
    real_run_mode, real_hash = ck.run_mode, cp._Dir.hash_ident
    armed = {"swap": True, "fault": False}

    def swapping(run_root):
        mode = real_run_mode(run_root)
        if armed["swap"]:
            armed["swap"] = False
            copy = target.with_name(target.name + ".swap")
            copy.write_bytes(target.read_bytes())
            os.replace(copy, target)
            armed["fault"] = True                      # the next read of that record is the snapshot's
        return mode

    def failing(self, name):
        if armed["fault"] and self.entry(name)[1] == f"checkpoints/{fid}/{cp.FIT_RECORD}":
            armed["fault"] = False
            if fault == "eio":
                raise OSError(errno.EIO, "injected: input/output error")
            raise ck.S10Error("injected: a contract refusal from the walk")
        return real_hash(self, name)

    monkeypatch.setattr(ck, "run_mode", swapping)
    monkeypatch.setattr(cp._Dir, "hash_ident", failing)
    with pytest.raises(ck.S10Error, match="injected"):
        cp.finalize_synthetic_pull(root, out["pull_id"], cells=CELLS, seeds=SEEDS)
    monkeypatch.setattr(ck, "run_mode", real_run_mode)
    monkeypatch.setattr(cp._Dir, "hash_ident", real_hash)
    assert armed == {"swap": False, "fault": False}                # the swap and the one-shot fault both fired
    folder = root / cp.PULL_DIR / out["pull_id"]
    assert (root / synthetic.MARKER).read_bytes() == old and not (folder / cp.FINALIZED).exists()
    with pytest.raises(ck.S10Error, match=r"\(finalize_synthetic_pull\)"):
        _pull(world)
    receipt = cp.finalize_synthetic_pull(root, out["pull_id"], cells=CELLS, seeds=SEEDS)
    assert receipt["marker_before_sha256"] == sha256_bytes(old)
    assert _without_pulls(root) == world["original"]


# --- V10: a non-contract failure inside the post-replacement run_mode also restores the old marker (reviewer 2) ----

@pytest.mark.parametrize("fault", ["permission", "eio", "value"])
def test_a_read_error_inside_the_post_replacement_check_restores_the_old_marker(world, monkeypatch, fault):
    """Inside the post-replacement ``run_mode`` only, the first path read of ``synthetic.verify_marker``
    (``synthetic.read_json``) fails once. In every case the old marker is restored, no receipt exists, the pull stays
    pending and a retry finishes.

    * ``permission`` (the V10 regression case, Codex fix-check 5 finding 1): ``PermissionError(EACCES)``.
      ``ck.run_mode``'s own ``_refusing`` passes a PermissionError through unchanged, so it reaches the finalizer's
      handler as a non-``ContractError``; V10 restores the old marker and re-raises it, and the public finalizer's
      ``_refusing`` passes it through too. V9 caught only ``ContractError``: the PermissionError skipped the restore
      and propagated, so on V9 this case fails at the old-marker assertion (the ``pytest.raises`` still passes).
    * ``eio`` and ``value`` (wrapped-error coverage, which already passed on V9): ``ck.run_mode``'s ``_refusing``
      turns a local ``OSError(EIO)`` or a plain ``ValueError`` into ``ck.S10Error``, a ``ContractError``, so V9's
      handler and V10's both restore the marker and refuse with the "do not complete the fixture scope" message."""

    root = world["root"]
    out = _pull(world)
    old = (root / synthetic.MARKER).read_bytes()
    real_run_mode, real_read = ck.run_mode, synthetic.read_json
    armed = {"fault": False, "fired": False}

    def checking(run_root):
        armed["fault"] = True                          # only the finalizer's one run_mode call
        try:
            return real_run_mode(run_root)
        finally:
            armed["fault"] = False

    def failing(path):
        if armed["fault"] and not armed["fired"]:
            armed["fired"] = True
            if fault == "permission":
                raise PermissionError(errno.EACCES, "injected: permission denied")
            if fault == "eio":
                raise OSError(errno.EIO, "injected: input/output error")
            raise ValueError("injected: malformed JSON")
        return real_read(path)

    monkeypatch.setattr(ck, "run_mode", checking)
    monkeypatch.setattr(synthetic, "read_json", failing)
    raised = PermissionError if fault == "permission" else ck.S10Error
    with pytest.raises(raised, match="injected") as exc:
        cp.finalize_synthetic_pull(root, out["pull_id"], cells=CELLS, seeds=SEEDS)
    if fault == "permission":                          # crossed both _refusing layers unchanged
        assert type(exc.value) is PermissionError and exc.value.errno == errno.EACCES
    else:                                              # wrapped by run_mode's _refusing, then V9's own path
        assert "do not complete the fixture scope" in str(exc.value)
    monkeypatch.setattr(ck, "run_mode", real_run_mode)
    monkeypatch.setattr(synthetic, "read_json", real_read)
    assert armed["fired"]
    folder = root / cp.PULL_DIR / out["pull_id"]
    assert (root / synthetic.MARKER).read_bytes() == old and not (folder / cp.FINALIZED).exists()
    with pytest.raises(ck.S10Error, match=r"\(finalize_synthetic_pull\)"):
        _pull(world)
    receipt = cp.finalize_synthetic_pull(root, out["pull_id"], cells=CELLS, seeds=SEEDS)
    assert receipt["marker_before_sha256"] == sha256_bytes(old)
    assert _without_pulls(root) == world["original"]
