"""Synthetic S03 upload-transfer controls: fake Volume only, no SDK, network, Modal or real data."""
import dataclasses
import enum
import hashlib
import json
import sys
import types

import pytest
import test_stream1_staging as staging_tests
import test_stream1_staging_execution as execution_tests
from test_stream1_staging import RATES, item

from cxr_audit.cloud import budget, s03_transfer, staging
from cxr_audit.cloud.allowlist import CloudPolicyError, validate_upload_manifest

transport_fixture = staging_tests.transport_fixture
inspection = execution_tests.inspection
PRODUCTION_AUTHORITY_ROOT = s03_transfer.AUTHORITY_ROOT


@pytest.fixture(autouse=True)
def authority_root(tmp_path, monkeypatch):
    """Test-only injection of a synthetic authority root; the production CLI has no way to set it."""
    root = tmp_path / "coordination" / "requests"
    root.mkdir(parents=True)
    monkeypatch.setattr(s03_transfer, "AUTHORITY_ROOT", root)
    return root


class FakeVolume:
    """In-memory create-only Volume with injectable faults; records every call."""

    def __init__(self, *, existing=(), fail_put_at=None, corrupt=None, exists_error=False, workspace="radiukp",
                 on_first_put=None):
        self.objects = {remote: b"synthetic-existing" for remote in existing}
        self.lists, self.puts, self.reads = [], [], []
        self.fail_put_at, self.corrupt, self.exists_error = fail_put_at, corrupt, exists_error
        self.workspace, self.on_first_put = workspace, on_first_put

    def exists(self, remote):
        self.lists.append(remote)
        if self.exists_error:
            raise ConnectionError("synthetic unreadable volume")
        return remote in self.objects

    def put(self, remote, source):
        if remote in self.objects:
            raise FileExistsError("synthetic create-only volume")
        if self.on_first_put is not None and not self.puts:
            self.on_first_put()
        self.puts.append(remote)
        if self.fail_put_at == len(self.puts):
            self.objects[remote] = source.read(3)
            raise ConnectionError("synthetic dropped upload")
        self.objects[remote] = source.read()

    def read(self, remote):
        self.reads.append(remote)
        data = self.objects[remote]
        if remote == self.corrupt:
            data = data[:-1] + bytes([data[-1] ^ 1])
        half = len(data) // 2
        yield data[:half]
        yield data[half:]


def _gate_file(tmp_path, report_sha256, *, line=None, name="20261201-1200_PI_hg9_s03_upload_FINAL.md", root=None):
    path = (s03_transfer.AUTHORITY_ROOT if root is None else root) / name
    path.parent.mkdir(parents=True, exist_ok=True)
    text = line if line is not None else s03_transfer.GATE_LINE.format(report_sha256=report_sha256)
    path.write_text(f"# Synthetic PI FINAL\n\n{text}\n", encoding="utf-8")
    return {"final_path": str(path), "final_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


@pytest.fixture
def package(transport_fixture, tmp_path):
    canvas, _, table, transport = transport_fixture
    rows = [item(canvas), item(table, kind="manifest")]
    report = staging.build_dry_run(rows, destination="modal", run_root=tmp_path, rates=RATES, transport=transport)
    published = json.dumps(report).encode("utf-8")
    items = validate_upload_manifest(rows, "modal")
    digest = hashlib.sha256(published).hexdigest()
    gate = s03_transfer.require_hg9_gate(_gate_file(tmp_path, digest), digest)
    return {"report": report, "published": published, "items": items, "gate": gate, "canvas": canvas,
            "table": table, "verified": s03_transfer.verify_package(published, report, items)}


def _transfer(package, volume, rows=None):
    rows = [] if rows is None else rows
    return s03_transfer.transfer_package(package["verified"], volume, gate=package["gate"], ledger=rows.append)


def test_success_reads_back_every_object_and_ledgers_it(package, tmp_path):
    volume, rows = FakeVolume(), []
    receipt = _transfer(package, volume, rows)
    objects = package["verified"].objects
    assert receipt["status"] == "UPLOADED_READ_BACK_VERIFIED" and receipt["read_back_complete"] is True
    assert len(objects) == 3 and volume.puts == volume.reads == [obj.remote for obj in objects]
    for obj in objects:
        stored = volume.objects[obj.remote]
        assert (len(stored), hashlib.sha256(stored).hexdigest()) == (obj.bytes, obj.sha256)
    canvas_remote, = [obj.remote for obj in objects if obj.kind == "canvas"]
    assert volume.objects[canvas_remote] == package["canvas"].read_bytes()
    assert [row["remote_path"] for row in rows] == [obj.remote for obj in objects]
    assert all(row["action"] == "upload" and row["volume"] == "cxr-canvases" for row in rows)
    assert receipt["bytes_read_back_verified"] == receipt["bytes_planned"] == package["report"]["total_bytes"]
    assert receipt["analysis_eligible"] is False and receipt["fold_binding_verified"] is False
    assert receipt["retried"] is receipt["deleted"] is receipt["overwritten"] is False
    assert str(tmp_path) not in json.dumps(receipt) and str(tmp_path) not in json.dumps(rows)


def test_read_back_mismatch_stops_before_ledger_or_next_object(package):
    first = package["verified"].objects[0].remote
    volume, rows = FakeVolume(corrupt=first), []
    with pytest.raises(s03_transfer.TransferRefused) as refused:
        _transfer(package, volume, rows)
    receipt = refused.value.receipt
    assert receipt["status"] == "READ_BACK_MISMATCH" and receipt["stopped_at"] == first
    assert receipt["objects_read_back_verified"] == [] and rows == [] and volume.puts == [first]
    assert first in volume.objects  # kept, never deleted


def test_partial_upload_keeps_sent_objects_and_never_retries(package):
    objects = package["verified"].objects
    volume, rows = FakeVolume(fail_put_at=2), []
    with pytest.raises(s03_transfer.TransferRefused) as refused:
        _transfer(package, volume, rows)
    receipt = refused.value.receipt
    assert receipt["status"] == "PARTIAL_UPLOAD_REFUSED" and receipt["stopped_at"] == objects[1].remote
    assert [entry["remote"] for entry in receipt["objects_read_back_verified"]] == [objects[0].remote]
    assert volume.puts == [objects[0].remote, objects[1].remote] and len(rows) == 1
    assert receipt["read_back_complete"] is False and receipt["retried"] is False


@pytest.mark.parametrize("index", [0, 2])
def test_existing_remote_object_refuses_before_any_byte_moves(package, index):
    remote = package["verified"].objects[index].remote
    volume = FakeVolume(existing=[remote])
    with pytest.raises(s03_transfer.TransferRefused) as refused:
        _transfer(package, volume)
    assert refused.value.receipt["status"] == "REFUSED_EXISTING_REMOTE_OBJECT"
    assert volume.puts == [] and volume.objects == {remote: b"synthetic-existing"}


def test_unreadable_volume_state_refuses_before_any_byte_moves(package):
    volume = FakeVolume(exists_error=True)
    with pytest.raises(s03_transfer.TransferRefused) as refused:
        _transfer(package, volume)
    assert refused.value.receipt["status"] == "REFUSED_REMOTE_STATE_UNKNOWN" and volume.puts == []


def test_oversize_object_or_package_or_storage_refuses(package, monkeypatch):
    args = (package["published"], package["report"], package["items"])
    monkeypatch.setattr(s03_transfer, "MAX_OBJECT_BYTES", package["canvas"].stat().st_size - 1)
    with pytest.raises(CloudPolicyError, match="oversize"):
        s03_transfer.verify_package(*args)
    monkeypatch.setattr(s03_transfer, "MAX_OBJECT_BYTES", 2**30)
    monkeypatch.setattr(s03_transfer, "MAX_TOTAL_BYTES", package["report"]["total_bytes"] - 1)
    with pytest.raises(CloudPolicyError, match="cap"):
        s03_transfer.verify_package(*args)
    config = {"budget": {"safety_factor": 1.5, "storage_reserve_usd": 0.0}}
    with pytest.raises(CloudPolicyError, match="storage reserve"):
        s03_transfer.require_storage_reserve(package["report"], config)
    config["budget"]["storage_reserve_usd"] = 10.0
    assert s03_transfer.require_storage_reserve(package["report"], config) <= 10.0


def test_gate_refusals(package, tmp_path):
    digest = package["verified"].report_sha256
    with pytest.raises(PermissionError, match="HG-9 blocks every upload"):
        s03_transfer.require_hg9_gate(None, digest)
    good = _gate_file(tmp_path, digest)
    with pytest.raises(PermissionError, match="SHA-256"):
        s03_transfer.require_hg9_gate({**good, "final_sha256": "0" * 64}, digest)
    with pytest.raises(PermissionError, match="exact dry-run package"):
        s03_transfer.require_hg9_gate(good, "1" * 64)
    unapproved = _gate_file(tmp_path, digest, line="HG-9 is not approved", name="20261201-1201_PI_other_FINAL.md")
    with pytest.raises(PermissionError, match="exact dry-run package"):
        s03_transfer.require_hg9_gate(unapproved, digest)
    for name in ("20261201-1202_integrator_hg9_FINAL.md", "20261201-1203_PI_hg9_DRAFT.md"):
        with pytest.raises(PermissionError, match="PI FINAL"):
            s03_transfer.require_hg9_gate(_gate_file(tmp_path, digest, name=name), digest)
    with pytest.raises(PermissionError, match="exactly"):
        s03_transfer.require_hg9_gate({**good, "extra": 1}, digest)


def test_gate_outside_the_authority_root_refuses(package, tmp_path, authority_root, monkeypatch):
    digest = package["verified"].report_sha256
    elsewhere = _gate_file(tmp_path, digest, root=tmp_path / "elsewhere" / "requests")
    with pytest.raises(PermissionError, match="outside the coordination authority root"):
        s03_transfer.require_hg9_gate(elsewhere, digest)
    nested = _gate_file(tmp_path, digest, root=authority_root / "requests")
    with pytest.raises(PermissionError, match="outside the coordination authority root"):
        s03_transfer.require_hg9_gate(nested, digest)
    valid = _gate_file(tmp_path, digest)
    assert s03_transfer.require_hg9_gate(valid, digest).report_sha256 == digest
    monkeypatch.setattr(s03_transfer, "AUTHORITY_ROOT", PRODUCTION_AUTHORITY_ROOT)
    with pytest.raises(PermissionError, match="authority root"):
        s03_transfer.require_hg9_gate(valid, digest)


def test_linked_authority_root_refuses(package, tmp_path, monkeypatch):
    digest = package["verified"].report_sha256
    real = tmp_path / "real" / "requests"
    real.mkdir(parents=True)
    (tmp_path / "linked").symlink_to(tmp_path / "real", target_is_directory=True)
    linked = tmp_path / "linked" / "requests"
    gate = _gate_file(tmp_path, digest, root=linked)
    monkeypatch.setattr(s03_transfer, "AUTHORITY_ROOT", linked)
    with pytest.raises(PermissionError, match="authority root is absent, linked or not canonical"):
        s03_transfer.require_hg9_gate(gate, digest)


def test_nothing_is_uploaded_without_a_verified_package_or_matching_gate(package, tmp_path):
    volume = FakeVolume()
    rebuilt = s03_transfer.VerifiedPackage(**package["verified"].__dict__)
    for candidate in (rebuilt, package["report"], None):
        with pytest.raises(CloudPolicyError, match="verified"):
            s03_transfer.transfer_package(candidate, volume, gate=package["gate"], ledger=[].append)
    other = s03_transfer.require_hg9_gate(_gate_file(tmp_path, "2" * 64, name="20261201-1204_PI_x_FINAL.md"),
                                          "2" * 64)
    rebuilt_gate = s03_transfer.Hg9Gate(**package["gate"].__dict__)
    for gate in (other, rebuilt_gate, None):
        with pytest.raises(PermissionError, match="HG-9"):
            s03_transfer.transfer_package(package["verified"], volume, gate=gate, ledger=[].append)
    assert volume.lists == volume.puts == [] and volume.objects == {}


def test_replaced_capabilities_refuse_at_every_boundary(package, monkeypatch):
    verified, gate = package["verified"], package["gate"]
    # A second, separately verified package B (same content, other published bytes) that no FINAL approved.
    other = s03_transfer.verify_package(json.dumps(package["report"], indent=1).encode("utf-8"),
                                        package["report"], package["items"])
    assert other.report_sha256 != gate.report_sha256
    replaced_gate = dataclasses.replace(gate, report_sha256=other.report_sha256)
    replaced_package = dataclasses.replace(verified, objects=verified.objects[:1],
                                           total_bytes=verified.objects[0].bytes)
    mutated = s03_transfer.verify_package(package["published"], package["report"], package["items"])
    object.__setattr__(mutated, "total_bytes", 1)
    volume, fake = FakeVolume(), _FakeModal(_AdapterVolume())
    monkeypatch.setitem(sys.modules, "modal", fake)
    for candidate_package, candidate_gate in ((other, replaced_gate), (verified, dataclasses.replace(gate))):
        with pytest.raises(PermissionError, match="HG-9"):
            s03_transfer.require_bound(candidate_package, candidate_gate)
        with pytest.raises(PermissionError, match="HG-9"):
            s03_transfer.transfer_package(candidate_package, volume, gate=candidate_gate, ledger=[].append)
        with pytest.raises(PermissionError, match="HG-9"):
            s03_transfer.modal_transport_factory(candidate_gate, workspace_verifier=lambda modal: "radiukp")
    for candidate_package in (replaced_package, mutated, dataclasses.replace(verified)):
        with pytest.raises(CloudPolicyError, match="verified by verify_package"):
            s03_transfer.require_bound(candidate_package, gate)
        with pytest.raises(CloudPolicyError, match="verified by verify_package"):
            s03_transfer.transfer_package(candidate_package, volume, gate=gate, ledger=[].append)
    assert volume.lists == volume.puts == [] and fake.calls == []
    s03_transfer.require_bound(verified, gate)


@pytest.mark.parametrize("nested", ["object_remote", "upload_item_sha256"])
def test_nested_mutation_of_an_issued_package_refuses(package, nested):
    verified, gate = package["verified"], package["gate"]
    s03_transfer.require_bound(verified, gate)
    if nested == "object_remote":
        object.__setattr__(verified.objects[0], "remote", "other/unapproved-name")
    else:
        canvas, = [obj for obj in verified.objects if obj.kind == "canvas"]
        object.__setattr__(canvas.item, "sha256", "5" * 64)
    volume, rows = FakeVolume(), []
    with pytest.raises(CloudPolicyError, match="verified by verify_package"):
        s03_transfer.require_bound(verified, gate)
    with pytest.raises(CloudPolicyError, match="verified by verify_package"):
        s03_transfer.transfer_package(verified, volume, gate=gate, ledger=rows.append)
    assert volume.lists == volume.puts == volume.reads == [] and rows == []


def test_wrong_or_missing_workspace_refuses_with_zero_listings_and_puts(package):
    for workspace in ("radiukp-other", None, b"radiukp"):
        volume, rows = FakeVolume(workspace=workspace), []
        with pytest.raises(s03_transfer.TransferRefused) as refused:
            _transfer(package, volume, rows)
        receipt = refused.value.receipt
        assert receipt["status"] == "REFUSED_WORKSPACE_UNVERIFIED" and receipt["workspace_verified"] is False
        assert receipt["workspace"] is None and receipt["destination"] is None
        assert volume.lists == volume.puts == volume.reads == [] and rows == []
    receipt = _transfer(package, FakeVolume())
    assert receipt["workspace"] == "radiukp" and receipt["destination"] == "modal://radiukp/cxr/cxr-canvases/"


def test_package_must_equal_the_approved_report_and_local_bytes(package):
    report, items = package["report"], package["items"]
    tampered = json.loads(package["published"])
    tampered["files"][0]["sha256"] = "4" * 64
    with pytest.raises(CloudPolicyError, match="changed since the approved dry run"):
        s03_transfer.verify_package(json.dumps(tampered).encode(), report, items)
    with pytest.raises(CloudPolicyError, match="local"):
        s03_transfer.verify_package(package["published"], report, items[:1])
    canvas = package["canvas"]
    canvas.write_bytes(canvas.read_bytes()[:-1] + b"\x01")
    with pytest.raises(CloudPolicyError, match="changed"):
        s03_transfer.verify_package(package["published"], report, items)


def test_local_payload_changed_after_verification_stops_the_upload(package):
    canvas = package["canvas"]
    canvas.write_bytes(canvas.read_bytes()[:-1] + b"\x01")
    canvas_remote, = [obj.remote for obj in package["verified"].objects if obj.kind == "canvas"]
    volume = FakeVolume()
    with pytest.raises(s03_transfer.TransferRefused) as refused:
        _transfer(package, volume)
    receipt = refused.value.receipt
    assert receipt["status"] == "LOCAL_PAYLOAD_CHANGED" and receipt["stopped_at"] == canvas_remote
    assert canvas_remote not in volume.puts


def test_validation_partition_is_not_part_of_the_initial_package(package):
    tampered = json.loads(package["published"])
    canvas_entry = next(entry for entry in tampered["files"] if entry["kind"] == "canvas")
    canvas_entry["partition"] = "validation_select"
    tampered["manifest_sha256"] = s03_transfer.sha256_json(tampered["files"])
    with pytest.raises(CloudPolicyError, match="train-only"):
        s03_transfer.verify_package(json.dumps(tampered).encode(), tampered, package["items"])


def test_ledger_failure_stops_after_the_verified_object(package):
    volume = FakeVolume()

    def broken(row):
        raise OSError("synthetic ledger fault")

    with pytest.raises(s03_transfer.TransferRefused) as refused:
        s03_transfer.transfer_package(package["verified"], volume, gate=package["gate"], ledger=broken)
    assert refused.value.receipt["status"] == "LEDGER_FAILED" and len(volume.puts) == 1


class _FakeModal(types.ModuleType):
    """A stand-in `modal` module; the real SDK is never imported by these tests."""

    def __init__(self, volume):
        super().__init__("modal")
        self.calls, fake = [], self

        class Volume:
            @staticmethod
            def from_name(name, environment_name=None):
                fake.calls.append(("from_name", name, environment_name))
                return volume

        self.Volume = Volume


_Kind = enum.Enum("FileEntryType", "FILE DIRECTORY SYMLINK")


class _AdapterVolume:
    """A stand-in Volume handle: one recursive root listing of synthetic entries, optionally malformed."""

    def __init__(self, files=None, shape=None):
        self.files, self.shape = dict(files or {}), shape
        self.forces, self.listings, self.puts = [], [], []

    def listdir(self, path, recursive=False):
        self.listings.append((path, recursive))
        if self.shape == "missing_error":
            raise type("NotFoundError", (Exception,), {})("synthetic name-alike exception")
        if (path, recursive) != ("/", True):
            raise AssertionError("the adapter lists the Volume root recursively only")
        kinds = {}
        for name in self.files:
            parts = name.split("/")
            for index in range(1, len(parts)):
                kinds.setdefault("/".join(parts[:index]), _Kind.DIRECTORY)
            kinds[name] = _Kind.FILE
        entries = [types.SimpleNamespace(path=name, type=kind) for name, kind in kinds.items()]
        malformed = {
            "dict_entries": lambda: [{"path": entry.path, "type": entry.type} for entry in entries],
            "bytes_path": lambda: [types.SimpleNamespace(path=entry.path.encode(), type=entry.type)
                                   for entry in entries],
            "string_type": lambda: [types.SimpleNamespace(path=entry.path, type=entry.type.name)
                                    for entry in entries],
            "symlink_entry": lambda: [types.SimpleNamespace(path=entry.path, type=_Kind.SYMLINK)
                                      for entry in entries],
            "unsafe_path": lambda: [types.SimpleNamespace(path="../" + entry.path, type=entry.type)
                                    for entry in entries],
            "duplicate_path": lambda: entries + entries[-1:],
            "tuple_result": lambda: tuple(entries),
            "iterator_result": lambda: iter(entries),
        }
        return malformed[self.shape]() if self.shape in malformed else entries

    def batch_upload(self, force=False):
        volume, self.forces = self, [*self.forces, force]

        class Batch:
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def put_file(self, source, remote):
                key = remote.lstrip("/")
                volume.puts.append(key)
                if key in volume.files and not force:
                    raise FileExistsError(key)
                volume.files[key] = source.read()

        return Batch()

    def read_file(self, path):
        yield self.files[path.lstrip("/")]


def _radiukp(modal):
    return "radiukp"


def test_modal_adapter_is_built_only_after_a_verified_gate(package, monkeypatch):
    adapter_volume = _AdapterVolume()
    fake = _FakeModal(adapter_volume)
    monkeypatch.setitem(sys.modules, "modal", fake)
    forged = s03_transfer.Hg9Gate("x", "3" * 64, package["verified"].report_sha256)
    with pytest.raises(PermissionError, match="HG-9"):
        s03_transfer.modal_transport_factory(forged, workspace_verifier=_radiukp)
    assert fake.calls == []
    transport = s03_transfer.modal_transport_factory(package["gate"], workspace_verifier=_radiukp)
    assert fake.calls == [("from_name", "cxr-canvases", "cxr")] and transport.workspace == "radiukp"
    receipt = s03_transfer.transfer_package(package["verified"], transport, gate=package["gate"], ledger=[].append)
    assert receipt["status"] == "UPLOADED_READ_BACK_VERIFIED" and set(adapter_volume.forces) == {False}
    assert set(adapter_volume.listings) == {("/", True)} and receipt["workspace"] == "radiukp"
    puts = list(adapter_volume.puts)
    with pytest.raises(s03_transfer.TransferRefused, match="already exists"):
        s03_transfer.transfer_package(package["verified"], transport, gate=package["gate"], ledger=[].append)
    assert adapter_volume.puts == puts


@pytest.mark.parametrize("verifier", [None, lambda modal: "radiukp-other", lambda modal: b"radiukp",
                                      lambda modal: 1 / 0])
def test_modal_adapter_refuses_an_unverified_workspace_before_any_listing(package, monkeypatch, verifier):
    adapter_volume = _AdapterVolume()
    fake = _FakeModal(adapter_volume)
    monkeypatch.setitem(sys.modules, "modal", fake)
    with pytest.raises(PermissionError, match="workspace"):
        s03_transfer.modal_transport_factory(package["gate"], workspace_verifier=verifier)
    assert fake.calls == [] and adapter_volume.listings == adapter_volume.puts == []
    adapter = s03_transfer._ModalVolumeTransport(adapter_volume, workspace="radiukp-other")
    with pytest.raises(s03_transfer.TransferRefused) as refused:
        s03_transfer.transfer_package(package["verified"], adapter, gate=package["gate"], ledger=[].append)
    assert refused.value.receipt["status"] == "REFUSED_WORKSPACE_UNVERIFIED"
    for call in (lambda: adapter.exists("a"), lambda: list(adapter.read("a")),
                 lambda: adapter.put("a", None)):
        with pytest.raises(PermissionError, match="workspace"):
            call()
    assert adapter_volume.listings == adapter_volume.puts == [] and adapter_volume.files == {}


@pytest.mark.parametrize("shape", ["dict_entries", "bytes_path", "string_type", "symlink_entry", "unsafe_path",
                                   "duplicate_path", "tuple_result", "iterator_result", "missing_error"])
def test_malformed_listing_is_an_unknown_state_and_moves_no_byte(package, monkeypatch, shape):
    later = package["verified"].objects[-1].remote
    adapter_volume = _AdapterVolume({later: b"synthetic-existing"}, shape=shape)
    monkeypatch.setitem(sys.modules, "modal", _FakeModal(adapter_volume))
    transport = s03_transfer.modal_transport_factory(package["gate"], workspace_verifier=_radiukp)
    with pytest.raises(s03_transfer.TransferRefused) as refused:
        s03_transfer.transfer_package(package["verified"], transport, gate=package["gate"], ledger=[].append)
    assert refused.value.receipt["status"] == "REFUSED_REMOTE_STATE_UNKNOWN"
    assert adapter_volume.puts == [] and adapter_volume.files == {later: b"synthetic-existing"}
    assert len(adapter_volume.listings) == 1


def test_file_at_an_ancestor_of_a_package_object_refuses_before_any_put(package, monkeypatch):
    nested = next(obj.remote for obj in package["verified"].objects if "/" in obj.remote)
    ancestor = nested.rpartition("/")[0]
    adapter_volume = _AdapterVolume({ancestor: b"synthetic-existing-file"})
    monkeypatch.setitem(sys.modules, "modal", _FakeModal(adapter_volume))
    transport = s03_transfer.modal_transport_factory(package["gate"], workspace_verifier=_radiukp)
    with pytest.raises(s03_transfer.TransferRefused) as refused:
        s03_transfer.transfer_package(package["verified"], transport, gate=package["gate"], ledger=[].append)
    assert refused.value.receipt["status"] == "REFUSED_EXISTING_REMOTE_OBJECT"
    assert adapter_volume.puts == [] and adapter_volume.files == {ancestor: b"synthetic-existing-file"}


def _upload_ready(inspection):
    root = inspection["root"]
    inspection["config"].write_text(json.dumps({"rates_snapshot": RATES, "budget": {
        "ledger": "cloud/modal_ledger.csv", "safety_factor": 1.5, "storage_reserve_usd": 10.0}}))
    ledger = root / "cloud/modal_ledger.csv"
    ledger.parent.mkdir(parents=True)
    budget.ensure_ledger(ledger, budget.MODAL_LEDGER_COLUMNS)
    staging.cloud_stage(run_id="synthetic-s03", manifest=str(inspection["package"]), destination="modal",
                        dry_run=True, out=str(inspection["target"]))
    digest = hashlib.sha256(inspection["target"].read_bytes()).hexdigest()
    return ledger, digest


def _upload(inspection, receipt, factory, **gate):
    return staging.cloud_stage(run_id="synthetic-s03", manifest=str(inspection["package"]), destination="modal",
                               upload_report=str(inspection["target"]), out=str(receipt),
                               transport_factory=factory, **gate)


def test_cli_upload_mode_transfers_the_approved_package_once(inspection, tmp_path):
    ledger, digest = _upload_ready(inspection)
    gate = _gate_file(tmp_path, digest)
    volume, made = FakeVolume(), []

    def factory(verified_gate):
        made.append(verified_gate.report_sha256)
        return volume

    receipt_path = tmp_path / "upload/receipt.json"
    result = _upload(inspection, receipt_path, factory, hg9_final=gate["final_path"],
                     hg9_final_sha256=gate["final_sha256"])
    receipt = json.loads(receipt_path.read_text())
    assert made == [digest] and result["status"] == "UPLOADED_READ_BACK_VERIFIED" and result["uploads_performed"] == 3
    assert receipt["report_sha256"] == digest and len(volume.puts) == 3 and receipt["workspace"] == "radiukp"
    attempt = json.loads((tmp_path / "upload/receipt.json.attempt.json").read_text())
    assert attempt["status"] == "ATTEMPT_STARTED_OUTCOME_PENDING" and attempt["report_sha256"] == digest
    assert sorted(path.name for path in receipt_path.parent.iterdir()) == ["receipt.json", "receipt.json.attempt.json"]
    assert len(budget.read_ledger(ledger, budget.MODAL_LEDGER_COLUMNS)) == 3
    assert str(tmp_path) not in receipt_path.read_text()
    with pytest.raises(PermissionError):
        _upload(inspection, receipt_path, factory, hg9_final=gate["final_path"], hg9_final_sha256=gate["final_sha256"])
    assert len(volume.puts) == 3 and made == [digest]


def test_cli_upload_without_gate_refuses_before_any_transport(inspection, tmp_path):
    _, digest = _upload_ready(inspection)
    made = []
    with pytest.raises(PermissionError, match="HG-9 blocks every upload"):
        _upload(inspection, tmp_path / "receipt.json", made.append)
    with pytest.raises(PermissionError, match="HG-9 blocks every upload"):
        staging.cloud_stage(run_id="synthetic-s03", manifest=str(inspection["package"]), destination="modal")
    with pytest.raises(PermissionError, match="--upload-report"):
        staging.cloud_stage(run_id="synthetic-s03", manifest=str(inspection["package"]), destination="modal",
                            dry_run=True, out=str(tmp_path / "x.json"), hg9_final="x", hg9_final_sha256=digest)
    assert made == [] and not (tmp_path / "receipt.json").exists()


def test_cli_upload_refuses_a_package_changed_after_approval(inspection, tmp_path):
    _, digest = _upload_ready(inspection)
    gate = _gate_file(tmp_path, digest)
    canvas = inspection["canvas"]
    canvas.write_bytes(canvas.read_bytes()[:-1] + b"\x01")
    made = []
    with pytest.raises(CloudPolicyError, match="differs"):
        _upload(inspection, tmp_path / "receipt.json", made.append, hg9_final=gate["final_path"],
                hg9_final_sha256=gate["final_sha256"])
    assert made == [] and not (tmp_path / "receipt.json").exists()
    assert not (tmp_path / "receipt.json.attempt.json").exists()


def test_cli_stopped_transfer_writes_its_receipt_then_refuses(inspection, tmp_path):
    _, digest = _upload_ready(inspection)
    gate = _gate_file(tmp_path, digest)
    volume = FakeVolume(fail_put_at=1)
    receipt_path = tmp_path / "receipt.json"
    with pytest.raises(CloudPolicyError, match="PARTIAL_UPLOAD_REFUSED"):
        _upload(inspection, receipt_path, lambda verified_gate: volume, hg9_final=gate["final_path"],
                hg9_final_sha256=gate["final_sha256"])
    assert json.loads(receipt_path.read_text())["status"] == "PARTIAL_UPLOAD_REFUSED"


def test_cli_gate_outside_the_authority_root_refuses_before_any_transport(inspection, tmp_path):
    _, digest = _upload_ready(inspection)
    gate = _gate_file(tmp_path, digest, root=tmp_path / "unrelated" / "requests")
    made = []
    with pytest.raises(PermissionError, match="outside the coordination authority root"):
        _upload(inspection, tmp_path / "receipt.json", made.append, hg9_final=gate["final_path"],
                hg9_final_sha256=gate["final_sha256"])
    assert made == [] and not (tmp_path / "receipt.json.attempt.json").exists()


def test_cli_production_factory_refuses_without_the_workspace_producer(inspection, tmp_path, monkeypatch):
    _, digest = _upload_ready(inspection)
    gate = _gate_file(tmp_path, digest)
    monkeypatch.delitem(sys.modules, "modal", raising=False)
    receipt_path = tmp_path / "receipt.json"
    with pytest.raises(PermissionError, match="workspace identity is unverified"):
        _upload(inspection, receipt_path, None, hg9_final=gate["final_path"], hg9_final_sha256=gate["final_sha256"])
    assert "modal" not in sys.modules and not receipt_path.exists()
    assert json.loads((tmp_path / "receipt.json.attempt.json").read_text())["report_sha256"] == digest


@pytest.mark.parametrize("problem", ["parent_is_a_file", "attempt_exists"])
def test_cli_receipt_preparation_failure_creates_no_transport(inspection, tmp_path, problem):
    _, digest = _upload_ready(inspection)
    gate = _gate_file(tmp_path, digest)
    if problem == "parent_is_a_file":
        (tmp_path / "blocked").write_text("synthetic regular file")
        receipt_path = tmp_path / "blocked" / "receipt.json"
    else:
        receipt_path = tmp_path / "receipt.json"
        (tmp_path / "receipt.json.attempt.json").write_text("synthetic earlier attempt")
    made = []
    with pytest.raises(CloudPolicyError, match="cannot be prepared"):
        _upload(inspection, receipt_path, made.append, hg9_final=gate["final_path"],
                hg9_final_sha256=gate["final_sha256"])
    assert made == [] and not receipt_path.exists()
    if problem == "attempt_exists":
        assert (tmp_path / "receipt.json.attempt.json").read_text() == "synthetic earlier attempt"


def test_cli_receipt_publication_failure_retains_attempt_and_outcome(inspection, tmp_path):
    _, digest = _upload_ready(inspection)
    gate = _gate_file(tmp_path, digest)
    receipt_path = tmp_path / "upload" / "receipt.json"
    # A concurrent writer takes the final name after the attempt was prepared: the publication must not overwrite.
    volume = FakeVolume(on_first_put=lambda: receipt_path.write_text("synthetic concurrent writer"))
    with pytest.raises(CloudPolicyError, match=r"could not be published under its final name; the complete "
                       r"fsynced outcome bytes are kept \(directory durability established\)"):
        _upload(inspection, receipt_path, lambda verified_gate: volume, hg9_final=gate["final_path"],
                hg9_final_sha256=gate["final_sha256"])
    assert len(volume.puts) == 3 and receipt_path.read_text() == "synthetic concurrent writer"
    attempt = json.loads((receipt_path.parent / "receipt.json.attempt.json").read_text())
    assert attempt["status"] == "ATTEMPT_STARTED_OUTCOME_PENDING"
    outcome, = receipt_path.parent.glob(".receipt.json.outcome-*")
    retained = json.loads(outcome.read_text())
    assert retained["status"] == "UPLOADED_READ_BACK_VERIFIED" and retained["report_sha256"] == digest
    assert len(retained["objects_read_back_verified"]) == 3 and str(tmp_path) not in outcome.read_text()


@pytest.mark.parametrize("fault", ["open", "fsync"])
def test_strict_directory_barrier_raises_on_open_or_fsync_failure(tmp_path, monkeypatch, fault):
    s03_transfer._durable_dir(tmp_path)  # the supported placement (the Linux container) establishes it

    def broken(*args, **kwargs):
        raise OSError("synthetic directory barrier fault")

    with monkeypatch.context() as patch:
        patch.setattr(s03_transfer.os, fault, broken)
        with pytest.raises(OSError, match="synthetic directory barrier fault"):
            s03_transfer._durable_dir(tmp_path)


def _failing_barrier(monkeypatch, fail_at):
    real, calls = s03_transfer._durable_dir, []

    def barrier(directory):
        calls.append(directory)
        if len(calls) == fail_at:
            raise OSError("synthetic directory fsync fault")
        real(directory)

    monkeypatch.setattr(s03_transfer, "_durable_dir", barrier)
    return calls


@pytest.mark.parametrize("fail_at", [1, 2])
def test_cli_preparation_barrier_failure_creates_no_transport(inspection, tmp_path, monkeypatch, fail_at):
    _, digest = _upload_ready(inspection)
    gate = _gate_file(tmp_path, digest)
    receipt_path = tmp_path / "upload" / "receipt.json"
    calls = _failing_barrier(monkeypatch, fail_at)  # 1: new receipt directory entry; 2: attempt record entry
    volume, made = FakeVolume(), []

    def factory(verified_gate):
        made.append(verified_gate.report_sha256)
        return volume

    with pytest.raises(CloudPolicyError, match="durability barrier cannot be prepared; nothing was uploaded"):
        _upload(inspection, receipt_path, factory, hg9_final=gate["final_path"],
                hg9_final_sha256=gate["final_sha256"])
    assert len(calls) == fail_at and made == [] and volume.lists == volume.puts == volume.reads == []
    assert not receipt_path.exists() and receipt_path.parent.is_dir()
    assert (receipt_path.parent / "receipt.json.attempt.json").exists() is (fail_at == 2)


def test_cli_publication_barrier_failure_after_link_never_claims_success(inspection, tmp_path, monkeypatch):
    _, digest = _upload_ready(inspection)
    gate = _gate_file(tmp_path, digest)
    receipt_path = tmp_path / "upload" / "receipt.json"
    calls = _failing_barrier(monkeypatch, 3)  # 3: the barrier after the no-overwrite link
    volume = FakeVolume()
    with pytest.raises(CloudPolicyError, match="was linked but its directory durability barrier failed; success "
                                               "is not claimed"):
        _upload(inspection, receipt_path, lambda verified_gate: volume, hg9_final=gate["final_path"],
                hg9_final_sha256=gate["final_sha256"])
    assert len(volume.puts) == 3 and len(calls) == 4
    outcome, = receipt_path.parent.glob(".receipt.json.outcome-*")
    assert outcome.read_bytes() == receipt_path.read_bytes()
    assert json.loads(outcome.read_text())["status"] == "UPLOADED_READ_BACK_VERIFIED"
    assert json.loads((receipt_path.parent / "receipt.json.attempt.json").read_text())["report_sha256"] == digest


@pytest.mark.parametrize("fault", ["dump", "fsync"])
def test_outcome_write_failure_is_reported_as_unknown_never_as_fsynced(tmp_path, monkeypatch, fault):
    target = tmp_path / "out" / "receipt.json"
    slot = s03_transfer.prepare_receipt(target, {"status": "ATTEMPT_STARTED_OUTCOME_PENDING"})
    receipt = {"status": "UPLOADED_READ_BACK_VERIFIED", "objects_read_back_verified": [{"remote": "a", "bytes": 1}]}

    def partial_dump(obj, handle, **kwargs):
        handle.write('{"status": "UPLOADED')
        raise OSError("synthetic no space left")

    def broken_fsync(fd):
        raise OSError("synthetic file fsync fault")

    with monkeypatch.context() as patch:
        if fault == "dump":
            patch.setattr(s03_transfer.json, "dump", partial_dump)
        else:
            patch.setattr(s03_transfer.os, "fsync", broken_fsync)
        with pytest.raises(CloudPolicyError) as refused:
            s03_transfer.publish_receipt(slot, receipt)
    message = str(refused.value)
    assert "UPLOADED_READ_BACK_VERIFIED) could not be completely written and fsynced" in message
    assert "partial, unverified outcome bytes are kept" in message and "durability are unknown" in message
    assert "complete fsynced" not in message and str(tmp_path) not in message and not target.exists()
    assert json.loads(slot.attempt.read_text())["status"] == "ATTEMPT_STARTED_OUTCOME_PENDING"
    outcome, = target.parent.glob(".receipt.json.outcome-*")
    if fault == "dump":
        assert outcome.read_text() == '{"status": "UPLOADED'
