"""S02 must consume a stable, published S01 candidate and preserve failed evidence."""
import pytest
import test_stream1_padchest_canvas as fixtures

from cxr_audit.data import padchest_canvas as cache
from cxr_audit.data.padchest_gr import BindingError
from cxr_audit.provenance.hashing import sha256_file


@pytest.mark.parametrize("suffix", [".pending", ".partial"])
@pytest.mark.parametrize("alias", [False, True])
def test_unpublished_source_refuses_before_manifest_read(tmp_path, monkeypatch, suffix, alias):
    args, _, _ = fixtures.fixture(tmp_path, 2)
    source = args["source_manifest"].parent
    unfinished = source.with_name(source.name + suffix)
    source.rename(unfinished)
    access = unfinished
    if alias:
        access = tmp_path / "ordinary-looking-alias"
        access.symlink_to(unfinished, target_is_directory=True)
    args["source_manifest"] = access / args["source_manifest"].name
    before = sha256_file(args["source_manifest"])

    def forbidden(*args):
        pytest.fail("unpublished S01 source was opened")

    monkeypatch.setattr(cache, "_records", forbidden)
    with pytest.raises(BindingError, match="S02 source is an unpublished"):
        cache.build_padchest_cache(**args)
    assert sha256_file(args["source_manifest"]) == before
    assert not args["out"].exists()


@pytest.mark.parametrize("target", ["manifest", "ledger"])
@pytest.mark.parametrize("mutation", ["replace", "delete"])
@pytest.mark.parametrize("moment", ["read", "render", "resume"])
def test_source_drift_refuses_without_replacing_cache_report(tmp_path, monkeypatch, target, mutation, moment):
    args, _, _ = fixtures.fixture(tmp_path, 2)
    report_path = args["out"] / "manifest.json"
    old_report = None
    if moment == "resume":
        cache.build_padchest_cache(**args, shard_size=1, max_shards=1)
        old_report = report_path.read_bytes()
    path = args["source_manifest"] if target == "manifest" else args["source_manifest"].parent / cache.NORMALIZED
    original_bytes = path.read_bytes()
    changed = False

    def mutate():
        nonlocal changed
        if changed:
            return
        changed = True
        if mutation == "replace":
            path.write_bytes(original_bytes + b"\n")
        else:
            path.unlink()

    name = {"read": "_records", "render": "_render", "resume": "_write_unit"}[moment]
    original = getattr(cache, name)

    def alter(*a, **kw):
        result = original(*a, **kw)
        mutate()
        return result

    monkeypatch.setattr(cache, name, alter)
    with pytest.raises(BindingError, match="S02 source changed") as error:
        cache.build_padchest_cache(**args, shard_size=1)
    assert "private-synthetic" not in str(error.value) and str(path) not in str(error.value)
    assert changed
    if mutation == "replace":
        assert path.read_bytes() == original_bytes + b"\n"
    else:
        assert not path.exists()
    if old_report is None:
        assert not report_path.exists()
    else:
        assert report_path.read_bytes() == old_report
    if moment == "read":
        assert not args["out"].exists()
    else:
        assert list(args["out"].glob("shard-*/receipt.json"))
