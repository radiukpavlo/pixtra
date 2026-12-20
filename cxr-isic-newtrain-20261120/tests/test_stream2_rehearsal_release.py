"""Rehearsal release tuple and M-5 input consistency (increment I-a): pure checks of generated records only.
Nothing here reads a clock, the environment, a credential, a ledger or any real review; a pass is consistency, never
an operational grant."""
from __future__ import annotations

import dataclasses
import importlib
import inspect
import os
import sys

import pytest

import cxr_audit.cloud
from cxr_audit.cloud import rehearsal_release as rel
from cxr_audit.cloud import rehearsal_terms as terms

RUN = "reh-20261026-a"
L1 = "2026-10-26T12:00:00Z"
H = "0123456789abcdef" * 4


def _hex(n: int) -> str:
    return f"{n:064x}"


def release_doc(**over):
    doc = {"schema": rel.RELEASE_SCHEMA, "run_id": RUN, "fits": ["convnext_tiny", "resnet50"],
           "commit": "a" * 40, "tree": "b" * 40, "source_manifest_sha256": H, "image_id": rel.IMAGE_ID,
           "terms": {"sha256": _hex(1), "schema": terms.TERMS_SCHEMA_V2},
           "runtime": {"image": "sha256:" + _hex(2), "lock_sha256": _hex(3), "recipe_sha256": _hex(4)},
           "collector": {"identity_sha256": _hex(5), "storage_sha256": _hex(6)},
           "scope": {"purpose": terms.REHEARSAL_PURPOSE, "usd_ceiling": "5.00", "fit_usd_cap": "2.50"},
           "author_vendor": "anthropic"}
    doc.update(over)
    return doc


MANIFEST = {"schema": rel.SOURCE_MANIFEST_SCHEMA, "entries": [
    {"path": "src/cxr_audit/__init__.py", "sha256": _hex(7), "bytes": 120},
    {"path": "src/cxr_audit/cloud/rehearsal_frame.py", "sha256": _hex(8), "bytes": 9000},
    {"path": "src/cxr_audit/cloud/rehearsal_terms.py", "sha256": _hex(9), "bytes": 30000}]}


class Bundle:
    """A consistent generated set of M-5 inputs for one fit; ``build`` re-derives every digest after overrides."""

    def __init__(self, *, fit="convnext_tiny", manifest=None, release=None, integrator=None, vendor=None,
                 operational=None, credit=None, expected_release=None, expected_manifest_sha=None):
        self.fit = fit
        self.manifest_raw = rel.record_bytes(manifest or MANIFEST)
        rdoc = release_doc(source_manifest_sha256=terms.sha256_hex(self.manifest_raw))
        rdoc.update(release or {})
        self.release_raw = rel.record_bytes(rdoc)
        rsha = terms.sha256_hex(self.release_raw)
        review = {"schema": rel.REVIEW_SCHEMA, "scope": rel.OPERATIONAL_SCOPE, "release_sha256": rsha,
                  "run_id": RUN, "fits": ["convnext_tiny", "resnet50"]}
        idoc = {**review, "role": "integrator_operational_acceptance", "verdict": "ACCEPT", "vendor": "openai",
                "reviewed_utc": "2026-10-26T10:00:00Z", **(integrator or {})}
        vdoc = {**review, "role": "other_vendor_operational_approval", "verdict": "APPROVE", "vendor": "openai",
                "reviewed_utc": "2026-10-26T10:30:00Z", **(vendor or {})}
        self.integrator_raw, self.vendor_raw = rel.record_bytes(idoc), rel.record_bytes(vdoc)
        odoc = {"schema": rel.OPERATIONAL_MANIFEST_SCHEMA, "release_sha256": rsha,
                "reviews": {"integrator": terms.sha256_hex(self.integrator_raw),
                            "other_vendor": terms.sha256_hex(self.vendor_raw)}, **(operational or {})}
        self.operational_raw = rel.record_bytes(odoc)
        cdoc = {"schema": rel.CREDIT_SCHEMA, "run_id": RUN, "fit": fit,
                "operational_manifest_sha256": terms.sha256_hex(self.operational_raw),
                "pi_authority_sha256": terms.PI_M4_AUTHORITY_SHA256, "observed_utc": "2026-10-26T11:00:00Z",
                "credits_usd": "31.25", "rate_usd_per_s": "0.00062978", **(credit or {})}
        self.credit_raw = rel.record_bytes(cdoc)
        expected_doc = expected_release if expected_release is not None else rdoc
        self.expected = rel.expected_pins(expected_doc, expected_manifest_sha or terms.sha256_hex(self.operational_raw))

    def kwargs(self, **over):
        args = {"expected": self.expected, "fit": self.fit, "l1_utc": L1, "release": self.release_raw,
                "source_manifest": self.manifest_raw, "integrator_review": self.integrator_raw,
                "other_vendor_review": self.vendor_raw, "operational_manifest": self.operational_raw,
                "credit_entry": self.credit_raw}
        args.update(over)
        return args

    def check(self, **over):
        return rel.check_release(**self.kwargs(**over))


def refused(reason, function, *args, **kwargs):
    with pytest.raises(terms.RehearsalRefusal) as caught:
        function(*args, **kwargs)
    assert caught.value.reason == reason, caught.value
    return caught.value


# ---- the consistent bundle, and what a pass is not ----

@pytest.mark.parametrize("fit", terms.FITS)
def test_a_consistent_bundle_is_consistent_and_nonoperational(fit):
    b = Bundle(fit=fit)
    result = b.check()
    assert result.status == rel.NONOPERATIONAL == "CONSISTENT_NONOPERATIONAL"
    assert (result.run_id, result.fit) == (RUN, fit)
    assert result.release_sha256 == terms.sha256_hex(b.release_raw)
    assert result.operational_manifest_sha256 == terms.sha256_hex(b.operational_raw)
    assert dict(result.reviews) == {"integrator": terms.sha256_hex(b.integrator_raw),
                                    "other_vendor": terms.sha256_hex(b.vendor_raw)}
    assert result.credit_sha256 == terms.sha256_hex(b.credit_raw)
    assert result.rate == terms.rate_entry("0.00062978", "2026-10-26")
    assert result.record()["status"] == rel.NONOPERATIONAL


def test_no_caller_settable_trust_exists():
    names = {f.name for f in dataclasses.fields(rel.ReleaseCheck)}
    assert not names & {"status", "trusted", "approved", "operational", "authorized", "granted"}
    assert set(inspect.signature(rel.check_release).parameters) == {
        "expected", "fit", "l1_utc", "release", "source_manifest", "integrator_review", "other_vendor_review",
        "operational_manifest", "credit_entry"}
    result = Bundle().check()
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.status = "APPROVED"                                    # type: ignore[misc]
    assert dataclasses.replace(result, fit="resnet50").status == rel.NONOPERATIONAL
    assert not hasattr(rel, "admit") and not hasattr(rel, "grant")


# ---- the expected-pin boundary ----

def test_no_expected_pins_means_nothing_is_checked():
    b = Bundle()
    refused("expected_authority_unavailable", b.check, expected=None)
    refused("expected_authority_unavailable", b.check, expected=dict(b.expected.release))


def test_hand_built_expected_pins_are_rechecked():
    b = Bundle()
    bad = rel.ExpectedPins({**b.expected.release, "commit": "x"}, b.expected.operational_manifest_sha256)
    refused("expected_authority_invalid", b.check, expected=bad)
    refused("expected_authority_invalid", rel.expected_pins, release_doc(), "f" * 63)


def test_the_operational_adapters_are_unavailable_by_default():
    refused("authority_unavailable", rel.resolve_expected, rel.OperationalAdapters())
    refused("authority_unavailable", rel.resolve_expected, None)

    def boom():
        raise RuntimeError("secret text")
    error = refused("boundary_failed", rel.resolve_expected, rel.OperationalAdapters(expected_pins=boom))
    assert "secret" not in str(error)
    refused("boundary_invalid", rel.resolve_expected, rel.OperationalAdapters(expected_pins=dict))
    pins = Bundle().expected
    assert rel.resolve_expected(rel.OperationalAdapters(expected_pins=lambda: pins)) is pins


# ---- strict JSON and exact types ----

@pytest.mark.parametrize("raw", [
    b'{"schema":"x","schema":"y"}\n',                                 # duplicate key
    b'{"a":1.5}\n',                                                   # float
    b'{"a":NaN}\n',                                                   # NaN
    b'{ "a": 1 }\n',                                                  # not canonical
    b'{"a":1}',                                                       # no trailing LF
    b"",                                                              # empty
])
def test_malformed_release_json_refuses(raw):
    refused("release_invalid", Bundle().check, release=raw)


@pytest.mark.parametrize("field", sorted(rel.RELEASE_FIELDS))
def test_a_missing_or_extra_release_field_refuses(field):
    doc = release_doc()
    del doc[field]
    refused("release_invalid", Bundle().check, release=rel.record_bytes(doc))
    refused("release_invalid", Bundle().check, release=rel.record_bytes({**release_doc(), "extra": 1}))


@pytest.mark.parametrize(("key", "value", "reason"), [
    ("commit", "c" * 40, "release_mismatch"),
    ("tree", "d" * 40, "release_mismatch"),
    ("terms", {"sha256": _hex(11), "schema": terms.TERMS_SCHEMA_V2}, "release_mismatch"),
    ("runtime", {"image": "sha256:" + _hex(12), "lock_sha256": _hex(3), "recipe_sha256": _hex(4)},
     "release_mismatch"),
    ("collector", {"identity_sha256": _hex(13), "storage_sha256": _hex(6)}, "release_mismatch"),
    ("author_vendor", "google", "release_mismatch"),
    ("run_id", "reh-other", "release_mismatch"),
    ("image_id", "im-0000000000000000000000", "image_id_mismatch"),
    ("fits", ["resnet50", "convnext_tiny"], "fit_order_invalid"),
    ("fits", ["convnext_tiny", "resnet50", "resnet50"], "fit_order_invalid"),
    ("fits", ["convnext_tiny"], "fit_order_invalid"),
    ("terms", {"sha256": _hex(1), "schema": terms.TERMS_SCHEMA}, "release_invalid"),
    ("runtime", {"image": _hex(2), "lock_sha256": _hex(3), "recipe_sha256": _hex(4)}, "release_invalid"),
    ("scope", {"purpose": "W1", "usd_ceiling": "5.00", "fit_usd_cap": "2.50"}, "release_invalid"),
    ("scope", {"purpose": terms.REHEARSAL_PURPOSE, "usd_ceiling": "6.00", "fit_usd_cap": "2.50"},
     "release_invalid"),
    ("scope", {"purpose": terms.REHEARSAL_PURPOSE, "usd_ceiling": "5.00", "fit_usd_cap": "1e1"}, "release_invalid"),
    ("scope", {"purpose": terms.REHEARSAL_PURPOSE, "usd_ceiling": 5, "fit_usd_cap": "2.50"}, "release_invalid"),
    ("scope", {"purpose": terms.REHEARSAL_PURPOSE, "usd_ceiling": "5.0", "fit_usd_cap": "2.50"},
     "release_mismatch"),
    ("commit", True, "release_invalid"),
    ("author_vendor", "Anthropic", "release_invalid"),
])
def test_a_substituted_release_value_refuses(key, value, reason):
    b = Bundle()
    doc = release_doc(source_manifest_sha256=terms.sha256_hex(b.manifest_raw), **{key: value})
    refused(reason, b.check, release=rel.record_bytes(doc))


def test_the_literal_image_check_is_a_string_comparison():
    rel.check_image_id(rel.IMAGE_ID)
    for value in (None, rel.IMAGE_ID + " ", rel.IMAGE_ID.lower(), b"im-c6kqIE0ok3hq8vPhGdnC4B"):
        refused("image_id_mismatch", rel.check_image_id, value)


# ---- the source manifest, as text ----

@pytest.mark.parametrize("path", [
    "/src/cxr_audit/x.py", "src/cxr_audit/../x.py", "src/cxr_audit/./x.py", "src\\cxr_audit\\x.py",
    "__PIXTRA_DRIVE_ROOT_82179DA17054__/src/cxr_audit/x.py", "src/cxr_audit/.env", "src/cxr_audit/cloud/", "src/cxr_audit/data.csv",
    "configs/v4/cloud.yaml", "src/cxr_audit/__pycache__/x.py", "src/cxr_audit/cloud/token_store.py",
    "src/cxr_audit/secrets.py", "src/cxr_audit/credentials.py", "", "src//cxr_audit/x.py", "src/cxr_audit",
    "src/cxr_audit/.hidden.py", "src/other/x.py", "src/cxr_audit/x.py\n", 7,
])
def test_an_unsafe_manifest_path_refuses(path):
    refused("manifest_path_unsafe", rel.check_manifest_path, path)


def test_reviewed_package_paths_pass_without_being_read():
    for path in ("src/cxr_audit/__init__.py", "src/cxr_audit/cloud/rehearsal_release.py",
                 "src/cxr_audit/cloud/rehearsal_frame.py", "src/cxr_audit/does_not_exist_anywhere.py"):
        rel.check_manifest_path(path)


def _manifest(entries):
    return rel.record_bytes({"schema": rel.SOURCE_MANIFEST_SCHEMA, "entries": entries})


@pytest.mark.parametrize(("entries", "reason"), [
    ([], "manifest_invalid"),
    ([MANIFEST["entries"][0], MANIFEST["entries"][0]], "manifest_duplicate"),
    ([MANIFEST["entries"][1], MANIFEST["entries"][0]], "manifest_invalid"),
    ([{**MANIFEST["entries"][0], "bytes": True}], "manifest_invalid"),
    ([{**MANIFEST["entries"][0], "bytes": 0}], "manifest_invalid"),
    ([{**MANIFEST["entries"][0], "sha256": "F" * 64}], "manifest_invalid"),
    ([{**MANIFEST["entries"][0], "mode": "0644"}], "manifest_invalid"),
    ([{**MANIFEST["entries"][0], "path": "src/cxr_audit/cloud"}], "manifest_path_unsafe"),
])
def test_a_malformed_source_manifest_refuses(entries, reason):
    refused(reason, rel.check_source_manifest, _manifest(entries))


def test_a_source_manifest_the_release_does_not_name_refuses():
    b = Bundle()
    other = _manifest(MANIFEST["entries"][:2])
    refused("manifest_mismatch", b.check, source_manifest=other)


# ---- the two operational reviews ----

@pytest.mark.parametrize(("slot", "over", "reason"), [
    ("integrator", {"scope": "component_source"}, "review_not_operational"),
    ("vendor", {"scope": "component_source"}, "review_not_operational"),
    ("vendor", {"verdict": "REQUEST_CHANGES"}, "review_not_approved"),
    ("integrator", {"verdict": "APPROVE"}, "review_not_approved"),
    ("integrator", {"release_sha256": _hex(99)}, "review_mismatch"),
    ("vendor", {"run_id": "reh-other"}, "review_mismatch"),
    ("vendor", {"fits": ["resnet50", "convnext_tiny"]}, "review_mismatch"),
    ("vendor", {"vendor": "anthropic"}, "review_not_other_vendor"),
    ("vendor", {"vendor": "Open AI"}, "review_invalid"),
    ("integrator", {"reviewed_utc": "2026-10-26T12:00:01Z"}, "review_future"),
    ("integrator", {"reviewed_utc": "2026-10-26 10:00:00"}, "review_invalid"),
    ("integrator", {"role": "other_vendor_operational_approval", "verdict": "APPROVE"}, "review_role_invalid"),
])
def test_a_wrong_review_refuses(slot, over, reason):
    b = Bundle(**{slot: over})
    refused(reason, b.check)


def test_swapped_or_doubled_reviews_refuse():
    b = Bundle()
    refused("review_role_invalid", b.check, integrator_review=b.vendor_raw, other_vendor_review=b.integrator_raw)
    refused("review_role_invalid", b.check, other_vendor_review=b.integrator_raw)


def test_a_component_approval_is_never_an_operational_review():
    b = Bundle(vendor={"scope": "component_source", "verdict": "APPROVE"})
    error = refused("review_not_operational", b.check)
    assert "APPROVE" not in str(error)


# ---- the operational manifest ----

@pytest.mark.parametrize(("over", "reason"), [
    ({"release_sha256": _hex(98)}, "operational_manifest_mismatch"),
    ({"reviews": {"integrator": _hex(1), "other_vendor": _hex(2)}}, "operational_manifest_mismatch"),
    ({"schema": "cxr_audit.rehearsal_operational_manifest/2"}, "operational_manifest_invalid"),
    ({"extra": True}, "operational_manifest_invalid"),
])
def test_a_wrong_operational_manifest_refuses(over, reason):
    b = Bundle(operational=over)
    refused(reason, b.check)


def test_an_operational_manifest_with_swapped_or_extra_reviews_refuses():
    b = Bundle()
    isha, vsha = terms.sha256_hex(b.integrator_raw), terms.sha256_hex(b.vendor_raw)
    for reviews in ({"integrator": vsha, "other_vendor": isha}, {"integrator": isha, "other_vendor": vsha, "x": isha}):
        raw = rel.record_bytes({"schema": rel.OPERATIONAL_MANIFEST_SCHEMA,
                                "release_sha256": terms.sha256_hex(b.release_raw), "reviews": reviews})
        refused("operational_manifest_mismatch", b.check, operational_manifest=raw)


def test_an_operational_manifest_that_is_not_the_expected_one_refuses():
    b = Bundle(expected_manifest_sha=_hex(77))
    refused("operational_manifest_mismatch", b.check)


# ---- the PI credit and rate entry, and freshness from supplied times ----

@pytest.mark.parametrize(("over", "reason"), [
    ({"fit": "resnet50"}, "credit_entry_mismatch"),
    ({"run_id": "reh-other"}, "credit_entry_mismatch"),
    ({"operational_manifest_sha256": _hex(5)}, "credit_entry_mismatch"),
    ({"pi_authority_sha256": _hex(6)}, "credit_entry_mismatch"),
    ({"credits_usd": "-1"}, "credit_entry_invalid"),
    ({"credits_usd": 31}, "credit_entry_invalid"),
    ({"credits_usd": "Infinity"}, "credit_entry_invalid"),
    ({"rate_usd_per_s": "0"}, "credit_entry_invalid"),
    ({"rate_usd_per_s": "6.2978e-4"}, "credit_entry_invalid"),
    ({"observed_utc": "2026-10-26T11:00:00+00:00"}, "credit_entry_invalid"),
    ({"observed_utc": "2026-10-26T10:30:00Z"}, "credit_entry_before_review"),       # equal to a review time
    ({"observed_utc": "2026-10-26T10:15:00Z"}, "credit_entry_before_review"),
    ({"observed_utc": "2026-10-26T12:00:01Z"}, "credit_entry_future"),
    ({"extra": "x"}, "credit_entry_invalid"),
])
def test_a_wrong_credit_entry_refuses(over, reason):
    refused(reason, Bundle(credit=over).check)


def test_a_float_credit_refuses_at_parse():
    b = Bundle()
    raw = b.credit_raw.replace(b'"credits_usd":"31.25"', b'"credits_usd":31.25')
    refused("credit_entry_invalid", b.check, credit_entry=raw)


def test_the_two_hour_boundary_is_inclusive():
    reviews = {"integrator": {"reviewed_utc": "2026-10-26T09:00:00Z"},
               "vendor": {"reviewed_utc": "2026-10-26T09:30:00Z"}}
    assert Bundle(credit={"observed_utc": "2026-10-26T10:00:00Z"}, **reviews).check().status == rel.NONOPERATIONAL
    refused("credit_entry_stale", Bundle(credit={"observed_utc": "2026-10-26T09:59:59Z"}, **reviews).check)
    assert Bundle(credit={"observed_utc": L1}).check().status == rel.NONOPERATIONAL       # at L1, not future


def test_a_foreign_fit_or_bad_l1_time_refuses():
    b = Bundle()
    refused("fit_invalid", b.check, fit="vit_b16")
    refused("credit_entry_mismatch", b.check, fit="resnet50")
    refused("release_invalid", b.check, l1_utc="2026-10-26T12:00:00")
    refused("release_invalid", b.check, l1_utc=1793000000)


def test_the_second_fit_needs_its_own_entry():
    first = Bundle(fit="convnext_tiny")
    refused("credit_entry_mismatch", first.check, fit="resnet50")
    assert Bundle(fit="resnet50").check().fit == "resnet50"


# ---- purity ----

def test_importing_the_module_loads_no_heavy_or_cloud_module_and_writes_nothing(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    importlib.import_module("cxr_audit.cloud.rehearsal_release")
    monkeypatch.setattr(cxr_audit.cloud, "rehearsal_release", cxr_audit.cloud.rehearsal_release, raising=False)
    monkeypatch.delitem(sys.modules, "cxr_audit.cloud.rehearsal_release")
    before = set(sys.modules)
    importlib.import_module("cxr_audit.cloud.rehearsal_release")
    loaded = set(sys.modules) - before
    assert loaded == {"cxr_audit.cloud.rehearsal_release"}
    assert os.listdir(tmp_path) == []


def test_the_module_reads_no_clock_environment_or_file():
    source = inspect.getsource(rel)
    for forbidden in ("os.environ", "getenv", "time.time", "datetime.now", "utcnow", "open(", "Path(", "import os",
                      "import modal", "subprocess"):
        assert forbidden not in source, forbidden
