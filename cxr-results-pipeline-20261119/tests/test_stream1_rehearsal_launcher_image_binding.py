"""Binding B1 commit 2 (PI FINAL 20261112-0918, Q17 = B): the launcher's IMAGE_ID is bound to the observed S04
attempt 3 image and every other value refuses. WORKER_SDK_IDENTITY stayed OPEN until Step E (PI FINAL 20261117-1056)
bound it to the measured "1.6.1".
Pure checks: no SDK, network, clock, credential, ledger or state folder."""
from __future__ import annotations

import inspect

import pytest

from cxr_audit.cloud import rehearsal_release as rel
from cxr_audit.cloud import rehearsal_terms as terms
from cxr_rehearsal_launcher import launcher

BOUND = "im-c6kqIE0ok3hq8vPhGdnC4B"   # report.json line 8, S04-train-qualify-20261020T151228Z (d0498b82...511a)


def refused(reason, function, *args):
    with pytest.raises(terms.RehearsalRefusal) as caught:
        function(*args)
    assert caught.value.reason == reason, caught.value


def test_the_image_identity_is_bound_to_the_s04_attempt3_image():
    assert launcher.IMAGE_ID == BOUND
    assert launcher.DEFAULT_BINDINGS.image_id == BOUND
    assert rel.IMAGE_ID == BOUND
    launcher.check_image_id(BOUND)


@pytest.mark.parametrize("value", [
    "im-0000000000000000000000",
    BOUND.lower(),
    BOUND + " ",
    " " + BOUND,
    BOUND[:-1],
    BOUND + "x",
    "im-c6kqIE0ok3hq8vPhGdnC4C",
])
def test_a_different_image_identity_refuses(value):
    refused("image_mismatch", launcher.check_image_id, value)


@pytest.mark.parametrize("value", [None, BOUND.encode("ascii"), 0, ""])
def test_a_missing_or_non_string_image_identity_refuses(value):
    reason = "image_mismatch" if value == "" else "image_unbound"
    refused(reason, launcher.check_image_id, value)


def test_admission_uses_the_bound_image_check():
    source = inspect.getsource(launcher)
    assert source.count("check_image_id(bindings.image_id)") == 1
    assert source.count('"image_unbound"') == 1
    assert source.count('"worker_sdk_unbound"') == 1


def test_the_worker_sdk_identity_is_bound_to_the_measured_version():
    """Step E: the value m1host5's measuring fit recorded in the worker, in P's version grammar."""
    assert launcher.WORKER_SDK_IDENTITY == "1.6.1"
    assert launcher.DEFAULT_BINDINGS.worker_sdk_identity == "1.6.1"
    assert launcher.frame.worker_sdk_version_ok(launcher.WORKER_SDK_IDENTITY)
