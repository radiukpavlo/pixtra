"""Generated journal controls for the 1653/1714/1729 successor rulings.

Every provider record, checked input, charge and clock here is generated. Observation
never confers authority; no real provider, study data or model is accessed.
"""
from __future__ import annotations

import json
import os
from dataclasses import replace

import pytest
from stream2_rehearsal_fixtures import (
    APP_ID,
    APP_NAME,
    FIT,
    RUN,
    T0_S,
    WEIGHTS,
    Fit,
    at,
    frame_reads,
    generated,
    good_refusal_frame,
    good_weight_frame,
)

from cxr_audit.cloud import rehearsal_authority as authority
from cxr_audit.cloud import rehearsal_frame as frame
from cxr_audit.cloud import rehearsal_journal as journal
from cxr_audit.cloud import rehearsal_store as store
from cxr_audit.cloud import rehearsal_terms as terms

FILES = journal.FILES


def refuses(reason):
    return pytest.raises(terms.RehearsalRefusal, match=f"^{reason}:")


def change(subject, name, /, **fields):
    """Corrupt generated evidence only, never a production repair."""
    doc = json.loads(subject.raw(name))
    doc.update(fields)
    (subject.journal / name).write_bytes(terms.canonical_bytes(doc, newline=True))
    return doc


def plant(subject, name, raw):
    """A file the exclusive writer would refuse to name (a dot-file or a staging name), created exclusively."""
    with open(subject.journal / name, "xb") as handle:
        handle.write(raw)


def validated(fit, received=None):
    fit.at_j2()
    raw, _ = fit.receive(received)
    return fit.validate(raw)


def test_complete_generated_path_binds_outputs_and_verifies_closure(tmp_path):
    fit = Fit(tmp_path)
    fit.closed()
    result = fit.authorize()
    assert all(result.granted(name) for name in authority.GRANTS)
    assert result.outcome == "completed" and result.identity_source == "J2"
    assert result.validation["weights_sha256"] == terms.sha256_hex(WEIGHTS)
    assert (fit.journal / "outputs" / frame.output_names(FIT)[0]).read_bytes() == WEIGHTS
    assert FILES["J12"] in result.grants["closed"].evidence
    assert result.snapshot[FILES["J0"]] == fit.sha(FILES["J0"])
    state = fit.scan()
    assert state.j8_placed and not state.gap
    assert not hasattr(state, "closed") and not hasattr(state, "safety_identity")


def test_j3_records_observation_and_j3v_binds_the_exact_saved_bytes(tmp_path):
    fit = Fit(tmp_path)
    fit.at_j2()
    raw, doc = fit.receive()
    assert set(doc) == journal.J3_FIELDS
    assert doc["j2_sha256"] == fit.sha(FILES["J2"])
    assert doc["disposition"] == "received" and "weights_sha256" not in raw.decode()
    assert fit.scan().last == "J3" and not (fit.journal / FILES["J3V"]).exists()
    with refuses("journal_gap"):
        fit.validate(raw + b" ")
    _, _, validation = fit.validate(raw)
    assert validation["j3_sha256"] == terms.sha256_hex(raw)
    with refuses("journal_gap"):
        fit.validate(raw)
    with refuses("journal_gap"):
        fit.receive()


@pytest.mark.parametrize(("received", "disposition", "outcome"), [
    (bytearray(b"generated"), "not_bytes", "payload_refused"),
    (b"XXXXXXXX" + good_weight_frame()[8:], "received", "payload_refused"),
    (good_refusal_frame("startup"), "received", "refused_in_container"),
])
def test_non_weight_branches_preserve_observations_without_outputs(tmp_path, received, disposition, outcome):
    fit = Fit(tmp_path)
    fit.at_j2()
    raw, doc = fit.receive(received)
    assert doc["disposition"] == disposition
    if disposition == "received":
        verified, validation_raw, _ = fit.validate(raw)
        with refuses("outputs_invalid"):
            fit.publish(verified, validation_raw)
    fit.outcome(outcome)
    assert fit.authorize().granted("outcome")
    assert not (fit.journal / "outputs").exists()


def test_over_cap_frame_is_retained_and_never_parsed(tmp_path):
    fit = Fit(tmp_path)
    fit.at_j2()
    received = b"x" * (fit.ctx.lifecycle.f_cap + 1)
    raw, doc = fit.receive(received)
    assert doc["disposition"] == "over_cap"
    assert (fit.journal / "refused/frame.bin").read_bytes() == received
    with refuses("journal_gap"):
        fit.validate(raw)
    fit.outcome("payload_refused")
    assert fit.authorize().granted("outcome")


@pytest.mark.parametrize("outcome", ["startup_timeout", "execution_timeout", "deadline_exit"])
def test_no_result_branch_closes_without_result_records(tmp_path, outcome):
    fit = Fit(tmp_path)
    fit.at_j2(j1=False)
    fit.stream(text="generated complete stream with no markers\n")
    fit.outcome(outcome)
    fit.stop()
    fit.account(entries=[], delivering=None)
    fit.retain()
    fit.cost(items={"compute": "0"})
    fit.close()
    assert fit.authorize().granted("closed")
    assert not any((fit.journal / FILES[key]).exists() for key in ("J3", "J3V", "J5"))


def test_existing_contradiction_outcome_is_kept_and_cannot_be_replaced(tmp_path):
    fit = Fit(tmp_path)
    fit.at_j2()
    fit.outcome("provider_terms_contradicted")
    original = fit.raw(FILES["J6"])
    with refuses("journal_outcome_exists"):
        fit.outcome("deadline_exit")
    assert fit.raw(FILES["J6"]) == original
    assert fit.authorize().granted("outcome") and not fit.authorize().granted("closed")


@pytest.mark.parametrize("kind", ["not_bytes", "over_cap", "invalid", "refusal", "weights"])
def test_recovery_label_does_not_imply_weight_publication(tmp_path, kind):
    fit = Fit(tmp_path)
    fit.at_j2()
    received = {"not_bytes": bytearray(b"generated"), "invalid": b"bad frame",
                "refusal": good_refusal_frame(), "weights": good_weight_frame()}.get(kind)
    if kind == "over_cap":
        received = b"x" * (fit.ctx.lifecycle.f_cap + 1)
    raw, doc = fit.receive(received)
    if doc["disposition"] == "received":
        fit.validate(raw)
    assert journal.recovery_outcome(fit.scan()) == "client_lost_during_publication"
    fit.outcome("client_lost_during_publication", "recovery")
    proof = authority.write_publication_state(fit.paths, **fit.kw())
    assert set(proof["outputs"].values()) == {"absent"}
    result = fit.authorize()
    assert result.granted("outcome")
    if kind != "weights":
        assert result.validation is None or result.validation["kind"] == "refusal"


@pytest.mark.parametrize("field", ["header_sha256", "weights_sha256"])
def test_well_formed_forged_j3v_metadata_is_rederived(tmp_path, field):
    fit = Fit(tmp_path)
    verified, raw, doc = validated(fit)
    change(fit, FILES["J3V"], frame={**doc["frame"], field: "0" * 64})
    result = fit.authorize()
    assert FILES["J3V"] in result.state.survivors                    # N-3: an unverifiable receipt is a gap
    assert result.grants["publication"].reason == "journal_gap"
    with refuses("journal_gap"):
        fit.publish(verified, raw)


def test_changed_output_breaks_binding_without_cleanup(tmp_path):
    fit = Fit(tmp_path)
    fit.live()
    path = fit.journal / "outputs" / frame.output_names(FIT)[0]
    changed = b"G" + path.read_bytes()[1:]
    path.write_bytes(changed)
    assert not fit.authorize().granted("outcome")
    assert path.read_bytes() == changed


@pytest.mark.parametrize("name", ["stray.json", ".unknown", ".unknown.1.0123456789abcdef.part",
                                 ".00_submit_intent.json.1.ab.part"])
def test_unknown_names_are_preserved_survivors_and_withhold_writers(tmp_path, name):
    fit = Fit(tmp_path)
    fit.at_j2()
    plant(fit, name, b"generated unknown evidence")
    assert name in fit.scan().survivors and journal.recovery_outcome(fit.scan()) is None
    with refuses("journal_gap"):
        fit.receive()
    with refuses("journal_gap"):
        fit.outcome("client_lost_after_app_id", "recovery")
    assert fit.raw(name) == b"generated unknown evidence"


def test_unresolved_recognized_partial_prevents_verified_closure(tmp_path):
    fit = Fit(tmp_path)
    fit.closed()
    name = f".{FILES['J12']}.7.0123456789abcdef.part"
    plant(fit, name, b"generated interrupted staging")
    assert fit.scan().partials == (name,)
    assert not fit.authorize().granted("closed")
    assert fit.raw(name) == b"generated interrupted staging"


def test_gap_permits_independently_validated_safety_stop_and_accounting(tmp_path):
    fit = Fit(tmp_path)
    fit.at_j2()
    fit.stream(text="generated complete empty stream\n")
    fit.put("stray.json", b"generated survivor")
    fit.stop(branch="safety")
    fit.account(entries=[], delivering=None)
    result = fit.authorize()
    assert result.state.gap and result.granted("identity")
    assert result.granted("stopped") and result.granted("accounted")
    assert not result.granted("publication") and not result.granted("closed")
    assert fit.raw("stray.json") == b"generated survivor"


def test_missing_late_boundaries_do_not_withhold_earlier_safety_authority(tmp_path):
    fit = Fit(tmp_path)
    fit.at_j2()
    fit.put("stray.json", b"generated survivor")
    fit.stop(branch="safety")
    fit.readers = replace(fit.readers, inventory=None, retention=None, billing=None)
    fit.inputs = replace(fit.inputs, cost=None, run_money=None, reconciled_row=None)
    result = fit.authorize()
    assert result.granted("identity") and result.granted("stopped")
    assert not result.granted("accounted") and not result.granted("closed")


def test_present_malformed_process_record_is_a_gap_not_a_safety_veto(tmp_path):
    fit = Fit(tmp_path)
    fit.at_j2()
    fit.put("stray.json", b"generated survivor")
    fit.stop(branch="safety")
    original = change(fit, FILES["J1"], pid=True)
    result = fit.authorize()
    assert FILES["J1"] in result.state.survivors and not result.granted("publication")
    assert result.granted("identity") and result.granted("stopped")
    assert json.loads(fit.raw(FILES["J1"])) == original


@pytest.mark.parametrize("key", ["J0", "J1", "J2", "J8", "J9", "J10", "J11", "J12"])
@pytest.mark.parametrize("corruption", ["truncated", "schema", "run_id", "fit", "extra"])
def test_each_authoritative_record_rejects_malformed_or_foreign_content(tmp_path, key, corruption):
    fit = Fit(tmp_path)
    fit.closed()
    name = FILES[key]
    if corruption == "truncated":
        (fit.journal / name).write_bytes(fit.raw(name)[:-3])
    else:
        values = {"schema": "generated.unknown/99", "run_id": "reh-other", "fit": "resnet50", "extra": True}
        change(fit, name, **{corruption: values[corruption]})
    result = fit.authorize()
    assert not result.granted("closed")
    if key in ("J0", "J1", "J2"):
        assert not result.granted("publication")


@pytest.mark.parametrize(("key", "field"), [
    ("J2", "j0_sha256"), ("J8", "intent_sha256"), ("J8", "raw_sha256"),
    ("J8", "identity_sha256"), ("J9", "j8_sha256"), ("J10", "j9_sha256"),
    ("J11", "j9_sha256"), ("J11", "j10_sha256"), ("J12", "j11_sha256"),
])
def test_digest_shaped_unbound_predecessors_never_close(tmp_path, key, field):
    fit = Fit(tmp_path)
    fit.closed()
    change(fit, FILES[key], **{field: "0" * 64})
    assert not fit.authorize().granted("closed")


@pytest.mark.parametrize("field", ["capture", "clock", "cost", "run_money", "reconciled_row"])
def test_consistent_records_need_independently_checked_inputs(tmp_path, field):
    fit = Fit(tmp_path)
    fit.closed()
    fit.inputs = replace(fit.inputs, **{field: None})
    assert not fit.authorize().granted("closed")


def test_unchecked_context_never_confers_authority(tmp_path):
    fit = Fit(tmp_path)
    fit.closed()
    with refuses("context_unchecked"):
        authority.authorize(fit.paths, context=replace(fit.ctx, weights_length=len(WEIGHTS) + 1), inputs=fit.inputs,
                            readers=fit.readers)


def test_future_j12_cannot_supply_its_own_clock_proof(tmp_path):
    fit = Fit(tmp_path)
    fit.closed()
    change(fit, FILES["J12"], utc=at(2001))
    result = fit.authorize()
    assert not result.granted("closed") and result.grants["closed"].reason == "closure_future_dated"


@pytest.mark.parametrize("offsets", [(799, 1400), (800, 1399)])
def test_inventory_reads_need_trusted_j8_and_spacing(tmp_path, offsets):
    fit = Fit(tmp_path)
    fit.closed()
    for n, offset in enumerate(offsets, 1):
        fit.work.set(journal.numbered_name("J9R", n), offset)
    result = fit.authorize()
    assert not result.granted("accounted") and result.grants["accounted"].reason == "inventory_timing"


def test_run_total_includes_other_actuals_and_outstanding_reservations(tmp_path):
    fit = Fit(tmp_path)
    fit.live()
    fit.stop()
    fit.account()
    fit.retain()
    fit.cost(prior=("2.50",), outstanding=("2.50",))
    result = fit.authorize()
    assert not result.granted("cost") and result.grants["cost"].reason == "envelope_breach"


@pytest.mark.parametrize("kind", ["recovered", "absent", "ambiguous"])
def test_lookup_requires_checked_original_reads_and_unambiguous_app(tmp_path, kind):
    fit = Fit(tmp_path, listing_complete=True)
    fit.j0()
    names = [journal.numbered_name("APPR", n) for n in (1, 2)]
    apps = [{"app_id": APP_ID, "name": APP_NAME, "created_utc": at(-5)}] if kind == "recovered" else []
    for name, offset in zip(names, (10, 70)):
        fit.put(name, generated({"apps": apps}), offset)
    fit.record("LOOKUP", journal.APP_LOOKUP[kind], j0_sha256=fit.sha(FILES["J0"]), kind=kind,
               app_id=APP_ID if kind == "recovered" else None, reads=[fit.ref(name) for name in names])
    assert fit.authorize().granted("identity") == (kind == "recovered")
    if kind == "recovered":
        fit.work.set(names[1], 69)
        assert not fit.authorize().granted("identity")


@pytest.mark.skipif(not hasattr(os, "O_NOFOLLOW"), reason="strict descriptor boundary requires Linux")
@pytest.mark.parametrize("key", ["J0", "J2", "J8", "J12"])
def test_event_symlink_never_confers_authority(tmp_path, key):
    fit = Fit(tmp_path)
    fit.closed()
    path = fit.journal / FILES[key]
    target = tmp_path / "generated-target"
    target.write_bytes(path.read_bytes())
    path.unlink()
    path.symlink_to(target)
    result = fit.authorize()
    assert FILES[key] in result.state.survivors and not result.granted("closed")
    assert path.is_symlink()


def test_two_link_final_is_incomplete_only_with_its_own_staging_inode(tmp_path):
    fit = Fit(tmp_path)
    fit.at_j2()
    name = f".{FILES['J2']}.7.0123456789abcdef.part"
    os.link(fit.journal / FILES["J2"], fit.journal / name)
    assert FILES["J2"] in fit.scan().incomplete
    assert not fit.authorize().granted("identity")


def test_unrelated_staging_inode_does_not_explain_a_two_link_final(tmp_path):
    fit = Fit(tmp_path)
    fit.at_j2()
    os.link(fit.journal / FILES["J2"], tmp_path / "generated-other-link")
    name = f".{FILES['J2']}.7.0123456789abcdef.part"
    plant(fit, name, fit.raw(FILES["J2"]))
    state = fit.scan()
    assert FILES["J2"] in state.survivors and FILES["J2"] not in state.incomplete
    assert not fit.authorize().granted("identity")


def test_nonregular_final_record_is_a_preserved_survivor(tmp_path):
    fit = Fit(tmp_path)
    fit.at_j2()
    path = fit.journal / FILES["J2"]
    path.unlink()
    path.mkdir()
    assert f"{FILES['J2']}/" in fit.scan().survivors
    assert not fit.authorize().granted("identity") and path.is_dir()


def test_writer_revalidates_its_own_lock_before_any_publication(tmp_path):
    fit = Fit(tmp_path)
    fit.at_j2()
    # Another generated lock handle cannot authorize the writer, even in the same layout.
    with refuses("lock_not_held"):
        authority.record_received(fit.paths, received=good_weight_frame(),
                                  **{**fit.kw(), "own": replace(fit.own, nonce="f" * 32)})
    assert not (fit.journal / FILES["J3"]).exists()


def test_orphan_status_distinguishes_absent_and_unvalidated_j0(tmp_path):
    fit = Fit(tmp_path)
    rows = [{"run_id": RUN, "wave_id": fit.ctx.wave_id, "action": "wave_submitted"}]
    assert authority.orphan_status(rows, fit.authorize(), run_id=RUN, fit=FIT) == "orphan_reservation"
    fit.put(FILES["J0"], b"generated unchecked J0")
    assert authority.orphan_status(rows, fit.authorize(), run_id=RUN, fit=FIT) == "j0_unvalidated"
    assert authority.orphan_status([], None, run_id=RUN, fit=FIT) is None


def test_snapshot_mutation_withholds_every_grant(tmp_path):
    fit = Fit(tmp_path)
    fit.closed()

    def changing_clock():
        change(fit, FILES["J2"], app_id="ap-changed")
        return T0_S + 2000

    fit.inputs = replace(fit.inputs, clock=changing_clock)
    result = fit.authorize()
    assert all(not grant.granted and grant.reason == "snapshot_changed" for grant in result.grants.values())


# ---- the observed graph: placement only, never authority (the e0e22c1 scan coverage, ported) ----

n = journal.numbered_name


def placeholder(subject, name):
    """Presence only: the scan places later families by name; no authority is ever granted from it."""
    subject.put(name, generated({"placeholder": name}))


def test_deadline_exit_may_follow_j0_and_timeouts_or_mislabelled_outcomes_may_not(tmp_path):
    fit = Fit(tmp_path)
    fit.j0()
    for outcome, by in (("startup_timeout", "client"), ("client_lost_before_app_id", "client"),
                        ("deadline_exit", "recovery"), ("finished", "client"), ("deadline_exit", "pi")):
        with refuses("journal_record_invalid"):
            fit.outcome(outcome, by)
    assert fit.outcome("deadline_exit")["follows"] == "J0"


def test_a_lost_prerequisite_makes_every_later_entry_a_survivor_and_nothing_is_back_filled(tmp_path):
    fit = Fit(tmp_path)
    fit.at_j2(j1=False)
    fit.receive()
    os.remove(fit.journal / FILES["J2"])                                      # J2 lost, J3 survived
    state = fit.scan()
    assert state.last == "J0" and set(state.survivors) == {"received/", "received/frame.bin", FILES["J3"]}
    assert journal.recovery_outcome(state) is None
    with refuses("journal_gap"):
        fit.outcome("client_lost_before_app_id", "recovery")
    assert not (fit.journal / FILES["J2"]).exists() and not (fit.journal / FILES["J6"]).exists()


@pytest.mark.parametrize("doc", [
    {"schema": journal.SCHEMAS["J6"], "outcome": "completed", "by": "client", "follows": "J5",
     "follows_sha256": "0" * 64},                                             # not the observed state
    {"schema": "cxr_audit.rehearsal_outcome/1", "outcome": "startup_timeout", "by": "client", "follows": "J2"},
])
def test_a_j6_that_is_not_an_outcome_of_the_observed_state_is_a_survivor(tmp_path, doc):
    fit = Fit(tmp_path)
    fit.at_j2()
    fit.put(FILES["J6"], terms.canonical_bytes({"run_id": RUN, "fit": FIT, **doc}, newline=True))
    state = fit.scan()
    assert state.outcome is None and FILES["J6"] in state.survivors


def test_an_invalid_or_rebound_j3v_is_a_survivor_not_a_scan_failure(tmp_path):
    fit = Fit(tmp_path)
    _, _, doc = validated(fit)
    os.remove(fit.journal / FILES["J3V"])
    placeholder(fit, FILES["J3V"])
    state = fit.scan()
    assert state.last == "J3" and FILES["J3V"] in state.survivors
    os.remove(fit.journal / FILES["J3V"])
    fit.put(FILES["J3V"], terms.canonical_bytes({**doc, "j3_sha256": "0" * 64}, newline=True))
    state = fit.scan()
    assert state.last == "J3" and FILES["J3V"] in state.survivors


def test_a_frame_changed_after_j3_breaks_its_identity(tmp_path):
    fit = Fit(tmp_path)
    verified, raw, _ = validated(fit)
    saved = fit.journal / "received" / "frame.bin"
    data = bytearray(saved.read_bytes())
    data[-1] ^= 1
    with open(saved, "r+b") as handle:                                       # same inode, same length
        handle.write(bytes(data))
    state = fit.scan()
    assert {FILES["J3"], FILES["J3V"]} <= set(state.survivors) and state.last == "J2"
    with refuses("journal_gap"):
        fit.publish(verified, raw)


@pytest.mark.parametrize(("steps", "expected"), [
    ((), None), (("J0",), "client_lost_before_app_id"), (("J0", "J1"), "client_lost_before_app_id"),
    (("J0", "J2"), "client_lost_after_app_id"), (("J0", "J1", "J2"), "client_lost_after_app_id"),
])
def test_recovery_maps_the_gap_free_prefix_to_one_client_lost_outcome(tmp_path, steps, expected):
    fit = Fit(tmp_path)
    for key in steps:
        {"J0": fit.j0, "J1": fit.j1, "J2": fit.j2}[key]()
    assert journal.recovery_outcome(fit.scan()) == expected
    if expected is not None:
        assert fit.outcome(expected, "recovery")["follows"] == steps[-1]


def test_an_interrupted_publication_is_recorded_never_completed_or_cleaned(tmp_path):
    fit = Fit(tmp_path)
    validated(fit)
    weights_name, header_name, sidecar_name = frame.output_names(FIT)
    os.mkdir(fit.journal / "outputs")
    fit.put(f"outputs/{weights_name}", WEIGHTS)
    fit.put(f"outputs/{header_name}", b"generated: not the header")
    partial = f"outputs/.{sidecar_name}.7.0123456789abcdef.part"
    plant(fit, partial, b"generated partial")
    state = fit.scan()
    assert not state.gap and state.last == "J3V" and state.partials == (partial,)
    with refuses("outcome_absent"):
        authority.write_publication_state(fit.paths, **fit.kw())              # J6 comes first
    fit.outcome(journal.recovery_outcome(state), "recovery")
    doc = authority.write_publication_state(fit.paths, **fit.kw())
    assert doc["outputs"] == {weights_name: "present_digest_equal", header_name: "present_different",
                              sidecar_name: "absent"}
    assert doc["partials"] == [partial] and doc["j6_sha256"] == fit.sha(FILES["J6"])
    assert fit.raw(partial) == b"generated partial" and not (fit.journal / "outputs" / sidecar_name).exists()
    result = fit.authorize()
    assert result.granted("outcome") and journal.PUBLICATION_STATE in result.grants["publication"].evidence
    with pytest.raises(store.WriteFailure):
        authority.write_publication_state(fit.paths, **fit.kw())              # once


def test_a_stop_round_needs_an_identity_and_an_outcome_or_a_gap(tmp_path):
    fit = Fit(tmp_path)
    fit.at_j2()
    placeholder(fit, n("J7I", 1))
    state = fit.scan()
    assert n("J7I", 1) in state.survivors and state.stop_rounds == 0
    bare = Fit(tmp_path / "bare")
    bare.j0()
    bare.put("stray.json", b"generated survivor")
    placeholder(bare, n("J7I", 1))
    assert n("J7I", 1) in bare.scan().survivors                              # a gap but no identity


def test_stop_rounds_proofs_and_inventory_reads_follow_their_order(tmp_path):
    fit = Fit(tmp_path)
    fit.at_j2()
    fit.outcome("startup_timeout")
    placeholder(fit, n("J7I", 2))                                             # round 1 missing
    placeholder(fit, n("J9R", 1))                                             # before J8
    state = fit.scan()
    assert {n("J7I", 2), n("J9R", 1)} <= set(state.survivors) and state.stop_rounds == 0
    both = Fit(tmp_path / "both")
    both.at_j2()
    both.outcome("startup_timeout")
    for name in (n("J7I", 1), FILES["J8"], FILES["J8U"]):                     # no raw for round 1, and both proofs
        placeholder(both, name)
    state = both.scan()
    assert {FILES["J8"], FILES["J8U"]} <= set(state.survivors) and not state.j8_placed
    lost = Fit(tmp_path / "lost")
    lost.at_j2()
    lost.outcome("startup_timeout")
    for name in (n("J7I", 1), n("J7I", 2), n("J7R", 2), FILES["J8U"]):        # round 1's raw lost: legal
        placeholder(lost, name)
    state = lost.scan()
    assert state.stop_rounds == 2 and not state.gap and not state.j8_placed
    placeholder(lost, n("J9R", 1))
    assert n("J9R", 1) in lost.scan().survivors                               # no inventory after stop_unproved


STOPPED = (n("J7I", 1), n("J7R", 1), FILES["J8"])
ACCOUNTED = (*STOPPED, n("J9R", 1), n("J9R", 2), FILES["J9"])


@pytest.mark.parametrize(("names", "survivor"), [
    ((*STOPPED, n("J9R", 1), FILES["J9"]), FILES["J9"]),                      # one inventory read is not enough
    ((*ACCOUNTED, FILES["J10"]), FILES["J10"]),                               # J10 needs its raw evidence
    ((*ACCOUNTED, n("J10R", 1), FILES["J11C"]), FILES["J11C"]),               # cost evidence only after J10
    ((*ACCOUNTED, n("J10R", 1), FILES["J10"], FILES["J11C"], FILES["J11"]), FILES["J11"]),     # needs both raws
    ((*ACCOUNTED, n("J10R", 1), FILES["J10"], FILES["J11C"], FILES["J11L"], FILES["J11"], FILES["J12"]),
     FILES["J12"]),                                                           # J12 needs the reconciled row
])
def test_each_later_record_needs_its_raw_evidence_placed_first(tmp_path, names, survivor):
    fit = Fit(tmp_path)
    fit.at_j2()
    fit.outcome("startup_timeout")
    for name in names:
        placeholder(fit, name)
    assert fit.scan().survivors == (survivor,)


def test_a_captured_stream_follows_j2_and_is_numbered_from_one(tmp_path):
    fit = Fit(tmp_path)
    fit.j0()
    fit.stream()
    assert n("STREAM", 1) in fit.scan().survivors
    other = Fit(tmp_path / "other")
    other.at_j2()
    other.stream(2)
    assert n("STREAM", 2) in other.scan().survivors
    other.stream(1)
    assert not other.scan().gap


def test_the_app_lookup_needs_j0_no_j2_two_reads_and_one_answer(tmp_path):
    fit = Fit(tmp_path)
    fit.j0()
    recovered, absent = journal.APP_LOOKUP["recovered"], journal.APP_LOOKUP["absent"]
    placeholder(fit, n("APPR", 1))
    placeholder(fit, recovered)
    assert recovered in fit.scan().survivors                                  # one read only
    placeholder(fit, n("APPR", 2))
    state = fit.scan()
    assert not state.gap and state.app_lookup == "recovered"
    placeholder(fit, absent)
    state = fit.scan()
    assert {recovered, absent} <= set(state.survivors) and state.app_lookup is None
    beside = Fit(tmp_path / "beside")
    beside.at_j2()
    placeholder(beside, n("APPR", 1))
    assert n("APPR", 1) in beside.scan().survivors


def test_recovery_listings_and_observations_are_numbered_from_one(tmp_path):
    fit = Fit(tmp_path)
    fit.at_j2()
    placeholder(fit, n("LIST", 1))
    placeholder(fit, n("OBS", 1))
    assert not fit.scan().gap
    placeholder(fit, n("OBS", 3))
    assert n("OBS", 3) in fit.scan().survivors


# ---- the 2252 corrections: bounded frame reads (F-H) and the strict saved byte count (F-I) ----

def identity_of(path, raw):
    info = os.stat(path)
    return {"bytes": len(raw), "sha256": terms.sha256_hex(raw), "device": info.st_dev, "inode": info.st_ino}


def test_the_held_reader_checks_its_limit_before_reading_and_keeps_nothing_beyond_it(tmp_path, monkeypatch):
    path, raw = tmp_path / "frame.bin", b"0123456789"
    path.write_bytes(raw)
    identity = identity_of(path, raw)
    assert journal.matches_identity(path, identity, limit=len(raw)) == (True, raw)
    assert journal.matches_identity(path, identity) == (True, None)        # streamed and hashed, nothing kept
    one = tmp_path / "one.bin"
    one.write_bytes(b"x")
    opened, reads = [], []
    original_open, original_read = journal._open_held, os.read
    monkeypatch.setattr(journal, "_open_held", lambda p: opened.append(p) or original_open(p))
    monkeypatch.setattr(journal.os, "read", lambda fd, size: reads.append(size) or original_read(fd, size))
    assert journal.matches_identity(path, identity, limit=len(raw) - 1) == (False, None)
    assert journal.matches_identity(one, {**identity_of(one, b"x"), "bytes": True}, limit=1) == (False, None)
    assert journal.matches_identity(one, {**identity_of(one, b"x"), "bytes": True}) == (False, None)
    assert journal.matches_identity(one, identity_of(one, b"x"), limit=True) == (False, None)
    assert opened == [] and reads == []                                    # refused before the file is opened
    grown = {**identity, "bytes": len(raw) - 1, "sha256": terms.sha256_hex(raw[:-1])}
    assert journal.matches_identity(path, grown, limit=len(raw)) == (False, None)
    assert opened == [path] and reads == []                                # the held size refuses before any read


def test_a_received_frame_is_kept_once_and_only_within_the_scan_bound(tmp_path, monkeypatch):
    fit = Fit(tmp_path)
    fit.at_j2()
    raw, doc = fit.receive()
    fit.validate(raw)
    calls = frame_reads(monkeypatch)
    state = fit.scan()
    assert state.last == "J3V" and not state.survivors
    assert calls == [("received/frame.bin", terms.PER_FIT_BYTES, doc["frame_length"])]  # no context: the ceiling
    calls.clear()
    cap = fit.ctx.lifecycle.f_cap
    assert journal.scan(fit.journal, run_id=RUN, fit=FIT, f_cap=cap).last == "J3V"
    assert calls == [("received/frame.bin", cap, doc["frame_length"])]     # a checked F_cap is never widened


@pytest.mark.parametrize("value", [True, 0, -1, terms.PER_FIT_BYTES, "1"])
def test_a_scan_bound_is_a_checked_f_cap_below_the_transport_ceiling(tmp_path, value):
    fit = Fit(tmp_path)
    with refuses("term_invalid"):
        journal.scan(fit.journal, run_id=RUN, fit=FIT, f_cap=value)


def test_an_over_cap_frame_is_streamed_and_hashed_and_never_kept(tmp_path, monkeypatch):
    fit = Fit(tmp_path)
    fit.at_j2()
    fit.receive(b"x" * (fit.ctx.lifecycle.f_cap + 1))
    calls = frame_reads(monkeypatch)
    assert fit.scan().last == "J3" and calls == [("refused/frame.bin", None, None)]
    fit.outcome("payload_refused")
    fit.stop()
    fit.account(entries=[], delivering=None)
    calls.clear()
    result = fit.authorize()
    assert result.granted("outcome") and result.granted("stopped") and result.granted("accounted")
    assert calls and set(calls) == {("refused/frame.bin", None, None)}    # both scans and the authority's own read


@pytest.mark.parametrize("case", ["no_j0", "j0_cap_not_int", "j0_cap_over_ceiling", "j0_cap_over_context",
                                  "received_over_j0_cap", "over_cap_within_j0_cap"])
def test_no_frame_is_read_before_its_placement_disposition_and_length_are_decided(tmp_path, monkeypatch, case):
    fit = Fit(tmp_path)
    fit.at_j2()
    cap = fit.ctx.lifecycle.f_cap
    _, doc = fit.receive(b"x" * (cap + 1) if case == "over_cap_within_j0_cap" else None)
    original = fit.raw(FILES["J3"])
    if case == "no_j0":
        (fit.journal / FILES["J0"]).unlink()
    else:
        f_cap = {"j0_cap_not_int": True, "j0_cap_over_ceiling": terms.PER_FIT_BYTES + 1,
                 "j0_cap_over_context": cap + 1, "received_over_j0_cap": doc["frame_length"] - 1,
                 "over_cap_within_j0_cap": doc["frame_length"]}[case]
        change(fit, FILES["J0"], envelope={**json.loads(fit.raw(FILES["J0"]))["envelope"], "f_cap": f_cap})
    calls = frame_reads(monkeypatch)
    state = journal.scan(fit.journal, run_id=RUN, fit=FIT, f_cap=cap if case == "j0_cap_over_context" else None)
    assert FILES["J3"] in state.survivors and calls == []                 # a typed survivor, its frame never read
    assert fit.raw(FILES["J3"]) == original


@pytest.mark.parametrize(("length", "count", "valid"), [(1, True, False), (0, False, False), (1, 1, True),
                                                        (0, 0, True)])
def test_the_saved_byte_count_is_an_integer_never_a_boolean(tmp_path, length, count, valid):
    fit = Fit(tmp_path)
    fit.at_j2()
    _, doc = fit.receive()
    doc = {**doc, "frame_length": length, "file": {**doc["file"], "bytes": count}}
    if valid:
        assert journal.check_j3(doc, run_id=RUN, fit=FIT) == doc
    else:
        with refuses("journal_record_invalid"):
            journal.check_j3(doc, run_id=RUN, fit=FIT)
