"""Synthetic end-to-end run of S11-S17 through the CLI (``python -m cxr_audit.cli``), synthetic data only.

The run root is a pytest temporary folder built by :func:`cxr_audit.stageio.synthetic.build_synthetic_run` (tiny
encoders, nonsquare box images in the S02 cache format, a ``SYNTHETIC_FIXTURE`` contract). The test checks that every
stage runs in graph order, that sealed reads are refused before their freeze markers, that each freeze refuses an
incomplete or changed inventory (every artifact class, cell, seed, head and companion) and that frozen inputs changed
after their freeze are refused when consumed, and that the outputs land in the SPEC §14 layout. Its numbers are
integration checks of a toy problem, never evidence.
"""

from __future__ import annotations

import hashlib
import json

import etm_read_audit as audit
import pytest

from cxr_audit import cli
from cxr_audit.stageio import freeze, synthetic

CELLS = ("cnxt_grid", "cnxt_gap")
PARTITIONS = ("train", "validation_select", "validation_gate", "test")
STABILITY_SEED = 23                              # one §11.7 stability rebuild per cell (S11 train and validation_select)
CORE = "rules/cnxt_grid/seed17/Y_pcgr_core"
COMPANIONS = ("companion_label", "measured_b_oracle_d_model", "measured_b_oracle_label")
POOLED = ("validation_select", "validation_gate")
SECONDARY_NOT_RUN = [                            # stageio.secondary gate: synthetic, test, no seed or control inputs
    *(f"secondary_estimands.{n}" for n in ("encoder_training_optimism", "seed_variance", "pretraining_seed_variance",
                                           "f1_ridge_vs_mean", "f2_ridge_vs_nonlinear", "f4_discretizers",
                                           "f5_rule_policy")),
    *(f"synthetic_controls.{n}" for n in ("randomly_initialized_encoder", "permuted_b_transition",
                                          "permuted_label_rules"))]


@pytest.fixture(scope="module")
def run_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("synthetic_run")
    synthetic.build_synthetic_run(root, cells=CELLS, seeds=(17, STABILITY_SEED))
    return root


def stage(root, *args) -> int:
    return cli.main([*args, "--run-root", str(root)])


def refused_without(root, args, rels) -> None:
    """Each of ``rels`` (a file or a folder) moved away in turn refuses ``args``; nothing is written meanwhile."""

    for rel in rels:
        path = root / rel
        away = path.with_name(path.name + ".away")
        path.rename(away)
        try:
            assert stage(root, *args) == cli.EXIT_REFUSED, rel
        finally:
            away.rename(path)


def refused_after_edit(root, args, rel, edit) -> None:
    """``args`` refuses while ``rel`` holds edited bytes, then the original bytes are restored."""

    path = root / rel
    original = path.read_bytes()
    path.write_bytes(edit(original))
    try:
        assert stage(root, *args) == cli.EXIT_REFUSED, rel
    finally:
        path.write_bytes(original)


def add_seed(raw: bytes) -> bytes:
    data = json.loads(raw)
    data["seeds"] = [*data["seeds"], 42]
    return json.dumps(data).encode()


def bump_threshold(raw: bytes) -> bytes:
    data = json.loads(raw)
    data["fits"]["full"]["Y_pcgr_core"]["threshold"] += 0.01
    return json.dumps(data).encode()


def count_b_reads(monkeypatch) -> list[list[str]]:
    """The partitions of every measured-B read through ``stageio.evaluation``; each read is passed through unchanged."""

    from cxr_audit.stageio import evaluation

    reads: list[list[str]] = []
    real = evaluation.read_b_table

    def counted(layout, dataset, partitions, **kwargs):
        reads.append(list(partitions))
        return real(layout, dataset, partitions, **kwargs)

    monkeypatch.setattr(evaluation, "read_b_table", counted)
    return reads


def recording_gate(calls, refuse=None):
    """G1-a: wrap the real ``freeze.latents_gate``; record each ``(boundary, partition)`` call in order, then refuse
    with an injected ``PartitionAccessError`` at ``refuse`` (a ``(boundary, partition)`` pair) or take the real gate."""

    from cxr_audit.provenance.gating import PartitionAccessError

    real = freeze.latents_gate

    def gate(ctx, part, boundary):
        calls.append((boundary, part))
        if refuse == (boundary, part):
            raise PartitionAccessError(f"injected {boundary} refusal of {part}")
        return real(ctx, part, boundary)
    return gate


def semantic_support_refusals(root, b_reads) -> None:
    """C23 P3/P4: a repeated or absent measured-B identifier and a genuine reader or permission refusal stop S16
    before it writes anything; a reordered B is realigned by ``sample_id`` to byte-identical outputs; and the real-S16
    hold refuses before any measured-B read."""

    import dataclasses

    import numpy as np

    from cxr_audit.provenance.gating import PartitionAccessError
    from cxr_audit.stageio import evaluation
    from cxr_audit.stageio.common import Context, context
    from cxr_audit.stageio.contract import ContractError

    ctx = context({"run_root": str(root)})
    pooled = evaluation._pooled(ctx, "cnxt_grid", POOLED)[0]["sample_id"].tolist()
    certified = sorted(p for p in (root / "rules" / "cnxt_grid" / "seed17").rglob("certified/*") if p.is_file())
    before = {p: p.read_bytes() for p in certified}
    reader = evaluation.read_b_table                        # the counting reader of the main test

    def duplicated(B):
        idx = np.r_[np.arange(len(B.sample_ids)), 0]
        return dataclasses.replace(B, sample_ids=tuple(B.sample_ids[i] for i in idx), patient_ids=B.patient_ids[idx],
                                   partitions=B.partitions[idx], values=B.values[idx], states=B.states[idx])

    def raising(exc):
        def read(*args, **kwargs):
            raise exc
        return read

    def absent(*a, **k):
        B = reader(*a, **k)
        return B.rows([s for s in B.sample_ids if s != pooled[0]])

    variants = {
        "repeated id": lambda *a, **k: duplicated(reader(*a, **k)),
        "absent id": absent,
        "reader refusal": raising(ContractError("synthetic reader refusal")),
        "permission refusal": raising(PartitionAccessError("synthetic permission refusal")),
    }
    for name, variant in variants.items():
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(evaluation, "read_b_table", variant)
            assert stage(root, "rule-certify", "--cell", "cnxt_grid") == cli.EXIT_REFUSED, name
        assert {p: p.read_bytes() for p in certified} == before, name           # nothing written

    def reversed_rows(*a, **k):
        B = reader(*a, **k)
        return B.rows(list(reversed(B.sample_ids)))

    with pytest.MonkeyPatch.context() as mp:                # realigned by the exact join, never by position
        mp.setattr(evaluation, "read_b_table", reversed_rows)
        assert stage(root, "rule-certify", "--cell", "cnxt_grid") == 0
    assert {p: p.read_bytes() for p in certified} == before
    # reader receipts (C23): a missing or foreign allocation or Y envelope refuses S16. An allocation refusal comes
    # before any write; a label refusal stops before its companion is written, after the cell's earlier books were
    # rewritten. What is observed here is that every certified file keeps its bytes.
    from cxr_audit.stageio import fitting

    read_alloc, read_y = evaluation.read_allocations, fitting.read_y_table

    def foreign_file(A):
        return dataclasses.replace(A, receipts=(dataclasses.replace(A.receipts[0], file="contracts/other.parquet"),))

    def first_y_receipt_only(*a, **k):
        Y = read_y(*a, **k)
        return dataclasses.replace(Y, receipts=Y.receipts[:1])

    receipt_variants = {
        "allocations without a receipt": (evaluation, "read_allocations",
                                          lambda *a, **k: dataclasses.replace(read_alloc(*a, **k), receipts=())),
        "allocations receipt of another file": (evaluation, "read_allocations",
                                                lambda *a, **k: foreign_file(read_alloc(*a, **k))),
        "Y without a receipt": (fitting, "read_y_table",
                                lambda *a, **k: dataclasses.replace(read_y(*a, **k), receipts=())),
        "Y receipt of one partition only": (fitting, "read_y_table", first_y_receipt_only),
    }
    for name, (module, attr, variant) in receipt_variants.items():
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(module, attr, variant)
            assert stage(root, "rule-certify", "--cell", "cnxt_grid") == cli.EXIT_REFUSED, name
        assert {p: p.read_bytes() for p in certified} == before, name
    reads = len(b_reads)
    with pytest.MonkeyPatch.context() as mp:                # a real context: the S16 hold refuses first
        mp.setattr(evaluation, "context", lambda options: Context(ctx.layout, False, ctx.registry))
        with pytest.raises(ContractError, match=evaluation.S16_SENSITIVITY_HOLD):
            evaluation.certify_stage(cell="cnxt_grid", run_root=str(root))
    assert len(b_reads) == reads


def semantic_support_outputs(root) -> None:
    """C23 P3/P4: every S16-certified book (each cell's primary of each head and the three companions) carries the
    §11.8 diagnostic in both copies, checked by the structural and frozen-binding validators, and a
    ``semantic_support_inputs`` bound to the population, sources and frozen inputs its certification used, recomputed
    here from the synthetic inputs; the legacy certification records, order and tiers are unchanged."""

    import numpy as np

    from cxr_audit.provenance.hashing import hash_ids, sha256_file, sha256_json
    from cxr_audit.semtra.production_rules import (
        SEMANTIC_SUPPORT_SPEC,
        certify,
        check_semantic_support,
        check_semantic_support_binding,
        first_fire,
    )
    from cxr_audit.stageio import contract, evaluation
    from cxr_audit.stageio.common import context
    from cxr_audit.stageio.fitting import (
        COMPANION_SPEC,
        full_bundle,
        label_target,
        measured_frame,
        rulebook_dirs,
    )
    from cxr_audit.stageio.layout import jsonable

    ctx = context({"run_root": str(root)})
    man = contract.read_manifest(ctx.layout, "padchest_gr", allow_synthetic=True, registry=ctx.registry)
    B = contract.read_b_table(ctx.layout, "padchest_gr", list(POOLED), allow_synthetic=True, registry=ctx.registry)
    files = {p: ctx.layout.outcome("padchest_gr", "B", p).name for p in POOLED}
    measured_b = {"dataset": "padchest_gr",
                  "manifest": {"digest": sha256_json(man), "encoding": evaluation.MANIFEST_DIGEST_ENCODING},
                  "registry_sha256": ctx.registry.sha256,
                  "payloads": {p: {"file": f, "sha256": man["partition_files"][p][f]["sha256"],
                                   "ordered_row_sha256": man["partition_files"][p][f]["ordered_row_sha256"]}
                               for p, f in files.items()}}
    registry = {"sha256": ctx.registry.sha256, "encoding": contract.REGISTRY_HASH_ENCODING,
                "version": ctx.registry.version}
    specs = evaluation.feature_bindings(ctx.registry)
    added = ("semantic_support_by_feature", "decided_ids_sha256")
    books = [("cnxt_grid", "Y_pcgr_core", None), ("cnxt_grid", "Y_aux_effusion", None),
             ("cnxt_gap", "Y_pcgr_core", None), *(("cnxt_grid", "Y_pcgr_core", k) for k in COMPANIONS)]
    for cell, head, kind in books:
        bhat, alloc = evaluation._pooled(ctx, cell, POOLED)
        ids = bhat["sample_id"].tolist()
        anchors = alloc.anchor.astype(bool)
        primary = full_bundle(ctx, cell, head)
        d = np.concatenate([evaluation._decisions(ctx, cell, p, head, bhat.loc[bhat["_partition"] == p, "sample_id"]
                                                  .tolist(), primary["thresholds"]) for p in POOLED])
        consequent, substrate = COMPANION_SPEC[kind] if kind else ("d_model", "reconstructed")
        bundle = full_bundle(ctx, cell, head, kind=kind)
        target, mask = d, anchors
        if consequent == "label":
            label, seen = label_target(ctx, POOLED, ids, head)
            target, mask = label, anchors & seen
        expected = [s for s, m in zip(ids, mask, strict=True) if m]
        anchor_ids = [s for s, a in zip(ids, anchors, strict=True) if a]
        values = measured_frame(B.rows(ids), list(bundle["cut_points"])) if substrate == "measured" else bhat
        data = evaluation.decision_frame(values.loc[mask], bundle["cut_points"]).reset_index(drop=True)
        legacy = certify(bundle["rulebook"], data, target[mask])
        folder = rulebook_dirs(ctx, cell, 17, head, kind)[0] / "certified"
        cert = json.loads((folder / "certification.json").read_text(encoding="utf-8"))
        plain = json.loads((folder / "rulebook.json").read_text(encoding="utf-8"))
        where = f"{cell}/{head}/{kind or 'primary'}"
        # group 12: legacy statistics, tiers, minority and record order unchanged; only the two fields are added
        assert [{k: v for k, v in r.items() if k not in added} for r in cert["records"]] == jsonable(
            [dict(r) for r in legacy.certification]), where
        assert cert["tiers"] == [r["tier"] for r in legacy.certification] and cert["n_anchors"] == len(expected)
        sinp = cert["semantic_support_inputs"]
        assert {k: sinp[k] for k in ("schema", "spec", "cell", "seed", "head", "rulebook", "consequent",
                                     "consequent_kind", "substrate")} == {
            "schema": evaluation.SEMANTIC_SUPPORT_INPUTS, "spec": SEMANTIC_SUPPORT_SPEC, "cell": cell, "seed": 17,
            "head": head, "rulebook": kind or "primary", "consequent": head if consequent == "label" else "d_model",
            "consequent_kind": bundle["rulebook"].consequent_kind, "substrate": substrate}, where
        # the population captured at certification: the anchors, or a label consequent's own observed-label anchors
        assert sinp["population"] == {
            "selection": "anchor_and_label_observed" if consequent == "label" else "anchor", "n": len(expected),
            "ordered_sample_ids_sha256": hash_ids(expected), "n_anchors": len(anchor_ids),
            "anchor_ids_sha256": hash_ids(anchor_ids), "pooled_n": len(ids),
            "pooled_ordered_sample_ids_sha256": hash_ids(ids)}, where
        assert (sinp["population"]["ordered_sample_ids_sha256"] == hash_ids(anchor_ids)) is (expected == anchor_ids)
        assert sinp["decision_frame"] == {"projection": "projected", "decoder": "frozen", "inputs": bundle["inputs"]}
        assert sinp["decisions"] == (None if consequent == "label" else {"inputs": primary["inputs"]}), where
        assert {k: v for k, v in cert["inputs"].items() if not k.endswith("/baselines.json")} == bundle["inputs"]
        recon = {ctx.layout.reconstructed(cell, 17, p).relative_to(ctx.root).as_posix():
                 freeze.bound_sha(ctx, ctx.layout.reconstructed(cell, 17, p), "FROZEN_RULES.json") for p in POOLED}
        # reader receipts: the full-source receipt and, separately, the selected pooled rows (never compared)
        fresh = contract.read_allocations(ctx.layout, allow_synthetic=True)
        assert fresh.receipts[0].file_sha256 == sha256_file(ctx.layout.contract("padchest_gr", "allocations"))
        allocation = {"receipts": [r.to_dict() for r in fresh.receipts], "n": len(ids),
                      "selected_ordered_row_sha256": hash_ids(ids)}
        labels = "NOT_USED"
        if consequent == "label":
            fresh_y = contract.read_y_table(ctx.layout, "padchest_gr", list(POOLED), allow_synthetic=True)
            observed = [s for s, o in zip(ids, seen, strict=True) if o]
            labels = {"receipts": [r.to_dict() for r in fresh_y.receipts], "n": len(ids),
                      "selected_ordered_row_sha256": hash_ids(ids), "head": head, "head_order": list(fresh_y.heads),
                      "n_observed": len(observed), "observed_ids_sha256": hash_ids(observed)}
            assert [r["partition"] for r in labels["receipts"]] == list(POOLED)
            # R-2: every observed selected row, recorded apart from the certification population (anchors & seen)
            assert (labels["observed_ids_sha256"] == sinp["population"]["ordered_sample_ids_sha256"]) is (
                observed == expected)
        assert sinp["sources"] == {"reconstruction": recon, "measured_b": measured_b, "allocation": allocation,
                                   "labels": labels}, where
        assert sinp["registry"] == registry
        # the diagnostic in both copies: raw (certification.json) and plain (rulebook.json), in its typed context
        rb = bundle["rulebook"]
        fired = first_fire(rb, data)
        oracle = rb.consequent_kind == "oracle"
        for i, (rule, record, written) in enumerate(zip(rb.rules, cert["records"], plain["rules"], strict=True)):
            entry = record["semantic_support_by_feature"]
            assert record["decided_ids_sha256"] == hash_ids([s for s, f in zip(expected, fired, strict=True)
                                                             if f == i]), where
            assert written["certification"]["decided_ids_sha256"] == record["decided_ids_sha256"]
            ctx_name = "default" if rule.is_default else "oracle" if oracle else "rule"
            predicates = [p.to_dict() for p in rule.predicates]
            if ctx_name == "rule":
                check_semantic_support_binding(entry, predicates=predicates, matched=record["matched"],
                                               cut_records=bundle["cut_points"], feature_specs=specs)
            else:
                check_semantic_support(entry, predicates=predicates, matched=record["matched"], context=ctx_name)
            check_semantic_support(written["certification"]["semantic_support_by_feature"],
                                   predicates=written["predicates"], matched=written["certification"]["matched"],
                                   context=ctx_name, serializer="plain")
            if rule.is_default:
                assert entry == {}
            elif oracle:
                assert {f["status"] for f in entry.values()} == {"NOT_APPLICABLE"}
            else:
                for f in entry.values():
                    for a in f["antecedents"].values():
                        assert (a["status"] == "NE") is (a["n_comparable"] == 0)
        # the existing conditional Markdown shows the recorded diagnostic
        md = (folder / "rulebook.md").read_text(encoding="utf-8")
        assert "- Semantic support (diagnostic): no antecedents (default rule)" in md
        assert ("NOT_APPLICABLE (ANTECEDENTS_ARE_THE_REFERENCE)" in md) is (oracle and len(rb.rules) > 1)


def s16_decision_identity_outputs(root, monkeypatch) -> None:
    """C23 L3 (authored, not run): on the built run root after S16, the S16 decision-identity helper gives exactly the
    ordinary decisions of every pooled partition, from one bound read, with the FROZEN_RULES digests of the three
    latent files, an L1 receipt that agrees with them, and the bundle's own calibration values. Root ruling 2 (EV):
    S16 decides through it with the calibration bound to its producer (``_bound_decisions``), whose values equal the
    ordinary decisions; the bound identity records the calibration source and discloses the caller-supplied source
    seam and the reopen seam, and a changed calibration value, producer digest, fit id, checkpoint or history is
    refused (on ``validation_gate`` only the fit identity is compared, as the producer never read that table). D3:
    every certified ``d_model`` book persists exactly the rebuilt ``s16_decisions`` record, and every label book the
    named inapplicable decisions with its genuine Y receipt."""

    import numpy as np

    from cxr_audit.extract import latents
    from cxr_audit.provenance.hashing import hash_ids
    from cxr_audit.stageio import evaluation
    from cxr_audit.stageio.common import context
    from cxr_audit.stageio.contract import ContractError
    from cxr_audit.stageio.fitting import full_bundle

    ctx = context({"run_root": str(root)})
    reads, real_read = [], latents.read_latent_table
    with monkeypatch.context() as mp:
        mp.setattr(latents, "read_latent_table", lambda path: reads.append(path.name) or real_read(path))
        for cell in CELLS:
            bhat, _ = evaluation._pooled(ctx, cell, POOLED)
            th = full_bundle(ctx, cell, "Y_pcgr_core")["thresholds"]
            for p in POOLED:
                ids = bhat.loc[bhat["_partition"] == p, "sample_id"].tolist()
                ordinary = evaluation._decisions(ctx, cell, p, "Y_pcgr_core", ids, th)
                del reads[:]
                d, identity = evaluation._decisions_with_identity(ctx, cell, p, "Y_pcgr_core", ids, th)
                assert reads == [f"A_{p}.parquet"]                               # one checked read
                assert np.array_equal(d, ordinary), (cell, p)
                files = freeze.latent_files(ctx, cell, 17, "full", p)
                bound = [freeze.bound_sha(ctx, f, "FROZEN_RULES.json") for f in files]
                latent = identity["latent"]
                assert [latent["a_sha256"], latent["logits_sha256"], latent["sidecar_sha256"]] == bound
                assert [latent["a_file"], latent["logits_file"], latent["sidecar_file"]] == [
                    f.relative_to(root).as_posix() for f in files]
                assert latent["fit_id"] == freeze._expected_slot(ctx, cell, 17, "full")
                assert latent["heads"] == list(freeze._expected_heads(ctx))
                receipt = identity["reader_receipt"]
                assert (receipt["a_sha256"], receipt["logits_sha256"]) == tuple(bound[:2])
                assert (receipt["fit_id"], receipt["partition"]) == (latent["fit_id"], p)
                assert identity["selection"]["ordered_sample_ids_sha256"] == hash_ids(ids)
                assert identity["calibration"] == {"temperature": float(th["temperature"]),
                                                   "threshold": float(th["threshold"])}
                assert identity["decisions"]["n_positive"] == int(ordinary.sum())
                assert "THRESHOLD_TO_FIT_PROVENANCE_OPEN" in identity["seams"]
    for cell in CELLS:                                       # root ruling 2: the bound S16 path
        bhat, _ = evaluation._pooled(ctx, cell, POOLED)
        bundle = full_bundle(ctx, cell, "Y_pcgr_core")
        th = bundle["thresholds"]
        ordinary = np.concatenate([evaluation._decisions(ctx, cell, p, "Y_pcgr_core", bhat.loc[
            bhat["_partition"] == p, "sample_id"].tolist(), th) for p in POOLED])
        assert np.array_equal(evaluation._bound_decisions(ctx, cell, "Y_pcgr_core", bhat, bundle), ordinary), cell
        calibration = evaluation._bound_calibration(ctx, cell, "Y_pcgr_core", bundle)
        rel = f"thresholds/{cell}/seed17/thresholds.json"
        assert (calibration["thresholds_file"], calibration["thresholds_sha256"]) == (
            rel, freeze.bound_sha(ctx, root / rel, "FROZEN_RULES.json"))
        select = freeze.latent_files(ctx, cell, 17, "full", "validation_select")
        assert [calibration["producer_read"][f"{k}_sha256"] for k in ("a", "logits", "sidecar")] == [
            freeze.bound_sha(ctx, f, "FROZEN_RULES.json") for f in select]
        for p in POOLED:
            ids = bhat.loc[bhat["_partition"] == p, "sample_id"].tolist()
            d, identity = evaluation._decisions_with_identity(ctx, cell, p, "Y_pcgr_core", ids, th,
                                                              calibration=calibration)
            assert identity["calibration_source"] == calibration
            assert identity["seams"] == list(evaluation.S16_BOUND_IDENTITY_SEAMS) == [
                "CALIBRATION_SOURCE_SUPPLIED_BY_THE_CALLER_NOT_CHECKED_HERE", "SEQUENTIAL_REOPENS_NOT_ATOMIC"]

            def refused(match, cal=calibration, thresholds=th, p=p, ids=ids, cell=cell):
                with pytest.raises(ContractError, match=match):
                    evaluation._decisions_with_identity(ctx, cell, p, "Y_pcgr_core", ids, thresholds,
                                                        calibration=cal)

            read = calibration["producer_read"]
            refused(r"\['threshold'\]", thresholds={**th, "threshold": float(th["threshold"]) + 0.01})
            refused(r"\['temperature'\]", cal={**calibration, "temperature": calibration["temperature"] + 1.0})
            refused(r"producer_read\.fit_id", cal={**calibration, "producer_read": {**read, "fit_id": "x"}})
            refused(r"producer_read\.checkpoint_sha256", cal={**calibration, "producer_read": {
                **read, "checkpoint_sha256": "0" * 64}})
            refused("not an S16 calibration binding", cal={**calibration, "schema": "x"})
            other = {**calibration, "producer_read": {**read, "a_sha256": "0" * 64}}
            if p == "validation_select":                     # the producer read this very table
                refused(r"producer_read\.a_sha256", cal=other)
            else:                                            # it never read validation_gate: fit identity only
                evaluation._decisions_with_identity(ctx, cell, p, "Y_pcgr_core", ids, th, calibration=other)
        history = bundle["threshold_history"]
        full = next(r for r in history["reads"] if (r["fit"], r["partition"]) == ("full", "validation_select"))
        for bad in ({**bundle, "threshold_history": None},
                    {**bundle, "threshold_history": {**history, "producer": "x"}},
                    {**bundle, "threshold_history": {**history, "reads": [*history["reads"], full]}},
                    {**bundle, "threshold_history": {**history, "reads": [
                        r for r in history["reads"] if r is not full]}}):
            with pytest.raises(ContractError):
                evaluation._bound_calibration(ctx, cell, "Y_pcgr_core", bad)
    # D3: every certified book persists the identities S16 decided with (s16_decisions), equal to their rebuild
    heads = {"cnxt_grid": ("Y_pcgr_core", "Y_aux_effusion"), "cnxt_gap": ("Y_pcgr_core",)}
    for cell, cell_heads in heads.items():
        bhat, _ = evaluation._pooled(ctx, cell, POOLED)
        for head in cell_heads:
            want = freeze._as_written(evaluation._bound_decisions_with_record(ctx, cell, head, bhat,
                                                                              full_bundle(ctx, cell, head))[1])
            base = root / "rules" / cell / "seed17" / head
            books = [base] + ([base / k for k in COMPANIONS] if (cell, head) == ("cnxt_grid", "Y_pcgr_core") else [])
            for folder in books:
                written = json.loads((folder / "certified" / "certification.json").read_text(encoding="utf-8"))
                record = written["s16_decisions"]
                if folder.name.endswith("_label"):           # companion_label and measured_b_oracle_label
                    na = evaluation.S16_LABEL_CONSEQUENT_INAPPLICABLE
                    assert record == {"schema": evaluation.S16_CERTIFICATION_DECISIONS, "cell": cell, "seed": 17,
                                      "head": head, "consequent": "label", "calibration_source": na,
                                      "partitions": na, "decisions": na,
                                      "labels": written["semantic_support_inputs"]["sources"]["labels"]}, folder
                    assert record["labels"]["head"] == head and record["labels"]["receipts"]
                else:                                        # the primary book and measured_b_oracle_d_model
                    assert record == want, folder
                    assert [p["partition"] for p in record["partitions"]] == list(POOLED)
                    assert record["calibration_source"]["thresholds_sha256"] == freeze.bound_sha(
                        ctx, root / f"thresholds/{cell}/seed17/thresholds.json", "FROZEN_RULES.json")


def producer_history_outputs(root, capsys) -> None:
    """R2 (PI FINAL 1416; authored, not run): every thresholds, discovery and refit-bootstrap record holds the producer
    read history of the latent tables it consumed, equal to an independent recomputation from the files; a
    self-consistent rewrite of one fold ``validation_select`` table after S14, which every inventory check accepts, is
    refused against that history before anything is written, and the original files pass again."""

    from cxr_audit.extract.latents import read_latent_table
    from cxr_audit.provenance.hashing import sha256_file
    from cxr_audit.stageio.common import context

    records = [(f"thresholds/{c}/seed{s}/thresholds.json", "thresholds", freeze.THRESHOLD_READS)
               for c in CELLS for s in (17, STABILITY_SEED)]
    records += [(f"{CORE}/discovery.json", "out_of_fold_decisions", freeze.DECISION_READS),
                (f"{CORE}/companion_label/discovery.json", "out_of_fold_decisions", freeze.DECISION_READS),
                (f"{CORE}/refit_bootstrap.json", "refit_bootstrap_inputs", freeze.REFIT_READS)]
    # G1-a: S12's own reads, full train at every seed, then all six fits of each present planned partition
    records += [(f"transitions/{c}/seed{s}/transition_fit.json", freeze.S12_PRODUCER,
                 freeze.s12_expected_reads(present))
                for c in CELLS for s, present in ((17, PARTITIONS[1:]), (STABILITY_SEED, PARTITIONS[1:2]))]
    for rel, producer, expected in records:
        history = json.loads((root / rel).read_text(encoding="utf-8"))["producer_receipts"]
        assert (history["schema"], history["producer"]) == (freeze.PRODUCER_RECEIPTS_SCHEMA, producer), rel
        assert [(r["fit"], r["partition"]) for r in history["reads"]] == list(expected), rel
        for r in history["reads"]:
            assert [r[f"{k}_sha256"] for k in ("a", "logits", "sidecar")] == [
                sha256_file(root / r[f"{k}_file"]) for k in ("a", "logits", "sidecar")], (rel, r["fit"])
            assert r["reader_receipt"]["a_sha256"] == r["a_sha256"] and r["reader_receipt"]["partition"] == r[
                "partition"]
        if producer == "thresholds":                        # root ruling 1: the Y read beside each latent read
            doc = json.loads((root / rel).read_text(encoding="utf-8"))
            labels = doc["label_receipts"]
            assert (labels["schema"], labels["producer"]) == (freeze.PRODUCER_LABEL_RECEIPTS_SCHEMA, "thresholds")
            assert [(y["fit"], y["partition"]) for y in labels["reads"]] == list(expected), rel
            for y, r in zip(labels["reads"], history["reads"], strict=True):
                assert (y["schema"], y["source"]) == (freeze.PRODUCER_LABEL_READ_SCHEMA, "Y")
                assert (y["n"], y["selected_ordered_row_sha256"]) == (r["rows"], r["ordered_id_sha256"]), rel
                assert len(y["receipts"]) == 1 and y["receipts"] == labels["reads"][0]["receipts"]
                assert y["receipts"][0]["partition"] == "validation_select"
    ctx = context({"run_root": str(root)})
    files = freeze.latent_files(ctx, "cnxt_gap", 17, "fold2", "validation_select")
    original = [f.read_bytes() for f in files]
    table = read_latent_table(files[0])
    table.logits = table.logits + 0.25
    table.to_parquet(files[0])                              # A, logits companion and sidecar agree with each other
    try:
        assert read_latent_table(files[0]).receipt is not None
        capsys.readouterr()
        assert stage(root, "rule-discovery", "--freeze") == cli.EXIT_REFUSED
        err = capsys.readouterr().err
        assert "PRODUCER_DIGEST_DIFFERS" in err and "the fold2 validation_select read" in err
        assert not (root / "FROZEN_RULES.json").exists() and not (root / freeze.RULES_INVENTORY).exists()
    finally:
        for f, raw in zip(files, original, strict=True):
            f.write_bytes(raw)


def semantic_support_freeze_refusals(root, capsys) -> None:
    """C23 P5/P6 (authored, not run): on the S16 output of every cell, Freeze 3 refuses each changed diagnostic with
    its named code and writes nothing; a coherent record whose both copies agree but whose decided-row digest, recorded
    population or measured-B identity is not what the gated re-read yields, which checks 1-4 accept by construction,
    is refused only by the independent recomputation (check 5); and measured-B payload bytes changed under their
    manifest entry are refused by the reader inside that recomputation: appended bytes, and a valid parseable payload
    whose only change is one OBSERVED non-null finite floating value (E2E-L1), refused with the reader's own hash
    reason; the original bytes are restored."""

    from cxr_audit.stageio.common import context

    cert, book = f"{CORE}/certified/certification.json", f"{CORE}/certified/rulebook.json"

    def refused(code, edits) -> None:
        originals = {rel: (root / rel).read_bytes() for rel in edits}
        try:
            for rel, edit in edits.items():
                data = json.loads(originals[rel])
                edit(data)
                (root / rel).write_text(json.dumps(data), encoding="utf-8")
            capsys.readouterr()
            assert stage(root, "rule-certify", "--freeze") == cli.EXIT_REFUSED, code
            assert code in capsys.readouterr().err, code
            assert not (root / "FROZEN.json").exists() and not (root / freeze.BUNDLE_INVENTORY).exists()
        finally:
            for rel, raw in originals.items():
                (root / rel).write_bytes(raw)

    def digest(record_key, value):
        return lambda d: d["records"][-1].update({record_key: value})

    refused("SEMANTIC_SUPPORT_MISSING", {cert: lambda d: d["records"][0].pop("semantic_support_by_feature")})
    refused("SEMANTIC_SUPPORT_KEYS", {cert: lambda d: d["records"][-1].update(semantic_support_by_feature={"x": {}})})
    refused("SEMANTIC_SUPPORT_ARITHMETIC", {cert: lambda d: d["records"][-1].update(matched=-1)})   # the default rule
    refused("SEMANTIC_SUPPORT_COPY", {book: lambda d: d["rules"][-1]["certification"].update(
        decided_ids_sha256="0" * 64)})
    refused("SEMANTIC_SUPPORT_INPUTS", {cert: lambda d: d["semantic_support_inputs"]["registry"].update(version="x")})
    refused("SEMANTIC_SUPPORT_RECOMPUTE", {cert: digest("decided_ids_sha256", "f" * 64),
                                           book: lambda d: d["rules"][-1]["certification"].update(
                                               decided_ids_sha256="f" * 64)})
    refused("SEMANTIC_SUPPORT_RECOMPUTE", {cert: lambda d: d["semantic_support_inputs"]["population"].update(
        ordered_sample_ids_sha256="e" * 64)})                  # another population with the same counts
    refused("SEMANTIC_SUPPORT_RECOMPUTE", {cert: lambda d: d["semantic_support_inputs"]["sources"]["measured_b"][
        "manifest"].update(digest="d" * 64)})
    refused("SEMANTIC_SUPPORT_RECOMPUTE", {"rules/cnxt_grid/seed17/Y_pcgr_core/companion_label/certified/"
                                           "certification.json": lambda d: d["semantic_support_inputs"]["population"]
                                           .update(n=d["semantic_support_inputs"]["population"]["n"] + 1)})
    payload = context({"run_root": str(root)}).layout.outcome("padchest_gr", "B", "validation_gate")
    original = payload.read_bytes()
    payload.write_bytes(original + b"\0")                       # bytes changed under the unchanged manifest entry
    try:
        assert stage(root, "rule-certify", "--freeze") == cli.EXIT_REFUSED
        assert not (root / "FROZEN.json").exists()
    finally:
        payload.write_bytes(original)
    import math  # E2E-L1: a valid payload with one changed value

    import pyarrow as pa
    import pyarrow.parquet as pq

    def observed_cell(t):
        """(column, row) of the first OBSERVED cell with a non-null finite floating ``<feature>__value``."""

        for k, f in enumerate(t.schema):
            state = f.name.removesuffix("__value") + "__state"
            if not (f.name.endswith("__value") and pa.types.is_floating(f.type) and state in t.schema.names):
                continue
            for i, (v, s) in enumerate(zip(t.column(k).to_pylist(), t.column(state).to_pylist(), strict=True)):
                if s == "OBSERVED" and v is not None and math.isfinite(v):
                    return k, i
        raise AssertionError("the synthetic B payload holds no observed non-null floating value")

    table = pq.read_table(payload)
    k, i = observed_cell(table)
    column = table.column(k).to_pylist()
    column[i] = 1.0 if column[i] != 1.0 else 0.0                # still an OBSERVED, non-null, finite value
    changed = table.set_column(k, table.schema.field(k), pa.array(column, type=table.schema.field(k).type))
    assert all(changed.column(j).equals(table.column(j)) for j in range(table.num_columns) if j != k)
    try:
        pq.write_table(changed, payload)
        assert payload.read_bytes() != original and not pq.read_table(payload).equals(table)
        assert pq.read_table(payload).column("sample_id").equals(table.column("sample_id"))   # a parseable B table
        capsys.readouterr()
        assert stage(root, "rule-certify", "--freeze") == cli.EXIT_REFUSED
        err = capsys.readouterr().err                           # the reader's reason, aggregated by resolve (P5-L1)
        assert f"validation_gate/{payload.name} is missing or changed after the build" in err
        assert not (root / "FROZEN.json").exists() and not (root / freeze.BUNDLE_INVENTORY).exists()
    finally:
        payload.write_bytes(original)
    assert payload.read_bytes() == original


def s16_decision_freeze_refusals(root, capsys) -> None:
    """D4 (authored, not run): Freeze 3 re-derives every certified book's ``s16_decisions`` behind the S16 gates and
    refuses before FROZEN.json: a removed record (MISSING); a coherent edit of ``thresholds_sha256`` in both copies, the
    record's calibration source and every partition identity's (RECOMPUTE: a copy-to-copy comparison would accept it);
    a changed decision digest (RECOMPUTE); encoder decisions invented for a label book (RECOMPUTE); and a calibration
    the helper accepts because it never checks its source, here another ``thresholds_file`` (SOURCE). Every original
    byte is restored."""

    from cxr_audit.stageio import evaluation

    cert = f"{CORE}/certified/certification.json"
    label = f"{CORE}/companion_label/certified/certification.json"

    def none_written(code) -> None:
        assert stage(root, "rule-certify", "--freeze") == cli.EXIT_REFUSED, code
        assert code in capsys.readouterr().err, code
        assert not (root / "FROZEN.json").exists() and not (root / freeze.BUNDLE_INVENTORY).exists()

    def refused(code, rel, edit) -> None:
        path = root / rel
        original = path.read_bytes()
        try:
            data = json.loads(original)
            edit(data)
            path.write_text(json.dumps(data), encoding="utf-8")
            capsys.readouterr()
            none_written(code)
        finally:
            path.write_bytes(original)
        assert path.read_bytes() == original

    def coherent_source(data):
        record = data["s16_decisions"]
        for source in (record["calibration_source"], *(p["calibration_source"] for p in record["partitions"])):
            source["thresholds_sha256"] = "e" * 64

    primary = json.loads((root / cert).read_text(encoding="utf-8"))["s16_decisions"]
    refused("S16_DECISIONS_MISSING", cert, lambda d: d.pop("s16_decisions"))
    refused("S16_DECISIONS_RECOMPUTE", cert, coherent_source)
    refused("S16_DECISIONS_RECOMPUTE", cert, lambda d: d["s16_decisions"]["partitions"][1]["decisions"].update(
        sha256="0" * 64))
    refused("S16_DECISIONS_RECOMPUTE", label, lambda d: d["s16_decisions"].update(
        calibration_source=primary["calibration_source"], partitions=primary["partitions"],
        decisions=primary["decisions"]))
    real = evaluation._bound_calibration
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(evaluation, "_bound_calibration",
                   lambda *a, **k: {**real(*a, **k), "thresholds_file": "thresholds/other/seed17/thresholds.json"})
        capsys.readouterr()
        none_written("S16_DECISIONS_SOURCE")


def freeze_with_g1a_gate_counts(root, freeze_rules) -> None:
    """G1-a controls 6c-6e on the complete run root, each through the real gate with one injected refusal of
    ``validation_gate``, then the successful rules freeze with every fresh latents gate counted. A refusal at item-list
    construction (6c) or at the history step (6e) propagates as the raw ``PartitionAccessError``; one inside an item
    check (6d: the S12 receipt check, a decision input) is flattened by ``resolve`` into its ``FreezeError``. No
    refusal writes the inventory or the marker. The successful freeze takes, in order: the construction gate of every
    planned partition of every unit; per unit the S12-check gate of each planned partition, then one item gate per
    A/logits/sidecar item (the six ``train`` fits, then six fits of each present planned partition); then the history
    gate of each planned partition of every unit."""

    from cxr_audit.provenance.gating import PartitionAccessError
    from cxr_audit.stageio import fitting
    from cxr_audit.stageio.common import context

    ctx, vg = context({"run_root": str(root)}), "validation_gate"
    units = [(c, s) for c, seeds in freeze.planned_scope(ctx).seeds.items() for s in seeds]
    assert sorted(units) == sorted((c, s) for c in CELLS for s in (17, STABILITY_SEED))
    planned = tuple(fitting.LATENT_PARTITIONS)              # a factorial cell plans all five (configuration)
    present = {17: PARTITIONS[1:], STABILITY_SEED: PARTITIONS[1:2]}
    want = [("freeze_construction", p) for _unit in units for p in planned]
    for _cell, seed in units:
        want += [("freeze_s12_check", p) for p in planned]
        want += [("freeze_item", p) for p in ("train", *present[seed])
                 for _fit in freeze.FITS for _file in range(3)]
    want += [("freeze_history", p) for _unit in units for p in planned]
    assert len(want) == 4 * 5 * 3 + 2 * 18 * 4 + 2 * 18 * 2 == 276
    for boundary in ("freeze_construction", "freeze_history"):            # 6c, 6e: raw, before anything is written
        calls: list = []
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(freeze, "latents_gate", recording_gate(calls, (boundary, vg)))
            with pytest.raises(PartitionAccessError, match=f"injected {boundary} refusal of {vg}") as exc:
                freeze.freeze_rules(ctx)
        assert not isinstance(exc.value, freeze.FreezeError)
        assert calls == want[:want.index((boundary, vg)) + 1]              # every earlier gate, then the refusal
        assert not (root / "FROZEN_RULES.json").exists() and not (root / freeze.RULES_INVENTORY).exists()
    for boundary, refused in (("freeze_s12_check", len(units)), ("freeze_item", 3 * 6 * 2)):  # A, logits, sidecar
        calls = []
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(freeze, "latents_gate", recording_gate(calls, (boundary, vg)))
            with pytest.raises(freeze.FreezeError, match=f"injected {boundary} refusal of {vg}") as exc:
                freeze.freeze_rules(ctx)
        assert not isinstance(exc.value, freeze.ProducerReceiptError)
        assert calls.count((boundary, vg)) == refused and not any(b == "freeze_history" for b, _ in calls)
        assert not (root / "FROZEN_RULES.json").exists() and not (root / freeze.RULES_INVENTORY).exists()
    calls = []
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(freeze, "latents_gate", recording_gate(calls))
        assert stage(root, *freeze_rules) == 0
    assert calls == want                                     # the actual total and order of the fresh gates


def freeze_with_s16_read_counts(root, freeze_bundle, b_reads) -> None:
    """Authored D4 read-budget control: count the real final-freeze boundaries, then no read after FROZEN.

    The fixture has grid core+aux and gap core: six bound latent loads, three full bundles, two label books.
    Their two Y reads are check 5's reads; D4 must reuse them. No row values or identifiers are captured.
    """

    from collections import Counter

    from cxr_audit.extract import latents
    from cxr_audit.stageio import evaluation, fitting
    from cxr_audit.stageio.common import DATASET
    from cxr_audit.stageio.layout import Layout

    calls = {k: [] for k in ("bound_latents", "raw_latents", "bundles", "label_ports", "Y")}

    def counted(kind, real, project):
        def invoke(*args, **kwargs):
            calls[kind].append(project(args, kwargs))
            return real(*args, **kwargs)
        return invoke

    before_b = len(b_reads)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(freeze, "frozen_latent_table_with_binding", counted(
            "bound_latents", freeze.frozen_latent_table_with_binding, lambda a, k: tuple(a[1:])))
        mp.setattr(latents, "read_latent_table", counted(
            "raw_latents", latents.read_latent_table, lambda a, k: a[0].relative_to(root).as_posix()))
        mp.setattr(fitting, "full_bundle", counted("bundles", fitting.full_bundle, lambda a, k: tuple(a[1:3])))
        mp.setattr(fitting, "label_target_with_receipt", counted(
            "label_ports", fitting.label_target_with_receipt, lambda a, k: (tuple(a[1]), a[3])))
        mp.setattr(fitting, "read_y_table", counted(
            "Y", fitting.read_y_table, lambda a, k: (a[1], tuple(a[2]))))
        # Evaluation imported these aliases before the fitting patches; count those call sites as well.
        mp.setattr(evaluation, "full_bundle", counted(
            "bundles", evaluation.full_bundle, lambda a, k: tuple(a[1:3])))
        mp.setattr(evaluation, "label_target_with_receipt", counted(
            "label_ports", evaluation.label_target_with_receipt, lambda a, k: (tuple(a[1]), a[3])))
        assert stage(root, *freeze_bundle) == 0
        expected_units = [("cnxt_grid", "Y_pcgr_core"), ("cnxt_grid", "Y_aux_effusion"),
                          ("cnxt_gap", "Y_pcgr_core")]
        assert Counter(calls["bundles"]) == Counter(expected_units)
        assert Counter(calls["bound_latents"]) == Counter(
            (cell, 17, "full", p, "FROZEN_RULES.json") for cell, _head in expected_units for p in POOLED)
        layout = Layout(root)
        assert Counter(calls["raw_latents"]) == Counter(
            layout.latent(cell, 17, "full", p).relative_to(root).as_posix()
            for cell, _head in expected_units for p in POOLED)
        assert calls["label_ports"] == [(POOLED, "Y_pcgr_core")] * 2
        assert calls["Y"] == [(DATASET, POOLED)] * 2
        assert b_reads[before_b:] == [list(POOLED)] * len(CELLS)
        saved = {k: list(v) for k, v in calls.items()}
        after_b = len(b_reads)
        assert stage(root, "rule-certify", "--cell", "cnxt_grid") == cli.EXIT_REFUSED
        assert calls == saved and len(b_reads) == after_b


def _etm_unit(run_root, cell):
    """The S15 cell's class M (R9, synthetic mode) and its seed-17 full-train fit id, derived outside any recording."""

    from cxr_audit.stageio import evaluation, selection

    bound = selection.read_bound_selection(run_root) if cell in selection.factorial_cells() else None
    return evaluation.etm_class_m(run_root), selection.resolve_slot(cell, 17, "full", slots=bound)["fit_id"]


# Commit F (the O7 base): its stageio/evaluation.py, read from Git and pinned by SHA-256, is the independent baseline of
# the outcome-(i) S15 output bytes (Codex O7 finding 5, adopted by the integrator).
F_COMMIT = "cfe0ad4f9d9c11e90f6856f6dec1b6d31944a9d8"
F_EVALUATION = ("src/cxr_audit/stageio/evaluation.py", 82955,
                "67a3ffc47957f35584bbe0a288003689560e2cdf6bd38c8f079f762b9b4c8891")


def _evaluation_at_f():
    """Commit F's ``stageio/evaluation.py`` as its own module object, compiled from the Git blob after its size and
    SHA-256 are checked against :data:`F_EVALUATION`. It imports the same unchanged ``cxr_audit`` modules."""

    import subprocess
    import sys
    import types

    from cxr_audit.config import repo_root

    path, size, digest = F_EVALUATION
    source = subprocess.run(["git", "show", f"{F_COMMIT}:{path}"], cwd=repo_root(), capture_output=True,
                            check=True).stdout
    assert (len(source), hashlib.sha256(source).hexdigest()) == (size, digest)
    module = types.ModuleType("cxr_audit.stageio._evaluation_at_cfe0ad4f")
    with pytest.MonkeyPatch.context() as mp:
        mp.setitem(sys.modules, module.__name__, module)
        exec(compile(source, f"{F_COMMIT}:{path}", "exec"), module.__dict__)  # noqa: S102 - pinned commit-F source
    return module


# Main 482db2d (INC-2's outcome-(i) baseline): its stageio/evaluation.py is byte-identical to commit F's
# (F_EVALUATION), and its stageio/audit.py is pinned here, so S17's outcome-(i) outputs are compared with main's own.
MAIN_COMMIT = "482db2d93be32c2f54592f38d5a978931a1e2c08"
MAIN_AUDIT = ("src/cxr_audit/stageio/audit.py", 17543, "020199c78cc2688ba3718669bd3345404b62a0db49343076c6bee3375961fefd")


def _audit_at_main():
    """Main's ``stageio/audit.py`` as its own module object, compiled from the Git blob after its size and SHA-256 are
    checked against :data:`MAIN_AUDIT`."""

    import subprocess
    import sys
    import types

    from cxr_audit.config import repo_root

    path, size, digest = MAIN_AUDIT
    source = subprocess.run(["git", "show", f"{MAIN_COMMIT}:{path}"], cwd=repo_root(), capture_output=True,
                            check=True).stdout
    assert (len(source), hashlib.sha256(source).hexdigest()) == (size, digest)
    module = types.ModuleType("cxr_audit.stageio._audit_at_482db2d")
    with pytest.MonkeyPatch.context() as mp:
        mp.setitem(sys.modules, module.__name__, module)
        exec(compile(source, f"{MAIN_COMMIT}:{path}", "exec"), module.__dict__)  # noqa: S102 - pinned main source
    return module


def s17_outcome_i_equals_mains(run_root) -> None:
    """INC-2 O14 and O17 regression: under outcome (i), main's own ``evaluate_stage`` (:func:`_evaluation_at_f`, the
    main source), with main's ``audit.py`` (:func:`_audit_at_main`) in place of the current one for its
    ``decision_span`` and ``flip_diagnostic``, rewrites the S17 report and every decision-span and flip report byte for
    byte, so the outcome-aware consumers read and write as at main."""

    import sys

    outs = [run_root / "metrics" / "test" / "evaluation.json",
            *sorted((run_root / "audits").glob("*/seed17/*_test.json"))]
    now = {p: p.read_bytes() for p in outs}
    assert len(outs) > 1
    main_eval, main_audit = _evaluation_at_f(), _audit_at_main()
    with pytest.MonkeyPatch.context() as mp:
        mp.setitem(sys.modules, "cxr_audit.stageio.audit", main_audit)
        main_eval.evaluate_stage(split="test", run_root=str(run_root))
    assert {p: p.read_bytes() for p in outs} == now


class _ZipClock:
    """A fixed clock for ``zipfile`` (it calls only ``time.time`` and ``time.localtime``), so every NPZ member
    timestamp is controlled; ``np.savez`` members written through ``ZipFile.open`` already carry the fixed default."""

    FIXED = 1_000_000_000.0

    @staticmethod
    def time():
        return _ZipClock.FIXED

    @staticmethod
    def localtime(secs=None):
        import time

        return time.localtime(_ZipClock.FIXED if secs is None else secs)


def _outputs(out):
    return (out / "etm.json").read_bytes(), (out / "operators.npz").read_bytes()


def etm_reads_outcome_i(run_root, cell):
    """O7 (schema R11 sections 4.2 and 9): S15 of ``cell`` under outcome (i), recorded by the instrumented reader, with
    every closure name replaced by a stand-in that fails when used. S15 succeeds without consulting them, opens only
    closure files (and the outcome-(i) gate reads, which stay as at main), writes only its O outputs and, with no
    FROZEN.json yet, never opens FROZEN.json or its inventory. Then the output bytes: commit F's own ``etm_stage``
    (:func:`_evaluation_at_f`) and a plain O7 run, each under :class:`_ZipClock`, write byte-identical ``etm.json``
    and ``operators.npz``; the instrumented run's ``etm.json`` equals them too, and the operator arrays agree."""

    import io
    import zipfile

    import numpy as np

    from cxr_audit.stageio import evaluation
    from cxr_audit.stageio.common import DATASET

    class_m, fit_id = _etm_unit(run_root, cell)
    out = run_root / "etm" / cell / "seed17"
    names = ("ETM_READS", "ETM_PRE_REFUSAL_READS", "ETM_OUTCOME_I_GATE_READS", "etm_read_class", "etm_class_m",
             "etm_class_m_globs")
    with pytest.MonkeyPatch.context() as mp, audit.recorded_opens(run_root) as events:
        for name in names:
            mp.setattr(evaluation, name, audit.Unconsulted(name))
        assert stage(run_root, "etm", "--cell", cell) == 0
    reads = audit.opened(events, run_root)
    assert audit.unlisted(events, run_root=run_root, cell=cell, fit_id=fit_id, synthetic=True, frozen_present=False,
                          class_m=class_m) == []
    assert audit.opened(events, run_root, write=True) <= {f"etm/{cell}/seed17/{n}"
                                                          for n in ("etm.json", "etm.json.tmp", "operators.npz")}
    assert not reads & {"FROZEN.json", freeze.BUNDLE_INVENTORY}
    assert class_m <= reads                                 # verify_marker hashed every class-M file, all recorded
    assert {f"contracts/validation_select/reference_geometry_{DATASET}.parquet",   # PyArrow's native reader
            f"checkpoints/{fit_id}/best_weights.pt", synthetic.MARKER} <= reads
    assert any(r.startswith(f"canvases/{DATASET}/etm/validation_select/") and r.endswith(".npy") for r in reads)
    instrumented = _outputs(out)
    at_f = _evaluation_at_f()
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(zipfile, "time", _ZipClock)
        at_f.etm_stage(cell=cell, run_root=str(run_root))
        baseline = _outputs(out)
        assert stage(run_root, "etm", "--cell", cell) == 0
        plain = _outputs(out)
    assert plain == baseline                                # commit F's bytes, etm.json and operators.npz
    assert instrumented[0] == baseline[0]
    for raw in (instrumented[1], plain[1]):                 # the arrays agree too (extra evidence)
        with np.load(io.BytesIO(baseline[1])) as want, np.load(io.BytesIO(raw)) as got:
            assert sorted(got.files) == sorted(want.files)
            assert all(np.array_equal(got[k], want[k], equal_nan=True) for k in want.files)


def etm_reads_pre_refusal(run_root, cell):
    """O7 and R15's pre-refusal exception: with FROZEN.json in the run root, S15 reads FROZEN.json and its inventory
    (``context`` -> ``require_freeze_mode`` -> ``recorded_mode``) and then refuses (``refuse_after``), writing nothing.
    Both reads are admitted only because FROZEN.json exists."""

    class_m, fit_id = _etm_unit(run_root, cell)
    with audit.recorded_opens(run_root) as events:
        assert stage(run_root, "etm", "--cell", cell) == cli.EXIT_REFUSED
    pre = {"FROZEN.json", freeze.BUNDLE_INVENTORY}
    assert pre <= audit.opened(events, run_root)
    assert audit.opened(events, run_root, write=True) == set()
    kwargs = {"run_root": run_root, "cell": cell, "fit_id": fit_id, "synthetic": True, "class_m": class_m}
    assert audit.unlisted(events, frozen_present=True, **kwargs) == []
    assert set(audit.unlisted(events, frozen_present=False, **kwargs)) == {(rel, False) for rel in pre}


def test_s11_to_s17_run_in_graph_order(run_root, monkeypatch, capsys):
    _assert_s11_to_s17_graph_order(run_root, monkeypatch, capsys)


# The complete asserted S11-S17 graph run on the given root, unchanged; shared by the graph test (module root) and
# the refit-bootstrap test (its own fresh root), so neither depends on another test or on the xdist worker.
def _assert_s11_to_s17_graph_order(run_root, monkeypatch, capsys):
    from cxr_audit.stageio import fitting

    monkeypatch.setenv(synthetic.ENV, "1")
    for cell in CELLS:
        for seed, parts in (("17", PARTITIONS), (str(STABILITY_SEED), PARTITIONS[:2])):
            for part in parts:
                assert stage(run_root, "extract-latents", "--cell", cell, "--seed", seed, "--partition", part) == 0
            gates: list = []
            with pytest.MonkeyPatch.context() as mp:            # G1-a: S12's fresh gates through the real gate
                mp.setattr(freeze, "latents_gate", recording_gate(gates))
                assert stage(run_root, "transition-fit", "--cell", cell, "--seed", seed) == 0
            assert gates == [*(("s12_preflight", p) for p in fitting.LATENT_PARTITIONS),
                             *(("s12_read", p) for p in ("train", *fitting.LATENT_PARTITIONS))]
            assert stage(run_root, "semantic-gate", "--cell", cell, "--seed", seed) == 0
    capsys.readouterr()
    # ETM reads validation_select geometry only after FROZEN_RULES.json; evaluation only after FROZEN.json
    assert stage(run_root, "etm", "--cell", "cnxt_grid") == cli.EXIT_REFUSED
    assert stage(run_root, "evaluate", "--split", "test") == cli.EXIT_REFUSED
    b_reads = count_b_reads(monkeypatch)                    # C23 P4: S16's measured-B reads (stageio.evaluation)
    assert stage(run_root, "rule-certify", "--cell", "cnxt_grid") == cli.EXIT_REFUSED   # gated before any read
    assert b_reads == []
    assert stage(run_root, "rule-discovery", "--cell", "cnxt_grid", "--seed", "17") == 0
    # FROZEN_RULES needs the whole planned inventory: a missing cell refuses and writes nothing
    assert stage(run_root, "rule-discovery", "--freeze") == cli.EXIT_REFUSED
    assert not (run_root / "FROZEN_RULES.json").exists() and not (run_root / freeze.RULES_INVENTORY).exists()
    assert stage(run_root, "rule-discovery", "--cell", "cnxt_gap", "--seed", "17") == 0
    stability_outputs(run_root, capsys)
    freeze_rules = ("rule-discovery", "--freeze")
    refused_without(run_root, freeze_rules, [
        f"{CORE}/seed_stability.json", f"{CORE}/refit_bootstrap.json",            # §11.7 (435d1c6 finding 2)
        "rules/cnxt_gap/seed17/Y_pcgr_core/seed_stability.json", "rules/cnxt_gap/seed23/Y_pcgr_core/rulebook.json",
        "transitions/cnxt_grid/seed17/mapper_fold2/transition.npz",               # §11.4 t_f (435d1c6 finding 1)
        "transitions/cnxt_gap/seed17/fold3/transition.npz", "transitions/cnxt_grid/seed17/transition_fit.json",
        "reconstructed/cnxt_grid/seed17/Bhat_test.parquet", "crossfit/cnxt_gap/seed17/semantic_gate.json",
        "thresholds/cnxt_grid/seed17/thresholds.json", "rules/cnxt_grid/seed17/Y_aux_effusion",
        "granules/cnxt_grid/seed17/Y_pcgr_core/measured_b_oracle_label", "rules/cnxt_grid/seed17/Y_pcgr_core/baselines.json",
        "rules/cnxt_gap/seed17/Y_pcgr_core/discovery.json", "rules/cnxt_gap/seed17/Y_pcgr_core/candidate_pool.json",
        "rules/cnxt_gap"])
    refused_after_edit(run_root, freeze_rules, synthetic.MARKER, add_seed)      # a planned seed, no artifacts
    # thresholds changed after discovery no longer match the hashes discovery.json recorded
    refused_after_edit(run_root, freeze_rules, "thresholds/cnxt_gap/seed17/thresholds.json", bump_threshold)
    producer_history_outputs(run_root, capsys)              # R2: the producer read history against the inventory
    # a mandatory artifact is never replaced by an NE receipt, whatever its "authority" text (finding 1)
    pool = "rules/cnxt_gap/seed17/Y_pcgr_core/candidate_pool.json"
    (run_root / pool).rename(run_root / (pool + ".away"))
    (run_root / (pool + freeze.NE_SUFFIX)).write_text(json.dumps(
        {"artifact": pool, "status": "NE", "reason": "synthetic check",
         "authority": "protocol-v4.0.0 (pending at Freeze 1)"}),
        encoding="utf-8")
    assert stage(run_root, *freeze_rules) == cli.EXIT_REFUSED
    (run_root / (pool + freeze.NE_SUFFIX)).unlink()
    (run_root / (pool + ".away")).rename(run_root / pool)
    freeze_with_g1a_gate_counts(run_root, freeze_rules)    # G1-a: controls 6c-6e, then the counted freeze
    assert (run_root / "FROZEN_RULES.json").is_file()
    bound = json.loads((run_root / "FROZEN_RULES.json").read_text(encoding="utf-8"))["rulebooks"]
    assert {f"{CORE}/refit_bootstrap.json", f"{CORE}/seed_stability.json",
            "rules/cnxt_gap/seed17/Y_pcgr_core/seed_stability.json"} <= set(bound)        # §11.7, bound
    assert bound[synthetic.MARKER] == hashlib.sha256((run_root / synthetic.MARKER).read_bytes()).hexdigest()
    # a synthetic freeze is never a real gate (stream-2 review of 435d1c6, finding 1; Codex finding 4): a real context
    # refuses it even when the marker has been moved out of the run root
    with pytest.MonkeyPatch.context() as mp:
        mp.delenv(synthetic.ENV)
        away = run_root / (synthetic.MARKER + ".away")
        (run_root / synthetic.MARKER).rename(away)
        try:
            capsys.readouterr()
            assert stage(run_root, "etm", "--cell", "cnxt_grid") == cli.EXIT_REFUSED
            assert "records a synthetic freeze" in capsys.readouterr().err
        finally:
            away.rename(run_root / synthetic.MARKER)
    assert stage(run_root, "rule-discovery", "--refit-bootstrap") == cli.EXIT_REFUSED      # frozen now
    assert stage(run_root, *freeze_rules) == cli.EXIT_REFUSED                  # markers are immutable
    assert stage(run_root, "rule-discovery", "--cell", "cnxt_grid", "--seed", "17") == cli.EXIT_REFUSED
    etm_reads_outcome_i(run_root, CELLS[0])                 # O7: an instrumented S15, then a plain one (same outputs)
    for cell in CELLS[1:]:
        assert stage(run_root, "etm", "--cell", cell) == 0
    assert stage(run_root, "rule-certify", "--cell", "cnxt_grid") == 0
    assert b_reads == [list(POOLED)]                        # one measured-B read for the whole cell (C23 P3)
    semantic_support_refusals(run_root, b_reads)
    assert stage(run_root, "rule-certify", "--freeze") == cli.EXIT_REFUSED     # cnxt_gap not certified yet
    assert not (run_root / "FROZEN.json").exists() and not (run_root / freeze.BUNDLE_INVENTORY).exists()
    reads = len(b_reads)
    # thresholds are bound at FROZEN_RULES (before validation_gate opens) and verified when certification reads them
    refused_after_edit(run_root, ("rule-certify", "--cell", "cnxt_gap"), "thresholds/cnxt_gap/seed17/thresholds.json",
                       bump_threshold)
    assert len(b_reads) == reads                            # refused at its verified bundle, before the B read
    assert stage(run_root, "rule-certify", "--cell", "cnxt_gap") == 0
    assert len(b_reads) == reads + 1
    semantic_support_outputs(run_root)
    s16_decision_identity_outputs(run_root, monkeypatch)
    assert stage(run_root, "evaluate", "--split", "test") == cli.EXIT_REFUSED
    freeze_bundle = ("rule-certify", "--freeze")
    refused_without(run_root, freeze_bundle, [
        "rules/cnxt_grid/seed17/Y_pcgr_core/certified/baselines.json",
        "rules/cnxt_grid/seed17/Y_pcgr_core/companion_label/certified",
        "rules/cnxt_gap/seed17/Y_pcgr_core/certified/certification.json", "etm/cnxt_gap/seed17/operators.npz",
        "rules/cnxt_grid/seed17/Y_aux_effusion/certified"])
    refused_after_edit(run_root, freeze_bundle, "rules/cnxt_gap/seed17/Y_pcgr_core/candidate_pool.json",
                       lambda raw: raw + b" ")                                 # changed after FROZEN_RULES
    semantic_support_freeze_refusals(run_root, capsys)      # C23 P5/P6: named checks 1-4 and the recomputation
    s16_decision_freeze_refusals(run_root, capsys)          # D3/D4: the persisted S16 identities re-derived
    freeze_with_s16_read_counts(run_root, freeze_bundle, b_reads)  # D4/T1: exact reads; none after FROZEN
    etm_reads_pre_refusal(run_root, CELLS[0])               # O7: R15's pre-refusal reads, then S15 refuses
    refused_after_edit(run_root, ("evaluate", "--split", "test"),
                       "rules/cnxt_gap/seed17/Y_pcgr_core/certified/rulebook.json", lambda raw: raw + b" ")
    refused_after_edit(run_root, ("evaluate", "--split", "test"),                  # a frozen §11.4 mapper changed
                       "transitions/cnxt_grid/seed17/mapper_fold4/transition.npz", lambda raw: raw + b" ")
    capsys.readouterr()
    assert stage(run_root, "evaluate", "--split", "test") == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["cells"] == sorted(CELLS)
    s17_outcome_i_equals_mains(run_root)                    # INC-2: outcome (i) S17 and audits as main's own

    report = json.loads((run_root / "metrics" / "test" / "evaluation.json").read_text(encoding="utf-8"))
    assert report["synthetic"] is True
    # S17 secondary pieces (stageio.secondary): synthetic, two cells, the frozen test B-hat^ens read for crossfit
    assert report["not_run"] == ["attribution", *SECONDARY_NOT_RUN]
    pieces = report["secondary"]["pieces"]
    assert {k for k, p in pieces.items() if p["status"] == "OK"} == {
        f"secondary_estimands.{n}" for n in ("rho_rmse", "f6_key_secondary_tests", "pretraining_contrast",
                                             "crossfit_optimism")}
    assert pieces["secondary_estimands.f3_external_transport"]["status"] == "NOT_APPLICABLE"
    for cell in CELLS:
        cf = report["estimates"][f"crossfit_optimism.{cell}.s17.all.test"]
        assert cf["family"] == "F7" and cf["status"] in ("OK", "NE")
        assert cf["reason"] != "missing_ensemble_reconstruction"
        assert report["estimates"][f"rho_rmse.{cell}.s17.all.test"]["status"] in ("OK", "NE")
    assert report["estimates"]["delta_rho.cnxt_grid-rn50_grid.s17.all.test"]["reason"] == "missing_cell:rn50_grid"
    assert report["estimates"]["rho.cnxt_grid.s17.all.test"]["family"] == "F6"
    assert report["secondary"]["controls"] is None
    f6, e9_id = report["secondary"]["f6"], "rho.cnxt_grid.s17.all.test"
    ok_members = sorted(m for m, t in f6["tests"].items() if t["p"] is not None)
    assert ok_members in ([], [e9_id])                     # the rn50 cells are absent: only estimand 9 can be OK
    assert (f6["status"], f6["n_ok"]) == (("OK", 1) if ok_members else ("NE", 0))
    e9, e9_view = report["estimates"][e9_id], f6["estimand9"]
    assert e9_view["status"] == e9["status"]
    if e9["status"] == "OK":                               # a two-sided rejection of rho < 0 is never superiority
        assert e9_view["estimate"] == pytest.approx(e9["value"])
        assert e9_view["direction"] == ("positive" if e9["value"] > 0 else "negative" if e9["value"] < 0 else "zero")
        assert e9_view["interval_excludes_zero"] is (e9["ci"]["lower"] > 0)
        assert e9_view["interval_excludes_zero"] is report["co_primary"]["estimand9"]["interval_excludes_zero"]
    assert report["secondary"]["control_settings"] is None          # S17 passes no control inputs: never read
    for cell in CELLS:
        est = report["estimates"][f"rho.{cell}.s17.all.test"]
        assert est["status"] in ("OK", "NE") and (est["value"] is None) == (est["status"] != "OK")
    assert report["co_primary"] is not None and isinstance(report["co_primary"]["h1_accepted"], bool)
    for key in ("cnxt_grid.Y_pcgr_core", "cnxt_gap.Y_pcgr_core", "cnxt_grid.Y_aux_effusion"):
        adequacy = report["rulebook_adequacy"][key]
        assert isinstance(adequacy["criterion_1"]["met"], bool) and "routes" in adequacy and "fidelity" in adequacy
        # CART, 1R and majority on the same predicates and test rows (§11.11)
        assert set(adequacy["baselines"]) == {"cart", "one_r", "majority"}
        assert adequacy["baselines"]["majority"]["status"] == "OK"
        for b in adequacy["baselines"].values():
            assert b["status"] in ("OK", "NE") and (b["status"] != "OK" or isinstance(b["criterion_1"]["met"], bool))
        # the unprojected symbolic sensitivity next to the routes: named, descriptive, outside BH (K40)
        sens = adequacy["unprojected_symbolic_sensitivity"]
        assert (sens["name"], sens["exposure"], sens["family"], sens["p_value"]) == (
            "unprojected_symbolic_sensitivity", "descriptive", None, None)
        assert sens["routes"]["n_attempted"] == adequacy["routes"]["n_attempted"]
        assert "FEATURE_DOMAIN_BLOCKED" not in sens["routes"]["reason_codes"]
    assert "cnxt_gap.Y_aux_effusion" not in report["rulebook_adequacy"]       # auxiliary heads: cnxt_grid only
    # companions: the primary cell's core head only (D13, D38)
    assert set(report["companions"]) == {f"cnxt_grid.Y_pcgr_core.{k}" for k in COMPANIONS}
    for key, comp in report["companions"].items():
        assert comp["status"] == "OK" and isinstance(comp["criterion_1"]["met"], bool)
        assert comp["consequent"] == ("d_model" if key.endswith("d_model") else "Y_pcgr_core")
        assert comp["substrate"] == ("measured" if ".measured_b_oracle" in key else "reconstructed")
    # decision span (§13.5.3) and the flip diagnostic (§10.5), both cells, internal test only
    for cell in CELLS:
        span = report["decision_span"][cell]["Y_pcgr_core"]
        est = report["estimates"][f"decision_span_r2.{cell}.s17.Y_pcgr_core.test"]
        null = report["estimates"][f"null_quantile.{cell}.s17.Y_pcgr_core.test.decision_span_r2"]
        assert span["status"] in ("OK", "NE") and (est["value"] is None) == (est["status"] != "OK")
        if span["status"] == "OK":
            assert span["n_subspaces"] == 1000 and 0 < span["p_value"] <= 1 and span["null_seed"] == 20260924
            assert null["status"] == "OK" and (est["status"] != "OK" or est["family"] == "F8")
        assert (run_root / "audits" / cell / "seed17" / "decision_span_test.json").is_file()
        # SPEC D5 (C16): the audited head is the core head only; Y_aux_effusion keeps its rulebook but no span audit
        assert set(report["decision_span"][cell]) == {"Y_pcgr_core"}
        written = json.loads((run_root / "audits" / cell / "seed17" / "decision_span_test.json").read_text(
            encoding="utf-8"))
        assert set(written["heads"]) == {"Y_pcgr_core"}
        aux = (f"decision_span_r2.{cell}.s17.Y_aux_effusion.", f"null_quantile.{cell}.s17.Y_aux_effusion.")
        assert not [eid for eid in report["estimates"] if eid.startswith(aux)]
        flip = report["flip_consistency"][cell]
        assert flip["n_images"] == synthetic.PATIENTS["test"] and flip["ridge"]["status"] == "OK"
        assert "box_centroid_x" in flip["ridge"]["targets"] and flip["etm"]["status"] in ("OK", "NE")
        assert flip["ridge"]["statistics"]["flip_defect"]["n"] > 0
        assert (run_root / "audits" / cell / "seed17" / "flip_test.parquet").is_file()
        assert flip["complete"] is True and flip["ridge"]["laterality"]["status"] in ("OK", "NE")
    flip_failures(run_root)
    route_instability(run_root, report)

    rules = run_root / "rules" / "cnxt_grid" / "seed17" / "Y_pcgr_core"
    certified = json.loads((rules / "certified" / "rulebook.json").read_text(encoding="utf-8"))
    tiers = [r["certification"]["tier"] for r in certified["rules"]]
    assert certified["rules"][-1]["is_default"] and set(tiers) <= {"CERTIFIED", "PROVISIONAL", "UNCERTIFIED"}
    assert (rules / "rulebook.md").is_file() and (rules / "routes_test.parquet").is_file()
    # cross-validated certification (§11.7) of the primary rulebook and of every companion
    for folder in (rules, *(rules / k for k in COMPANIONS)):
        disc = json.loads((folder / "discovery.json").read_text(encoding="utf-8"))
        # D38 exclusion audit and the §11.4 transition-mapper stability of every attribute (findings 3 and 4)
        assert {"opacity_core", "alveolar_pattern", "consolidation", "infiltrates"} <= set(disc["exclusion_audit"]
                                                                                           ["excluded"])
        status = {r["status"] for r in disc["object_stability"].values()}
        assert status == ({"NOT_APPLICABLE"} if "measured_b_oracle" in folder.name else {"OK"})
        cv = disc["cross_validated_certification"]
        assert cv["status"] == "OK" and cv["n_folds"] == 5 and cv["n_held_out"] == disc["n_discovery_anchors"]
        assert set(cv["by_ladder_level"]) == {"L1", "L2", "L3", "default"} and len(cv["rules"]) == disc["n_rules"]
        assert {"exact", "relaxed"} <= set(cv["stability"]["pairwise_folds"])
        assert cv["stability"]["pairwise_folds"]["pairs"] == 10 and cv["stability"]["folds_vs_final"]["pairs"] == 5
        companion = json.loads((folder / "certified" / "rulebook.json").read_text(encoding="utf-8"))
        assert companion["rules"][-1]["is_default"] and companion["rules"][-1]["certification"]["tier"]
    aux = json.loads((run_root / "rules/cnxt_grid/seed17/Y_aux_effusion/discovery.json").read_text(encoding="utf-8"))
    assert aux["exclusion_audit"]["assertions"] == ["pleural_effusion"]
    assert "pleural_effusion" in aux["exclusion_audit"]["excluded"] and aux["exclusion_audit"]["source_category"]
    assert (run_root / "granules/cnxt_grid/seed17/Y_pcgr_core" / freeze.OBJECT_STABILITY).is_file()
    baselines = json.loads((rules / "certified" / "baselines.json").read_text(encoding="utf-8"))["baselines"]
    assert set(baselines) == {"cart", "one_r", "majority"} and len(baselines["majority"]["leaves"]) == 1
    assert len(baselines["cart"]["leaves"]) <= 12
    frozen_rules = json.loads((run_root / "FROZEN_RULES.json").read_text(encoding="utf-8"))
    assert sum("/rulebook.json" in k and "measured_b_oracle" in k for k in frozen_rules["rulebooks"]) == 2
    assert freeze.RULES_INVENTORY in frozen_rules["rulebooks"]
    assert {f"thresholds/{c}/seed17/thresholds.json" for c in CELLS} <= set(frozen_rules["cut_points"])
    assert len([k for k in frozen_rules["transitions"] if k.endswith("transition.npz")]) == 11 * len(CELLS) * 2
    frozen_bundle = json.loads((run_root / "FROZEN.json").read_text(encoding="utf-8"))
    assert frozen_bundle["thresholds"] == {k: v for k, v in frozen_rules["cut_points"].items() if k.startswith("thresh")}
    assert sum(k.endswith("certified/rulebook.json") for k in frozen_bundle["certification"]) == 3 + len(COMPANIONS)
    inventory = json.loads((run_root / freeze.BUNDLE_INVENTORY).read_text(encoding="utf-8"))
    assert inventory["ne_receipts"] == {} and len(inventory["scope"]["rulebooks"]) == 3 + len(COMPANIONS) + 2
    etm = json.loads((run_root / "etm" / "cnxt_grid" / "seed17" / "etm.json").read_text(encoding="utf-8"))
    assert etm["selection"]["status"] and set(etm["generators"]) == {"translation_x", "translation_y", "rotation"}
    gate = json.loads((run_root / "crossfit" / "cnxt_grid" / "seed17" / "semantic_gate.json").read_text("utf-8"))
    assert gate["n_train_rows"] > 0 and isinstance(gate["eligible_ranked"], list)
    centroid = {s["target"]: s for s in gate["support"]}["box_centroid_x"]["counts"]   # K17: no box, NOT_APPLICABLE
    assert centroid["not_applicable_anchor_rows"] > 0 and centroid["applicable_anchor_rows"] > 0
    assert centroid["applicable_anchor_rows"] + centroid["not_applicable_anchor_rows"] == centroid["anchor_rows"]
    assert centroid["observed_anchor_share"] == pytest.approx(centroid["observed_anchor_rows"]
                                                              / centroid["applicable_anchor_rows"])
    for name in ("PROTOCOL_TAG.json", "FROZEN_ENCODERS.json", "FROZEN_RULES.json", "FROZEN.json"):
        assert (run_root / name).is_file()


def stability_outputs(root, capsys) -> None:
    """§11.7 (Codex review of 435d1c6, finding 2): the seed-23 rebuilds, both seed comparisons and the 200-replicate
    refit bootstrap through the CLI, including a resumed run after an interruption."""

    seed = str(STABILITY_SEED)
    assert stage(root, "rule-discovery", "--cell", "cnxt_grid", "--seed-stability") == cli.EXIT_REFUSED   # no seed 23
    for cell in CELLS:
        assert stage(root, "rule-discovery", "--cell", cell, "--seed", seed) == 0
        assert not (root / f"rules/{cell}/seed{seed}/Y_aux_effusion").exists()          # core head only (§11.7)
        assert stage(root, "rule-discovery", "--cell", cell, "--seed-stability") == 0
        rec = json.loads((root / f"rules/{cell}/seed17/Y_pcgr_core/seed_stability.json").read_text(encoding="utf-8"))
        assert rec["seeds"] == [STABILITY_SEED] and rec["comparisons"][seed]["status"] in ("OK", "NE")
    assert stage(root, "rule-discovery", "--freeze", "--seed-stability") == cli.EXIT_REFUSED      # one mode at a time
    # the refit must reproduce the frozen rulebook byte for byte before any replicate
    refused_after_edit(root, ("rule-discovery", "--refit-bootstrap"), f"{CORE}/rulebook.json",
                       lambda raw: raw.replace(b'"n_discovery_rows": ', b'"n_discovery_rows": 1'))
    capsys.readouterr()
    assert stage(root, "rule-discovery", "--refit-bootstrap", "--workers", "2") == 0
    first = json.loads((root / CORE / "refit_bootstrap.json").read_text(encoding="utf-8"))
    assert first["replicates"] == 200 and len(first["per_replicate"]) == 200 and first["reused_parts"] == 0
    assert first["status"] in ("OK", "NE") and first["n_valid"] + first["n_failed"] == 200
    assert first["reproduction"]["status"] == "IDENTICAL" and first["bootstrap_seed"] == 20260906
    assert len(first["rules"]) == first["n_rules"]["final"]
    # a power cut: two parts never written; the rerun refits exactly those two in its own attempt directory, keeps the
    # earlier summary under superseded/ and never touches a part (Codex review of e766f86, finding 3)
    parts = root / CORE / "refit_bootstrap.parts" / first["fingerprint"]
    for b in (5, 77):
        (parts / f"rep-{b:04d}.json").unlink()
    kept = (parts / "rep-0100.json").read_bytes()
    old_summary = (root / CORE / "refit_bootstrap.json").read_bytes()
    assert stage(root, "rule-discovery", "--refit-bootstrap") == 0
    again = json.loads((root / CORE / "refit_bootstrap.json").read_text(encoding="utf-8"))
    assert again["reused_parts"] == 198 and {**again, "reused_parts": 0} == first
    assert (parts / "rep-0100.json").read_bytes() == kept
    assert [p.read_bytes() for p in (parts.parent / "superseded").iterdir()] == [old_summary]
    # a part of other inputs inside the attempt stops the rerun before anything is written, and survives
    (parts / "rep-0100.json").write_text(json.dumps({**json.loads(kept), "fingerprint": "0" * 64}), encoding="utf-8")
    tampered, summary = (parts / "rep-0100.json").read_bytes(), (root / CORE / "refit_bootstrap.json").read_bytes()
    capsys.readouterr()
    assert stage(root, "rule-discovery", "--refit-bootstrap") == cli.EXIT_REFUSED
    assert "is not a verified replicate part" in capsys.readouterr().err
    assert (parts / "rep-0100.json").read_bytes() == tampered
    assert (root / CORE / "refit_bootstrap.json").read_bytes() == summary
    (parts / "rep-0100.json").write_bytes(kept)
    capsys.readouterr()


def route_instability(root, report) -> None:
    """§11.4 at inference (Codex review of 435d1c6, finding 1): S17's per-row FEATURE_UNSTABLE flags equal the five
    frozen mapper transitions applied to each test row's A and decoded with the frozen decoder, recomputed here."""

    import numpy as np
    import pandas as pd

    from cxr_audit.semtra import wedd
    from cxr_audit.semtra.discovery import decoder_of
    from cxr_audit.stageio.common import context, load_transition, read_frame
    from cxr_audit.stageio.fitting import _aligned, _latents, full_bundle

    ctx = context({"run_root": str(root)})
    cuts = full_bundle(ctx, "cnxt_grid", "Y_pcgr_core")["cut_points"]
    bhat = read_frame(root / "reconstructed/cnxt_grid/seed17/Bhat_test.parquet")
    ids = bhat["sample_id"].tolist()
    targets = json.loads((root / "transitions/cnxt_grid/seed17/transition_fit.json").read_text("utf-8"))["targets"]
    A = _aligned(_latents(ctx, "cnxt_grid", 17, "test", fits=["full"])["full"], ids)
    preds = [load_transition(root / f"transitions/cnxt_grid/seed17/mapper_fold{k}/transition.npz").predict_scores(A)
             for k in range(5)]
    expected = [[] for _ in ids]
    for name in sorted(cuts):
        dec, j = decoder_of(cuts[name]), targets.index(name)
        final = dec.apply(bhat[name].to_numpy(dtype=np.float64))
        votes = np.column_stack([dec.apply(p[:, j]) for p in preds])
        agree = ((votes == final[:, None]) & (votes != wedd.UNAVAILABLE)).sum(axis=1)
        for i in np.flatnonzero((final != wedd.UNAVAILABLE) & (agree < 4)):
            expected[i].append(name)
    routes = pd.read_parquet(root / "rules/cnxt_grid/seed17/Y_pcgr_core/routes_test.parquet")
    assert routes["unstable_features"].tolist() == [";".join(e) for e in expected]
    adequacy = report["rulebook_adequacy"]["cnxt_grid.Y_pcgr_core"]
    stab = adequacy["feature_stability"]
    assert stab["status"] == "OK" and set(stab["features"]) == set(cuts)
    assert {n: r["n_unstable"] for n, r in stab["features"].items()} == {n: sum(n in e for e in expected) for n in cuts}
    rb = json.loads((root / "rules/cnxt_grid/seed17/Y_pcgr_core/certified/rulebook.json").read_text("utf-8"))
    used = {p["feature"] for r in rb["rules"] for p in r["predicates"]}
    flagged = sum(bool(set(e) & used) for e in expected)
    assert sum(adequacy["routes"]["unstable_by_route"].values()) == flagged
    assert adequacy["routes"]["reason_codes"].get("FEATURE_UNSTABLE", 0) == flagged


def flip_failures(root) -> None:
    """S17 flip diagnostic (finding 8): a corrupt ETM cache propagates, an absent one is PENDING in a synthetic run
    and refused in a real one, and an S15 selection without gamma is NE with its frozen evidence."""

    from cxr_audit.stageio import audit, inputs
    from cxr_audit.stageio.common import Context, context
    from cxr_audit.stageio.contract import ContractError

    ctx = context({"run_root": str(root)})
    folder = ctx.layout.etm_canvas_dir("padchest_gr", "test")
    shard = folder / "shard-000000" / "canvases.npy"
    read, load, enc = audit.read_json, inputs.load_canvases, audit._encoder

    def selected(path):                                   # the ETM cache is read only when S15 selected a gamma
        rec = read(path)
        if path.name == "etm.json" and rec["selection"].get("gamma") is None:
            rec = {**rec, "selection": {**rec["selection"], "gamma": 0.0}}
        return rec

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(audit, "read_json", selected)
        original = shard.read_bytes()
        shard.write_bytes(original[:-4] + bytes(b ^ 0xFF for b in original[-4:]))
        try:
            with pytest.raises(ContractError, match="changed after the build"):
                audit.flip_diagnostic(ctx, "cnxt_grid", "test")
        finally:
            shard.write_bytes(original)
        folder.rename(folder.with_name("test.away"))
        try:
            pending = audit.flip_diagnostic(ctx, "cnxt_grid", "test")
            assert pending["etm"]["status"] == "PENDING" and pending["complete"] is False
            real = Context(ctx.layout, False, ctx.registry)   # a real run root reading the same synthetic inputs
            mp.setattr(inputs, "load_canvases", lambda *a, **k: load(*a, **{**k, "synthetic_allowed": True}))
            mp.setattr(audit, "_encoder", lambda c, cell: enc(ctx, cell))
            with pytest.raises(ContractError, match="S17 flip diagnostic refused.*PENDING_ETM_RENDERER"):
                audit.flip_diagnostic(real, "cnxt_grid", "test")
        finally:
            folder.with_name("test.away").rename(folder)
    with pytest.MonkeyPatch.context() as mp:              # an S15 selection without gamma
        mp.setattr(audit, "read_json", lambda path: {**read(path), "selection": {
            "gamma": None, "reasons": ["no_gamma_meets_the_degradation_bound"]}} if path.name == "etm.json" else
            read(path))
        ne = audit.flip_diagnostic(ctx, "cnxt_grid", "test")
    assert ne["etm"]["status"] == "NE" and ne["complete"] is True
    assert ne["etm"]["evidence"]["etm_json_sha256"] == freeze.bound_sha(ctx, root / ne["etm"]["evidence"]["etm_json"],
                                                                         "FROZEN.json")


def test_s12_gates_every_planned_partition_before_writing_and_keeps_a_late_refusal_partial(tmp_path, monkeypatch):
    """G1-a controls 6a and 6b on a fresh one-cell run root, through the real gate with one injected refusal: at the
    preflight of a planned partition S12 writes nothing (6a); at a later partition's read the refusal propagates
    unchanged after the transitions, the train reconstructions and the earlier partitions' reconstructions were
    written, which stay as they are (no back-fill, no replay, no retry), and ``transition_fit.json`` (the success
    receipt with S12's read history) is not written (6b)."""

    from cxr_audit.provenance.gating import PartitionAccessError
    from cxr_audit.provenance.hashing import sha256_file
    from cxr_audit.stageio import fitting
    from cxr_audit.stageio.layout import Layout

    monkeypatch.setenv(synthetic.ENV, "1")
    root, cell = tmp_path / "run", "cnxt_grid"
    synthetic.build_synthetic_run(root, cells=(cell,), seeds=(17,))
    for part in PARTITIONS:
        assert stage(root, "extract-latents", "--cell", cell, "--seed", "17", "--partition", part) == 0

    def files():
        return {f.relative_to(root).as_posix(): sha256_file(f) for f in root.rglob("*") if f.is_file()}

    def rel(path):
        return path.relative_to(root).as_posix()

    before, L, calls = files(), Layout(root), []
    with monkeypatch.context() as mp:
        mp.setattr(freeze, "latents_gate", recording_gate(calls, ("s12_preflight", "validation_gate")))
        with pytest.raises(PartitionAccessError, match="injected s12_preflight refusal of validation_gate"):
            fitting.transition_stage(run_root=str(root), cell=cell, seed="17")
    assert calls == [("s12_preflight", "validation_select"), ("s12_preflight", "validation_gate")]
    assert files() == before                                         # 6a: nothing written before every gate passed
    calls.clear()
    real_presence, probed = freeze.latent_present, []

    def presence(path):
        probed.append(path)
        return real_presence(path)

    with monkeypatch.context() as mp:
        mp.setattr(freeze, "latent_present", presence)
        mp.setattr(freeze, "latents_gate", recording_gate(calls, ("s12_read", "test")))
        with pytest.raises(PartitionAccessError, match="injected s12_read refusal of test"):
            fitting.transition_stage(run_root=str(root), cell=cell, seed="17")
    assert all(L.latent(cell, 17, "full", p) in probed for p in POOLED)
    assert L.latent(cell, 17, "full", "test") not in probed
    assert calls == [*(("s12_preflight", p) for p in fitting.LATENT_PARTITIONS),
                     *(("s12_read", p) for p in PARTITIONS)]         # 6b: the refused read is the last call; no retry
    after = files()
    assert {r: after.get(r) for r in before} == before               # every earlier file unchanged and in place
    written = set(after) - set(before)
    assert {rel(L.transition(cell, 17, f)) for f in (*freeze.FITS, *freeze.MAPPER_FITS)} <= written
    kept = ["train_oof", "train_encoder_conditional", *freeze.MAPPER_COHORTS,
            *(c for p in POOLED for c in (p, f"{p}_ens"))]
    assert {rel(L.reconstructed(cell, 17, c)) for c in kept} <= written
    assert not {rel(L.reconstructed(cell, 17, c)) for c in ("test", "test_ens")} & set(after)
    assert not (L.transition(cell, 17, "full").parent.parent / "transition_fit.json").exists()


def test_a_synthetic_root_is_refused_without_the_switch(run_root, monkeypatch):
    monkeypatch.delenv(synthetic.ENV, raising=False)
    assert stage(run_root, "transition-fit", "--cell", "cnxt_grid", "--seed", "17") == cli.EXIT_REFUSED


def test_the_freeze_recomputes_the_refit_bootstrap(tmp_path, monkeypatch, capsys):
    """Codex review of 435d1c6, finding 2: the bound refit bootstrap is re-verified from its stored replicate rules, and
    a fabricated replicate with internally consistent statistics is caught by the audit refit."""

    from cxr_audit.semtra.routes import rulebook_from_dict
    from cxr_audit.stageio import stability
    from cxr_audit.stageio.common import context
    from cxr_audit.stageio.contract import ContractError

    run_root = tmp_path / "synthetic_run"                    # its own fresh root, never another test's or worker's
    synthetic.build_synthetic_run(run_root, cells=CELLS, seeds=(17, STABILITY_SEED))
    _assert_s11_to_s17_graph_order(run_root, monkeypatch, capsys)   # the complete asserted graph run first
    monkeypatch.setenv(synthetic.ENV, "1")
    ctx = context({"run_root": str(run_root)})
    path = run_root / CORE / "refit_bootstrap.json"
    original = path.read_bytes()
    rec = json.loads(original)
    stability.verify_refit_bootstrap(ctx, path, "cnxt_grid", 200)
    final = rulebook_from_dict(json.loads((run_root / CORE / "rulebook.json").read_text(encoding="utf-8")))

    def consistent(r):                                     # statistics recomputed after an edit of the entries
        raw = [stability._raw(e) for e in r["per_replicate"]]
        return {**r, **stability.summarize(final, raw, 200)}

    audit = rec["audit_replicate"]

    def fabricate(r, b):
        entries = [dict(e) for e in r["per_replicate"]]
        e = next(x for x in entries if x["replicate"] == b)
        e.update(status="OK", rules=stability.rule_records(final))        # the frozen rules, never refitted
        e.pop("error", None)
        return consistent({**r, "per_replicate": entries})

    cases = [
        (lambda r: {**r, "per_replicate": r["per_replicate"][:-1]}, "exactly 200 replicate entries"),
        (lambda r: {**r, "per_replicate": [*r["per_replicate"][:-1], r["per_replicate"][0]]}, "one entry per replicate"),
        (lambda r: {**r, "jaccard_to_final": {}}, "recomputation"),                       # an absent summary
        (lambda r: {**r, "n_valid": 200, "n_failed": 0, "status": "OK"} if r["n_failed"] else
         {**r, "status": "NE", "reason": "invented"}, "recomputation"),
        (lambda r: {**r, "inputs": {**r["inputs"], next(iter(r["inputs"])): "0" * 64}}, "input files changed"),
        (lambda r: {**r, "bootstrap_seed": 1}, "bootstrap seed"),
        (lambda r: {**r, "reproduction": {"status": "NOT_RUN"}}, "reproduces the frozen rulebook"),
        (lambda r: {**r, "audit_replicate": (r["audit_replicate"] + 1) % 200}, "audit replicate"),
        (lambda r: {**r, "fingerprint": "0" * 64}, "fingerprint"),
        (lambda r: fabricate(r, audit), "refitted again, differs"),
    ]
    try:
        for edit, message in cases:
            edited = edit(json.loads(original))
            path.write_text(json.dumps(edited), encoding="utf-8")
            if edited == rec:                                # the audit replicate already holds the frozen rules
                continue
            with pytest.raises(ContractError, match=message):
                stability.verify_refit_bootstrap(ctx, path, "cnxt_grid", 200)
    finally:
        path.write_bytes(original)
    stability.verify_refit_bootstrap(ctx, path, "cnxt_grid", 200)


def test_the_certification_population_is_one_pure_explicit_selection():
    """C23 P3/P4: one population object selects the rows, the target and the identity from explicit values (no
    context argument); a label consequent keeps its own observed-label anchors; equal counts over other identifiers
    give another identity; malformed identifiers, masks and frames refuse."""

    import inspect

    import numpy as np
    import pandas as pd

    from cxr_audit.provenance.hashing import hash_ids
    from cxr_audit.stageio.contract import ContractError
    from cxr_audit.stageio.evaluation import certification_population

    assert list(inspect.signature(certification_population).parameters) == ["pooled_ids", "anchors", "seen"]
    ids = ["s1", "s2", "s3", "s4", "s5"]
    anchors = np.array([True, False, True, True, False])
    pop = certification_population(ids, anchors)
    frame = pd.DataFrame({"sample_id": ids, "x": [0.1, 0.2, 0.3, 0.4, 0.5]})
    assert pop.selection == "anchor" and pop.ids == ["s1", "s3", "s4"]
    assert pop.rows(frame)["sample_id"].tolist() == pop.ids and pop.take(np.arange(5)).tolist() == [0, 2, 3]
    assert pop.identity() == {"selection": "anchor", "n": 3, "ordered_sample_ids_sha256": hash_ids(["s1", "s3", "s4"]),
                              "n_anchors": 3, "anchor_ids_sha256": hash_ids(["s1", "s3", "s4"]), "pooled_n": 5,
                              "pooled_ordered_sample_ids_sha256": hash_ids(ids)}
    a = certification_population(ids, anchors, seen=np.array([True, True, False, True, True]))
    b = certification_population(ids, anchors, seen=np.array([True, True, True, False, True]))
    assert a.selection == b.selection == "anchor_and_label_observed"
    assert (a.ids, b.ids) == (["s1", "s4"], ["s1", "s3"])
    assert a.identity()["n"] == b.identity()["n"] == 2                     # the same count over other rows ...
    assert a.identity()["ordered_sample_ids_sha256"] != b.identity()["ordered_sample_ids_sha256"]   # ... differs
    assert a.identity()["anchor_ids_sha256"] == pop.identity()["ordered_sample_ids_sha256"]
    anchors[0] = False                                                      # the population holds its own copy
    assert pop.ids == ["s1", "s3", "s4"]
    for pooled, anc, seen in [(["s1", "s1", "s3", "s4", "s5"], np.ones(5, bool), None),   # a repeated identifier
                              ([*ids[:4], 5], np.ones(5, bool), None),                     # a non-string identifier
                              (ids, np.ones(4, bool), None),                               # one mask entry short
                              (ids, np.ones(5, int), None),                                # not a Boolean mask
                              (ids, np.ones(5, bool), np.ones(5, int))]:                   # nor the label mask
        with pytest.raises(ContractError):
            certification_population(pooled, anc, seen=seen)
    with pytest.raises(ContractError, match="not the pooled rows"):
        pop.rows(frame.iloc[::-1].reset_index(drop=True))
    with pytest.raises(ContractError, match="frame rows"):
        pop.rows(frame.iloc[:4])
    with pytest.raises(ContractError, match="entries"):
        pop.take(np.arange(4))
