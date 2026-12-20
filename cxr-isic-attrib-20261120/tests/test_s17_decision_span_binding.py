"""R1 of the desk review of 0474b80: ``audit.decision_span`` reads the continuous logits and ``A`` of full/train and
full/test only through ``freeze.frozen_latent_table``, so every one of the six files is checked against its
FROZEN_RULES hash before it is parsed, and a refused input writes no audit output.

The slot, head and encoder authority is stubbed here (it is controlled on a built run root in
``test_stageio_freeze.py``); the transition, semantic gate, encoder and configuration are small stand-ins so the real
``audit.decision_span`` runs to its output."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("pyarrow")

from cxr_audit.audits import decision_span as ds
from cxr_audit.extract.latents import LatentTable
from cxr_audit.provenance import gating
from cxr_audit.provenance.hashing import sha256_file
from cxr_audit.stageio import audit, fitting, freeze
from cxr_audit.stageio.contract import ContractError
from cxr_audit.stageio.layout import Layout

CELL, HEAD, FIT_ID = "cnxt_grid", "Y_pcgr_core", "S06-cnxt_grid-s17-lr1e-04"
N_SUBSPACES = 20
ROWS = {"train": 40, "test": 30}


class _Row:
    """One head row of a stand-in ``model.head.linear.weight``."""

    def __init__(self, values):
        self.values = np.asarray(values, dtype=np.float64)

    def detach(self):
        return self

    def double(self):
        return self

    def numpy(self):
        return self.values


def data():
    rng = np.random.default_rng(3)
    beta = np.array([1.0, -0.5, 0.25, 0.0])
    out = {}
    for part, n in ROWS.items():
        A = rng.normal(size=(n, 4)).astype(np.float32)
        out[part] = (A, (A @ beta + 0.1 * rng.normal(size=n)).astype(np.float32))
    return out


def write(root, part, A, logit, *, fit_id=FIT_ID):
    table = LatentTable(cell_id=CELL, fit_id=fit_id, partition=part, checkpoint_sha256="1" * 64,
                        sample_ids=tuple(f"{part}{i}" for i in range(len(A))), A=A, logits=logit[:, None],
                        heads=(HEAD,))
    return table.to_parquet(Layout(root).latent(CELL, 17, "full", part))


def bind(monkeypatch, root, rels):
    marker = gating.FrozenRulesMarker(transitions={r: sha256_file(root / r) for r in rels}, cut_points={"c": "0" * 64},
                                      rulebooks={"r": "0" * 64}, tier_criteria_sha256="0" * 64)
    real = gating.read_marker
    monkeypatch.setattr(gating, "read_marker", lambda r, name: marker if name == gating.FROZEN_RULES else real(r, name))


def files(ctx):
    return [f.relative_to(ctx.root).as_posix() for part in ROWS
            for f in freeze.latent_files(ctx, CELL, 17, "full", part)]


@pytest.fixture
def run(tmp_path, monkeypatch):
    """Both bound tables and the stand-ins around them; returns the context, the data and the output path."""

    import cxr_audit.config
    import cxr_audit.transition.preprocess

    ctx = SimpleNamespace(root=tmp_path, layout=Layout(tmp_path), synthetic=True, registry=None)
    tables = data()
    for part, (A, logit) in tables.items():
        write(tmp_path, part, A, logit)
    bind(monkeypatch, tmp_path, files(ctx))
    monkeypatch.setattr(freeze, "_expected_slot", lambda ctx, cell, seed, fit: FIT_ID)
    monkeypatch.setattr(freeze, "_expected_heads", lambda ctx: (HEAD,))
    monkeypatch.setattr(freeze, "_frozen_encoder", lambda ctx, fid, sha: None)
    W = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0], [0.0, 0.0]])
    coords = SimpleNamespace(V=np.eye(4), sd=np.ones(4), keep=np.arange(4))
    monkeypatch.setattr(audit, "frozen", lambda ctx, path, marker: path)
    monkeypatch.setattr(audit, "load_transition", lambda path: SimpleNamespace(coords=coords, W=W, fitted=[True, True]))
    monkeypatch.setattr(audit, "read_json", lambda path: {"support": [{"target": "t0", "passed": True},
                                                                      {"target": "t1", "passed": True}]})
    monkeypatch.setattr(audit, "transition_targets", lambda reg: [SimpleNamespace(name=t) for t in ("t0", "t1")])
    model = SimpleNamespace(head=SimpleNamespace(linear=SimpleNamespace(weight=[_Row([1.0, -0.5, 0.25, 0.0])])))
    monkeypatch.setattr(audit, "_encoder", lambda ctx, cell: (model, "1" * 64, (HEAD,)))
    monkeypatch.setattr(cxr_audit.config, "load_v4", lambda name: {"decision_span": {"n_subspaces": N_SUBSPACES}})
    monkeypatch.setattr(cxr_audit.transition.preprocess, "apply_coordinates", lambda coords, A: A)
    out = Layout(tmp_path).audits(CELL, 17) / "decision_span_test.json"
    return ctx, tables, W, out


def span(ctx):
    n = ROWS["test"]
    draws = SimpleNamespace(codes=lambda patients: np.arange(len(patients)), counts=np.ones((3, n), dtype=np.int64),
                            replicates=3)
    patients = {f"test{i}": f"p{i}" for i in range(n)}
    return audit.decision_span(ctx, CELL, (HEAD,), split="test", patients=patients, draws=draws)


def test_the_bound_inputs_give_the_direct_decision_span_computation(run):
    ctx, tables, W, out = run
    got = span(ctx)[HEAD]
    (A_fit, l_fit), (A_eval, l_eval) = tables["train"], tables["test"]
    direct = ds.decision_span_audit(A_fit.astype(np.float64), l_fit.astype(np.float64), A_eval.astype(np.float64),
                                    l_eval.astype(np.float64), W, n_subspaces=N_SUBSPACES, seed=ds.NULL_SEED)
    assert got["status"] == "OK" and got["r2"] == pytest.approx(direct.r2)
    assert got["n_fit_rows"] == ROWS["train"] and got["n_eval_rows"] == ROWS["test"] and out.is_file()


SUPPORT = [{"target": "t0", "passed": True}, {"target": "t1", "passed": True}, {"target": "t2", "passed": False}]
JOINT = {"stage": "S13", "cell": CELL, "seed": 17, "n_train_rows": 40, "support": SUPPORT, "reconstruction": [],
         "not_fitted": [], "eligible_ranked": ["t0", "t1"]}
DATA_SUPPORT_ONLY = {"stage": "S13", "producer": fitting.DATA_SUPPORT_ONLY_PRODUCER, "cell": CELL, "seed": 17,
                     "n_train_rows": 40, "support": SUPPORT,
                     **dict.fromkeys(fitting.S13_RECONSTRUCTION_ITEMS, fitting.NOT_OBTAINED)}


@pytest.mark.parametrize("report", [JOINT, DATA_SUPPORT_ONLY], ids=["joint", "data_support_only"])
def test_f8_takes_the_passed_targets_from_the_support_of_either_s13_report(run, monkeypatch, report):
    """PI FINAL 20261111-1951 item 2: decision_span reads only ``support``, from the joint or the data-support-only
    report; the FROZEN_RULES binding of the read is unchanged (stubbed here as above)."""

    ctx, *_ = run
    monkeypatch.setattr(audit, "read_json", lambda path: report)
    got = span(ctx)[HEAD]
    assert got["targets"] == ["t0", "t1"] and got["status"] == "OK"
    assert fitting.support_passed(report) == {"t0", "t1"}                  # t2 failed the data-support gates


@pytest.mark.parametrize("report", [{**DATA_SUPPORT_ONLY, "producer": "another"},
                                    {**DATA_SUPPORT_ONLY, "eligible_ranked": ["t0"]}],
                         ids=["unknown_producer", "filled_reconstruction_item"])
def test_f8_refuses_an_s13_report_of_another_kind_before_any_output(run, monkeypatch, report):
    ctx, _, _, out = run
    monkeypatch.setattr(audit, "read_json", lambda path: report)
    with pytest.raises(ContractError, match="names another producer"):
        span(ctx)
    assert not out.exists()


def rehashed_logits(ctx, tables, monkeypatch):
    A, logit = tables["test"]
    moved = logit.copy()
    moved[0] = -moved[0] + 5.0                                   # A unchanged; the sidecar's logits hash updated
    write(ctx.root, "test", A, moved)
    return "logits_test.parquet changed after FROZEN_RULES"


def changed_fit_a(ctx, tables, monkeypatch):
    A, logit = tables["train"]
    write(ctx.root, "train", A + np.float32(0.5), logit)
    return "A_train.parquet changed after FROZEN_RULES"


def changed_sidecar(ctx, tables, monkeypatch):
    sidecar = Layout(ctx.root).latent(CELL, 17, "full", "test").with_suffix(".json")
    sidecar.write_text(sidecar.read_text(encoding="utf-8") + " ", encoding="utf-8")
    return "A_test.json changed after FROZEN_RULES"


def unbound_sidecar(ctx, tables, monkeypatch):
    bind(monkeypatch, ctx.root, [r for r in files(ctx) if not r.endswith("A_test.json")])
    return "A_test.json is not bound by FROZEN_RULES"


def wrong_fit_rebound(ctx, tables, monkeypatch):
    for part, (A, logit) in tables.items():                    # consistent, and every new hash bound
        write(ctx.root, part, A, logit, fit_id="S07-cnxt_grid-s17")
    bind(monkeypatch, ctx.root, files(ctx))
    return f"comes from fit S07-cnxt_grid-s17, not {FIT_ID}"


@pytest.mark.parametrize("tamper", [rehashed_logits, changed_fit_a, changed_sidecar, unbound_sidecar,
                                    wrong_fit_rebound])
def test_a_changed_unbound_or_misattributed_input_is_refused_before_any_output(run, monkeypatch, tamper):
    ctx, tables, _, out = run
    message = tamper(ctx, tables, monkeypatch)
    with pytest.raises(freeze.FreezeError, match=message):
        span(ctx)
    assert not out.exists()
