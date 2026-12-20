"""S04 training-step qualification producer (review 1420 launch holds; review 2237): the production fit path on
synthetic tensors for every cell and the S09 detector, the steady-state memory probe and the timed-peak margin, the
calibrated detector trunk (the non-finite loss of attempt S04-train-qualify-20261019T200757Z), the recorded failures,
the ported sorted RoIAlign backward, and the standard-library derivation that the wave reader repeats. CPU only,
64- to 128-pixel canvases, no loader workers, tmp directories only; no Modal call."""
from __future__ import annotations

import copy
import math
from datetime import datetime, timedelta

import numpy as np
import pytest
from conftest import require_module

torch = pytest.importorskip("torch")
tq = require_module("cxr_audit.models.train_qualify")
wj = require_module("cxr_audit.cloud.wave_journal")
factory = require_module("cxr_audit.models.factory")
fit_spec = require_module("cxr_audit.train.fit_spec")
config = require_module("cxr_audit.config")
roi_align = require_module("cxr_audit.models.roi_align")
detector_mod = require_module("cxr_audit.train.detector")
pretrain_core = require_module("cxr_audit.train.pretrain_core")
determinism = require_module("cxr_audit.models.determinism")


@pytest.fixture
def restore_numerics():
    saved = (torch.are_deterministic_algorithms_enabled(), torch.backends.cudnn.deterministic,
             torch.backends.cudnn.benchmark, torch.get_float32_matmul_precision())
    yield
    torch.use_deterministic_algorithms(saved[0])
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = saved[1], saved[2]
    torch.set_float32_matmul_precision(saved[3])


def tiny_configs():
    """The study configs with a 64-pixel canvas and effective batches of 4 (microbatch candidates 2 and 4)."""

    finetune, models = copy.deepcopy(config.load_v4("finetune")), copy.deepcopy(config.load_v4("models"))
    detector = copy.deepcopy(config.load_yaml(config.repo_root() / wj.DETECTOR_CONFIG))
    finetune["input"]["canvas"] = models["input"]["canvas_finetune"] = 64
    finetune["effective_batch"], finetune["microbatch_candidates"] = 4, [2, 4]
    detector["base_class_kwargs"].update(min_size=64, max_size=64)
    detector["training"]["effective_batch"] = 4
    return finetune, models, detector


def _utc(value: str, seconds: float) -> str:
    moment = datetime.fromisoformat(value) + timedelta(seconds=seconds)
    return moment.strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def evidence_for(report, *, lag=0.3, same_app=False):
    """Synthetic submission and collection for a report: the submitting client closes ``lag`` seconds after its
    pending_utc (the reader compares no time of the workstation's clock with one of the container's)."""

    pending = _utc(report["started_utc"], -1.0)
    closed = _utc(pending, lag)
    submission = {"schema": wj.QUALIFICATION_SUBMISSION_SCHEMA, "state": "spawned", "call_id": "fc-synthetic",
                  "app_id": "ap-" + "S" * 22, "pending_utc": pending, "client_closed_utc": closed,
                  "authorization": "synthetic test"}
    collection = {"schema": wj.QUALIFICATION_COLLECTION_SCHEMA, "call_id": "fc-synthetic",
                  "app_id": "ap-" + ("S" if same_app else "C") * 22, "outcome": "completed",
                  "started_utc": _utc(closed, 1.0), "collected_utc": _utc(closed, 2.0)}
    return submission, collection


def with_long_run(report, seconds=120.0):
    """The report with its finish moved to ``seconds`` after its start if it ran shorter: the CPU run is shorter than
    the survival margin (a stand-in, not a measurement)."""

    out = copy.deepcopy(report)
    span = (datetime.fromisoformat(out["finished_utc"]) - datetime.fromisoformat(out["started_utc"])).total_seconds()
    out["finished_utc"] = _utc(out["started_utc"], max(span, seconds))
    return out


# The grid cells need the 512-pixel canvas (a 16 x 16 last-stage map), too slow on the CPU; the gap cells take the
# same production path at 64 pixels.
TINY_CELLS = ("rn50_gap", "cnxt_gap")


def with_grid_stand_ins(report):
    """The tiny report with each grid cell's entry copied from its backbone's gap cell, so that the reader's exact-scope
    derivation can run on a CPU report (the copies are stand-ins, not measurements)."""

    out = copy.deepcopy(report)
    out["cells"]["rn50_grid"] = copy.deepcopy(out["cells"]["rn50_gap"])
    out["cells"]["cnxt_grid"] = copy.deepcopy(out["cells"]["cnxt_gap"])
    return out


def run_tiny(**changes):
    finetune, models, detector = tiny_configs()
    options = {"cells": TINY_CELLS, "train_rows": 8, "validation_rows": 4, "epochs": 2,
               "probe_images": 4, "n_heads": 3, "workers": 0, "finetune_cfg": finetune, "models_cfg": models,
               "detector_cfg": detector, **changes}
    return tq.run_training_qualification("cpu", **options), (finetune, models, detector)


def _projection(cell, epochs, train_rows=8, eval_rows=4):
    first, second = cell["epochs"]
    train, val = second["train_seconds"] / train_rows, second["eval_seconds"] / eval_rows
    return (cell["setup_seconds"] + max(0.0, first["train_seconds"] - train_rows * train)
            + max(0.0, first["eval_seconds"] - eval_rows * val)
            + epochs * (wj.PLANNED_TRAIN_ROWS * train + wj.PLANNED_VALIDATION_SELECT_ROWS * val
                        + max(e["checkpoint_seconds"] for e in cell["epochs"])))


def test_qualified_entries_are_both_backbones_and_the_detector():
    assert set(wj.CLASSIFIER_BACKBONES) == {c.backbone for c in factory.CELLS.values()}
    assert set(wj.QUALIFIED_BACKBONES) == set(wj.CLASSIFIER_BACKBONES) | {"detector"}
    assert set(wj.REQUIRED_BACKBONES) == set(fit_spec.STAGE_ROLES) | {"S09"}
    assert tq.QUALIFICATION_REPORT_SCHEMA == wj.QUALIFICATION_REPORT_SCHEMA
    assert wj.QUALIFIED_CELLS == {**{c: spec.backbone for c, spec in factory.CELLS.items()}, "detector": "detector"}
    assert wj.DETECTOR_SPEC_SCHEMA == detector_mod.DETECTOR_SPEC_SCHEMA and tq.MEMORY_FRACTION == wj.MEMORY_FRACTION


def test_cpu_training_qualification_measures_both_backbones_and_the_detector(restore_numerics):
    report, (finetune, models, detector) = run_tiny()
    assert report["passed"] is True and report["failures"] == []
    assert report["ieee_fp32"] is True and report["deterministic_algorithms"] is True
    assert report["microbatch_by_backbone"] == {"convnext_tiny": 4, "resnet50": 4, "detector": 4}
    assert [p["phase"] for p in report["phases"]] == ["probe:rn50_gap", "probe:cnxt_gap", "synthetic-data",
                                                      "fit:rn50_gap", "fit:cnxt_gap", "probe:detector",
                                                      "fit:detector", "done"]
    assert report["total_memory_bytes"] is None and report["settings"]["memory_fraction"] == wj.MEMORY_FRACTION
    assert report["recipe"]["detector"] == {"effective_batch": 4, "epochs": 30, "seed": 17,
                                            "microbatch_candidates": [2, 4]}
    for cell in report["cells"].values():
        assert [p["microbatch"] for p in cell["probe"]] == [2, 4] and all(p["fits"] for p in cell["probe"])
        assert all(p["optimizer_state_initialized"] is True for p in cell["probe"])
        assert all("peak_memory_bytes" in p for p in cell["probe"])          # None on the CPU, bytes on the L40S
        assert [e["epoch"] for e in cell["epochs"]] == [1, 2]
        assert all(e["train_images"] == 8 and e["eval_images"] == 4 and e["optimizer_steps"] == 2
                   for e in cell["epochs"])
    submission, collection = evidence_for(report)
    with pytest.raises(wj.WaveJournalError, match="exactly the cells"):          # the reader needs every cell
        wj.training_qualification_measured(report, submission, collection, finetune_cfg=finetune, models_cfg=models,
                                           detector_cfg=detector)
    report = with_long_run(with_grid_stand_ins(report))
    measured = wj.training_qualification_measured(report, submission, collection, finetune_cfg=finetune,
                                                  models_cfg=models, detector_cfg=detector)
    by_backbone = measured["fit_wall_seconds_by_backbone"]
    assert set(by_backbone) == {"convnext_tiny", "resnet50", "detector"}
    assert measured["microbatch_by_backbone"]["detector"] == 4
    assert measured["fit_wall_seconds_max"] == max(by_backbone.values())
    assert measured["proposed_timeout_s"] == math.ceil(2.5 * measured["fit_wall_seconds_max"])
    assert measured["strict_fp32_verified"] is True and measured["gpu"] is None          # CPU: not the L40S
    assert measured["detached_survival_verified"] is True and measured["cross_app_collect_verified"] is True
    assert by_backbone["resnet50"] == pytest.approx(max(_projection(report["cells"][c], 40)
                                                        for c in ("rn50_grid", "rn50_gap")))
    assert by_backbone["detector"] == pytest.approx(_projection(report["cells"]["detector"], 30))
    other = copy.deepcopy(detector)
    other["training"]["epochs"] = 31
    with pytest.raises(wj.WaveJournalError, match="other finetune/models/detector configs"):
        wj.training_qualification_measured(report, submission, collection, finetune_cfg=finetune, models_cfg=models,
                                           detector_cfg=other)
    span = (datetime.fromisoformat(report["finished_utc"])
            - datetime.fromisoformat(report["started_utc"])).total_seconds()
    for lag, same_app, key in ((span - 30.0, False, "detached_survival_verified"),        # at most 30 s after close
                               (0.3, True, "cross_app_collect_verified")):
        submission, collection = evidence_for(report, lag=lag, same_app=same_app)
        assert wj.training_qualification_measured(report, submission, collection, finetune_cfg=finetune,
                                                  models_cfg=models, detector_cfg=detector)[key] is False


def test_a_failed_probe_is_recorded_and_never_qualifies(monkeypatch, restore_numerics):
    failed = {"fits": False, "error": "OutOfMemoryError: synthetic"}
    monkeypatch.setattr(tq, "_probe", lambda cell_id, mb, **_: {"microbatch": mb, **failed})
    monkeypatch.setattr(tq, "_detector_probe", lambda mb, **_: {"microbatch": mb, **failed})
    report, (finetune, models, detector) = run_tiny()
    assert report["passed"] is False
    assert report["microbatch_by_backbone"] == {"convnext_tiny": None, "resnet50": None, "detector": None}
    assert len(report["failures"]) == 3 and all("epochs" not in c for c in report["cells"].values())
    submission, collection = evidence_for(report)
    with pytest.raises(wj.WaveJournalError, match="did not pass"):
        wj.training_qualification_measured(report, submission, collection, finetune_cfg=finetune, models_cfg=models,
                                           detector_cfg=detector)


def test_the_qualified_detector_is_built_as_production_builds_it():
    _, _, detector = tiny_configs()
    model = tq._detector(detector)
    frozen = type(model.backbone.body.bn1).__name__
    trainable = {n.split(".")[2] for n, p in model.backbone.body.named_parameters(prefix="backbone.body")
                 if p.requires_grad}
    assert frozen == "FrozenBatchNorm2d" and trainable == {"layer2", "layer3", "layer4"}    # 3 trainable layers
    assert type(model.backbone.body.layer2[0].downsample[0]).__name__ == "Subsampled1x1"
    assert model.transform.min_size == (64,) and model.roi_heads.box_predictor.cls_score.out_features == 2
    broken = copy.deepcopy(detector)
    broken["training"]["execution_form"]["roi_align_backward"] = "native_atomic_add"
    with pytest.raises(ValueError, match="execution forms"):
        tq._detector(broken)


def test_the_ported_sorted_roi_align_backward_matches_the_native_gradient(restore_numerics):
    gen = torch.Generator().manual_seed(3)
    feat = torch.randn(2, 8, 24, 24, generator=gen)
    k = 40
    xy = torch.rand(k, 2, generator=gen) * 180
    wh = torch.rand(k, 2, generator=gen) * 75 + 2
    rois = torch.cat([torch.randint(0, 2, (k, 1), generator=gen).float(), xy, xy + wh], 1)
    rois[:3, 1:] = torch.tensor([-10.0, -10.0, 210.0, 210.0])                       # boxes crossing the border
    g_out = torch.randn(k, 8, 7, 7, generator=gen)
    x = feat.clone().requires_grad_(True)
    native = torch.ops.torchvision.roi_align(x, rois, 0.125, 7, 7, 2, False)
    native.backward(g_out)
    torch.use_deterministic_algorithms(True)                      # as in every fit: index_put_ then sorts
    grads = []
    for _ in range(2):
        y = feat.clone().requires_grad_(True)
        out = roi_align.sorted_roi_align(y, rois, 7, spatial_scale=0.125, sampling_ratio=2)
        out.backward(g_out)
        grads.append(y.grad.detach().clone())
    assert torch.equal(out.detach(), native.detach())
    assert float(torch.linalg.norm(grads[0] - x.grad) / torch.linalg.norm(x.grad)) <= 1e-5
    assert torch.equal(grads[0], grads[1])


# ----------------------------------------------------------------------------- review 2237 and attempt 1


def test_the_memory_probe_measures_with_initialized_optimizer_state(monkeypatch, restore_numerics):
    """Review 2237 item 2: one step on one microbatch creates the AdamW state, then the peak is reset and the 100-image
    step is measured; every forward of the measured step runs with the state resident."""

    finetune, models, _ = tiny_configs()
    recipe = fit_spec.recipe_from_config(finetune, models)
    events, holder = [], {}

    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(3 * 8 * 8, 2)

        def forward(self, x):
            events.append(("forward", bool(holder["optimizer"].state)))
            return self.linear(x.flatten(1))

    real_make, real_step = pretrain_core.make_optimizer, pretrain_core.optimizer_step

    def make(model, cfg):
        holder["optimizer"] = real_make(model, cfg)
        return holder["optimizer"]

    def step(model, optimizer, batches, device):
        events.append(("step", len(batches)))
        return real_step(model, optimizer, batches, device)

    monkeypatch.setattr(tq, "_cell", lambda *a, **k: Tiny())
    monkeypatch.setattr(pretrain_core, "make_optimizer", make)
    monkeypatch.setattr(pretrain_core, "optimizer_step", step)
    monkeypatch.setattr(tq, "_reset_peak", lambda dev: events.append(("reset", None)))
    out = tq._probe("rn50_gap", 4, recipe=recipe, models_cfg=models, dev=torch.device("cpu"), canvas=8, n_heads=2,
                    images=100, seed=17)
    assert out["fits"] and out["loss_finite"] and out["optimizer_state_initialized"] is True
    reset = events.index(("reset", None))
    assert events[:reset] == [("step", 1), ("forward", False)]                     # the warm-up creates the state
    assert events[reset + 1] == ("step", 25)
    assert events[reset + 2:] == [("forward", True)] * 25                            # the measured step: steady state


def test_the_detector_probe_measures_with_initialized_momentum(monkeypatch, tmp_path, restore_numerics):
    finetune, models, detector = tiny_configs()
    recipe = fit_spec.recipe_from_config(finetune, models)
    shard = tmp_path / "probe.npy"
    np.save(shard, np.random.default_rng(0).random((4, 64, 64), dtype=np.float32), allow_pickle=False)
    events, real_step = [], tq._detection_step

    def step(model, optimizer, group, dev):
        events.append((len(group), bool(optimizer.state)))
        return real_step(model, optimizer, group, dev)

    monkeypatch.setattr(tq, "_detection_step", step)
    monkeypatch.setattr(tq, "_reset_peak", lambda dev: events.append("reset"))
    out = tq._detector_probe(2, det_cfg=detector, recipe=recipe, dev=torch.device("cpu"), shard=str(shard), images=4,
                             seed=17)
    assert out["fits"] and out["optimizer_state_initialized"] is True
    assert events == [(1, False), "reset", (2, True)]


@pytest.mark.parametrize(("timed_peak", "expected_pass"), [(80, True), (95, False)])
def test_the_timed_peak_keeps_the_ten_percent_margin(monkeypatch, restore_numerics, timed_peak, expected_pass):
    """Review 2237 item 2 (the reviewer's control-flow probe): synthetic capacity 100, probe peak 50, timed peak 80
    passes and 95 fails; ``cuda`` is a device label only, every CUDA path is replaced."""

    from cxr_audit.train.finetune import configure_numerics

    finetune, models, detector = tiny_configs()
    flags = configure_numerics(17, fit_spec.recipe_from_config(finetune, models))
    monkeypatch.setattr(determinism, "numeric_environment", lambda dev: {
        "device": "cuda", "gpu_name": "NVIDIA L40S", "gpu_total_memory_bytes": 100, "flags": flags})
    monkeypatch.setattr(tq, "_probe", lambda cell, mb, **kw: {
        "microbatch": mb, "images": 100, "fits": True, "loss_finite": True, "optimizer_state_initialized": True,
        "peak_memory_bytes": 50, "total_memory_bytes": 100, "seconds": 1.0})
    monkeypatch.setattr(tq, "_timed_fit", lambda *a, **kw: {
        "setup_seconds": 1.0, "peak_memory_bytes": timed_peak, "epochs": [
            {"epoch": e, "optimizer_steps": 2, "train_images": 8, "train_seconds": 1.0, "eval_images": 4,
             "eval_seconds": 1.0, "checkpoint_seconds": 1.0, "wall_seconds": 3.0} for e in (1, 2)]})
    report = tq.run_training_qualification("cuda", cells=("rn50_gap", "cnxt_gap"), train_rows=8, validation_rows=4,
                                           epochs=2, probe_images=100, n_heads=2, workers=0, detector=False,
                                           finetune_cfg=finetune, models_cfg=models, detector_cfg=detector)
    assert report["total_memory_bytes"] == 100 and report["passed"] is expected_pass
    assert any("timed peak 95" in f for f in report["failures"]) is (not expected_pass)
    assert tq._timed_peak_failures({"a": {"epochs": [], "peak_memory_bytes": None}}, 100)    # missing on the GPU
    assert tq._timed_peak_failures({"a": {"epochs": [], "peak_memory_bytes": None}}, None) == []   # the CPU


def _uncalibrated_trunk(seed):
    """The trunk of 5e5f4a4..d282906: a random ResNet-50 with fresh (identity) FrozenBatchNorm2d statistics."""

    from torchvision.models import resnet50
    from torchvision.ops.misc import FrozenBatchNorm2d

    return resnet50(weights=None, norm_layer=FrozenBatchNorm2d)


def _synthetic_sgd(model, detector, tmp_path, steps, side=128, batch=2):
    """``steps`` SGD steps of detector.yaml's optimizer on the producer's synthetic detection rows."""

    shard = tmp_path / f"rows-{side}.npy"
    np.save(shard, np.random.default_rng(0).random((steps * batch, side, side), dtype=np.float32), allow_pickle=False)
    data = tq._SyntheticDetection(str(shard), steps * batch, 17)
    loader = tq._detection_loader(data, batch, workers=0, seed=17, shuffle=False, dataloader={})
    optimizer = tq._detector_optimizer(model, detector["training"])
    model.train()
    losses = []
    with tq._deterministic_roi_align():
        for images, targets in loader:
            loss, _ = tq._detection_step(model, optimizer, [(images, targets)], torch.device("cpu"))
            losses.append(loss)
            if not math.isfinite(loss):
                break
    return losses


def test_the_uncalibrated_detector_trunk_reproduces_the_non_finite_loss(monkeypatch, tmp_path, restore_numerics):
    """Attempt S04-train-qualify-20261019T200757Z stopped with a non-finite detector loss. Source-level reproducer: the
    previous random trunk with identity frozen statistics, at detector.yaml's unchanged SGD rate, momentum and weight
    decay, explodes within a few steps; the calibrated trunk, with the same graph and recipe, stays finite."""

    from cxr_audit.train.finetune import configure_numerics

    finetune, models, detector = tiny_configs()
    detector["base_class_kwargs"].update(min_size=128, max_size=128)
    recipe = fit_spec.recipe_from_config(finetune, models)
    assert detector["training"]["learning_rate"] == config.load_yaml(
        config.repo_root() / wj.DETECTOR_CONFIG)["training"]["learning_rate"]                 # the frozen recipe
    configure_numerics(17, recipe)
    with monkeypatch.context() as patch:
        patch.setattr(tq, "_calibrated_resnet50", _uncalibrated_trunk)
        broken = _synthetic_sgd(tq._detector(detector, 17), detector, tmp_path, steps=6)
    assert not all(math.isfinite(v) and v < 1e3 for v in broken), broken                   # reproduced
    configure_numerics(17, recipe)
    fixed = _synthetic_sgd(tq._detector(detector, 17), detector, tmp_path, steps=12)
    assert len(fixed) == 12 and all(math.isfinite(v) and v < 50.0 for v in fixed), fixed


def test_the_calibrated_trunk_has_measured_frozen_statistics(restore_numerics):
    from torchvision.ops.misc import FrozenBatchNorm2d

    torch.manual_seed(17)
    net = tq._calibrated_resnet50(17)
    norms = [m for m in net.modules() if isinstance(m, (torch.nn.BatchNorm2d, FrozenBatchNorm2d))]
    assert norms and all(type(m) is FrozenBatchNorm2d for m in norms)
    assert not torch.equal(net.bn1.running_var, torch.ones_like(net.bn1.running_var))
    torch.manual_seed(17)
    raw = _uncalibrated_trunk(17).eval()
    x = (torch.rand(2, 3, 128, 128) - 0.45) / 0.225
    with torch.no_grad():
        calibrated = float(net.eval()(x).abs().mean())
        identity = float(raw(x).abs().mean())
    assert math.isfinite(calibrated) and identity > 5 * calibrated                            # the scale it removes
