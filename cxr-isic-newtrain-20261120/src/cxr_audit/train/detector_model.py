"""The S09 detector network: torchvision's Faster R-CNN ResNet-50 FPN with one foreground class, built exactly as
SPECIFICATION.md §8.4 and ``configs/base_model/detector.yaml`` prescribe, plus its two deterministic execution forms.

Construction calls torchvision's own builder with ``weights=None``, ``weights_backbone=ResNet50_Weights.IMAGENET1K_V1``,
``trainable_backbone_layers=3`` and ``num_classes=2``, and passes ``min_size``, ``max_size``, ``box_score_thresh``,
``box_nms_thresh`` and ``box_detections_per_img`` as keyword arguments to the base class. The builder therefore keeps
its frozen batch norm and its layer freezing exactly. Weights are never downloaded at run time: the builder reads
the V1 file from a private torch hub directory that holds only the hash-verified staged copy, and the loaded backbone
is then compared tensor for tensor with that verified file. Afterwards the backbone's strided 1x1 downsample
convolutions get the execution form of §8.1.4 (``cxr_audit.models.backbones.subsample_strided_downsample``) and the
box pooler the sorted-accumulation RoIAlign backward (``cxr_audit.models.roi_align``).

:func:`resolved_defaults` lists every constructor default the built network actually uses. S09 writes it beside the
fit record; S10 places it at ``configs/detector.resolved.yaml`` (§8.4: "All constructor defaults resolved at runtime
are saved").
"""

from __future__ import annotations

import os
import shutil
import tempfile
from collections.abc import Mapping
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import urlparse

import torch
from torch import nn

ARCHITECTURE = "fasterrcnn_resnet50_fpn"
BACKBONE_ENUM = "ResNet50_Weights.IMAGENET1K_V1"
BASE_CLASS_KEYS = ("min_size", "max_size", "box_score_thresh", "box_nms_thresh", "box_detections_per_img")
DOWNSAMPLE_FORM = "subsample_then_conv1x1_stride1"
ROI_ALIGN_FORM = "sorted_index_put_accumulate"


class DetectorBuildError(PermissionError):
    """The detector cannot be built exactly as specified from verified weights; nothing is trained."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise DetectorBuildError(message)


def backbone_weights() -> Any:
    from torchvision.models import ResNet50_Weights

    return ResNet50_Weights.IMAGENET1K_V1


def weights_file_name() -> str:
    """``resnet50-0676ba61.pth``: the file name torchvision publishes the V1 weights under."""

    return PurePosixPath(urlparse(backbone_weights().url).path).name


def weights_hash_prefix() -> str:
    """The SHA-256 prefix torchvision embeds in the published file name (``resnet50-<prefix>.pth``)."""

    stem = PurePosixPath(weights_file_name()).stem
    prefix = stem.rsplit("-", 1)[-1]
    _require(len(prefix) >= 8 and all(c in "0123456789abcdef" for c in prefix),
             f"cannot read the SHA-256 prefix from torchvision's file name {weights_file_name()!r}")
    return prefix


def build_detector(weights_path: str | os.PathLike[str], weights_sha256: str, recipe: Mapping[str, Any]) -> nn.Module:
    """The Faster R-CNN of §8.4 from the hash-verified V1 backbone file, in both deterministic execution forms."""

    from torchvision.models.detection import fasterrcnn_resnet50_fpn
    from torchvision.ops import misc as misc_nn_ops

    from cxr_audit.models.backbones import (
        load_verified_state_dict,
        subsample_strided_downsample,
    )
    from cxr_audit.models.roi_align import install_deterministic_roi_align

    _require(recipe["architecture"] == ARCHITECTURE, f"only {ARCHITECTURE} is implemented")
    builder, base = dict(recipe["builder_args"]), dict(recipe["base_class_kwargs"])
    _require(builder.get("weights") is None and builder.get("weights_backbone") == BACKBONE_ENUM,
             f"the detector is built with weights=None and weights_backbone={BACKBONE_ENUM} (§8.4)")
    _require(set(base) == set(BASE_CLASS_KEYS), f"base-class keyword arguments must be exactly {BASE_CLASS_KEYS}")
    path = Path(weights_path)
    name = weights_file_name()
    _require(path.name == name, f"the V1 backbone weights are staged as {name}, not {path.name}")
    verified = load_verified_state_dict(path, weights_sha256)
    previous = torch.hub.get_dir()
    with tempfile.TemporaryDirectory(prefix="cxr-detector-hub-") as hub:
        checkpoints = Path(hub) / "checkpoints"
        checkpoints.mkdir()
        shutil.copyfile(path, checkpoints / name)
        torch.hub.set_dir(hub)
        try:
            model = fasterrcnn_resnet50_fpn(weights=None, weights_backbone=backbone_weights(), progress=False,
                                            trainable_backbone_layers=int(builder["trainable_backbone_layers"]),
                                            num_classes=int(builder["num_classes"]), **base)
        finally:
            torch.hub.set_dir(previous)
    body = model.backbone.body
    loaded = body.state_dict()
    _require(set(loaded) <= set(verified) and all(torch.equal(loaded[k], verified[k]) for k in loaded),
             "the builder's backbone differs from the hash-verified V1 file; refuse to train")
    _require(isinstance(body.bn1, misc_nn_ops.FrozenBatchNorm2d),
             "the pretrained backbone must keep torchvision's frozen batch norm")
    changed = subsample_strided_downsample(body)
    _require(changed == ["layer2.0.downsample.0", "layer3.0.downsample.0", "layer4.0.downsample.0"],
             f"the strided 1x1 downsample form must change layer2-layer4, changed {changed}")
    install_deterministic_roi_align()
    return model


def trainable_backbone_layers(model: nn.Module) -> list[str]:
    body = model.backbone.body
    return sorted({name.split(".")[0] for name, p in body.named_parameters() if p.requires_grad})


def resolved_defaults(model: nn.Module, recipe: Mapping[str, Any]) -> dict[str, Any]:
    """Every constructor value the built network uses (explicit and defaulted), as plain YAML/JSON values."""

    import torchvision

    from cxr_audit.models.roi_align import deterministic_roi_align_installed

    transform, rpn, roi = model.transform, model.rpn, model.roi_heads
    anchors, pool = rpn.anchor_generator, roi.box_roi_pool
    weights = backbone_weights()
    body = model.backbone.body

    def plain(value: Any) -> Any:
        if isinstance(value, str):
            return str(value)                    # also torch's TorchVersion, a str subclass
        if isinstance(value, (tuple, list)):
            return [plain(v) for v in value]
        if isinstance(value, Mapping):
            return {str(k): plain(v) for k, v in value.items()}
        return value.item() if hasattr(value, "item") else value

    return plain({
        "architecture": ARCHITECTURE, "builder": "torchvision.models.detection.fasterrcnn_resnet50_fpn",
        "torch": torch.__version__, "torchvision": torchvision.__version__,
        "builder_args": dict(recipe["builder_args"]), "base_class_kwargs": dict(recipe["base_class_kwargs"]),
        "weights_backbone": {"enum": BACKBONE_ENUM, "url": weights.url, "file": weights_file_name()},
        "num_classes": int(roi.box_predictor.cls_score.out_features),
        "transform": {"min_size": transform.min_size, "max_size": transform.max_size,
                      "image_mean": transform.image_mean, "image_std": transform.image_std,
                      "size_divisible": transform.size_divisible, "fixed_size": transform.fixed_size},
        "backbone": {"norm_layer": type(body.bn1).__name__, "trainable_layers": trainable_backbone_layers(model),
                     "fpn_out_channels": int(model.backbone.out_channels),
                     "fpn_extra_blocks": type(model.backbone.fpn.extra_blocks).__name__},
        "rpn": {"anchor_sizes": anchors.sizes, "aspect_ratios": anchors.aspect_ratios,
                "pre_nms_top_n": dict(rpn._pre_nms_top_n), "post_nms_top_n": dict(rpn._post_nms_top_n),
                "nms_thresh": rpn.nms_thresh, "fg_iou_thresh": rpn.proposal_matcher.high_threshold,
                "bg_iou_thresh": rpn.proposal_matcher.low_threshold,
                "batch_size_per_image": rpn.fg_bg_sampler.batch_size_per_image,
                "positive_fraction": rpn.fg_bg_sampler.positive_fraction, "score_thresh": rpn.score_thresh,
                "min_size": rpn.min_size},
        "roi_heads": {"featmap_names": pool.featmap_names, "output_size": pool.output_size,
                      "sampling_ratio": pool.sampling_ratio, "fg_iou_thresh": roi.proposal_matcher.high_threshold,
                      "bg_iou_thresh": roi.proposal_matcher.low_threshold,
                      "batch_size_per_image": roi.fg_bg_sampler.batch_size_per_image,
                      "positive_fraction": roi.fg_bg_sampler.positive_fraction,
                      "bbox_reg_weights": roi.box_coder.weights, "score_thresh": roi.score_thresh,
                      "nms_thresh": roi.nms_thresh, "detections_per_img": roi.detections_per_img},
        "execution_forms": {"strided_1x1_downsample": DOWNSAMPLE_FORM, "roi_align_backward": ROI_ALIGN_FORM,
                            "roi_align_installed": deterministic_roi_align_installed()},
    })
