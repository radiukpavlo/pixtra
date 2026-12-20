"""Networks of the v4 cells (ADR-0004 decisions 3-6).

``backbones`` (hash-verified ResNet-50 and ConvNeXt-Tiny trunks), ``heads`` (GAP and the 4 x 4 grid bottleneck),
``factory`` (``build_cell``), ``determinism`` (seeds, deterministic algorithms, IEEE FP32, numeric environment)
and ``qualify`` (S04). Submodules import torch; this package file does not, so ``import cxr_audit.models`` stays
cheap for the CLI.
"""
