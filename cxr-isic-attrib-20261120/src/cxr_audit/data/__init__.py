"""Cohort adapters, canvases and splits (SPECIFICATION.md §4, §7, §8.2, §12).

``padchest_gr`` (S01), ``rsna`` and ``mimic`` (external cohorts; S17, S18), ``chexpert`` (pretraining-only source,
D25), ``chexmask`` (auxiliary mask tier), ``canvas`` (S02) and ``splits`` (partitions and the leakage firewall).
Restricted data are read only on the workstation, through ``configs/source_bindings/*.json``.
"""
