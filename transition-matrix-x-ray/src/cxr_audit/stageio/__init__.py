"""Stage I/O shared by S11-S17: the run-root layout (SPECIFICATION.md §14 "Repository and artifact layout") and the
reader of the S01 B-table contract (stream 1, ``cxr_audit.s01_B_contract/1``; coordination request of 18 October
2026, 23:17). The maths stays in the stage modules; this package only reads, validates, joins and writes.
"""
