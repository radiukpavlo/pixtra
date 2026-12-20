"""Provenance: hashing, row alignment, run manifests, fit records, freeze markers, the partition gate and the
blocked-artifact protocol (SPECIFICATION.md §14). Standard library only.

The names re-exported here are the v3 acceptance-test interface (``tests/test_contract_and_alignment.py``,
``tests/test_inference_routes.py``).
"""

from cxr_audit.provenance.alignment import AlignmentError, assert_aligned
from cxr_audit.provenance.sealing import synthetic_frozen_bundle
from cxr_audit.provenance.status import read_status, write_blocked

__all__ = ["AlignmentError", "assert_aligned", "read_status", "synthetic_frozen_bundle", "write_blocked"]
