"""CXR-TRANS-AUDIT v4: research-only transition-matrix audit of frozen chest-radiograph classifiers.

Design: ``SPECIFICATION.md`` 4.0.0 and its binding interview record
``docs/adr/0004-v4-semantic-ready-network-and-cloud-compute.md`` (implementation contract in the annex).
One CLI drives the readiness-gated stage graph S00-S20: ``python -m cxr_audit.cli stages``.

Importing the package is side-effect free and needs only the standard library; torch, numpy and Modal are
imported lazily by the modules that need them.
"""

__version__ = "0.1.0.dev0"
