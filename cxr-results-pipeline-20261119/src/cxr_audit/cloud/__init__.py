"""Cloud compute under CPE-CXR-1 (ADR-0004 decisions 10-12, 31, 32 and 35).

``budget`` (projected-cost and compute-unit guards, ledgers), ``allowlist`` (upload policy), ``staging`` (S03, S10),
``colab`` (L4 pin and session ledger rows for S08 and the sandbox). ``modal_app`` is the Modal app ``cxr-train``; it imports ``modal``, which is not a project
dependency, so nothing in the package (CLI, tests) imports it. It runs only through ``uvx ... modal run``.
"""
