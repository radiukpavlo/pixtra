"""``python -m cxr_audit`` is an alias of ``python -m cxr_audit.cli``."""

from cxr_audit.cli import main

raise SystemExit(main())
