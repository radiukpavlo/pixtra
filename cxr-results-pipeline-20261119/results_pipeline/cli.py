"""Command line: ``python -B -m results_pipeline {verify,build} ...`` (run from the clone root).

Exit status: 0 done; 2 refused (the reason is printed; nothing is written for a refused build).
"""

from __future__ import annotations

import argparse
import json
import sys

from .build import ISIC_PRIMARY_VARIANT, build, combine
from .common import ISIC_VARIANTS, RefuseError
from .release import load_release
from .slots_cxr import PERM_FIDELITY_BOOK


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="results_pipeline")
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("verify", help="verify one or more release folders; print their identity")
    v.add_argument("--release", action="append", required=True)
    v.add_argument("--allow-synthetic", action="store_true", help="tests and rehearsals only")
    b = sub.add_parser("build", help="build values, tables, figures and provenance from release folders")
    b.add_argument("--release", action="append", required=True)
    b.add_argument("--out", required=True, help="a new or empty folder outside every release folder")
    b.add_argument("--allow-synthetic", action="store_true", help="tests and rehearsals only")
    b.add_argument("--isic-test-variant", choices=ISIC_VARIANTS, default=ISIC_PRIMARY_VARIANT,
                   help="D5: the primary ISIC classifier (default full: plan l.507, config l.115 at 2ed2d89)")
    b.add_argument("--isic-config", default=None,
                   help="the ISIC study config file; must hash to the seed-1 receipt's config_sha256 and name the "
                        "same primary_classifier")
    b.add_argument("--format-json", default=None, help="number-format overrides (decision D1)")
    b.add_argument("--perm-fidelity-book", default=PERM_FIDELITY_BOOK,
                   help="the s12 rulebook of perm-fidelity-cnxt_grid (default primary_shared_geometry)")
    a = ap.parse_args(argv)
    try:
        if a.cmd == "verify":
            rels = [load_release(d, allow_synthetic=a.allow_synthetic) for d in a.release]
            combine(rels)                     # review M4: the cross-release checks of a build, before any output
            for r in rels:
                print(json.dumps({"folder": r.root.name, "study": r.study, "point": r.point, "seed": r.seed,
                                  "synthetic": r.synthetic, "manifest_sha256": r.manifest_sha256,
                                  "files": len(r.files)}, sort_keys=True))
            return 0
        summary = build(a.release, a.out, allow_synthetic=a.allow_synthetic, isic_test_variant=a.isic_test_variant,
                        format_path=a.format_json,
                        perm_fidelity_book=a.perm_fidelity_book, isic_config=a.isic_config)
        print(json.dumps(summary, sort_keys=True))
        return 0
    except RefuseError as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
