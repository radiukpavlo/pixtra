"""Build a fetch list (scripts/data/fetch.sh format) from a PhysioNet SHA256SUMS.txt.

Every selected file keeps its release-relative path under --dest-root and carries the release's SHA-256,
so fetch.sh verifies it on arrival. Selection is by regular expression (--include/--exclude) or by an exact
list of release-relative paths (--paths); a requested path absent from SHA256SUMS.txt is an error.

    python scripts/data/sums_to_list.py --sums .../SHA256SUMS.txt \
        --base https://physionet.org/files/mimic-cxr-jpg/2.1.0/ \
        --dest-root /workspace/data/restricted/mimic/mimic-cxr-jpg/2.1.0 --auth netrc \
        --include '^mimic-cxr-2\\.0\\.0-(metadata|split)\\.csv\\.gz$' > list.tsv
"""
from __future__ import annotations

import argparse
import posixpath
import re
import sys
import urllib.parse


def read_sums(path: str) -> dict[str, str]:
    sums: dict[str, str] = {}
    with open(path, encoding="utf-8") as fh:
        for n, line in enumerate(fh, 1):
            line = line.rstrip("\n")
            if not line.strip():
                continue
            # coreutils writes "<hash>  <path>" or "<hash> *<path>"; PhysioNet writes "<hash> <path>" (one space)
            m = re.fullmatch(r"([0-9a-f]{64}) (?:[ *])?(.+)", line)
            if not m:
                sys.exit(f"checksum line {n}: not a sha256sum line")
            rel = m.group(2).removeprefix("./")
            if rel in sums and sums[rel] != m.group(1):
                sys.exit("checksum list has conflicting hashes")
            sums[rel] = m.group(1)
    return sums


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sums", required=True)
    ap.add_argument("--base", required=True, help="release base URL ending in /")
    ap.add_argument("--dest-root", required=True)
    ap.add_argument("--auth", choices=["none", "netrc"], required=True)
    ap.add_argument("--include", action="append", default=[], help="regex on the release-relative path")
    ap.add_argument("--exclude", action="append", default=[], help="regex on the release-relative path")
    ap.add_argument("--paths", help="file with one release-relative path per line")
    args = ap.parse_args(argv)
    if not args.base.endswith("/"):
        ap.error("--base must end with /")
    if not (args.include or args.paths):
        ap.error("give --include and/or --paths")

    sums = read_sums(args.sums)
    chosen: dict[str, str] = {}
    if args.include:
        inc = [re.compile(p) for p in args.include]
        exc = [re.compile(p) for p in args.exclude]
        for rel, sha in sums.items():
            if any(p.search(rel) for p in inc) and not any(p.search(rel) for p in exc):
                chosen[rel] = sha
    if args.paths:
        missing = []
        with open(args.paths, encoding="utf-8") as fh:
            for line in fh:
                rel = line.strip().removeprefix("./")
                if not rel:
                    continue
                if rel in sums:
                    chosen[rel] = sums[rel]
                else:
                    missing.append(rel)
        if missing:
            sys.exit(f"{len(missing)} requested path(s) missing from checksum list")

    for rel in sorted(chosen):
        if rel.startswith("/") or ".." in rel.split("/"):
            sys.exit("unsafe release path")
        url = args.base + urllib.parse.quote(rel)
        dest = posixpath.join(args.dest_root, rel)
        sys.stdout.write(f"{url}\t{dest}\t{chosen[rel]}\t{args.auth}\t-\n")
    print(f"selected {len(chosen)} of {len(sums)} files", file=sys.stderr)
    return 0 if chosen else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception:  # noqa: BLE001 - private paths must never appear in tracebacks
        raise SystemExit("invalid or incomplete private checksum input (details withheld)") from None
