"""List a PadChest B2DROP share and write a fetch list (scripts/data/fetch.sh format).

Used for the PadChest-GR share (every release file) and, with --only/--max-bytes/--expected none, for the original
PadChest share, of which only the metadata table is fetched (acquire.sh padchest_meta).

B2DROP is a Nextcloud service. An unprotected share is readable without credentials at
<site>/public.php/dav/files/<token>/; a password-protected one at <site>/public.php/webdav/ with the share token
as the user name. The share details come from /cache/secrets (scripts/data/set_secret.sh) and are never printed.
The progression prior studies are excluded: the protocol never reads them.

    python scripts/data/b2drop_list.py --out /workspace/data/manifests/acquisition/padchest_gr.tsv \
        --listing /archive/padchest_gr/_share_listing.json
"""
from __future__ import annotations

import argparse
import json
import netrc
import pathlib
import re
import shlex
import sys
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

DAV = "{DAV:}"
EXCLUDE = re.compile(r"(^|/)PadChest_GR_progression_prior_studies(/|$)", re.IGNORECASE)
EXPECTED = ["grounded_reports_20240819.json", "master_table.csv.zip"] + [f"PadChest_GR.zip.{i:03d}" for i in range(1, 38)]
PROPFIND_BODY = (b'<?xml version="1.0"?><d:propfind xmlns:d="DAV:"><d:prop>'
                 b"<d:resourcetype/><d:getcontentlength/><d:getetag/><d:getlastmodified/></d:prop></d:propfind>")


def read_env(path: str) -> dict[str, str]:
    env = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if "=" in line:
                k, v = line.rstrip("\n").split("=", 1)
                env[k] = shlex.split(v)[0] if v else ""
    return env


def parse_multistatus(xml_bytes: bytes, root_path: str) -> list[dict]:
    """Return entries {rel, is_dir, bytes, etag, modified} relative to the share root path."""
    out = []
    for resp in ET.fromstring(xml_bytes).iter(f"{DAV}response"):
        href = urllib.parse.unquote(urllib.parse.urlparse(resp.findtext(f"{DAV}href", "")).path)
        if not href.startswith(root_path):
            raise ValueError(f"unexpected href outside the share root: {href}")
        rel = href[len(root_path):].strip("/")
        prop = None
        for ps in resp.iter(f"{DAV}propstat"):
            if "200" in (ps.findtext(f"{DAV}status") or ""):
                prop = ps.find(f"{DAV}prop")
        if prop is None:
            continue
        rtype = prop.find(f"{DAV}resourcetype")
        is_dir = rtype is not None and rtype.find(f"{DAV}collection") is not None
        length = prop.findtext(f"{DAV}getcontentlength")
        out.append({"rel": rel, "is_dir": is_dir, "bytes": int(length) if length and not is_dir else None,
                    "etag": prop.findtext(f"{DAV}getetag"), "modified": prop.findtext(f"{DAV}getlastmodified")})
    return out


def propfind(url: str, auth: tuple[str, str] | None) -> bytes:
    handlers = []
    if auth is not None:
        mgr = urllib.request.HTTPPasswordMgrWithPriorAuth()
        mgr.add_password(None, url, auth[0], auth[1], is_authenticated=True)
        handlers.append(urllib.request.HTTPBasicAuthHandler(mgr))
    opener = urllib.request.build_opener(*handlers)
    req = urllib.request.Request(url, data=PROPFIND_BODY, method="PROPFIND",
                                 headers={"Depth": "1", "Content-Type": "application/xml"})
    with opener.open(req, timeout=120) as r:
        return r.read()


def walk(base: str, root_path: str, auth: tuple[str, str] | None, max_depth: int | None = None) -> list[dict]:
    """All files of the share; folders deeper than max_depth (root = 0) are not listed."""
    files, todo, seen = [], [("", 0)], set()
    while todo:
        rel_dir, depth = todo.pop()
        if rel_dir in seen:
            continue
        seen.add(rel_dir)
        url = base + (urllib.parse.quote(rel_dir) + "/" if rel_dir else "")
        for e in parse_multistatus(propfind(url, auth), root_path):
            if e["rel"] == rel_dir or EXCLUDE.search(e["rel"]):
                continue
            if e["is_dir"]:
                if max_depth is None or depth + 1 <= max_depth:
                    todo.append((e["rel"], depth + 1))
            else:
                files.append(e)
    return sorted(files, key=lambda e: e["rel"])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--env", default="/cache/secrets/padchest_gr_share.env")
    ap.add_argument("--netrc", default="/cache/secrets/netrc")
    ap.add_argument("--dest-root", default="/archive/padchest_gr")
    ap.add_argument("--out", required=True, help="fetch list to write (TSV)")
    ap.add_argument("--listing", required=True, help="share listing JSON for provenance (no secrets)")
    ap.add_argument("--expected", choices=["padchest_gr", "none"], default="padchest_gr",
                    help="compare the listing with the documented PadChest-GR release files")
    ap.add_argument("--only", help="fetch only files whose share path matches this regular expression")
    ap.add_argument("--max-depth", type=int, help="list folders at most this deep (root = 0)")
    ap.add_argument("--max-bytes", type=int, help="never fetch a selected file larger than this")
    args = ap.parse_args(argv)

    env = read_env(args.env)
    host, prefix, token = env["PCGR_HOST"], env.get("PCGR_PREFIX", ""), env["PCGR_TOKEN"]
    site = f"{env.get('PCGR_SCHEME', 'https')}://{host}{prefix}"   # PCGR_SCHEME: test hook only
    if env.get("PCGR_HAS_PASSWORD") == "1":
        # Password-protected share: legacy public WebDAV, share token and password from netrc.
        login, _, password = netrc.netrc(args.netrc).authenticators(host) or (None, None, None)
        if login != token:
            sys.exit("netrc entry for the share host is missing or does not match the stored share")
        base, creds, auth_col = f"{site}/public.php/webdav/", (login, password or ""), "netrc"
    else:
        # Unprotected share (PadChest-GR on b2drop.bsc.es, Nextcloud 32): public WebDAV, no credential.
        base, creds, auth_col = f"{site}/public.php/dav/files/{urllib.parse.quote(token)}/", None, "none"
    listed = walk(base, urllib.parse.urlparse(base).path, creds, args.max_depth)
    only = re.compile(args.only) if args.only else None
    for e in listed:
        e["selected"] = only is None or bool(only.search(e["rel"]))
        if e["selected"] and args.max_bytes is not None and (e["bytes"] or 0) > args.max_bytes:
            e["selected"], e["skipped"] = False, "larger than --max-bytes"
    files = [e for e in listed if e["selected"]]

    for path in (args.out, args.listing):
        pathlib.Path(path).parent.mkdir(parents=True, exist_ok=True)
    expected = EXPECTED if args.expected == "padchest_gr" else []
    names = {e["rel"].rsplit("/", 1)[-1] for e in files}
    missing = [n for n in expected if n not in names]
    extra = sorted(names - set(expected)) if expected else []
    files.sort(key=lambda e: (e["bytes"] or 0, e["rel"]))   # small metadata files first, then the image parts
    with open(args.out, "w", encoding="utf-8", newline="\n") as fh:
        fh.writelines(f"{base}{urllib.parse.quote(e['rel'])}\t{args.dest_root}/{e['rel']}\t-\t{auth_col}\t{e['bytes']}\n"
                      for e in files)
    with open(args.listing, "w", encoding="utf-8", newline="\n") as fh:
        json.dump({"host": host, "files": listed, "expected_missing": missing, "unexpected": extra}, fh, indent=1)
    total = sum(e["bytes"] or 0 for e in files)
    print(f"listed={len(listed)} bytes_listed={sum(e['bytes'] or 0 for e in listed)} "
          f"files={len(files)} bytes={total} expected_missing={len(missing)} unexpected={len(extra)}")
    for e in files:
        if args.expected == "none":
            print(f"SELECTED {e['rel']} {e['bytes']}")
    for e in listed:
        if e.get("skipped"):
            print(f"SKIPPED {e['rel']} {e['bytes']} ({e['skipped']})")
    for n in missing:
        print(f"EXPECTED-BUT-ABSENT {n}")
    for n in extra:
        print(f"NOT-IN-EXPECTED-LIST {n}")
    return 0 if files else 1


if __name__ == "__main__":
    raise SystemExit(main())
