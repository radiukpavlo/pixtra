
"""Export only the approved frozen clean-subset primary melanoma AUROC."""
import argparse
import csv
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import sys

FINAL_SHA = "424267dec25ee4d010c03b0f106fab6dff8a8b45eabfe133cff2aa5cc8b481a5"
COORD = Path("__R1_COORDINATION_ROOT__")
FINAL = COORD / "requests/20261212-0005_PI_R1_GAP_AUDIT_2_BATCH_H1_ROW_H2_SHORT_M3_FROZEN_VALUE_M4_LETTER_SUPP_H4_M5_M7_FINAL.md"
PRIVATE = Path("__R1_R1_PRIVATE_WORK__")
RELEASE = COORD / "evidence/20261120-155209Z_RESULTS_RELEASE_ISIC_test_opening"
MANIFEST_SHA = "7853097c1d3ceef172b4b75c2e747605a0f9f7611846ba944348d621dc282378"
MEMBER = "results/test_opening/TEST_RESULTS.json"
MEMBER_SHA = "a12c43d8f961efdda612380e7c51053d2e403b4cb582b832ca6f27aee09319d4"
POINTER = "/results/clean_subset/cells/cnxt_grid/classification/full/Y_melanoma/auroc"
PARENT = PRIVATE / "values_stage_20261211T201449Z_s16_launch_in_change" / "r1"
PARENT_SHA = "80299577889528f55379215987277aa85906ca0c42cf90d9aeb085129e26de17"
TABLE = "tables/supp_r1_amendment_log_rows.tex"
AMEND_PROV = "provenance/r1_amendment_provenance.json"
RECEIPT = "PRIVATE_COMPLETE.json"
BIND = "r1_values_bind.tex"
ASSET = "values/r1_isic_m3_clean_auroc.tex"
SLOT = "r1-isic-test-clean-auroc-mel-cnxt-grid"
ABSENT = object()


def sha(data):
    return sha256(data).hexdigest()


def checked(path, expected):
    data = path.read_bytes()
    if sha(data) != expected:
        raise ValueError("pin mismatch")
    return data


def now():
    return datetime.now(timezone.utc)


def json_data(value):
    return (json.dumps(value, indent=2, sort_keys=True) + "\n").encode("ascii")


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        f.write(data)


def select(doc):
    leaf = doc
    for key in POINTER.removeprefix("/").split("/"):
        if isinstance(leaf, dict) and (leaf.get("ne") is True or leaf.get("status") == "NE"):
            return "NE", None
        if not isinstance(leaf, dict) or key not in leaf:
            return "absent", None
        leaf = leaf[key]
    if leaf is None or (isinstance(leaf, dict) and
                        (leaf.get("ne") is True or leaf.get("status") == "NE" or
                         ("value" in leaf and leaf["value"] is None))):
        return "NE", None
    if not isinstance(leaf, dict) or "value" not in leaf or "ci95" not in leaf:
        raise ValueError("malformed frozen point/interval envelope")
    value, ci = leaf["value"], leaf["ci95"]
    if not probability(value):
        raise ValueError("invalid point")
    if ci is None and leaf.get("interval_ne") is True:
        return "NE", {"value": value, "ci95": None, "interval_ne": True}
    if not isinstance(ci, list) or len(ci) != 2 or not all(probability(x) for x in ci) or ci[0] > ci[1]:
        raise ValueError("invalid interval")
    return "finite", {"value": value, "ci95": ci, "interval_ne": False}


def probability(value):
    return type(value) in (int, float) and math.isfinite(value) and 0 <= value <= 1


def mock(leaf):
    for key in reversed(POINTER.removeprefix("/").split("/")):
        leaf = {key: leaf}
    return leaf


def precheck_inputs(args):
    checked(FINAL, FINAL_SHA)
    amendment = checked(args.amendment, args.amendment_sha)
    first_line = amendment.splitlines()[0].decode("ascii")
    match = re.fullmatch(r"# (\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ) Round 1 M3 post hoc reporting amendment", first_line)
    if not match:
        raise ValueError("amendment timestamp")
    start = datetime.fromisoformat(match[1].replace("Z", "+00:00"))
    if start >= now():
        raise ValueError("amendment must precede precheck")
    manifest = json.loads(checked(RELEASE / "RELEASE.json", MANIFEST_SHA))
    match = [m for m in manifest["files"] if m["path"] == MEMBER]
    if match != [{"path": MEMBER, "bytes": 861162, "sha256": MEMBER_SHA}]:
        raise ValueError("aggregate manifest binding")
    member = (RELEASE / MEMBER).resolve(strict=True)
    if not member.is_relative_to(RELEASE.resolve()) or member.stat().st_size != 861162:
        raise ValueError("aggregate metadata mismatch")
    receipt = json.loads(checked(PARENT / RECEIPT, PARENT_SHA))
    if receipt["schema"] != "pixtra.r1.values_stage/1":
        raise ValueError("parent receipt schema")
    for rel, digest in receipt["files"].items():
        file = (PARENT / rel).resolve(strict=True)
        if not file.is_relative_to(PARENT):
            raise ValueError("parent receipt path")
        data = checked(file, digest)
        if rel.endswith(".tex") and ("{" + SLOT + "}").encode("ascii") in data:
            raise ValueError("new slot is already in parent")
    resolved = args.output.resolve()
    if resolved == PRIVATE.resolve() or not resolved.is_relative_to(PRIVATE.resolve()) or resolved.exists():
        raise ValueError("create-only private output required")
    return resolved, member, receipt, start


def render(result, metric):
    if result == "NE":
        return "NE"
    lo, hi = metric["ci95"]
    return f"{metric['value']:.3f} [{lo:.3f}, {hi:.3f}]"


def stage(out, receipt, start, amendment, amendment_hash, result, metric):
    target = out / "r1"
    files = receipt["files"]
    prior_table = checked(PARENT / TABLE, files[TABLE])
    prior_prov = json.loads(checked(PARENT / AMEND_PROV, files[AMEND_PROV]))
    prior_bind = checked(PARENT / BIND, files[BIND])
    for rel, pin in sorted(files.items()):
        if rel not in {TABLE, AMEND_PROV, BIND}:
            write(target / rel, checked(PARENT / rel, pin))
    date = start.strftime("%Y-%m-%d").replace("-", r"-\allowbreak{}")
    study = "Post hoc reporting of the frozen clean-subset melanoma AUROC for the primary ISIC 2017 cell"
    row = rf"{date} & {study}\space\textit{{output time only}} & Frozen test aggregate only \\" + "\n"
    prior_prov.append({"kind": "output time only", "launch_record":"output time only",
                       "source":amendment.name, "sha256":amendment_hash, "line":7})
    for rel, data in ((TABLE, prior_table + row.encode("ascii")), (AMEND_PROV, json_data(prior_prov))):
        write(target / rel, data)
        files[rel] = sha(data)
    if result != "absent":
        formatted = render(result, metric)
        tex = (rf"\resultvalue{{{SLOT}}}{{{formatted}}}" + "\n").encode("ascii")
        write(target / ASSET, tex)
        files[ASSET] = sha(tex)
        prior_bind += (r"\input{\rOneOut/" + ASSET + "}\n").encode("ascii")
        rel = "provenance/r1_isic_m3_clean_auroc_source_map.csv"
        with (target / rel).open("x", encoding="ascii", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(("asset","place","slot","how","status","printed","source","pointer","raw","sha256"))
            w.writerow((ASSET, SLOT, SLOT, "frozen_aggregate_export", "OK" if result=="finite" else "NE",
                        formatted, MEMBER, POINTER, json.dumps(metric, sort_keys=True), MEMBER_SHA))
        files[rel] = sha((target / rel).read_bytes())
        receipt["slots"] += 1
    write(target / BIND, prior_bind)
    files[BIND] = sha(prior_bind)
    write(target / RECEIPT, json_data(receipt))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("precheck", "export"))
    for key in ("amendment","output","precheck"):
        p.add_argument("--" + key, required=True, type=Path)
    p.add_argument("--amendment-sha", required=True)
    p.add_argument("--precheck-sha")
    args = p.parse_args()
    out, member, receipt, t = precheck_inputs(args)
    facts = {"amendment_sha256": args.amendment_sha, "wrapper_sha256": sha(Path(__file__).read_bytes()),
             "output": out.as_posix(), "manifest_sha256": MANIFEST_SHA, "member": MEMBER,
             "member_sha256": MEMBER_SHA, "pointer": POINTER, "parent_stage_sha256": PARENT_SHA}
    if args.mode == "precheck":
        assert select(mock({"value": 0.4, "ci95": [0.3, 0.5]}))[0] == "finite"
        assert select(mock({"value": None, "ci95": None, "interval_ne": True}))[0] == "NE"
        assert select({}) == ("absent", None)
        assert render("NE", None) == "NE"
        write(args.precheck, json_data(facts))
        print("PASS")
        return
    if not args.precheck_sha or json.loads(checked(args.precheck, args.precheck_sha)) != facts:
        raise ValueError("precheck lock")
    out.mkdir()
    launch = now().isoformat()
    write(out / "LOCAL_WRAPPER_START.json", json_data({"utc":launch, **facts}))
    # This is the sole payload read. Bind integrity and extraction to the same bytes.
    aggregate = checked(member, MEMBER_SHA)
    result, metric = select(json.loads(aggregate))
    stage(out, receipt, t, args.amendment, args.amendment_sha, result, metric)
    write(out / "LOCAL_WRAPPER_COMPLETE.json", json_data({"utc":now().isoformat(),"status":result,
                                                             "launch_type":"output time only in S16"}))
    print(result)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError, AssertionError):
        sys.exit("STOP M3 gate")
