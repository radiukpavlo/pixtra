"""Convert final selector statuses to the lane's values-free JSON contract."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import sys

CUTOFF = datetime(2026, 12, 20, 22, tzinfo=timezone.utc)
ROOT = Path("__R1_R1_PRIVATE_WORK__")
KEY = re.compile(r"V\d{2}(?:\.[A-Z]?\d+)*")
LETTER = re.compile(r"[A-Z][0-9]?")



WORDING_CODES = {
    "V06.K1": {"PASS": "SHARE", "FAIL percentage wording": "PERCENT"},
    "V06.K2": {"PASS": "PIXELS", "FAIL scaled wording": "SCALED"},
    "V06.K6": {"PASS": "PASS", "FAIL use NE key": "FAIL-NE",
               "FAIL use dash key": "FAIL-DASH", "FAIL PI check": "FAIL-PI"},
    "V09.C1": {"PASS": "PASS", "FAIL use default-route wording": "FAIL-DEFAULT",
               "FAIL PI check": "FAIL-PI"},
    "V09.C3": {"PASS": "PASS", "FAIL use L and R wording": "FAIL-LR",
               "FAIL remove laterality sentence": "FAIL-DELETE"},
    "V09.C7": {"PASS": "STUDIES", "FAIL PI check": "PI"},
}
CHECK_IDS = {"V06.K0", "V06.K3", "V06.K4", "V06.K5", "V06.K7", "V06.K8", "V06.K9",
             "V09.C0", "V09.C2", "V09.C4", "V09.C5", "V09.C6", "V09.C8"}
NO_KEEP = {"V01", "V10.R3", "V06.K2"}


def summarize_tests(slots, pilot):
    keys = ("cnxt_grid", "cnxt_gap", "rn50_grid", "rn50_gap")
    low = True
    for cell in keys:
        key = "isic-rho-oof-" + cell
        item = slots.get(key, {})
        estimate = item.get("est") if isinstance(item, dict) else None
        if (not isinstance(item, dict) or item.get("ne") is not False
                or type(estimate) not in (int, float) or not math.isfinite(estimate)):
            return {}, {"LOW": "STOP-MISSING " + key}
        low = low and estimate < 0.10
    underlying = pilot.get("checks", {})
    checks = {"gate_records": pilot.get("per_rule_gate_agreement_records") is True}
    for check in ("fidelity", "balanced_fidelity", "qualified_coverage"):
        checks[check] = underlying.get(check) is True
    verdicts = {k: "PASS" if v else "FAIL" for k,v in checks.items()}
    tests = {"LOW": "TRUE" if low else "FALSE", "PILOT_EQ": verdicts}
    return tests, {} if all(checks.values()) else {"PILOT_EQ": "STOP-PILOT"}


def pinned_json(path, digest):
    data = path.read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError("selector support pin differs")
    return json.loads(data)


def format_decisions(text, wordings_pin):
    letters = {}
    checks = {}
    stops = {}
    seen = set()
    for line in text.splitlines():
        key, sep, decision = line.partition(" ")
        if not sep or not KEY.fullmatch(key) or key in seen:
            raise ValueError("unexpected or repeated selector item")
        seen.add(key)
        if decision == "KEEP" and key in NO_KEEP:
            stops[key] = "STOP-MISSING EXPLICIT-WORDING-CODE"
        elif key in WORDING_CODES and decision in WORDING_CODES[key]:
            letters[key] = WORDING_CODES[key][decision]
            checks[key] = decision
        elif key in CHECK_IDS and decision.split()[0] in ("PASS", "FAIL"):
            letters[key] = decision.split()[0]
            checks[key] = decision
        elif LETTER.fullmatch(decision) or decision == "KEEP":
            letters[key] = decision
        elif decision.startswith("STOP") or decision == "UNEVALUATED":
            stops[key] = decision
        elif decision in ("PASS", "FAIL") or decision.startswith(("PASS ", "FAIL ")):
            checks[key] = decision
        else:
            raise ValueError("unexpected selector status")
    if not seen:
        raise ValueError("empty selector output")
    return {"wordings_sha256": wordings_pin, "letters": letters}, {"checks": checks, "stops": stops}


def write(path, record):
    with path.open("x", encoding="ascii", newline="\n") as stream:
        json.dump(record, stream, indent=2, sort_keys=True)
        stream.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("decisions", "letters", "audit", "inputs"):
        parser.add_argument("--" + flag, type=Path, required=True)
    for flag in ("decisions-sha256", "wordings-sha256", "inputs-sha256"):
        parser.add_argument("--" + flag, required=True)
    args = parser.parse_args()
    if datetime.now(timezone.utc) < CUTOFF:
        parser.exit(1, "STOP cutoff has not passed\n")
    if not re.fullmatch(r"[0-9a-f]{64}", args.wordings_sha256):
        parser.exit(1, "STOP invalid wordings pin\n")
    if any(not p.resolve().is_relative_to(ROOT.resolve()) for p in (args.decisions, args.inputs)):
        parser.exit(1, "STOP expected private selector output and inputs\n")
    data = args.decisions.read_bytes()
    if sha256(data).hexdigest() != args.decisions_sha256:
        parser.exit(1, "STOP decisions pin mismatch\n")
    choices, audit = format_decisions(data.decode("ascii"), args.wordings_sha256)
    manifest = pinned_json(args.inputs / "INPUT_PINS.json", args.inputs_sha256)
    if manifest.get("schema") != "pixtra.r1.letter_inputs/2":
        raise ValueError("selector support manifest shape")
    files = manifest["files"]
    tests, stops = summarize_tests(
        pinned_json(args.inputs / "E0.json", files["E0.json"]),
        pinned_json(args.inputs / "PILOT_EQ.json", files["PILOT_EQ.json"]),
    )
    choices["tests"] = tests
    audit["tests"] = tests
    audit["stops"].update(stops)
    write(args.audit, audit)
    if audit["stops"]:
        parser.exit(1, "STOP selector items require resolution\n")
    write(args.letters, choices)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError):
        sys.exit("STOP letter interchange")

