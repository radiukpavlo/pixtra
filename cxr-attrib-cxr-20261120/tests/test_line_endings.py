"""Keep checkout bytes portable, except the five hash-bound S04 records."""

import subprocess
from pathlib import Path

BYTE_EXACT_EVIDENCE = {
    "cloud/qualification/s04_pretraining_gtx1080_20261017.json",
    "cloud/qualification/s04_pretraining_gtx1080_20261017_isolation.txt",
    "cloud/qualification/s04_pretraining_gtx1080_20261017_attempt2_isolation.txt",
    "cloud/qualification/s04_pretraining_gtx1080_20261017_scheduler_fix.json",
    "cloud/qualification/s04_pretraining_gtx1080_20261017_scheduler_fix_isolation.txt",
}


def test_tracked_text_files_use_lf():
    root = Path(__file__).resolve().parents[1]
    output = subprocess.check_output(
        ["git", "ls-files", "--eol", "-z"], cwd=root
    ).decode("utf-8")
    violations = []
    exempt = set()
    for record in output.split("\0"):
        if not record:
            continue
        metadata, path = record.split("\t", 1)
        if path in BYTE_EXACT_EVIDENCE:
            exempt.add(path)
            assert "attr/-text" in metadata, f"Lost byte-exact attribute: {path}"
        elif "w/crlf" in metadata or "w/mixed" in metadata:
            violations.append(path)
    assert exempt == BYTE_EXACT_EVIDENCE, "Missing protected evidence file"
    assert not violations, "Unexpected CRLF checkout bytes: " + ", ".join(violations)
