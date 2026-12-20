"""Real GNU Wget/aria2 against loopback-only synthetic files; no study data or secrets."""
import base64
import hashlib
import http.server
import os
import subprocess
import threading
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BODY = b"synthetic download content\n" * 128
AUTH = "Basic " + base64.b64encode(b"synthetic:fixture-only").decode()


@pytest.fixture
def download(tmp_path):
    state = {"requests": [], "deny": False}

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_GET(self):
            public = self.path.startswith("/public")
            state["requests"].append((self.headers.get("User-Agent", ""), self.headers.get("Range")))
            if state["deny"] or (not public and (self.headers.get("Authorization") != AUTH
                                                    or not self.headers.get("User-Agent", "").startswith("Wget/"))):
                self.send_response(403)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            start = 0
            if self.headers.get("Range"):
                start = int(self.headers["Range"].split("=", 1)[1].split("-", 1)[0])
            if start >= len(BODY):
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{len(BODY)}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            self.send_response(206 if start else 200)
            if start:
                self.send_header("Content-Range", f"bytes {start}-{len(BODY)-1}/{len(BODY)}")
            self.send_header("Content-Length", str(len(BODY) - start))
            self.end_headers()
            self.wfile.write(BODY[start:])

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    netrc = tmp_path / "synthetic.netrc"
    netrc.write_text("machine 127.0.0.1 login synthetic password fixture-only\n")
    netrc.chmod(0o600)
    root = tmp_path / "private files"
    root.mkdir()
    listing = tmp_path / "list.tsv"
    env = dict(os.environ, CXR_ALLOW_UNMOUNTED="1", CXR_NETRC=str(netrc),
               CXR_DATA_ROOT=str(root), CXR_ARCHIVE_ROOT=str(tmp_path / "archive"),
               CXR_LOG_DIR=str(tmp_path / "logs"), CXR_LEDGER_DIR=str(tmp_path / "ledger"))

    def run(*, auth="netrc", sha=None, expected_bytes=None, jobs="2", count=1):
        digest = hashlib.sha256(BODY).hexdigest() if sha is None else sha
        size = str(len(BODY)) if expected_bytes is None else str(expected_bytes)
        prefix = "public" if auth == "none" else "private"
        rows = [(f"http://127.0.0.1:{server.server_port}/{prefix}/{i}?private-fixture-token",
                 root / f"file '{i}.bin", digest, auth, size) for i in range(count)]
        listing.write_text("".join("\t".join(map(str, row)) + "\n" for row in rows))
        result = subprocess.run(["bash", str(ROOT / "scripts/data/fetch.sh"), str(listing),
                                 "--name", "synthetic", "--jobs", jobs, "--split", "1"],
                                text=True, capture_output=True, env=env, timeout=25, check=False)
        return result, [row[1] for row in rows]

    yield run, state, root, tmp_path, netrc
    server.shutdown()
    thread.join(timeout=5)
    server.server_close()


def test_real_wget_credentialed_download_private_netrc_and_verified_skip(download):
    run, state, _, tmp, _ = download
    result, files = run(count=3)
    assert result.returncode == 0, result.stderr
    assert "wget exit code 0" in result.stdout
    assert all(path.read_bytes() == BODY for path in files)
    assert all(agent.startswith("Wget/") for agent, _ in state["requests"])
    assert "private-fixture-token" not in result.stdout + result.stderr
    assert "fixture-only" not in result.stdout + result.stderr
    assert all(not Path(str(path) + ".part").exists() for path in files)
    before = len(state["requests"])
    result, _ = run(count=3)
    assert result.returncode == 0
    assert "already_complete=3 to_fetch=0" in result.stdout
    assert len(state["requests"]) == before
    assert len((tmp / "ledger/synthetic.done.tsv").read_text().splitlines()) == 3


def test_wget_resumes_private_part_with_exact_bytes(download):
    run, state, root, _, _ = download
    partial = root / "file '0.bin.part"
    partial.write_bytes(BODY[:123])
    result, files = run()
    assert result.returncode == 0, result.stderr
    assert files[0].read_bytes() == BODY
    assert any(value == "bytes=123-" for _, value in state["requests"])
    assert not partial.exists()


def test_failed_wget_never_accepts_unknown_length_partial(download):
    run, state, root, tmp, _ = download
    partial = root / "file '0.bin.part"
    partial.write_bytes(BODY[:123])
    state["deny"] = True
    result, files = run(sha="-", expected_bytes="-")
    assert result.returncode == 1
    assert partial.exists()
    assert not files[0].exists()
    assert not (tmp / "ledger/synthetic.done.tsv").read_text()
    assert "private-fixture-token" not in result.stdout + result.stderr


@pytest.mark.parametrize("wrong", ["hash", "size"])
def test_wget_still_refuses_bad_published_checks(download, wrong):
    run, _, _, tmp, _ = download
    options = {"sha": "0" * 64} if wrong == "hash" else {"expected_bytes": len(BODY) + 1}
    result, _ = run(**options)
    assert result.returncode == 1
    assert ("HASH-MISMATCH" if wrong == "hash" else "SIZE-MISMATCH") in result.stdout
    assert not (tmp / "ledger/synthetic.done.tsv").read_text()


def test_old_aria2_chunks_and_control_preserved_before_wget(download):
    run, _, root, _, _ = download
    old = root / "file '0.bin"
    old.write_bytes(b"synthetic noncontiguous old chunks")
    control = Path(str(old) + ".aria2")
    control.write_bytes(b"synthetic control")
    result, files = run()
    assert result.returncode == 0, result.stderr
    assert files[0].read_bytes() == BODY
    assert [p.read_bytes() for p in root.glob("*.bin.pre-wget-*")] == [b"synthetic noncontiguous old chunks"]
    assert [p.read_bytes() for p in root.glob("*.aria2.pre-wget-*")] == [b"synthetic control"]


def test_public_download_retains_real_aria2_backend(download):
    run, state, _, _, _ = download
    result, files = run(auth="none")
    assert result.returncode == 0, result.stderr
    assert "aria2c exit code 0" in result.stdout and "wget exit" not in result.stdout
    assert files[0].read_bytes() == BODY
    assert any(agent.startswith("aria2/") for agent, _ in state["requests"])


def test_credential_permissions_still_checked_before_request(download):
    run, state, _, _, netrc = download
    netrc.chmod(0o644)
    result, _ = run()
    assert result.returncode == 5
    assert "must have mode 600" in result.stderr
    assert not state["requests"]


@pytest.mark.parametrize("jobs", ["0", "-1", "two"])
def test_jobs_cannot_enable_unbounded_xargs_workers(download, jobs):
    run, state, _, _, _ = download
    result, _ = run(jobs=jobs)
    assert result.returncode == 2
    assert "positive integer" in result.stderr
    assert not state["requests"]
