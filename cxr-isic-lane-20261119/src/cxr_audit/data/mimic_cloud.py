"""Selected-object PhysioNet AWS acquisition. No network or credential reads here.

Only the host wrapper launches Amazon's CLI. Plans and per-file evidence are private
volume files; the CLI returns aggregate counters/hashes and fixed error categories.
"""
from __future__ import annotations

import contextlib
import csv
import datetime as dt
import hashlib
import importlib.util
import json
import os
import re
import subprocess
import uuid
from pathlib import Path
from urllib.parse import quote

BASE = "https://physionet.org/files/"
ACCESS = "s3://arn:aws:s3:us-east-1:724665945834:accesspoint/"
SOURCES = {
    "mimic-cxr-jpg/2.1.0": "mimic-cxr-jpg-v2-1-0-01",
    "mimic-cxr/2.1.0": "mimic-cxr-v2-1-0-01",
    "chest-imagenome/1.0.0": "chest-imagenome-v1-0-0-01",
    "ms-cxr/1.1.0": "ms-cxr-v1-1-0-01",
    "mimiciv/3.1": "mimiciv-v3-1-02",
}
PROJECTS = {"index": tuple(SOURCES)[:2] + ("mimiciv/3.1",),
            "labels": ("chest-imagenome/1.0.0", "ms-cxr/1.1.0"), "jpg": ()}
LISTS = {"index": "jpg_index.tsv", "labels": "mimic_labels.tsv", "jpg": "mimic_jpg.tsv"}
LEDGERS = {"index": "physionet_index", "labels": "mimic_labels_and_derivatives", "jpg": "mimic_jpg"}
INDEX = {
    "mimic-cxr-jpg/2.1.0": {"LICENSE.txt", "IMAGE_FILENAMES", "mimic-cxr-2.0.0-metadata.csv.gz",
                            "mimic-cxr-2.0.0-split.csv.gz"},
    "mimic-cxr/2.1.0": {"LICENSE.txt", "cxr-record-list.csv.gz", "cxr-study-list.csv.gz"},
    "mimiciv/3.1": {"LICENSE.txt", "hosp/patients.csv.gz"},
}
JPG_LABELS = {"mimic-cxr-2.0.0-chexpert.csv.gz", "mimic-cxr-2.0.0-negbio.csv.gz",
              "mimic-cxr-2.1.0-test-set-labeled.csv"}
HEX = re.compile(r"[0-9a-f]{64}")


class Refused(ValueError):
    """Messages contain fixed categories only, never input-derived strings."""


def digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def encoded(value) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n").encode()


def atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp-" + uuid.uuid4().hex)
    try:
        with temp.open("xb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp, path)
        # Directory fsync makes the rename durable on the Linux volume.
        fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    finally:
        temp.unlink(missing_ok=True)


def safe_rel(value: str) -> str:
    if (not value or any(ord(c) < 33 or ord(c) > 126 for c in value)
            or any(c in value for c in "\\%*?[]:")
            or any(p in ("", ".", "..") for p in value.split("/"))):
        raise Refused("unsafe_path")
    return value


class Context:
    def __init__(self, data: Path, repo: Path, decisions: Path):
        self.data, self.repo, self.decisions = data, repo, decisions
        self.root = data / "restricted/mimic"
        self.man = data / "manifests"
        self.ac = self.man / "acquisition"
        self.lists = self.ac / "lists"
        self.freeze = repo / "protocol/mimic_sample_freeze.json"
        self.config = repo / "configs/cohorts.yaml"

    def contained(self, path: Path, root: Path | None = None) -> Path:
        root = root or self.data
        if not path.is_relative_to(root) or path.resolve() != path.absolute():
            raise Refused("path_escape_or_symlink")
        return path

    @contextlib.contextmanager
    def lock(self):
        self.contained(self.ac)
        self.ac.mkdir(parents=True, exist_ok=True)
        lock = self.contained(self.ac / ".mimic-aws.lock")
        try:
            lock.mkdir()
        except FileExistsError:
            raise Refused("writer_lock_busy_recover_only_after_stopped") from None
        try:
            yield
        finally:
            lock.rmdir()

    def policy(self) -> dict:
        import yaml

        cfg = yaml.safe_load(self.config.read_text())["mimic"]
        decisions = dict(line.strip().split("=", 1) for line in self.decisions.read_text().splitlines()
                         if line.startswith(("MIMIC_AGE=", "MIMICIV_VERSION=")))
        if (cfg.get("age_rule") != "mimiciv_anchor_age_gt_18"
                or str(cfg.get("releases", {}).get("mimiciv")) != "3.1"
                or decisions != {"MIMIC_AGE": "yes", "MIMICIV_VERSION": "3.1"}):
            raise Refused("adult_policy")
        return cfg

    def ledger(self, name: str) -> dict:
        path = self.contained(self.ac / (name + ".done.tsv"))
        if not path.exists():
            return {}
        with path.open(newline="") as handle:
            rows = list(csv.reader(handle, delimiter="\t"))
        if any(len(row) != 4 or not HEX.fullmatch(row[2]) or not row[1].isdigit() for row in rows):
            raise Refused("invalid_ledger")
        return {row[0]: row for row in rows}

    def complete(self, record: dict) -> bool:
        dest = self.contained(Path(record["dest"]))
        if not dest.is_file() or any(Path(str(dest) + s).exists() for s in (".part", ".aria2")):
            return False
        got = digest(dest)
        if record["sha"] != "-":
            return got == record["sha"]
        old = self.ledger(record["ledger"]).get(str(dest))
        return bool(old and int(old[1]) == dest.stat().st_size and old[2] == got)

    def sums(self, project: str) -> dict[str, str]:
        record = self.record(project, "SHA256SUMS.txt", "-", "sums_" + project.replace("/", "_"))
        if not self.complete(record):
            raise Refused("checksum_bootstrap_required")
        result = {}
        for line in Path(record["dest"]).read_text().splitlines():
            if not line.strip():
                continue
            match = re.fullmatch(r"([0-9a-f]{64}) (?:[ *])?(.+)", line)
            if not match:
                raise Refused("invalid_checksum_list")
            rel = safe_rel(match[2].removeprefix("./"))
            if rel in result:
                raise Refused("duplicate_checksum_path")
            result[rel] = match[1]
        if not result:
            raise Refused("empty_checksum_list")
        return result

    def record(self, project: str, rel: str, sha: str, ledger: str) -> dict:
        safe_rel(rel)
        if project not in SOURCES or (sha != "-" and not HEX.fullmatch(sha)):
            raise Refused("invalid_source")
        return {"project": project, "rel": rel, "sha": sha, "ledger": ledger,
                "url": BASE + project + "/" + quote(rel),
                "source": ACCESS + SOURCES[project] + "/" + project + "/" + rel,
                "dest": str(self.contained(self.root / project / rel))}

    def index_records(self) -> list[dict]:
        result = []
        for project, names in INDEX.items():
            sums = self.sums(project)
            if not names <= sums.keys():
                raise Refused("missing_index_checksum")
            result.extend(self.record(project, name, sums[name], LEDGERS["index"]) for name in sorted(names))
        return result

    def require_index(self) -> list[dict]:
        rows = self.index_records()
        if not all(self.complete(row) for row in rows):
            raise Refused("index_incomplete")
        return rows

    def frozen(self) -> dict:
        # A staged addition, an untracked marker, or a dirty committed marker is insufficient.
        result = subprocess.run(["git", "-C", str(self.repo), "show", "HEAD:protocol/mimic_sample_freeze.json"],
                                capture_output=True, check=False)
        if result.returncode or result.stdout != self.freeze.read_bytes():
            raise Refused("committed_freeze_required")
        value = json.loads(result.stdout)
        cohort = self.policy()["patient_sample"]
        manifest = self.contained(self.man / "mimic_sample_manifest.csv")
        if (value.get("label_files_absent_at_run") is not True
                or value.get("age_restriction") != "mimiciv_anchor_age_gt_18"
                or value.get("id_format") != cohort["namespaced_id_format"]
                or value.get("hash_salt") != cohort["hash_salt"]
                or value.get("n_patients") != cohort["n_patients"]
                or value.get("manifest", {}).get("sha256") != digest(manifest)):
            raise Refused("freeze_manifest_or_policy")
        index = {Path(row["dest"]): row["sha"] for row in self.require_index()}
        required = {"metadata": "mimic-cxr-jpg/2.1.0/mimic-cxr-2.0.0-metadata.csv.gz",
                    "split": "mimic-cxr-jpg/2.1.0/mimic-cxr-2.0.0-split.csv.gz",
                    "image_filenames": "mimic-cxr-jpg/2.1.0/IMAGE_FILENAMES",
                    "reports": "mimic-cxr/2.1.0/cxr-study-list.csv.gz",
                    "mimiciv_patients": "mimiciv/3.1/hosp/patients.csv.gz"}
        for key, relative in required.items():
            pin = value.get("inputs", {}).get(key, {})
            path = self.root / relative
            if pin.get("path") != str(path) or pin.get("sha256") != index[path]:
                raise Refused("freeze_input_binding")
        commit = subprocess.run(["git", "-C", str(self.repo), "log", "-1", "--format=%H %ct", "--",
                                 "protocol/mimic_sample_freeze.json"], capture_output=True, check=False)
        fields = commit.stdout.decode().strip().split()
        if commit.returncode or len(fields) != 2 or not re.fullmatch(r"[0-9a-f]{40}", fields[0]):
            raise Refused("freeze_commit_evidence")
        return {"marker_sha256": digest(self.freeze), "manifest_sha256": digest(manifest),
                "freeze_commit": fields[0], "freeze_commit_epoch": int(fields[1])}

    def labels(self) -> list[dict]:
        result = []
        for project in ("mimic-cxr-jpg/2.1.0", "mimic-cxr/2.1.0", *PROJECTS["labels"]):
            sums = self.sums(project)
            if project.startswith("mimic-cxr-jpg/"):
                names = sorted(JPG_LABELS)
                if not JPG_LABELS <= sums.keys():
                    raise Refused("missing_label_checksum")
            elif project.startswith("mimic-cxr/"):
                names = sorted(set(sums) & {"mimic-cxr-reports.zip", "mimic-cxr-reports.tar.gz"})
                if not names:
                    raise Refused("missing_report_archive_checksum")
            else:
                names = sorted(sums)  # Same release-level selection as acquire.sh, not remote enumeration.
            result.extend(self.record(project, name, sums[name], LEDGERS["labels"]) for name in names)
        return result

    def jpgs(self) -> list[dict]:
        if not all(self.complete(row) for row in self.labels()):
            raise Refused("labels_incomplete")
        with (self.man / "mimic_sample_manifest.csv").open(newline="") as handle:
            sample = [safe_rel(row["jpg_relpath"]) for row in csv.DictReader(handle)]
        # Use the same existing identifier path grammar, without reading report text.
        spec = importlib.util.spec_from_file_location("_mimic_aws_sampler", self.repo / "scripts/data/mimic_sample.py")
        sampler = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sampler)
        images = self.contained(self.root / "mimic-cxr-jpg/2.1.0/IMAGE_FILENAMES")
        lookup = {Path(line).stem: safe_rel(line) for line in images.read_text().splitlines() if line}
        ms = list((self.root / "ms-cxr/1.1.0").glob("MS_CXR_Local_Alignment_v*.json"))
        if len(ms) != 1:
            raise Refused("mscxr_annotation_count")
        annotation = json.loads(self.contained(ms[0]).read_text())
        stems = {Path(im["file_name"]).stem for im in annotation["images"]}
        if not stems <= lookup.keys():
            raise Refused("mscxr_missing_images")
        paths = sorted(set(sample) | {lookup[stem] for stem in stems})
        if not paths or any(not sampler.PATH_RE.fullmatch(p) for p in paths):
            raise Refused("invalid_selected_jpg_paths")
        atomic(self.man / "mimic_sample_jpg_paths.txt", "".join(p + "\n" for p in sample).encode())
        atomic(self.man / "mimic_mscxr_jpg_paths.txt",
               "".join(p + "\n" for p in sorted({lookup[s] for s in stems} - set(sample))).encode())
        atomic(self.lists / "jpg_paths.txt", "".join(p + "\n" for p in paths).encode())
        sums = self.sums("mimic-cxr-jpg/2.1.0")
        if not set(paths) <= sums.keys():
            raise Refused("missing_jpg_checksum")
        return [self.record("mimic-cxr-jpg/2.1.0", p, sums[p], LEDGERS["jpg"]) for p in paths]

    def selection(self, phase: str, kind: str) -> tuple[list[dict], dict]:
        self.policy()
        gate = {} if phase == "index" else self.frozen()
        if kind == "bootstrap":
            rows = [self.record(p, "SHA256SUMS.txt", "-", "sums_" + p.replace("/", "_"))
                    for p in PROJECTS[phase]]
        else:
            rows = {"index": self.index_records, "labels": self.labels, "jpg": self.jpgs}[phase]()
        return rows, gate

    def plan(self, phase: str, kind: str) -> dict:
        rows, gate = self.selection(phase, kind)
        directory = self.contained(self.ac / "aws" / (phase + "-" + kind))
        checks = {str(self.config): digest(self.config), str(self.decisions): digest(self.decisions)}
        if phase != "index":
            checks.update({str(self.freeze): gate["marker_sha256"],
                           str(self.man / "mimic_sample_manifest.csv"): gate["manifest_sha256"]})
        if kind == "payload":
            text = "".join(f'{r["url"]}\t{r["dest"]}\t{r["sha"]}\tnetrc\t-\n' for r in rows)
            atomic(self.lists / LISTS[phase], text.encode())
            checks[str(self.lists / LISTS[phase])] = digest(self.lists / LISTS[phase])
            for project in {row["project"] for row in rows}:
                path = self.root / project / "SHA256SUMS.txt"
                checks[str(path)] = digest(path)
        body = {"schema": "cxr_audit.mimic_aws_plan/1", "phase": phase, "kind": kind,
                "gate": gate, "records": rows, "checks": checks, "max_bytes": 60_000_000_000,
                "request_payer": False, "workers": 4}
        binding = hashlib.sha256(encoded(body)).hexdigest()
        pending = [row for row in rows if not self.complete(row)]
        jobs = []
        for row in pending:
            target = self.contained(self.root / "_aws_staging" / hashlib.sha256(row["source"].encode()).hexdigest())
            jobs.append(f'{row["source"]}\t{target}\t{row["sha"]}\n')
        atomic(directory / "plan.json", encoded(body))
        atomic(directory / "jobs.tsv", "".join(jobs).encode())
        atomic(directory / "checks.tsv", "".join(f"{sha}  {p}\n" for p, sha in sorted(checks.items())).encode())
        gates = {p: sha for p, sha in checks.items() if p in
                 (str(self.freeze), str(self.man / "mimic_sample_manifest.csv"))}
        atomic(directory / "gate-checks.tsv", "".join(f"{sha}  {p}\n" for p, sha in sorted(gates.items())).encode())
        return {"listed": len(rows), "pending": len(pending), "binding": binding,
                "jobs_sha256": digest(directory / "jobs.tsv"), "checks_sha256": digest(directory / "checks.tsv"),
                "gate_sha256": digest(directory / "gate-checks.tsv")}

    def adopt(self, phase: str, kind: str) -> dict:
        directory = self.contained(self.ac / "aws" / (phase + "-" + kind))
        body = json.loads((directory / "plan.json").read_text())
        rows, gate = self.selection(phase, kind)
        if body.get("records") != rows or body.get("gate") != gate or body.get("phase") != phase or body.get("kind") != kind:
            raise Refused("plan_selection_drift")
        expected_checks = {str(self.config), str(self.decisions)}
        if phase != "index":
            expected_checks |= {str(self.freeze), str(self.man / "mimic_sample_manifest.csv")}
        if kind == "payload":
            expected_checks |= {str(self.lists / LISTS[phase])}
            expected_checks |= {str(self.root / r["project"] / "SHA256SUMS.txt") for r in rows}
        if (set(body["checks"]) != expected_checks or body.get("schema") != "cxr_audit.mimic_aws_plan/1"
                or body.get("max_bytes") != 60_000_000_000 or body.get("workers") != 4
                or body.get("request_payer") is not False):
            raise Refused("plan_policy_drift")
        for path, sha in body["checks"].items():
            if digest(Path(path)) != sha:
                raise Refused("plan_input_drift")
        binding = hashlib.sha256(encoded(body)).hexdigest()
        validated, completed, skipped = [], [], 0
        for row in rows:
            target = self.contained(self.root / "_aws_staging" / hashlib.sha256(row["source"].encode()).hexdigest())
            if self.complete(row):
                if target.exists() and digest(target) != digest(Path(row["dest"])):
                    raise Refused("cloud_https_copy_disagreement")
                completed.append(row)
                skipped += 1
                continue
            marker = Path(str(target) + ".ok")
            self.contained(marker)
            fields = marker.read_text().strip().split("\t")
            if len(fields) != 4 or fields[3] != binding or not fields[0].isdigit() or not HEX.fullmatch(fields[1]):
                raise Refused("invalid_staging_receipt")
            staged = dt.datetime.fromisoformat(fields[2])
            if (staged.tzinfo is None or staged.timestamp() > dt.datetime.now(dt.UTC).timestamp() + 60
                    or (gate and staged.timestamp() < gate["freeze_commit_epoch"])):
                raise Refused("invalid_staging_time")
            # A cut after promotion but before the ledger write must be recoverable,
            # including checksum-list rows with no independently published hash.
            candidate = target if target.exists() else self.contained(Path(row["dest"]))
            got = digest(candidate)
            if (candidate.stat().st_size != int(fields[0]) or got != fields[1]
                    or (row["sha"] != "-" and row["sha"] != got)):
                raise Refused("staged_checksum_or_size")
            validated.append((row, candidate, fields))
        now = dt.datetime.now(dt.UTC).isoformat(timespec="seconds")
        total = 0
        for row, target, fields in validated:
            dest = self.contained(Path(row["dest"]))
            dest.parent.mkdir(parents=True, exist_ok=True)
            # Preserve HTTP partials and control files. Never concatenate download formats.
            for candidate in (dest, Path(str(dest) + ".part"), Path(str(dest) + ".aria2")):
                self.contained(candidate)
                if candidate.exists() and candidate != target:
                    os.replace(candidate, Path(str(candidate) + ".pre-aws-" + uuid.uuid4().hex))
            if target != dest:
                os.replace(target, dest)
            directory_fd = os.open(dest.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
            old = self.ledger(row["ledger"])
            old[str(dest)] = [str(dest), fields[0], fields[1], now]
            atomic(self.ac / (row["ledger"] + ".done.tsv"),
                   "".join("\t".join(r) + "\n" for r in old.values()).encode())
            total += int(fields[0])
        for row in completed:
            dest = Path(row["dest"])
            old = self.ledger(row["ledger"])
            if str(dest) not in old or old[str(dest)][2] != digest(dest):
                old[str(dest)] = [str(dest), str(dest.stat().st_size), digest(dest), now]
                atomic(self.ac / (row["ledger"] + ".done.tsv"),
                       "".join("\t".join(r) + "\n" for r in old.values()).encode())
        receipt = {"schema": "cxr_audit.mimic_aws_adoption/1", "phase": phase, "kind": kind,
                   "binding": binding, "gate": gate, "utc": now, "adopted": len(validated),
                   "already_complete": skipped, "bytes": total, "failed": 0,
                   "checksum_trust": "official_access_point_manifest; HTTPS_equality_only_when_compared"}
        atomic(directory / ("adopted-" + uuid.uuid4().hex + ".json"), encoded(receipt))
        return receipt


def run(action: str, phase: str, kind: str) -> dict:
    os.umask(0o077)
    data = Path("/workspace/data")
    if not os.path.ismount(data):
        raise Refused("data_volume_required")
    ctx = Context(data, Path("/workspace"), Path("/archive/acquisition/decisions.env"))
    with ctx.lock():
        return {"plan": ctx.plan, "adopt": ctx.adopt}[action](phase, kind)
