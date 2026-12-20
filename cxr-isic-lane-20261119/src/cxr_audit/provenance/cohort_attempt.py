"""Immutable S01 attempt evidence; unknown runtime authority never implies acceptance."""
from __future__ import annotations

import json
import sys
from hashlib import sha256
from pathlib import Path, PurePosixPath
from uuid import uuid4

import yaml

from cxr_audit.config import repo_root
from cxr_audit.data.padchest_gr import BindingError
from cxr_audit.provenance.hashing import sha256_file, sha256_json
from cxr_audit.provenance.status import fsync_dir, utc_now, write_json_atomic


def observed_environment():
    """Read process/CPU observations only; never initialize CUDA or change flags."""
    import torch

    from cxr_audit.models.determinism import numeric_environment
    from cxr_audit.provenance.manifest import host_facts

    return {"image_id": None, "base_image_digests": None, "host_facts_reference": None,
            "uv_lock_sha256": sha256_file(Path(__file__).resolve().parents[3] / "uv.lock"),
            "process": host_facts(), "numerics": numeric_environment("cpu"),
            "cudnn": torch.backends.cudnn.version(), "interop_threads": torch.get_num_interop_threads()}


def cli_invocation(argv):
    """Distinguish a real Python process command from in-process CLI arguments."""
    if argv is None:
        return {"kind": "python_process", "command": list(sys.orig_argv), "supplied_cli_arguments": None}
    return {"kind": "explicit_cli_arguments", "command": None, "supplied_cli_arguments": list(argv)}


def _unlinked(path):
    path = Path(path)
    if not path.is_absolute():
        raise BindingError("S01 attempt evidence paths must be absolute; relative paths are refused")
    if any(part.is_symlink() for part in (path, *path.parents)) or path != path.resolve():
        raise BindingError("S01 attempt evidence path is linked")


def _relative(name):
    path = PurePosixPath(name)
    if not name or path.is_absolute() or ".." in path.parts or "\\" in name or ":" in name:
        raise BindingError("S01 output evidence path is invalid")
    return path


class CohortAttempt:
    """One attempt under <candidate>.execution; no stage-completed state is emitted.

    An abrupt cut leaves a UUID.partial directory. A cleanly recorded terminal
    attempt is renamed to its UUID. Each retry creates new evidence. These are
    local restricted records, not an accepted SOP-05 run or cloud upload inputs.
    """

    def __init__(self, *, out, execution, source_root, invocation=None):
        execution.require_unchanged()
        self.out = Path(out)
        _unlinked(self.out)
        parent = self.out.with_name(self.out.name + ".execution")
        _unlinked(parent)
        source = Path(source_root).resolve()
        if parent.resolve() == source or parent.resolve().is_relative_to(source) or source.is_relative_to(parent.resolve()):
            raise BindingError("S01 attempt evidence overlaps restricted sources")
        parent.mkdir(parents=True, exist_ok=True)
        self.final = parent / uuid4().hex
        self.partial = self.final.with_suffix(".partial")
        self.partial.mkdir()
        self.execution = execution
        self.finalizing = False
        self.inputs = []
        self.config_sections = {}
        self.input_receipt_sha256 = None
        self.start = {"schema": "cxr_audit.s01_stage_attempt/1", "stage": "S01", "stage_name": "cohort-build",
                      "run_id": execution.run_id, "status": "running", "started_utc": execution.started_utc,
                      "code_commit": execution.code_commit, "dirty": False,
                      "invocation": invocation or {"kind": "python_api", "command": None, "supplied_cli_arguments": None},
                      "environment": observed_environment(),
                      "device": {"backend": "local", "execution_device": "cpu", "execution_form": "python",
                                 "gpu_model": None, "gpu_uuid": None, "driver": None},
                      "gpu_isolation": {"status": "NOT_APPLICABLE", "reason": "S01_CPU_ONLY"},
                      "protocol_tag": None, "protocol_tag_status": "NOT_VERIFIED_BY_THIS_ATTEMPT",
                      "ledger_rows": [], "seeds": [], "seed_status": "NO_RANDOM_SAMPLING_IN_TRAINING_KERNEL",
                      "analysis_eligible": False, "full_stage_provenance": False}
        write_json_atomic(self.partial / "started.json", self.start)
        self.start_hash = sha256_file(self.partial / "started.json")

    def _pending_inventory(self):
        _unlinked(self.partial)
        expected = {"started.json"}
        if self.input_receipt_sha256 is not None:
            expected.add("inputs.json")
        if {path.name for path in self.partial.iterdir()} != expected:
            raise BindingError("S01 attempt inventory differs; preserve existing evidence")

    def bind_inputs(self, *, release, references, configuration_sources, consumed_sections):
        """Called only after the producer verifies its complete source snapshot."""
        if self.input_receipt_sha256 is not None:
            raise BindingError("S01 attempt inputs were already recorded")
        self._pending_inventory()
        inputs = [{"path": str(release.binding_path), "namespace": "local_binding", "role": "source_binding",
                   "sha256": release.binding_sha256}]
        for ref in references:
            inputs.append({"namespace": "restricted_source", "path": ref["path"], "role": ref.get("role", "source"),
                           "bytes": ref["bytes"], "sha256": ref["sha256"]})
        canonical = {}
        for name, digest in sorted(configuration_sources.items()):
            path = repo_root() / name
            raw = path.read_bytes()
            if sha256(raw).hexdigest() != digest:
                raise BindingError("S01 attempt configuration identity changed")
            # JSON bindings are recorded as exact raw inputs only. Do not pass
            # them through YAML 1.1 or mislabel a YAML reading as JSON identity.
            if path.suffix != ".json":
                canonical[name] = {"sha256": sha256_json(yaml.safe_load(raw.decode("utf-8"))),
                                   "hash_encoding": "sha256_json_loaded_yaml"}
            inputs.append({"namespace": "repository", "path": name, "role": "configuration", "sha256": digest})
        for name, value in consumed_sections.items():
            canonical[name] = {"sha256": sha256_json(value), "hash_encoding": "sha256_json_consumed_snapshot"}
        self.inputs = sorted(inputs, key=lambda item: (item["namespace"], item["path"], item["role"]))
        self.config_sections = canonical
        receipt = {"schema": "cxr_audit.s01_attempt_inputs/1", "inputs": self.inputs,
                   "config_sections": canonical, "source_binding_content_sha256": sha256_json(release.binding),
                   "sealing": {"opened_outcomes": ["train"], "authority": "S01_TRAIN_ONLY_SOURCE_CONTRACT",
                               "label_free_partition_metadata": True, "sealed_outcomes_opened": []},
                   "verified_utc": utc_now()}
        write_json_atomic(self.partial / "inputs.json", receipt)
        self.input_receipt_sha256 = sha256_file(self.partial / "inputs.json")

    def finish(self, *, report=None, error=None):
        self.finalizing = True
        self._pending_inventory()
        for name, digest in (("started.json", self.start_hash), ("inputs.json", self.input_receipt_sha256)):
            if digest is not None:
                path = self.partial / name
                _unlinked(path)
                if sha256_file(path) != digest:
                    raise BindingError("S01 attempt evidence changed before finalization")
        outputs = []
        if report is not None:
            self.execution.require_unchanged()
            if self.input_receipt_sha256 is None:
                raise BindingError("S01 attempt cannot record a candidate without verified input evidence")
            if report.get("status") != "BUILT_NOT_YET_ANALYSIS_ELIGIBLE" or not report.get("pending_checks"):
                raise BindingError("S01 attempt cannot declare stage acceptance")
            for name, digest in sorted(report["files"].items()):
                path = self.out / _relative(name)
                _unlinked(path)
                if not path.is_file() or sha256_file(path) != digest:
                    raise BindingError("S01 attempt output identity differs")
                outputs.append({"path": name, "sha256": digest, "bytes": path.stat().st_size})
            for name in ("B_padchest_gr.manifest.json", "publication.integrity.json"):
                path = self.out / name
                _unlinked(path)
                outputs.append({"path": name, "sha256": sha256_file(path), "bytes": path.stat().st_size})
            if json.loads((self.out / "B_padchest_gr.manifest.json").read_text()) != report:
                raise BindingError("S01 attempt published manifest differs from the returned candidate")
        status = "blocked" if report is not None else "refused" if isinstance(error, PermissionError) else "failed"
        record = {**self.start, "status": status, "ended_utc": utc_now(),
                  "started_receipt_sha256": self.start_hash, "inputs_receipt_sha256": self.input_receipt_sha256,
                  "inputs": self.inputs, "config_sections": self.config_sections, "outputs": outputs,
                  "output_root": str(self.out), "output_inventory_status": "VERIFIED_CANDIDATE" if report is not None else "NOT_COLLECTED_ON_FAILURE",
                  "candidate_status": report["status"] if report is not None else None,
                  "pending_acceptance": report["pending_checks"] if report is not None else [],
                  "error_type": type(error).__name__ if error is not None else None,
                  "sealing": {"opened_outcomes": ["train"] if self.input_receipt_sha256 else None,
                              "sealed_outcomes_opened": [] if self.input_receipt_sha256 else None,
                              "authority": "S01_TRAIN_ONLY_SOURCE_CONTRACT" if self.input_receipt_sha256 else None},
                  "provenance_pending": ["host_image_and_base_digest_receipt", "host_facts_reference", "protocol_tag_authority",
                                         "full_stage_acceptance_record"],
                  "code_verified_at_end": report is not None,
                  "code_identity_scope": "entry_and_candidate_publication" if report is not None else "verified_entry_only",
                  "publication_observation": "CANDIDATE_PRESENT" if report is not None else "NO_COMPLETION_CLAIM"}
        if self.start["invocation"]["command"] is None:
            record["provenance_pending"].append("exact_process_command")
        write_json_atomic(self.partial / "stage_record.json", record)
        _unlinked(self.final)
        if self.final.exists():
            raise BindingError("S01 attempt destination already exists")
        self.partial.rename(self.final)
        fsync_dir(self.final.parent)

    def fail(self, error):
        try:
            self.finish(error=error)
        except Exception as exc:  # noqa: BLE001 - fail closed without private paths/parser text
            raise BindingError(f"S01 attempt evidence finalization failed ({type(exc).__name__}); partial evidence is preserved") from None
