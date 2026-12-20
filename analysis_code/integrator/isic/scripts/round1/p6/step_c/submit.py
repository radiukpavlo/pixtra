"""Root-only, single P6 submission after the exact step-c pre-check PASS."""

from pathlib import Path
from hashlib import sha256
from datetime import datetime, timezone
import argparse
import ctypes
import json
import re
import shlex
import subprocess

PACKAGE = Path("__R1_COORDINATION_ROOT__/requests/20261212T233000Z_R1_P6_STEP_C_PRECHECK")
PRIVATE = Path("__R1_R1_PRIVATE_WORK__")
REMOTE = "__R1_ISIC2017_PROJECT_HOME__/records/"
SSH = "__R1_OPENSSH_INSTALL_ROOT__/ssh.exe"
SCP = "__R1_OPENSSH_INSTALL_ROOT__/scp.exe"
PINS = {
    "p6_extract.py": "831448bdb8188f7096cb38d4b1a4084e12b63b1e26d93729848926a136d4da34",
    "p6_frozen_intervals.py": "46933309a20e2ab345768624cc7ef7277f03edb8d9cc66fc5735aa225cdc29c4",
    "p6_step_c.sbatch": "07884273dbd0097dba3a730cb690e0cbf43a6cdd4a8fc0b4b05a415a65c8638d",
    "p6_amendment.md": "4bafda9da8d84659ff544c0b6ca87419c3ce2748821d76d8cf47750546000fbc",
}


def now():
    return datetime.now(timezone.utc).isoformat()


def pin(path, expected):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise RuntimeError("input_pin")
    return raw


def put(path, raw):
    with path.open("xb") as stream:
        stream.write(raw)


def document(path, data):
    put(path, (json.dumps(data, indent=2, sort_keys=True) + "\n").encode("ascii"))


def ssh(command, **kwargs):
    return subprocess.run([SSH, "-o", "BatchMode=yes", "-o", "ConnectTimeout=20",
                           "-o", "ServerAliveInterval=30", "meluxina", command], **kwargs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--go-note", type=Path, required=True)
    parser.add_argument("--go-sha256", required=True)
    parser.add_argument("--run-name", required=True)
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9a-f]{64}", args.go_sha256):
        raise RuntimeError("precheck_hash_argument")
    if not re.fullmatch(r"r1_p6_step_c_[0-9]{8}T[0-9]{6}Z", args.run_name):
        raise RuntimeError("run_name_argument")
    free = ctypes.c_ulonglong()
    if not ctypes.windll.kernel32.GetDiskFreeSpaceExW("__R1_FREE_SPACE_DRIVE__", ctypes.byref(free), None, None):
        raise RuntimeError("free_space_query")
    if free.value < 107374182400:
        raise RuntimeError("F_floor")
    containers = subprocess.run(["__R1_DOCKER_INSTALL_ROOT__/resources/bin/docker.exe", "ps", "-q"],
                                capture_output=True, check=True).stdout
    if containers.strip():
        raise RuntimeError("local_container_present")
    files = {name: pin(PACKAGE / name, digest) for name, digest in PINS.items()}
    files["PRECHECK.md"] = pin(args.go_note, args.go_sha256)
    files["PI_FINAL_0059.md"] = pin(Path("__R1_COORDINATION_ROOT__/requests/20261213-0059_PI_R1_P6_RESUME_ONLY_CUTOFF_17DEC_ASK_AGAIN_ON_FAIL_PRECHECK_ROUTE_MORE_LANES_FINAL.md"),
                                     "576741d653f684ca12b0cfb239b2688cd62c0b12059e6574c47816525c56052e")
    files["STEP_AB_RESULT.md"] = pin(Path("__R1_COORDINATION_ROOT__/requests/20261212T232103Z_R1_P6_STEP_AB_LAUNCH/RESULT_RECORD.md"),
                                     "cca02935bf4849f873c05edfcac62d66cc88c7acb452941206b47c16a5409936")
    template = json.loads(pin(PACKAGE / "AUTHORITY.template.json",
                             "ad828c16a5c7b3bda92c0b1142678cc1978f885d611a902818e8c819a8cee760"))
    template["precheck_sha256"] = args.go_sha256
    files["AUTHORITY.json"] = (json.dumps(template, indent=2, sort_keys=True) + "\n").encode("ascii")
    control = PRIVATE / ("p6_step_c_control_" + args.run_name.removeprefix("r1_p6_step_c_"))
    control.mkdir()
    for name, raw in files.items():
        put(control / name, raw)
    authority_sha = sha256(files["AUTHORITY.json"]).hexdigest()
    remote = REMOTE + args.run_name
    state = {"written_utc": now(), "state": "STAGING", "remote": remote, "go_sha256": args.go_sha256,
             "authority_sha256": authority_sha, "F_floor": "PASS", "containers": 0,
             "operator_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
             "files": {name: sha256(raw).hexdigest() for name, raw in files.items()}}
    document(control / "PREFLIGHT.json", state)
    try:
        ssh("umask 077; test ! -e " + shlex.quote(remote) + " && mkdir " + shlex.quote(remote), check=True)
        for name in files:
            subprocess.run([SCP, "-q", "-o", "BatchMode=yes", "-o", "ConnectTimeout=20",
                            str(control / name), "meluxina:" + remote + "/" + name], check=True)
        lines = ["set -euo pipefail", "umask 077", "cd " + shlex.quote(remote)]
        for name, raw in files.items():
            lines.append("printf '%s  %s\\n' " + sha256(raw).hexdigest() + " " + shlex.quote(name)
                         + " | sha256sum --status -c -")
        lines += ["test ! -e SUBMIT_ONCE", "( set -o noclobber; printf 'one submit\\n' > SUBMIT_ONCE )",
                  "sbatch --parsable --wait --chdir=\"$PWD\" --output=\"$PWD/STEP_C.out\" --error=\"$PWD/BATCH.stderr\" "
                  + "p6_step_c.sbatch " + shlex.quote(remote) + " " + authority_sha + " "
                  + args.go_sha256 + " | tee SUBMISSION.txt"]
        command = ("\n".join(lines) + "\n").encode("ascii")
        if b"\r" in command:
            raise RuntimeError("transport_line_endings")
        put(control / "SUBMIT_COMMAND.sh", command)
        process = subprocess.Popen([SSH, "-o", "BatchMode=yes", "-o", "ConnectTimeout=20",
                                    "-o", "ServerAliveInterval=30", "meluxina", "bash -s"],
                                   stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        process.stdin.write(command)
        process.stdin.close()
        with (control / "SUBMIT_WAIT.log").open("xb") as sink:
            for line in process.stdout:
                sink.write(line)
                sink.flush()
                if re.fullmatch(rb"[0-9]+(?:;[A-Za-z0-9_.-]+)?\r?\n", line):
                    job_id = line.decode("ascii").strip().split(";")[0]
                    state["job_id"] = job_id
                    put(control / "JOB_ID.txt", (job_id + "\n").encode("ascii"))
                    print("P6_STEP_C_JOB_ID=" + job_id, flush=True)
        result = process.wait()
        state.update({"written_utc": now(), "state": "JOB_EXIT_ZERO" if result == 0 else "STOP",
                      "submit_wait_exit": result})
        document(control / "P6_RESULT.json", state)
        print("P6_STEP_C_TERMINAL " + state["state"] + " " + str(control / "P6_RESULT.json"), flush=True)
        return result
    except Exception:
        state.update({"written_utc": now(), "state": "STOP", "category": "operator_or_transport"})
        document(control / "P6_RESULT.json", state)
        print("P6_STEP_C_TERMINAL STOP operator_or_transport " + str(control / "P6_RESULT.json"), flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
