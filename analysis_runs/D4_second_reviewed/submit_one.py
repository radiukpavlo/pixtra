"""Root operator. Default local check only; --submit is the sole launch path."""
from datetime import datetime, timezone, timedelta
from pathlib import Path
from hashlib import sha256
import argparse
import ctypes
import json
import re
import shlex
import subprocess
import sys

PACKAGE = Path(__file__).resolve().parent
sys.path.insert(0, str(PACKAGE))
import d4_common as C


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--authority-sha256', required=True)
    parser.add_argument('--pinset-sha256', required=True)
    parser.add_argument('--submit', action='store_true')
    args = parser.parse_args()
    authority, pins = C.load_control_package(PACKAGE, args.authority_sha256, args.pinset_sha256)
    C.require(re.fullmatch(r'r2_d4_second_[0-9]{8}T[0-9]{6}Z', authority['run_name']), 'run_name')
    cutoff = datetime.fromisoformat(authority['latest_finish_utc'])
    C.require(cutoff.tzinfo is not None and datetime.now(timezone.utc) + timedelta(seconds=C.WALL_SECONDS) < cutoff, 'finish_cutoff')
    if not args.submit:
        print('D4 OPERATOR LOCAL ADMINISTRATIVE CHECK PASS; NO SUBMISSION', flush=True)
        return 0
    op = authority['operator']
    C.require(op['host'] == 'meluxina', 'host')
    control = Path(op['local_control_root'])
    C.require(control.is_absolute() and control.is_dir() and not control.is_symlink(), 'local_control_root')
    C.require(not (control / 'R2_PAUSE').exists(), 'local_pause')
    free = ctypes.c_ulonglong()
    C.require(ctypes.windll.kernel32.GetDiskFreeSpaceExW('__PIXTRA_DRIVE_ROOT_D7FE3EFA590F__\\', ctypes.byref(free), None, None), 'F_query')
    C.require(free.value >= 107374182400, 'F_floor')
    active = subprocess.run([op['docker_executable'], 'ps', '-q'], capture_output=True, check=True).stdout
    C.require(not active.strip(), 'local_container_hold')
    # Permanent global local claim before first network operation. Never retry.
    C.put(control / 'R2_D4_SECOND_SUBMITTED_ONCE.json', {'state': 'CLAIMED_NO_RETRY',
        'authority_sha256': args.authority_sha256, 'pinset_sha256': args.pinset_sha256,
        'run_name': authority['run_name'], 'utc': datetime.now(timezone.utc).isoformat()})
    run = '__PIXTRA_HPC_HOME_FF3048533811__/__PIXTRA_HPC_ACCOUNT_965B93152EC6__/isic2017/records/' + authority['run_name']
    remote_claim = '__PIXTRA_HPC_HOME_FF3048533811__/__PIXTRA_HPC_ACCOUNT_965B93152EC6__/isic2017/records/R2_D4_SECOND_SUBMITTED_ONCE'
    ssh_base = [op['ssh_executable'], '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=20',
                '-o', 'ServerAliveInterval=30', op['host']]
    # Administrative scheduler/quota/storage reads only, with no study payload.
    preflight = """import datetime,json,pathlib,re,shutil,subprocess
root=pathlib.Path('__PIXTRA_HPC_HOME_FF3048533811__/__PIXTRA_HPC_ACCOUNT_965B93152EC6__/isic2017')
assert not (root/'records/R2_PAUSE').exists()
assert not pathlib.Path(REMOTE_CLAIM).exists()
assert not subprocess.run(['squeue','-h','-A','__PIXTRA_HPC_ACCOUNT_965B93152EC6__'],capture_output=True,text=True,check=True).stdout.strip()
text=subprocess.run(['myquota','-t','compute','--time','seconds'],capture_output=True,text=True,check=True).stdout
plain=re.sub(r'\\x1b\\[[0-9;]*m','',text)
fields=next(line for line in plain.splitlines() if line.startswith('__PIXTRA_HPC_ACCOUNT_965B93152EC6__ ')).split()
assert len(fields)==7 and fields[1]=='0' and fields[4].endswith('%')
assert int(fields[3])-int(fields[2]) >= REQUIRED_NODE_SECONDS
assert shutil.disk_usage(root).free >= MINIMUM_FREE_BYTES
assert datetime.datetime.now(datetime.timezone.utc)+datetime.timedelta(seconds=1680)<datetime.datetime.fromisoformat(CUTOFF)
print('D4 REMOTE ADMINISTRATIVE PREFLIGHT PASS')
"""
    prefix = ('REMOTE_CLAIM=' + repr(remote_claim) + '\nREQUIRED_NODE_SECONDS=' + repr(op['required_node_seconds'])
              + '\nMINIMUM_FREE_BYTES=' + repr(op['minimum_remote_free_bytes']) + '\nCUTOFF=' + repr(authority['latest_finish_utc']) + '\n')
    checked_python = ("printf '%s  %s\\n' " + shlex.quote(pins['runtime']['python_binary_sha256'])
                      + ' ' + shlex.quote(pins['runtime']['python'])
                      + ' | sha256sum --status -c - && ' + shlex.quote(pins['runtime']['python']) + ' -I -B -')
    result = subprocess.run(ssh_base + [checked_python],
                            input=(prefix + preflight).encode(), capture_output=True)
    C.require(result.returncode == 0 and result.stdout.strip() == b'D4 REMOTE ADMINISTRATIVE PREFLIGHT PASS', 'remote_preflight_STOP')
    files = {name: C.read_pin(PACKAGE / name, expected) for name, expected in pins['package'].items()}
    files.update({name: C.read_pin(PACKAGE / name, expected) for name, expected in authority['documents'].items()})
    files['PINSET.json'] = C.read_pin(PACKAGE / 'PINSET.json', args.pinset_sha256)
    files['AUTHORITY.json'] = C.read_pin(PACKAGE / 'AUTHORITY.json', args.authority_sha256)
    # Exactly three root-owned, admitted metadata projections are transported.
    # This runs only after --submit and both actual approvals, never check-only.
    for key, entry in authority['staged_metadata'].items():
        raw = C.read_pin(Path(entry['local_path']), pins['files'][key]['sha256'])
        C.require(len(raw) == pins['files'][key]['bytes'], 'staged_metadata_size')
        C.require(entry['remote_name'] not in files, 'metadata_name_collision')
        files[entry['remote_name']] = raw
    files['PAYLOAD.sha256'] = ''.join(sha256(raw).hexdigest() + '  ' + name + '\n' for name, raw in sorted(files.items())).encode()
    # A separate create-only spool holds exact transfer bytes; no overwritten files.
    spool = control / authority['run_name']
    spool.mkdir()
    for name, raw in files.items():
        with (spool / name).open('xb') as handle:
            handle.write(raw)
    command = 'umask 077; mkdir ' + shlex.quote(remote_claim) + ' && mkdir ' + shlex.quote(run)
    subprocess.run(ssh_base + [command], capture_output=True, check=True)
    for name in files:
        subprocess.run([op['scp_executable'], '-q', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=20',
                        str(spool / name), op['host'] + ':' + run + '/' + name], capture_output=True, check=True)
    deadline = cutoff.astimezone(timezone.utc).strftime('%Y-%m-%dT%H:%M:%S')
    lines = ['set -euo pipefail', 'umask 077', 'export TZ=UTC', 'cd ' + shlex.quote(run),
        'sha256sum --status -c PAYLOAD.sha256', 'test ! -e SUBMIT_ONCE',
        "( set -o noclobber; printf 'one submit\\n' > SUBMIT_ONCE )",
        'sbatch --parsable --wait --deadline=' + shlex.quote(deadline)
        + ' --time=00:28:00 --chdir="$PWD" --output="$PWD/JOB.out" --error="$PWD/BATCH.stderr"'
        + ' run_d4.sbatch ' + shlex.quote(run) + ' ' + args.authority_sha256 + ' ' + args.pinset_sha256
        + ' ' + shlex.quote(pins['runtime']['python'])]
    # No retries or second submission, including on transport uncertainty.
    command = ('\n'.join(lines) + '\n').encode('ascii')
    proc = subprocess.Popen(ssh_base + ['bash -s'], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    proc.stdin.write(command)
    proc.stdin.close()
    job_id = None
    with (spool / 'SUBMIT_WAIT.log').open('xb') as sink:
        for line in proc.stdout:
            sink.write(line)
            sink.flush()
            if re.fullmatch(rb'[0-9]+(?:;[A-Za-z0-9_.-]+)?\r?\n', line):
                C.require(job_id is None, 'multiple_submission_ids')
                job_id = line.decode().strip().split(';')[0]
                print('D4 JOB_ID=' + job_id, flush=True)
    C.require(proc.wait() == 0, 'submission_or_job_STOP')
    C.require(job_id is not None, 'job_id_unavailable')
    accounting = subprocess.run(ssh_base + ['sacct -X -n -P -j ' + job_id
        + ' --format=JobIDRaw,State,ExitCode,ElapsedRaw,AllocTRES'], capture_output=True, text=True, check=True).stdout
    rows = [line.strip().split('|') for line in accounting.splitlines() if line.strip()]
    rows = [row for row in rows if row[0] == job_id]
    C.require(len(rows) == 1, 'terminal_accounting_unavailable')
    row = rows[0]
    C.require(row[1] == 'COMPLETED' and row[2] == '0:0' and 0 < int(row[3]) <= C.WALL_SECONDS, 'terminal_accounting_state')
    tres = dict(token.split('=', 1) for token in row[4].split(',') if '=' in token)
    C.require(tres.get('gres/gpu') == '4' and tres.get('node') == '1', 'terminal_accounting_allocation')
    C.put(spool / 'ACCOUNTING.json', {'job_id': job_id, 'state': row[1], 'exit_code': row[2],
        'elapsed_seconds': int(row[3]), 'allocated_tres': row[4],
        'allocated_gpu_seconds': 4 * int(row[3])})
    # Terminal confirmation reads exactly one aggregate completion receipt.
    terminal = subprocess.run(ssh_base + ['cat ' + shlex.quote(run + '/RESULTS/COMPLETE.json')], capture_output=True, check=True).stdout
    done = json.loads(terminal)
    C.require(done['state'] == 'COMPLETE' and done['authority_sha256'] == args.authority_sha256
              and done['pinset_sha256'] == args.pinset_sha256, 'terminal_receipt_STOP')
    with (spool / 'COMPLETE.json').open('xb') as handle:
        handle.write(terminal)
    print('D4 TERMINAL COMPLETE; aggregate values retained for root custody', flush=True)
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except Exception as error:
        print('D4 OPERATOR STOP ' + type(error).__name__, file=sys.stderr, flush=True)
        sys.exit(1)
