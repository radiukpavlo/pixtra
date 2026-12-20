"""Root custody: explicit approved phase, one submission, tracked blocking terminal wait."""
from datetime import datetime,timezone,timedelta
from pathlib import Path
from hashlib import sha256
import argparse
import ctypes
import json
import re
import shlex
import subprocess
import sys

PACKAGE=Path(__file__).resolve().parent
PRIVATE=Path('__PIXTRA_DRIVE_ROOT_EA2A06B54E7E__/__PIXTRA_PRIVATE_WORK_NAME_68D59D47E317__/pixtra_r1_20261211')
SSH='__PIXTRA_DRIVE_ROOT_82179DA17054__/WINDOWS/System32/OpenSSH/ssh.exe'
SCP='__PIXTRA_DRIVE_ROOT_82179DA17054__/WINDOWS/System32/OpenSSH/scp.exe'
REMOTE='__PIXTRA_HPC_HOME_FF3048533811__/__PIXTRA_HPC_ACCOUNT_965B93152EC6__/isic2017/records/'
CUTOFF=datetime(2026,12,17,21,59,tzinfo=timezone.utc)
HOURS={'E0':2,'K1':2,'K2':18}

def require(ok,label):
    if not ok:raise RuntimeError(label)

def pin(path,expected):
    raw=Path(path).read_bytes()
    require(sha256(raw).hexdigest()==expected,'input_pin')
    return raw

def put(path,body):
    raw=(json.dumps(body,indent=2,sort_keys=True)+'\n').encode('ascii')
    path.open('xb').write(raw)
    return raw

def ssh(command,**kwargs):
    return subprocess.run([SSH,'-o','BatchMode=yes','-o','ConnectTimeout=20','-o','ServerAliveInterval=30','meluxina',command],**kwargs)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=HOURS,required=True)
    p.add_argument('--go-note',type=Path,required=True)
    p.add_argument('--go-sha256',required=True)
    p.add_argument('--pinset-sha256',required=True)
    p.add_argument('--run-name',required=True)
    p.add_argument('--e0-run')
    p.add_argument('--k1-run')
    p.add_argument('--check-only',action='store_true')
    a=p.parse_args()
    require(all(re.fullmatch('[0-9a-f]{64}',x) for x in (a.go_sha256,a.pinset_sha256)),'full_hash_arguments')
    require(re.fullmatch('r1_k1_k2_'+a.mode.lower()+r'_[0-9]{8}T[0-9]{6}Z',a.run_name),'run_name')
    bundle=json.loads(pin(PACKAGE/'PINSET.json',a.pinset_sha256))
    files={name:pin(PACKAGE/name,value) for name,value in bundle.items()}
    files['PRECHECK.md']=pin(a.go_note,a.go_sha256)
    require(datetime.now(timezone.utc)+timedelta(hours=HOURS[a.mode])<CUTOFF,'finish_before_cutoff')
    require(not (PRIVATE/'R1_PAUSE').exists(),'PI_pause')
    # Check-only is local, pin-only, and creates nothing or contacts no data source.
    if a.check_only:
        print('OPERATOR CHECK_ONLY PASS',flush=True);return 0
    require(a.go_note.resolve()!=(PACKAGE/'SYNTHETIC_PRECHECK.md').resolve(),'synthetic_go_forbidden')
    free=ctypes.c_ulonglong()
    require(ctypes.windll.kernel32.GetDiskFreeSpaceExW('__PIXTRA_DRIVE_ROOT_D7FE3EFA590F__\\',ctypes.byref(free),None,None),'F_query')
    require(free.value>=107374182400,'F_floor')
    docker=subprocess.run(['__PIXTRA_DRIVE_ROOT_82179DA17054__/Program Files/Docker/Docker/resources/bin/docker.exe','ps','-q'],capture_output=True,check=True).stdout
    require(not docker.strip(),'one_container')
    remote=REMOTE+a.run_name
    control=PRIVATE/('k1_k2_control_'+a.run_name)
    control.mkdir()
    state={'mode':a.mode,'remote':remote,'utc':datetime.now(timezone.utc).isoformat(),'state':'PREFLIGHT',
           'pinset_sha256':a.pinset_sha256,'precheck_sha256':a.go_sha256,'F_floor':'PASS','containers':0,
           'operator_sha256':sha256(Path(__file__).read_bytes()).hexdigest()}
    put(control/'PREFLIGHT.json',state)
    try:
        # Only scheduler/quota/receipt metadata; no study array is read here.
        verify="""import json,re,subprocess,sys
from pathlib import Path
root=Path('__PIXTRA_HPC_HOME_FF3048533811__/__PIXTRA_HPC_ACCOUNT_965B93152EC6__/isic2017')
assert not (root/'records/R1_PAUSE').exists()
assert not subprocess.run(['squeue','-h','-A','__PIXTRA_HPC_ACCOUNT_965B93152EC6__'],capture_output=True,text=True,check=True).stdout.strip()
raw=subprocess.run(['myquota','-t','compute','--time','seconds'],capture_output=True,text=True,check=True).stdout
plain=re.sub(r'\\x1b\\[[0-9;]*m','',raw)
line=next(x for x in plain.splitlines() if x.startswith('__PIXTRA_HPC_ACCOUNT_965B93152EC6__ '))
parts=line.split();assert len(parts)==7 and parts[1]=='0' and parts[4].endswith('%')
assert int(parts[3])-int(parts[2])>=REQUIRED_SECONDS
assert __import__('shutil').disk_usage(root).free>=15000000000
env=json.loads((root/'receipts/env_receipt_fd6af2a7d522.json').read_bytes())
assert subprocess.run([sys.executable,'-I','-m','pip','freeze','--all'],capture_output=True,text=True,check=True).stdout.splitlines()==env['freeze']
result={}
for name,run in PREDECESSORS.items():
 p=Path(run);assert p.parent==root/'records' and p.name.startswith('r1_k1_k2_')
 raw=(p/'PUBLIC_STATUS.json').read_bytes();status=json.loads(raw);assert status['state']=='PASS'
 if name=='e0':assert all(status[k]=='PASS' for k in ('p01','p02','p03','p04'))
 result[name+'_run']=run
 result[name+'_status_sha256']=__import__('hashlib').sha256(raw).hexdigest()
 if name=='e0':result['e0_complete_sha256']=__import__('hashlib').sha256((p/'RESULTS/COMPLETE.json').read_bytes()).hexdigest()
print(json.dumps(result))
"""
        predecessors={}
        if a.mode in ('K1','K2'):
            require(a.e0_run is not None,'E0_argument');predecessors['e0']=a.e0_run
        if a.mode=='K2':
            require(a.k1_run is not None,'K1_argument');predecessors['k1']=a.k1_run
        phase_claim=REMOTE+'r1_k1_k2_SUBMITTED_'+a.pinset_sha256+'_'+a.mode
        prefix='from pathlib import Path\nassert not Path('+repr(phase_claim)+').exists()\nREQUIRED_SECONDS='+str(HOURS[a.mode]*3600)+'\nPREDECESSORS='+repr(predecessors)+'\n'
        checked=ssh('__PIXTRA_HPC_HOME_FF3048533811__/__PIXTRA_HPC_ACCOUNT_965B93152EC6__/isic2017/code/fd6af2a7d522a521d94e1e6dbf6c85578a1a1454/.venv/bin/python -I -B -',input=(prefix+verify).encode(),capture_output=True)
        (control/'REMOTE_PREFLIGHT.log').open('xb').write(checked.stdout+checked.stderr)
        require(checked.returncode==0,'remote_preflight')
        predecessors=json.loads(checked.stdout)
        authority=json.loads(files['AUTHORITY.template.json'])
        authority.update({'mode':a.mode,'precheck_sha256':a.go_sha256,**predecessors})
        amendment='k1_amendment.md' if a.mode=='K1' else 'k2_amendment.md'
        authority.update({'amendment_file':amendment,'amendment_sha256':sha256(files[amendment]).hexdigest()})
        files['AUTHORITY.json']=(json.dumps(authority,indent=2,sort_keys=True)+'\n').encode('ascii')
        # Every staged byte except this checksum file is included; none is overwritten.
        files['PAYLOAD.sha256']=''.join(sha256(raw).hexdigest()+'  '+name+'\n' for name,raw in sorted(files.items())).encode('ascii')
        for name,raw in files.items():(control/name).open('xb').write(raw)
        ssh('umask 077; test ! -e '+shlex.quote(remote)+' && mkdir '+shlex.quote(remote),check=True,capture_output=True)
        for name in files:
            subprocess.run([SCP,'-q','-o','BatchMode=yes','-o','ConnectTimeout=20',str(control/name),'meluxina:'+remote+'/'+name],capture_output=True,check=True)
        authority_sha=sha256(files['AUTHORITY.json']).hexdigest()
        lines=['set -euo pipefail','umask 077','cd '+shlex.quote(remote),'sha256sum --status -c PAYLOAD.sha256',
               'mkdir '+shlex.quote(phase_claim),'test ! -e SUBMIT_ONCE',"( set -o noclobber; printf 'one submit\\n' > SUBMIT_ONCE )",
               'sbatch --parsable --wait --time='+str(HOURS[a.mode])+':00:00 --chdir="$PWD" --output="$PWD/JOB.out" --error="$PWD/BATCH.stderr" '
               +'run_study.sbatch '+shlex.quote(remote)+' '+a.mode+' '+authority_sha+' '+a.go_sha256+' | tee SUBMISSION.txt']
        command=('\n'.join(lines)+'\n').encode('ascii');require(b'\r' not in command,'transport_LF')
        (control/'SUBMIT_COMMAND.sh').open('xb').write(command)
        proc=subprocess.Popen([SSH,'-o','BatchMode=yes','-o','ConnectTimeout=20','-o','ServerAliveInterval=30','meluxina','bash -s'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
        proc.stdin.write(command);proc.stdin.close()
        with (control/'SUBMIT_WAIT.log').open('xb') as sink:
            for line in proc.stdout:
                sink.write(line);sink.flush()
                if re.fullmatch(rb'[0-9]+(?:;[A-Za-z0-9_.-]+)?\r?\n',line):
                    state['job_id']=line.decode().strip().split(';')[0]
                    print(a.mode+'_JOB_ID='+state['job_id'],flush=True)
        exitcode=proc.wait();state['submit_wait_exit']=exitcode
        if exitcode==0:
            status=ssh('cat '+shlex.quote(remote+'/PUBLIC_STATUS.json'),capture_output=True,check=True).stdout
            (control/'PUBLIC_STATUS.json').open('xb').write(status)
            require(json.loads(status)['state']=='PASS','study_gate_STOP')
        require(exitcode==0,'job_exit_STOP')
        state.update({'state':'PASS','utc':datetime.now(timezone.utc).isoformat()})
        put(control/(a.mode+'_RESULT.json'),state)
        print(a.mode+' TERMINAL PASS '+str(control/(a.mode+'_RESULT.json')),flush=True)
        return 0
    except Exception:
        state.update({'state':'STOP','utc':datetime.now(timezone.utc).isoformat()})
        put(control/(a.mode+'_RESULT.json'),state)
        print(a.mode+' TERMINAL STOP '+str(control/(a.mode+'_RESULT.json')),flush=True)
        return 1

if __name__=='__main__':
    try:sys.exit(main())
    except Exception as error:
        print('OPERATOR STOP '+type(error).__name__,file=sys.stderr,flush=True)
        sys.exit(1)
