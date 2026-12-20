"""Pinned administrative and training-only readers; model imports remain in K2."""
from pathlib import Path
from hashlib import sha256
from datetime import datetime, timezone
from decimal import Decimal, ROUND_HALF_UP
import json
import os
import subprocess
import sys

ROOT = Path('__PIXTRA_HPC_HOME_FF3048533811__/__PIXTRA_HPC_ACCOUNT_965B93152EC6__/isic2017')
CODE = ROOT/'code/554392175b0086f9091bee7f4f165c125c902777'
VENV = ROOT/'code/fd6af2a7d522a521d94e1e6dbf6c85578a1a1454/.venv'
ENV = ROOT/'receipts/env_receipt_fd6af2a7d522.json'
ENV_SHA = 'f4fb05f28065af64b20a2dc304d88ca06ee0017fb7bee1fd78d48a718f00ee1e'
TRAIN = ROOT/'results/train_analysis/ANALYZE_TRAIN_RECEIPT.json'
TRAIN_SHA = 'dadc198a8d340d8bd95ee4ce44b2869596ed6a9bfe1f315e3b1694323b9437d0'
ANNOTATION_ARCHIVES = {
    'ISIC-2017_Training_Part1_GroundTruth.zip':'a602bf91be39e32741f4e833c7a8a36ad966cdac976811424b264587540c4f99',
    'ISIC-2017_Training_Part2_GroundTruth.zip':'3312053763deea7700bd404c85d8d614a7935d4124e058afb1f8d2e81fb6b2e1',
}
DESIGN_SHA = '28501d8f108f36fd35a0623f838eaafb9780ed630ff8523b70f0ca20a9a3492d'
WORDINGS_SHA = '1dc66149020bbede41e9e8616142a12bcad15c33a6e446e8ad3421f64e2b28fc'
CELLS = ('cnxt_grid','cnxt_gap','rn50_grid','rn50_gap')
ALIASES = ('p01','p02','p03','p04')
CUTOFF = datetime(2026,12,17,21,59,tzinfo=timezone.utc)
STAGE = 'entry'


def require(ok, label):
    if not ok:
        raise ValueError(label)


def stage(name):
    global STAGE
    STAGE=name


def time_gate():
    require(datetime.now(timezone.utc) < CUTOFF, 'cutoff')
    require(not (ROOT/'records/R1_PAUSE').exists(),'PI_pause')


def digest(path):
    from hashlib import file_digest
    with Path(path).open('rb') as f:
        return file_digest(f,'sha256').hexdigest()


def checked(path,pin):
    raw=Path(path).read_bytes()
    require(sha256(raw).hexdigest()==pin,'input_pin')
    return raw


def put(path,obj):
    raw=(json.dumps(obj,sort_keys=True,indent=2,allow_nan=False)+'\n').encode('ascii')
    Path(path).open('xb').write(raw)
    return sha256(raw).hexdigest()


def start(run, mode, authority_sha):
    time_gate()
    run=Path(run)
    require(run.parent==ROOT/'records' and run.name.startswith('r1_k1_k2_'),'run_root')
    require(not (run/'STARTED.json').exists() and not (run/'RESULTS').exists(),'create_only')
    authority=json.loads(checked(run/'AUTHORITY.json',authority_sha))
    require(authority['mode']==mode and authority['design_sha256']==DESIGN_SHA and authority['wordings_sha256']==WORDINGS_SHA,'authority_scope')
    checked(run/'PRECHECK.md',authority['precheck_sha256'])
    for name,pin in authority['code_sha256'].items(): checked(run/name,pin)
    for name,pin in authority['documents_sha256'].items(): checked(run/name,pin)
    checked(run/authority['amendment_file'],authority['amendment_sha256'])
    require(datetime.fromisoformat(authority['amendment_utc'])<datetime.now(timezone.utc),'amendment_before_launch')
    require(Path(sys.prefix).resolve()==VENV.resolve(),'venv_prefix')
    env=json.loads(checked(ENV,ENV_SHA))
    freeze=subprocess.run([sys.executable,'-I','-m','pip','freeze','--all'],capture_output=True,text=True,check=True).stdout.splitlines()
    require(freeze==env['freeze'],'pip_freeze')
    manifest=json.loads(checked(run/'INPUTS_PUBLIC.json',authority['inputs_public_sha256']))
    put(run/'STARTED.json',{'mode':mode,'utc':datetime.now(timezone.utc).isoformat(),'authority_sha256':authority_sha})
    return run,authority,manifest


def meta_frame(manifest, labels=False, roles=False):
    import pandas as pd
    columns=['image_id','group_id','split']
    if roles: columns += ['role_f'+str(k) for k in range(5)]
    if labels: columns += ['Y_melanoma']
    frame=pd.read_parquet(ROOT/'cache/train_index.parquet',columns=columns)
    require(frame['split'].eq('train').all() and frame['image_id'].is_unique and frame['group_id'].notna().all(),'training_cohort')
    ids=frame['image_id'].astype(str).tolist()
    require(sha256('\n'.join(ids).encode('utf-8')).hexdigest()==manifest['train_ordered_id_sha256'],'ordered_train_ids')
    fields=['image_id','group_id','split']+(['role_f'+str(k) for k in range(5)] if roles else [])
    canonical=json.dumps(frame[fields].astype(str).to_dict(orient='list'),sort_keys=True,separators=(',',':')).encode('utf-8')
    name='metadata_with_roles_sha256' if roles else 'metadata_e0_sha256'
    require(sha256(canonical).hexdigest()==manifest[name],'selected_metadata')
    return frame


def analysis_api(manifest):
    for name,pin in manifest['analysis_code_sha256'].items(): checked(CODE/name,pin)
    sys.path[:0]=[str(CODE/'isic'),str(CODE/'src')]
    from isic2017 import analysis,evaluate
    receipt=json.loads(checked(TRAIN,TRAIN_SHA))
    require(receipt['settings']['n_boot']==2000 and receipt['settings']['boot_seed']==20260906,'bootstrap_settings')
    return analysis,evaluate,receipt


def rounded(value):
    return Decimal(repr(float(value))).quantize(Decimal('0.001'),rounding=ROUND_HALF_UP)


def branch(interval, names):
    bounds=interval.get('ci95')
    if interval.get('interval_ne') or bounds is None: return names[3]
    lo,hi=map(rounded,bounds)
    require(lo<=hi,'interval_order')
    return names[0] if lo>0 else names[2] if hi<0 else names[1]


def finish(run,mode,files,status):
    time_gate()
    require(not (run/'RESULTS').exists(),'output_exists')
    temporary=run/'RESULTS.pending'
    temporary.mkdir()
    pins={name:put(temporary/name,body) for name,body in files.items()}
    put(temporary/'COMPLETE.json',{'mode':mode,'files':pins,'status':status})
    os.rename(temporary,run/'RESULTS')
    put(run/'PUBLIC_STATUS.json',{'mode':mode,**status})
