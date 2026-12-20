"""Finite, root-closed D4 admission. No study imports occur in this module."""
from datetime import datetime, timezone, timedelta
from hashlib import sha256, file_digest
from pathlib import Path, PurePosixPath
import importlib.abc
import importlib.util
import json
import os
import re
import subprocess
import sys
import socket
import tempfile

ROOT = Path('__PIXTRA_HPC_HOME_FF3048533811__/__PIXTRA_HPC_ACCOUNT_965B93152EC6__/isic2017')
WALL_SECONDS = 1680
CELLS = ('cnxt_grid', 'rn50_grid')
STAGE = 'bootstrap'
FAILED_REQUIRE_TAG = 'no_recorded_require'


def require(ok, label):
    global FAILED_REQUIRE_TAG
    if not ok:
        FAILED_REQUIRE_TAG = label if isinstance(label, str) and re.fullmatch(r'[a-z][a-z0-9_]{0,95}', label) else 'unclassified_require'
        raise RuntimeError(label)


def canonical(body):
    return json.dumps(body, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8')


def digest(path):
    with Path(path).open('rb') as handle:
        return file_digest(handle, 'sha256').hexdigest()


def closed(body):
    """No null/unresolved/root-placeholder/empty fields may reach remote access."""
    if isinstance(body, dict):
        require(bool(body), 'empty_mapping')
        for key, value in body.items():
            require(isinstance(key, str) and key, 'mapping_key')
            closed(value)
    elif isinstance(body, list):
        require(bool(body), 'empty_list')
        for value in body:
            closed(value)
    elif isinstance(body, str):
        require(bool(body.strip()) and not re.search(r'__ROOT|TODO|SET_FROM|UNFILLED|PLACEHOLDER', body), 'unresolved_field')
    elif body is None:
        require(False, 'unresolved_null')


def put(path, body):
    raw = canonical(body) + b'\n'
    with Path(path).open('xb') as handle:
        handle.write(raw)
        handle.flush()
        os.fsync(handle.fileno())
    return sha256(raw).hexdigest()


def read_pin(path, expected):
    require(re.fullmatch('[0-9a-f]{64}', expected) is not None, 'full_hash')
    raw = Path(path).read_bytes()
    require(sha256(raw).hexdigest() == expected, 'metadata_pin')
    return raw


def deadline(authority, need_full_wall=False):
    cutoff = datetime.fromisoformat(authority['latest_finish_utc'])
    require(cutoff.tzinfo is not None, 'cutoff_timezone')
    now = datetime.now(timezone.utc)
    require(now + timedelta(seconds=WALL_SECONDS if need_full_wall else 0) < cutoff, 'finish_cutoff')
    require(not (ROOT / 'records/R2_PAUSE').exists(), 'PI_pause')


def expected_file_keys():
    keys = {'config', 'run_config', 'train_receipt', 'admission_witness',
            'runtime_receipt', 'train_index', 'train_B', 'canvas'}
    for cell in CELLS:
        keys.add(cell + '.reference')
        for fold in range(5):
            for arm, names in (('grid', ('receipt', 'A', 'rows')),
                               ('control', ('receipt', 'A', 'rows', 'probs', 'calibration', 'checkpoint'))):
                for name in names:
                    keys.add(f'{cell}.{fold}.{arm}.{name}')
    return keys


def load_control_package(package, authority_sha, pinset_sha):
    """Administrative bytes only. This is also the operator's local preflight."""
    authority = json.loads(read_pin(package / 'AUTHORITY.json', authority_sha))
    pins = json.loads(read_pin(package / 'PINSET.json', pinset_sha))
    closed(authority)
    closed(pins)
    require(authority['schema'] == 'pixtra.r2.d4_authority/1', 'authority_schema')
    require(pins['schema'] == 'pixtra.r2.d4_pinset/1', 'pinset_schema')
    require(authority['state'] == 'ROOT_CLOSED_AFTER_PRECHECK_AND_PI_GO', 'authority_not_closed')
    require(authority['pinset_sha256'] == pinset_sha
            and authority['precheck_pinset_sha256'] == pinset_sha
            and authority['go_pinset_sha256'] == pinset_sha, 'reviewed_pinset')
    require(authority['mode'] == 'D4_ONLY' and authority['wall_seconds'] == WALL_SECONDS, 'scope_wall')
    require(authority['accounting']['allocated_gpus'] == 4
            and authority['accounting']['allocated_nodes'] == 1
            and authority['accounting']['max_allocated_gpu_seconds'] == 6720,
            'accounting_envelope')
    require(isinstance(authority['operator']['required_node_seconds'], int)
            and authority['operator']['required_node_seconds'] >= WALL_SECONDS
            and isinstance(authority['operator']['minimum_remote_free_bytes'], int)
            and authority['operator']['minimum_remote_free_bytes'] > 0, 'operator_quota_storage')
    require(set(authority['staged_metadata']) == {'admission_witness', 'cnxt_grid.reference', 'rn50_grid.reference'}, 'staged_metadata_set')
    for key, value in authority['staged_metadata'].items():
        require(set(value) == {'local_path', 'remote_name'} and Path(value['remote_name']).name == value['remote_name'], 'metadata_stage_entry')
        require(pins['files'][key]['path'] == '__PIXTRA_HPC_HOME_FF3048533811__/__PIXTRA_HPC_ACCOUNT_965B93152EC6__/isic2017/records/'
                + authority['run_name'] + '/' + value['remote_name'], 'metadata_stage_destination')
    require(set(pins['files']) == expected_file_keys(), 'finite_study_read_set')
    require(set(pins['package']) == {'d4_common.py', 'd4_core.py', 'd4_run.py',
                                   'run_d4.sbatch', 'submit_one.py', 'READ_LIST.md',
                                   'OPERATOR.md', 'AMENDMENT_DRAFT.md'}, 'finite_package')
    for name, expected in pins['package'].items():
        read_pin(package / name, expected)
    require(set(authority['documents']) == {'PRECHECK.md', 'PI_GO.md', 'AMENDMENT_FINAL.md'}, 'authority_documents')
    for name, expected in authority['documents'].items():
        read_pin(package / name, expected)
    require(authority['amendment_is_final'] is True, 'draft_amendment')
    stamp = datetime.fromisoformat(authority['amendment_utc'])
    require(stamp.tzinfo is not None and stamp < datetime.now(timezone.utc), 'amendment_before_launch')
    require(PurePosixPath(pins['code_root']).is_absolute()
            and PurePosixPath(pins['code_root']).is_relative_to(PurePosixPath('__PIXTRA_HPC_HOME_FF3048533811__/__PIXTRA_HPC_ACCOUNT_965B93152EC6__/isic2017/code')), 'code_root')
    required = {'isic2017', 'isic2017.adapter', 'isic2017.common', 'isic2017.train',
                'isic2017.analysis', 'isic2017.evaluate', 'isic2017.transition', 'isic2017.semtra',
                'cxr_audit', 'cxr_audit.models', 'cxr_audit.models.factory',
                'cxr_audit.models.heads', 'cxr_audit.models.backbones',
                'cxr_audit.provenance', 'cxr_audit.provenance.hashing'}
    require(required <= set(pins['sources']), 'source_closure_incomplete')
    for name, entry in {**pins['files'], **pins['sources']}.items():
        require(set(entry) == {'path', 'resolved_path', 'sha256', 'bytes'}, 'read_entry_fields')
        require(re.fullmatch('[0-9a-f]{64}', entry['sha256']) is not None, 'read_entry_sha')
        require(isinstance(entry['bytes'], int) and entry['bytes'] >= (0 if name in pins['sources'] else 1), 'read_entry_size')
        path = PurePosixPath(entry['path'])
        require(path.is_absolute() and '..' not in path.parts
                and path.is_relative_to(PurePosixPath('__PIXTRA_HPC_HOME_FF3048533811__/__PIXTRA_HPC_ACCOUNT_965B93152EC6__/isic2017')), 'read_entry_root')
        if name in pins['sources']:
            require(path.is_relative_to(PurePosixPath(pins['code_root'])) and path.suffix == '.py', 'source_entry_path')
    return authority, pins


class Broker:
    def __init__(self, pins):
        self.entries = {**pins['files'], **{'source:' + k: v for k, v in pins['sources'].items()}}
        paths = [v['path'] for v in self.entries.values()]
        require(len(set(paths)) == len(paths), 'duplicate_read_paths')
        self.opened = set()

    def path(self, key):
        entry = self.entries[key]
        path = Path(entry['path'])
        require(not path.is_symlink() and str(path.resolve(strict=True)) == entry['resolved_path'], 'resolved_leaf_identity')
        require(path.stat().st_size == entry['bytes'] and digest(path) == entry['sha256'], 'input_member_pin')
        self.opened.add(key)
        return path

    def raw(self, key):
        entry = self.entries[key]
        path = self.path(key)
        raw = path.read_bytes()
        require(len(raw) == entry['bytes'] and sha256(raw).hexdigest() == entry['sha256'], 'read_bytes_pin')
        return raw

    def json(self, key):
        return json.loads(self.raw(key))

    def npy(self, key, np):
        # Small retained arrays only. Copy from verified bytes, no path reopening.
        import io
        return np.load(io.BytesIO(self.raw(key)), allow_pickle=False)

    def recheck(self):
        for key in sorted(self.opened):
            self.path(key)


class SourceFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Only finite pinned source modules; no stale .pyc or shadow source route."""
    def __init__(self, pins, broker):
        self.sources, self.broker = pins['sources'], broker

    def find_spec(self, fullname, path=None, target=None):
        protected = fullname == '_d4_width_source' or fullname.split('.')[0] in ('isic2017', 'cxr_audit')
        if not protected:
            return None
        require(fullname in self.sources, 'unlisted_study_import')
        file = self.sources[fullname]['path']
        return importlib.util.spec_from_file_location(fullname, file, loader=self,
                submodule_search_locations=[str(Path(file).parent)] if Path(file).name == '__init__.py' else None)

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        raw = self.broker.raw('source:' + module.__name__)
        exec(compile(raw, module.__spec__.origin, 'exec'), module.__dict__)


def guard_project_reads(package, pins):
    """Python-open guard in addition to explicit checked NumPy/Parquet routes.

    Native readers are not sandboxed by audit hooks; the runner calls them only
    through the finite broker. This is not an OS security boundary.
    """
    allowed = {str(Path(v['path'])) for v in pins['files'].values()}
    allowed |= {str(Path(v['path'])) for v in pins['sources'].values()}
    allowed |= {v['resolved_path'] for v in pins['files'].values()}
    allowed |= {v['resolved_path'] for v in pins['sources'].values()}
    runtime = Path(pins['runtime']['prefix']).resolve()
    resolved_root = ROOT.resolve()
    ipc_root = Path(tempfile.gettempdir()).resolve()
    def audit(event, args):
        if event == 'socket.connect':
            sock, address = args
            local = isinstance(address, (str, bytes)) and sock.family == socket.AF_UNIX
            path = Path(os.fsdecode(address)) if local else None
            permitted = local and path.is_absolute() and path.parent.parent.resolve() == ipc_root
            permitted = permitted and re.fullmatch(r'pymp-[A-Za-z0-9_-]+', path.parent.name) is not None
            permitted = permitted and re.fullmatch(r'listener-[A-Za-z0-9_-]+', path.name) is not None
            require(permitted, 'network_forbidden_in_task')
            return
        if event != 'open' or not isinstance(args[0], (str, bytes, os.PathLike)):
            return
        path = Path(os.fsdecode(args[0])).absolute()
        protected = path.is_relative_to(ROOT) or path.is_relative_to(resolved_root)
        mode, flags = args[1], args[2]
        writing = (isinstance(mode, str) and any(c in mode for c in 'wax+'))
        writing |= bool(flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC))
        if str(path) in allowed:
            require(not writing, 'study_input_write')
        in_runtime = path.is_relative_to(runtime) or path.is_relative_to(Path(pins['runtime']['prefix']))
        if protected and not path.is_relative_to(package) and not in_runtime:
            require(str(path) in allowed, 'unlisted_project_read')
            require(not writing, 'study_input_write')
    sys.addaudithook(audit)


def runtime_gate(pins, broker):
    rt = pins['runtime']
    require(Path(sys.prefix).resolve() == Path(rt['prefix']).resolve(), 'runtime_prefix')
    require(digest(sys.executable) == rt['python_binary_sha256'], 'python_binary')
    receipt = broker.json('runtime_receipt')
    freeze = subprocess.run([sys.executable, '-I', '-B', '-m', 'pip', 'freeze', '--all'],
                            capture_output=True, text=True, check=True).stdout.splitlines()
    require(freeze == receipt['freeze'], 'runtime_freeze')
    require(sys.version.split()[0] == receipt['python'], 'python_version')
    import torch
    import torchvision
    require(torch.__version__ == receipt['torch'] and torchvision.__version__ == receipt['torchvision']
            and torch.version.cuda == receipt['torch_cuda']
            and torch.backends.cudnn.version() == receipt['cudnn'], 'numeric_runtime')
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1, 'one_bound_gpu')
    require(torch.cuda.get_device_name(0) == rt['gpu_name']
            and list(torch.cuda.get_device_capability(0)) == rt['gpu_capability'], 'gpu_hardware')
    require(os.environ.get('SLURM_NTASKS') == '1'
            and os.environ.get('SLURM_CPUS_PER_TASK') == '8'
            and 'SLURM_ARRAY_TASK_ID' not in os.environ
            and os.environ.get('SLURM_RESTART_COUNT', '0') == '0', 'slurm_task_shape')
    require(os.environ.get('CUBLAS_WORKSPACE_CONFIG') == ':4096:8'
            and os.environ.get('PYTHONHASHSEED') == '0', 'numeric_environment')
    info = subprocess.run(['scontrol', 'show', 'job', os.environ['SLURM_JOB_ID'], '-o'],
                          capture_output=True, text=True, check=True).stdout
    fields = dict(token.split('=', 1) for token in info.split() if '=' in token)
    tres = dict(token.split('=', 1) for token in fields['AllocTRES'].split(',') if '=' in token)
    require(tres.get('gres/gpu') == '4' and tres.get('node') == '1'
            and fields['TimeLimit'] == '00:28:00', 'actual_allocation_accounting')
    return torch, {'python': receipt['python'], 'torch': receipt['torch'],
                   'torchvision': receipt['torchvision'], 'cuda': receipt['torch_cuda'],
                   'cudnn': receipt['cudnn'], 'gpu_name': rt['gpu_name'],
                   'alloc_tres': fields['AllocTRES'], 'job_id': os.environ['SLURM_JOB_ID']}


def finish(package, results, receipt, authority, broker):
    deadline(authority)
    load_control_package(package, receipt['authority_sha256'], receipt['pinset_sha256'])
    broker.recheck()  # every opened study/source member unchanged before publication
    pending, final = package / 'RESULTS.pending', package / 'RESULTS'
    require(not pending.exists() and not final.exists(), 'create_only_outputs')
    pending.mkdir(mode=0o700)
    value_sha = put(pending / 'D4_RESULTS.json', results)
    receipt['outputs'] = {'D4_RESULTS.json': value_sha}
    receipt['state'] = 'COMPLETE'
    deadline(authority)
    put(pending / 'COMPLETE.json', receipt)  # last file, create-only
    os.rename(pending, final)
