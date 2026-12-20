"""One admitted D4 job. No classifier/calibration fit or diagnosis metric."""
from dataclasses import replace
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
import io
import json
import sys
import time

PACKAGE = Path(__file__).resolve().parent
sys.path.insert(0, str(PACKAGE))
import d4_common as C
import d4_core as CORE


def fit_arm(arrays, B, groups, roles, st, bs, analysis, np, authority):
    pred = np.full(B.shape, np.nan, dtype=np.float64)
    base = np.full(B.shape, np.nan, dtype=np.float64)
    fitted = np.ones(B.shape[1], dtype=bool)
    sds, metadata = [], []
    for fold in range(5):
        C.deadline(authority)
        A = arrays[fold]
        C.require(A.shape == (len(B), 512) and A.dtype == np.float32 and np.isfinite(A).all(), 'A512_input')
        fit, held = roles[:, fold] == 'fit', roles[:, fold] == 'heldout'
        tf = analysis.fit_transition(A[fit], B[fit], groups[fit], st)
        prediction = tf.ridge.predict(A[held])
        C.require(np.isfinite(prediction[:, tf.ridge.fitted]).all(), 'eligible_prediction_finite')
        pred[held], base[held] = prediction, tf.mean
        fitted &= tf.ridge.fitted
        sds.append(tf.sd0)
        metadata.append({'fold': fold, 'rank': int(tf.ridge.prep.rank),
                         'explained': float(tf.ridge.prep.explained),
                         'lambda': tf.ridge.lam.tolist(), 'fitted': tf.ridge.fitted.tolist()})
        del tf
    # Exact original rho_mae reporting includes this SD pooling, although rho cancels SD.
    C.require(analysis.REPORTING_SD_POOLING == 'mean_of_fold_fit_sd_ddof0', 'reporting_SD_recipe')
    sd = np.nanmean(np.stack(sds), axis=0)
    res, _ = analysis.rho_analysis(pred, base, B, groups, fitted, bs, st, sd=sd)
    return {'pred': pred, 'base': base, 'ref': B, 'groups': groups,
            'fitted': fitted, 'res': res, 'folds': metadata}


def bind_members(prefix, receipt, broker, pins, names):
    for name, leaf in names.items():
        key = prefix + '.' + name
        entry = pins['files'][key]
        member_key = entry['path'] if name == 'checkpoint' else leaf
        C.require(receipt['members'][member_key] == entry['sha256'], 'receipt_member_binding')
        broker.path(key)


def main():
    C.require(len(sys.argv) == 3, 'arguments')
    authority_sha, pinset_sha = sys.argv[1:]
    authority, pins = C.load_control_package(PACKAGE, authority_sha, pinset_sha)
    C.require(PACKAGE.parent == (C.ROOT / 'records').resolve()
              and PACKAGE.name == authority['run_name']
              and PACKAGE.name.startswith('r2_d4_second_') and not PACKAGE.is_symlink(), 'run_directory')
    C.require(not any((PACKAGE / p).exists() for p in ('STARTED.json', 'RESULTS', 'RESULTS.pending', 'STOP.json')), 'no_retry')
    C.deadline(authority, need_full_wall=True)
    C.put(PACKAGE / 'STARTED.json', {'mode': 'D4_ONLY', 'authority_sha256': authority_sha,
          'pinset_sha256': pinset_sha, 'utc': datetime.now(timezone.utc).isoformat()})
    started = time.monotonic()
    broker = C.Broker(pins)
    C.STAGE = 'runtime_and_source_admission'
    torch, runtime = C.runtime_gate(pins, broker)
    C.guard_project_reads(PACKAGE, pins)
    for name in pins['sources']:
        broker.path('source:' + name)
    C.require(not any(name.split('.')[0] in ('isic2017', 'cxr_audit') for name in sys.modules), 'no_prior_study_import')
    sys.meta_path.insert(0, C.SourceFinder(pins, broker))
    import numpy as np
    import pandas as pd
    import yaml
    from isic2017 import analysis as AN, adapter as AD, train as T
    from cxr_audit.models import factory, heads

    config = yaml.safe_load(broker.raw('config'))
    run = yaml.safe_load(broker.raw('run_config'))['run']
    receipt = broker.json('train_receipt')
    witness = broker.json('admission_witness')
    C.require(receipt['schema'] == 'isic2017.analyze_train/1'
              and receipt['config_sha256'] == pins['files']['config']['sha256'], 'analysis_receipt')
    inputs = receipt['train_inputs']
    C.require(sha256(C.canonical(inputs)).hexdigest() == pins['retention']['train_inputs_identity_sha256'], 'retained_training_identity')
    # Cache/audit historical identities stay in these pinned metadata records.
    # No fresh cache-receipt, validation-audit or audit-pair file is opened.
    C.require(witness['schema'] == 'pixtra.r2.d4.training_admission_witness/1'
              and witness['historical_train_analysis_receipt_sha256'] == pins['files']['train_receipt']['sha256']
              and witness['historical_cache_receipt_sha256'] == inputs['receipt_sha256']
              and witness['historical_validation_audit_identity'] == inputs['validation_audit']
              and witness['train_inputs_identity_sha256'] == pins['retention']['train_inputs_identity_sha256']
              and witness['no_fresh_validation_audit_or_full_cache_verification_claim'] is True
              and witness['only_consumed_payloads_rehashed_before_use_and_publication'] is True,
              'root_admission_witness')
    # No fit.load_inputs, verify_cache, verify_audit, or diagnosis-label reader.
    for key in ('train_index', 'train_B', 'canvas'):
        C.require(inputs['members'][Path(pins['files'][key]['path']).name] == pins['files'][key]['sha256'], 'consumed_train_member')
        C.require(witness['payload_members'][Path(pins['files'][key]['path']).name] == pins['files'][key]['sha256'], 'witness_payload_member')
    source_by_relative = {str(Path(entry['path']).relative_to(pins['code_root'])): entry['sha256']
                          for entry in pins['sources'].values()}
    for name, value in receipt['code_sha256'].items():
        C.require(source_by_relative.get(name) == value, 'analysis_source_closure')
    st = receipt['settings']
    tr = config['analysis']['transition']
    expected = {'lambdas': [float(x) for x in tr['ridge']['lambdas']],
                'n_inner': tr['ridge']['n_inner'], 'min_obs': tr['ridge']['min_obs'],
                'var_frac': tr['latent']['var_frac'], 'cap': tr['latent']['cap'],
                'inner_salt': config['folds']['inner_salt'],
                'n_boot': config['evaluation']['n_boot'], 'boot_seed': config['evaluation']['boot_seed']}
    C.require(all(st[k] == v for k, v in expected.items()), 'frozen_transition_settings')
    C.require(witness['settings'] == st, 'root_settings_binding')
    C.require(config['classifier']['seed'] == 17 and config['folds']['n_outer'] == 5
              and run['eval_batch'] == 32 and run['torch_threads'] == 8,
              'frozen_extraction_settings')
    torch.set_num_threads(run['torch_threads'])
    C.STAGE = 'projected_training_cohort'
    columns = ['image_id', 'group_id', 'split'] + [f'role_f{f}' for f in range(5)]
    C.require(columns == witness['index_columns']
              and set(witness['forbidden_columns']) == {'diagnosis', 'Y_melanoma', 'Y_seborrheic_keratosis'}, 'projected_column_contract')
    frame = pd.read_parquet(broker.path('train_index'), columns=columns)
    C.require(frame['split'].eq('train').all() and frame['image_id'].is_unique
              and not frame[columns].isna().any().any(), 'train_identity_metadata')
    ordered_sha = sha256('\n'.join(frame['image_id'].astype(str)).encode()).hexdigest()
    C.require(ordered_sha == receipt['train_ordered_id_sha256'] == inputs['ordered_id_sha256']
              == witness['ordered_id_sha256'], 'ordered_train_ids')
    metadata_sha = sha256(C.canonical(frame[columns].astype(str).to_dict(orient='list'))).hexdigest()
    bframe = pd.read_parquet(broker.path('train_B'), columns=['image_id', *AN.TARGETS])
    C.require(frame['image_id'].equals(bframe['image_id'])
              and ['image_id', *AN.TARGETS] == witness['semantic_columns']
              and list(AN.TARGETS) == witness['target_order'], 'semantic_reference_order')
    B = bframe[list(AN.TARGETS)].to_numpy(dtype=np.float64)
    groups, roles = frame['group_id'].astype(str).to_numpy(), frame[columns[3:]].to_numpy()
    CORE.validate_cohort(B=B, groups=groups, roles=roles, settings=st, np=np)
    canvas_path = broker.path('canvas')
    canvas = np.load(canvas_path, mmap_mode='r', allow_pickle=False)
    C.require(canvas.shape == (len(frame), 512, 512, 3) and canvas.dtype == np.uint8, 'identity_canvas')
    del canvas, bframe
    dummy = np.zeros((len(frame), 2), dtype=np.float32)
    records, original_arrays = {}, {}
    C.STAGE = 'all_fold_admission'
    for cell in C.CELLS:
        original_arrays[cell] = []
        for fold in range(5):
            grid_key, ctrl_key = f'{cell}.{fold}.grid', f'{cell}.{fold}.control'
            original, control = broker.json(grid_key + '.receipt'), broker.json(ctrl_key + '.receipt')
            meta = pins['retention']['folds'][cell][str(fold)]
            C.require(receipt['fold_complete_receipts_sha256'][cell][fold] == pins['files'][grid_key + '.receipt']['sha256']
                      == meta['original_fold_sha256'], 'original_grid_receipt')
            for record in (original, control):
                C.require(record['schema'] == 'isic2017.stage/1' and record['stage'] == 'complete', 'complete_fold')
                ident = record['identity']
                C.require(ident['inputs'] == inputs and ident['fit'] == str(fold) and ident['cell'] == cell
                          and ident['seed'] == 1 and ident['smoke'] is None
                          and ident['config_sha256'] == receipt['config_sha256'], 'fold_identity')
                C.require(ident['imaging'] == config['imaging'] and ident['classifier'] == config['classifier']
                          and ident['run']['eval_batch'] == run['eval_batch'], 'retained_inference_route')
                for name, value in ident['code_sha256'].items():
                    C.require(source_by_relative.get(name) == value, 'classifier_source_closure')
            ident = control['identity']
            C.require(sha256(C.canonical(ident)).hexdigest() == meta['identity_sha256'], 'control_identity_pin')
            C.require(ident['variant'] == 'width_matched_gap' and ident['width'] == 32
                      and ident['original_fold_sha256'] == meta['original_fold_sha256']
                      and ident['runner_sha256'] == pins['retention']['retained_runner_sha256']
                      and ident['amendment_sha256'] == pins['retention']['retained_amendment_sha256'], 'width_control_identity')
            parent = {k: v for k, v in ident.items() if k not in (
                'post_hoc', 'variant', 'width', 'original_fold_sha256', 'runner_sha256', 'amendment_sha256')}
            C.require(parent == original['identity'], 'control_parent_identity')
            bind_members(grid_key, original, broker, pins, {'A': 'A.npy', 'rows': 'rows.npy'})
            bind_members(ctrl_key, control, broker, pins, {'A': 'A.npy', 'rows': 'rows.npy',
                'probs': 'probs.npy', 'calibration': 'calibration.json', 'checkpoint': 'best.pt'})
            for prefix in (grid_key, ctrl_key):
                C.require(np.array_equal(broker.npy(prefix + '.rows', np), np.arange(len(frame))), 'canonical_array_rows')
            original_arrays[cell].append(broker.npy(grid_key + '.A', np))
            records[(cell, fold)] = control

    # Gate 1 is GLOBAL. Every retained control replays before ANY transition fit.
    C.STAGE = 'global_retained_replay'
    control_arrays, replay_times = {}, {}
    device = torch.device('cuda')
    class WidthMatchedHead(torch.nn.Module):
        """Exact retained head shape/body from pinned r1_width_matched_fit source."""
        def __init__(self, grid):
            super().__init__()
            C.require(grid.channels == 32, 'projection_width')
            self.conv, self.bn, self.relu = grid.conv, grid.bn, grid.relu
            self.linear = torch.nn.Linear(32, grid.linear.out_features)
        @property
        def a_dim(self):
            return 32
        def latent(self, fmap):
            return self.relu(self.bn(self.conv(fmap))).mean(dim=(2, 3))
        def forward(self, fmap):
            return self.linear(self.latent(fmap))
    for cell in C.CELLS:
        control_arrays[cell] = []
        for fold in range(5):
            C.deadline(authority)
            tick = time.monotonic()
            key = f'{cell}.{fold}.control'
            T.set_determinism(int(config['classifier']['seed']))
            # Allocate architecture, then strictly overwrite EVERY tensor/buffer.
            # No pretrained-asset reader/download, classifier fit or optimizer.
            base = factory.build_cell(cell, 2, weights_path=None)
            base.head = WidthMatchedHead(base.head)
            base.spec = replace(base.spec, a_dim=32, bottleneck='width_matched_gap')
            model = T.IsicCell(base).to(device)
            state = torch.load(io.BytesIO(broker.raw(key + '.checkpoint')), map_location='cpu', weights_only=True)
            model.load_state_dict(state, strict=True)
            del state, base
            cal = broker.json(key + '.calibration')
            C.require(cal['fit_on'] == 'select' and cal['ordered_id_sha256'] == ordered_sha, 'saved_calibration_identity')
            temperatures = [cal['temperatures'][head] for head in AD.HEADS]
            ds = T.CanvasRGBSet(canvas_path, np.arange(len(frame)), dummy, 0, False)
            dl = T.loader(ds, int(run['eval_batch']), run)
            rows, A = CORE.extract_control_position(model=model, batches=dl, device=device,
                imaging=config['imaging'], saved_a32=broker.npy(key + '.A', np),
                saved_probs=broker.npy(key + '.probs', np), temperatures=temperatures,
                np=np, torch=torch, train=T, heads=heads, width_head_class=WidthMatchedHead)
            C.require(np.array_equal(rows, np.arange(len(frame))), 'extraction_order')
            control_arrays[cell].append(A)
            del model, dl, ds
            torch.cuda.empty_cache()
            replay_times[f'{cell}.{fold}'] = time.monotonic() - tick
    C.require(sum(len(v) for v in control_arrays.values()) == 10, 'global_replay_completion')
    # Gate 2 is GLOBAL. Reproduce BOTH original semantic reports before control fits.
    C.STAGE = 'original_reference_reproduction'
    bs = AN.bootstrap(groups, st)
    originals, references, fitting_times = {}, {}, {}
    for cell in C.CELLS:
        tick = time.monotonic()
        original = fit_arm(original_arrays[cell], B, groups, roles, st, bs, AN, np, authority)
        reference = broker.json(cell + '.reference')
        C.require(set(reference) == {'schema', 'source_path', 'source_sha256', 'rho_mae'}, 'semantic_projection_fields')
        C.require(reference['schema'] == 'pixtra.r2.d4.semantic_reference/1'
                  and reference['source_path'] == str(C.ROOT / 'results/train_analysis' / (cell + '.json'))
                  and reference['source_sha256'] == receipt['outputs'][cell + '.json'], 'semantic_projection_provenance')
        C.require(AN.canonical_json(original['res']) == AN.canonical_json(reference['rho_mae']), 'original_reference_exact_reproduction')
        originals[cell], references[cell] = original, pins['files'][cell + '.reference']['sha256']
        fitting_times[cell + '.original'] = time.monotonic() - tick
    C.STAGE = 'new_control_transition'
    results = {'schema': 'pixtra.r2.d4_results/1', 'post_hoc': True,
        'scope': 'five fixed training OOF folds; retained classifiers; MAE semantic reconstruction',
        'contrast': 'original-grid-minus-input-matched-control', 'backbones': {}, 'slots': {}}
    for cell, backbone in zip(C.CELLS, ('cnxt', 'rn50'), strict=True):
        tick = time.monotonic()
        control = fit_arm(control_arrays[cell], B, groups, roles, st, bs, AN, np, authority)
        delta = AN.delta_rho(originals[cell], control, bs, st)
        results['backbones'][backbone] = {'standalone_grid': originals[cell]['res'],
            'standalone_control': control['res'], 'common_target_comparison': delta,
            'control_transition_folds': control['folds'], 'grid_transition_folds': originals[cell]['folds']}
        values = (delta['rho_a'], delta['rho_b'], delta['delta'])
        for suffix, value in zip(('rho-grid-common', 'rho-control-common', 'rho-grid-minus-control'), values, strict=True):
            results['slots'][f'r2-input-matched-{backbone}-oof-{suffix}'] = value
        fitting_times[cell + '.control'] = time.monotonic() - tick
    C.require(len(results['slots']) == 6, 'six_slots')
    C.STAGE = 'final_identity_and_publication'
    complete = {'schema': 'pixtra.r2.d4_complete/1', 'mode': 'D4_ONLY',
        'authority_sha256': authority_sha, 'pinset_sha256': pinset_sha,
        'train_receipt_sha256': pins['files']['train_receipt']['sha256'],
        'root_admission_sha256': pins['files']['admission_witness']['sha256'],
        'projected_metadata_sha256': metadata_sha, 'ordered_id_sha256': ordered_sha,
        'reference_projection_sha256': references, 'runtime': runtime,
        'global_retained_replay': 'PASS_BITWISE_ALL_TEN', 'original_reference_reproduction': 'PASS_EXACT_BOTH',
        'classifier_fits': 0, 'calibration_fits': 0, 'transition_fits': 20,
        'read_entry_pins': {k: v['sha256'] for k, v in broker.entries.items() if k in broker.opened},
        'bootstrap_counts_sha256': sha256(bs.counts.tobytes(order='C')).hexdigest(),
        'replay_seconds': replay_times, 'transition_seconds': fitting_times,
        'elapsed_seconds_before_final_recheck': time.monotonic() - started,
        'peak_cuda_reserved_bytes': torch.cuda.max_memory_reserved(),
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'inference_limit': 'fixed trained models and transitions; group bootstrap, no refits in replicates'}
    results = json.loads(AN.canonical_json(results))
    C.finish(PACKAGE, results, complete, authority, broker)
    print('D4 TERMINAL COMPLETE', flush=True)  # no selected branch or result values


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        # No exception message/traceback: path, IDs and values stay private.
        if (PACKAGE / 'STARTED.json').exists() and not (PACKAGE / 'STOP.json').exists():
            C.put(PACKAGE / 'STOP.json', {'state': 'STOP', 'stage': C.STAGE, 'error_type': type(error).__name__,
                                         'require_tag': C.FAILED_REQUIRE_TAG})
        print('D4 TERMINAL STOP ' + C.STAGE + ' ' + type(error).__name__, file=sys.stderr, flush=True)
        sys.exit(1)
