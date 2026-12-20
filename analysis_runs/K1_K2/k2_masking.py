"""E0 annotation geometry, or K2 after E0 and global frozen-logit parity."""
from pathlib import Path
from hashlib import sha256
import json
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import study_common as C
import mask_geometry as G


def adapter_api(manifest):
    C.checked(C.CODE/'isic/isic2017/adapter.py',manifest['code_sha256']['isic/isic2017/adapter.py'])
    C.checked(C.CODE/'isic/isic2017/common.py',manifest['code_sha256']['isic/isic2017/common.py'])
    sys.path[:0]=[str(C.CODE/'isic'),str(C.CODE/'src')]
    from isic2017 import adapter
    return adapter


def annotation_rows(manifest,frame):
    path=Path(manifest['annotation_manifest_path'])
    C.require(path.is_relative_to(C.ROOT/'records'),'annotation_manifest_root')
    data=json.loads(C.checked(path,manifest['annotation_manifest_sha256']))
    C.require(len(data['rows'])==len(frame),'annotation_membership')
    for i,row in enumerate(data['rows']):
        C.require(row['image_id']==frame.iloc[i]['image_id'],'annotation_order')
        iid=row['image_id']
        C.require(set(row['members'])=={'superpixels','lesion','features'},'annotation_fields')
        for kind,entry in row['members'].items():
            p=Path(entry['path'])
            parent={'superpixels':'data','lesion':'part1','features':'part2'}[kind]
            resolved_root=(C.ROOT/'extracted/train'/parent).resolve()
            C.require(str(resolved_root)==manifest['annotation_resolved_roots'][parent],'training_root_pin')
            C.require(p.resolve().is_relative_to(resolved_root),'training_annotation_path')
            expected={'superpixels':(iid+'_superpixels.png',),
                      'lesion':(iid+'_segmentation.png',iid+'_Segmentation.png'),
                      'features':(iid+'.json',iid+'_features.json')}[kind]
            C.require(p.name in expected and not p.is_symlink(),'annotation_name')
    return data['rows']


def regions(row,adapter):
    raw={k:C.checked(Path(v['path']),v['sha256']) for k,v in row['members'].items()}
    return G.regions(raw['superpixels'],raw['lesion'],raw['features'],adapter)


def e0(directory,authority,manifest):
    C.stage('E0_metadata')
    frame=C.meta_frame(manifest)
    adapter=adapter_api(manifest)
    rows=annotation_rows(manifest,frame)
    C.require('torch' not in sys.modules,'E0_no_model_import')
    geometry_root=directory/'GEOMETRY'
    geometry_root.mkdir()
    n=len(frame)
    lcache=np.lib.format.open_memmap(geometry_root/'lesion.npy',mode='w+',dtype=np.float32,shape=(n,512,512))
    pcache=np.lib.format.open_memmap(geometry_root/'patterns.npy',mode='w+',dtype=np.float32,shape=(n,4,512,512))
    eligible=np.zeros((n,4),dtype=bool)
    nonempty=np.zeros((n,4),dtype=bool)
    for i,row in enumerate(rows):
        C.time_gate();C.stage('E0_annotation_geometry')
        lesion,patterns=regions(row,adapter)
        lcache[i]=lesion
        for j,pattern in enumerate(patterns):
            pcache[i,j]=pattern
            nonempty[i,j]=bool((pattern>0).any())
            _,valid=G.translations(pattern,lesion,first_only=True)
            eligible[i,j]=len(valid)>0
    lcache.flush();pcache.flush();del lcache,pcache
    np.save(geometry_root/'eligible.npy',eligible,allow_pickle=False)
    counts={};status={}
    for j,alias in enumerate(C.ALIASES):
        groups=frame.loc[eligible[:,j],'group_id'].astype(str).nunique()
        counts[alias]={'nonempty_images':int(nonempty[:,j].sum()),'eligible_images':int(eligible[:,j].sum()),'eligible_groups':int(groups),
                       'empty_pattern_images':int((~nonempty[:,j]).sum()),'no_admissible_control_images':int((nonempty[:,j]&~eligible[:,j]).sum())}
        status[alias]='PASS' if groups>=20 else 'FAIL'
    files={p.name:C.digest(p) for p in geometry_root.iterdir() if p.is_file()}
    for p in geometry_root.iterdir():p.chmod(0o444)
    C.require('torch' not in sys.modules,'E0_no_model_import')
    C.finish(directory,'E0',{'E0_COUNTS.json':counts,'E0_CACHE_METADATA.json':{'schema':'pixtra.r1.k2_geometry/1','cache_root':str(geometry_root),'files':files,'annotation_manifest_sha256':manifest['annotation_manifest_sha256'],'metadata_e0_sha256':manifest['metadata_e0_sha256']}},{'state':'PASS' if all(v=='PASS' for v in status.values()) else 'FAIL',**status})
    for alias in C.ALIASES: print(alias+' '+status[alias],flush=True)


def k2(directory,authority,manifest):
    C.stage('K2_predecessors')
    e0run=Path(authority['e0_run'])
    e0status=json.loads(C.checked(e0run/'PUBLIC_STATUS.json',authority['e0_status_sha256']))
    C.require(e0status['state']=='PASS' and all(e0status[k]=='PASS' for k in C.ALIASES),'E0_predecessor')
    k1status=json.loads(C.checked(Path(authority['k1_run'])/'PUBLIC_STATUS.json',authority['k1_status_sha256']))
    C.require(k1status['state']=='PASS','K1_predecessor')
    complete=json.loads(C.checked(e0run/'RESULTS/COMPLETE.json',authority['e0_complete_sha256']))
    info=json.loads(C.checked(e0run/'RESULTS/E0_CACHE_METADATA.json',complete['files']['E0_CACHE_METADATA.json']))
    geometry_root=Path(info['cache_root'])
    C.require(geometry_root==e0run/'GEOMETRY' and info['annotation_manifest_sha256']==manifest['annotation_manifest_sha256'],'geometry_binding')
    C.require(info['metadata_e0_sha256']==manifest['metadata_e0_sha256'],'geometry_metadata_binding')
    for name,pin in info['files'].items():C.require(C.digest(geometry_root/name)==pin,'geometry_cache_pin')
    frame=C.meta_frame(manifest,roles=True)
    lesion=np.load(geometry_root/'lesion.npy',mmap_mode='r',allow_pickle=False)
    patterns=np.load(geometry_root/'patterns.npy',mmap_mode='r',allow_pickle=False)
    eligible=np.load(geometry_root/'eligible.npy',allow_pickle=False)
    C.require(lesion.shape==(len(frame),512,512) and patterns.shape==(len(frame),4,512,512) and eligible.shape==(len(frame),4),'geometry_shapes')
    roles=frame[['role_f'+str(k) for k in range(5)]].to_numpy()
    C.require(((roles=='heldout').sum(axis=1)==1).all(),'one_heldout_model')
    C.require(frame.assign(outer=(roles=='heldout').argmax(axis=1)).groupby('group_id')['outer'].nunique().max()==1,'group_disjoint_folds')
    analysis,evaluate,receipt=C.analysis_api(manifest)
    for name,pin in manifest['code_sha256'].items():C.checked(C.CODE/name,pin)
    for name,pin in manifest['config_sha256'].items():C.checked(C.CODE/name,pin)
    C.stage('K2_input_pins')
    for name,pin in C.ANNOTATION_ARCHIVES.items():C.require(C.digest(C.ROOT/'raw'/name)==pin,'training_annotation_archive_pin')
    canvas_path=C.ROOT/'cache/train_canvas_512.npy'
    C.require(C.digest(canvas_path)==receipt['train_inputs']['members']['train_canvas_512.npy'],'canvas_pin')
    canvas=np.load(canvas_path,mmap_mode='r',allow_pickle=False)
    C.require(canvas.shape==(len(frame),512,512,3) and canvas.dtype==np.uint8,'training_canvas')
    records={}
    for cell in C.CELLS:
        for fold,pin in enumerate(receipt['fold_complete_receipts_sha256'][cell]):
            folder=C.ROOT/'artifacts'/cell/('fold'+str(fold))
            record=json.loads(C.checked(folder/'stage_complete.json',pin))
            C.require(record['identity']['inputs']==receipt['train_inputs'],'common_train_binding')
            for name in ('rows.npy','logits.npy'):C.require(C.digest(folder/name)==record['members'][name],'retained_array_pin')
            checkpoint=C.ROOT/'ckpt'/cell/('fold'+str(fold))/'best.pt'
            C.require(C.digest(checkpoint)==record['members'][str(checkpoint)],'checkpoint_pin')
            rows=np.load(folder/'rows.npy',allow_pickle=False,mmap_mode='r')
            C.require(np.array_equal(rows,np.arange(len(frame))),'retained_row_order')
            records[(cell,fold)]=(folder,checkpoint)
    # No model or CUDA operation occurs before the exact input pins above.
    C.stage('K2_runtime')
    import torch
    from isic2017 import train as T
    from steps import fit as frozen
    cfg=frozen.load_all(str(C.CODE/'isic/configs/isic2017.yaml'),str(C.CODE/'isic/configs/isic2017_run.yaml'))
    C.require(torch.cuda.is_available() and torch.cuda.device_count()==1,'bound_GPU')
    torch.set_num_threads(int(cfg['_run']['torch_threads']))
    device=torch.device('cuda')
    dummy=np.zeros((len(frame),2),dtype=np.float32)
    batch=int(cfg['_run']['eval_batch'])
    def model_for(cell,fold):
        T.set_determinism(int(cfg['classifier']['seed']))
        model=T.build_isic_cell(cell,2,*frozen.weights_of(cfg,cell)).to(device)
        model.load_state_dict(torch.load(records[(cell,fold)][1],map_location='cpu',weights_only=True))
        model.eval()
        return model
    baseline=np.full((len(C.CELLS),len(frame)),np.nan,dtype=np.float64)
    # Global parity first: no masked score is computed until all twenty folds pass.
    for ci,cell in enumerate(C.CELLS):
        for fold in range(5):
            C.time_gate();C.stage('K2_unmasked_identity')
            held=np.flatnonzero(roles[:,fold]=='heldout')
            model=model_for(cell,fold)
            ds=T.CanvasRGBSet(canvas_path,held,dummy,0,False)
            dl=T.loader(ds,batch,cfg['_run'])
            logits,_,row_order=T.predict(model,dl,cfg['imaging'],device)
            saved=np.load(records[(cell,fold)][0]/'logits.npy',mmap_mode='r',allow_pickle=False)
            C.require(saved.shape==(len(frame),2),'retained_logit_shape')
            C.require(np.array_equal(row_order,held) and logits.shape==(len(held),2),'baseline_rows')
            C.require(np.isfinite(logits).all() and np.allclose(logits,saved[held],atol=5e-5,rtol=5e-5),'retained_logit_identity')
            baseline[ci,held]=logits[:,0]
            del model;torch.cuda.empty_cache()
    C.require(np.isfinite(baseline).all(),'global_identity')
    C.put(directory/'BASELINE_PARITY.json',{'state':'PASS','global_identity':'PASS','tolerances':'atol=rtol=5e-5'})
    differences=np.full((len(C.CELLS),len(frame),4),np.nan,dtype=np.float64)
    def score_images(model,images):
        values=[]
        with torch.no_grad():
            for start in range(0,len(images),batch):
                x=np.stack(images[start:start+batch]).astype(np.float32)/255.0
                x=torch.from_numpy(np.ascontiguousarray(x.transpose(0,3,1,2))).to(device)
                x=T.normalise_rgb(x,cfg['imaging']['imagenet_mean'],cfg['imaging']['imagenet_std'])
                logits,_=model(x)
                values.extend(logits[:,0].double().cpu().numpy().tolist())
        out=np.asarray(values,dtype=np.float64)
        C.require(np.isfinite(out).all(),'finite_masked_logits')
        return out
    for ci,cell in enumerate(C.CELLS):
        for fold in range(5):
            C.time_gate();C.stage('K2_masked_inference')
            model=model_for(cell,fold)
            for row in np.flatnonzero(roles[:,fold]=='heldout'):
                C.time_gate()
                for j in range(4):
                    if not eligible[row,j]:continue
                    pattern=np.asarray(patterns[row,j])
                    lm=np.asarray(lesion[row])
                    fill=G.fill_rgb(canvas[row],lm,pattern)
                    masks=[pattern,*G.controls(pattern,lm,row,j)]
                    changed=score_images(model,[canvas[row],*[G.intervention(canvas[row],m,fill) for m in masks]])
                    C.require(np.allclose(changed[0],baseline[ci,row],atol=5e-5,rtol=5e-5),'masked_path_identity')
                    absolute=np.abs(changed[0]-changed[1:])
                    differences[ci,row,j]=absolute[0]-float(absolute[1:].mean())
            del model;torch.cuda.empty_cache()
    C.stage('K2_frozen_intervals')
    groups=frame['group_id'].astype(str).to_numpy()
    bs=analysis.bootstrap(groups,receipt['settings'])
    results={'schema':'pixtra.r1.k2/1','scope':'fixed training OOF models; marginal intervals conditional on fitted models','cells':{}}
    branches={}
    for ci,cell in enumerate(C.CELLS):
        results['cells'][cell]={};branches[cell]={}
        for j,alias in enumerate(C.ALIASES):
            mask=eligible[:,j]
            n_images=int(mask.sum());n_groups=int(len(np.unique(groups[mask])))
            values=differences[ci,:,j]
            C.require(np.isfinite(values[mask]).all(),'complete_eligible_outcomes')
            point=float(values[mask].mean()) if n_images else float('nan')
            reps=evaluate.boot_stat(bs,mask,lambda rows:float(values[rows].mean()) if len(rows) else float('nan'))
            interval=analysis.interval(point,reps)
            if n_groups<20:interval.update({'ci95':None,'interval_ne':True})
            answer=C.branch(interval,('B+','B0','B-','BNE'))
            slot='r1-k2-'+cell.replace('_','-')+'-'+alias+'-oof-absolute-logit-change-pattern-minus-random'
            results['cells'][cell][alias]={'slot':slot,'eligible_images':n_images,'eligible_groups':n_groups,'estimate_and_ci95':interval,'branch':answer}
            branches[cell][alias]=answer
    primary=list(branches['cnxt_grid'].values())
    summary='INCOMPLETE' if 'BNE' in primary else 'ALL_POSITIVE' if all(x=='B+' for x in primary) else 'NO_SEPARATION' if all(x=='B0' for x in primary) else 'ALL_NEGATIVE' if all(x=='B-' for x in primary) else 'MIXED'
    results['primary_summary']=summary
    C.finish(directory,'K2',{'K2_RESULTS.json':results},{'state':'PASS','branches':branches,'primary_summary':summary})
    print('K2 COMPLETE',flush=True)


if __name__=='__main__':
    try:
        mode=sys.argv[1]
        C.require(mode in ('E0','K2'),'mode')
        directory,authority,manifest=C.start(Path(sys.argv[2]),mode,sys.argv[3])
        e0(directory,authority,manifest) if mode=='E0' else k2(directory,authority,manifest)
    except Exception as error:
        print('STUDY STOP '+type(error).__name__+' '+C.STAGE,file=sys.stderr,flush=True)
        sys.exit(1)
