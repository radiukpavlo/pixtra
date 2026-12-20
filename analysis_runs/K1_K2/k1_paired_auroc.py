"""K1 only: archived OOF AUROC contrasts with the frozen paired group bootstrap."""
import json
import sys
from pathlib import Path
from hashlib import sha256
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import study_common as C


def run(directory,authority_sha):
    directory,authority,manifest=C.start(directory,'K1',authority_sha)
    e0=json.loads(C.checked(Path(authority['e0_run'])/'PUBLIC_STATUS.json',authority['e0_status_sha256']))
    C.require(e0['state']=='PASS' and all(e0[k]=='PASS' for k in C.ALIASES),'E0_predecessor')
    C.require(C.digest(C.ROOT/'cache/train_index.parquet')==manifest['train_index_sha256'],'K1_training_index_pin')
    frame=C.meta_frame(manifest,labels=True,roles=True)
    analysis,evaluate,receipt=C.analysis_api(manifest)
    roles=frame[['role_f'+str(k) for k in range(5)]].to_numpy()
    C.require(((roles=='heldout').sum(axis=1)==1).all(),'one_heldout_role')
    C.require(frame.assign(outer=(roles=='heldout').argmax(axis=1)).groupby('group_id')['outer'].nunique().max()==1,'group_disjoint_folds')
    labels=frame['Y_melanoma'].to_numpy()
    C.require(np.isin(labels,(0,1)).all(),'binary_training_labels')
    groups=frame['group_id'].astype(str).to_numpy()
    bs=analysis.bootstrap(groups,receipt['settings'])
    mask=np.ones(len(frame),dtype=bool)
    result={'schema':'pixtra.r1.k1/1','scope':'training out of fold','post_hoc':True,'cells':{},'format':'estimate and percentile 95 percent interval; three decimals'}
    answers={}
    for backbone in ('cnxt','rn50'):
        points,reps={},{}
        for variant in ('grid','gap'):
            cell=backbone+'_'+variant
            scores=np.full(len(frame),np.nan)
            for fold,pin in enumerate(receipt['fold_complete_receipts_sha256'][cell]):
                C.time_gate()
                folder=C.ROOT/'artifacts'/cell/('fold'+str(fold))
                record=json.loads(C.checked(folder/'stage_complete.json',pin))
                C.require(record['identity']['inputs']==receipt['train_inputs'],'common_train_binding')
                for name in ('probs.npy','rows.npy'):
                    C.require(C.digest(folder/name)==record['members'][name],'archive_pin')
                p=np.load(folder/'probs.npy',allow_pickle=False,mmap_mode='r')
                row=np.load(folder/'rows.npy',allow_pickle=False,mmap_mode='r')
                C.require(p.shape==(len(frame),2) and np.array_equal(row,np.arange(len(frame))),'common_row_order')
                heldout=roles[:,fold]=='heldout'
                scores[heldout]=p[heldout,0]
            C.require(np.isfinite(scores).all(),'finite_common_probabilities')
            points[variant]=evaluate.auroc(labels,scores)
            reps[variant]=evaluate.boot_stat(bs,mask,lambda rows:evaluate.auroc(labels[rows],scores[rows]))
        interval=analysis.interval(points['grid']-points['gap'],reps['grid']-reps['gap'])
        slot='r1-k1-'+backbone+'-oof-auroc-grid-minus-gap'
        answer=C.branch(interval,('K1_UP','K1_ZERO','K1_DOWN','K1_NE'))
        result['cells'][backbone]={'slot':slot,'estimate_and_ci95':interval,'branch':answer}
        answers[backbone]=answer
    C.require('torch' not in sys.modules,'CPU_only')
    C.finish(directory,'K1',{'K1_RESULTS.json':result},{'state':'PASS','branches':answers})
    print('K1 COMPLETE',flush=True)


if __name__=='__main__':
    try: run(Path(sys.argv[1]),sys.argv[2])
    except Exception as error:
        print('K1 STOP '+type(error).__name__,file=sys.stderr,flush=True)
        sys.exit(1)
