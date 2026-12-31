"""Retrospective controls: no model selection, existing V5 independent set already opened.
Run from archive root or set --root; write into external output directory."""
import os
os.environ['OMP_NUM_THREADS']='4'
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
from pathlib import Path
import sys, argparse, json, hashlib, time, concurrent.futures
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss
from threadpoolctl import threadpool_limits
parser=argparse.ArgumentParser()
parser.add_argument('--root',default='v5_review');parser.add_argument('--out',default='tmp/reviewer_controls')
args=parser.parse_args()
ROOT=Path(args.root).resolve(); OUT=Path(args.out).resolve();OUT.mkdir(exist_ok=True,parents=True)
sys.path[:0]=[str(ROOT/'Scripts/v4'),str(ROOT/'Scripts')]
from recurrence_hazard_features import encode_features
SOURCES={'original':'Datasets/processed/research_dataset/dataset_manifest.csv','v2_augmented':'Datasets/processed/v2_augmentation/augmentation_manifest.csv','v4_diverse':'Datasets/processed/v4/diverse_faults/dataset_manifest.csv','v5_mixed_motion':'Datasets/processed/v5/mixed_motion_faults/dataset_manifest.csv'}
TEST='Datasets/processed/v5/final_independent_prediction/dataset_manifest.csv'
SEEDS=[42,43,44]
PARAMS=dict(learning_rate=.08,max_iter=100,max_leaf_nodes=15,min_samples_leaf=80,l2_regularization=2.,early_stopping=False)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def extract(e):
    op=ROOT/e['observation_path'];lp=ROOT/e['label_path']
    for p,key in [(op,'observation_sha256'),(lp,'label_sha256')]:
        if isinstance(e.get(key),str):assert sha(p)==e[key],p
    with np.load(op,allow_pickle=False) as z:x=z['x']
    with np.load(lp,allow_pickle=False) as z:y=z['recurrence_target']
    t,s=np.where(y>=0)
    if not len(t):return None
    X=encode_features(x,t,s,'target_cross').astype('float32')
    return X,pd.DataFrame(dict(episode_id=e['episode_id'],parent=e['parent_episode_id'],domain=e['domain'],dataset=e['dataset'],scenario=e['scenario'],sensor=s,frame=t,y=y[t,s].astype('int8')))
def features(table,name):
    cache=OUT/(name+'.npz');metap=OUT/(name+'.csv.gz')
    if cache.exists() and metap.exists():
        with np.load(cache) as z:X=z['X']
        return X,pd.read_csv(metap)
    blocks=[];meta=[]
    with concurrent.futures.ProcessPoolExecutor(max_workers=8) as pool:
        for i,b in enumerate(pool.map(extract,table.to_dict('records'),chunksize=2),1):
            if b is not None:blocks.append(b[0]);meta.append(b[1])
            if i%50==0:print(name,i,'/',len(table),flush=True)
    X=np.concatenate(blocks);m=pd.concat(meta,ignore_index=True)
    np.savez(cache,X=X);m.to_csv(metap,index=False)
    return X,m
def weights(m):
    n=m.domain.nunique()
    c=m.groupby('domain').dataset.transform('nunique')
    f=m.groupby(['domain','dataset']).scenario.transform('nunique')
    p=m.groupby(['domain','dataset','scenario']).parent.transform('nunique')
    nr=m.groupby(['domain','dataset','scenario','parent']).y.transform('size')
    w=1/(n*c*f*p*nr);return (w*len(w)/w.sum()).to_numpy()
def sample_equal(m,rng,budget):
    # Select exactly half from each domain; stratify proportionally within domain by corpus/family/parent.
    parts=[]
    for domain in ['historical','mixed_motion']:
        sub=m[m.domain==domain]
        groups=list(sub.groupby(['dataset','scenario','parent'],sort=True).groups.values())
        sizes=np.array([len(i) for i in groups]); target=budget//2
        exact=sizes/sizes.sum()*target; quotas=np.floor(exact).astype(int)
        quotas[np.argsort(-(exact-quotas))[:target-quotas.sum()]]+=1
        for ids,k in zip(groups,quotas):
            parts.append(rng.choice(ids,k,replace=False))
    selected=np.sort(np.concatenate(parts));assert len(selected)==budget
    return selected
def shuffled(X,m,rng):
    # Block permutation of complete 14-feature peer vector within sensor/domain/corpus/family.
    # Preserves those stratum marginals, breaks frame alignment. Retrospective negative control, not online inference.
    z=X.copy()
    for ids in m.groupby(['domain','dataset','scenario','sensor'],sort=True).indices.values():
        z[ids,55:]=X[rng.permutation(ids),55:]
    return z
def fit_one(name,seed,X,m,T,tm):
    with threadpool_limits(limits=4,user_api='openmp'):
        model=HistGradientBoostingClassifier(**PARAMS,random_state=seed)
        model.fit(X,m.y.to_numpy(),sample_weight=weights(m))
        p=model.predict_proba(T)[:,1]
    y=tm.y.to_numpy()
    result=dict(model=name,seed=seed,train_targets=len(m),training_parents=m.parent.nunique(),features=X.shape[1],AP=average_precision_score(y,p),AUC=roc_auc_score(y,p),Brier=brier_score_loss(y,p))
    # Subgroup result for known weakest family (descriptive).
    mask=tm.scenario.eq('asynchronous_common_shocks').to_numpy()
    if mask.any():result['common_shock_AP']=average_precision_score(y[mask],p[mask])
    np.save(OUT/f'{name}_{seed}_prob.npy',p)
    return result
if __name__=='__main__':
    tables=[]
    for name,path in SOURCES.items():
        q=pd.read_csv(ROOT/path);q=q[q.split=='train'].copy()
        q['dataset']=name;q['domain']='mixed_motion' if name=='v5_mixed_motion' else 'historical';tables.append(q)
    train=pd.concat(tables,ignore_index=True);test=pd.read_csv(ROOT/TEST);test['dataset']='independent';test['domain']='independent'
    assert set(train.parent_episode_id).isdisjoint(test.parent_episode_id)
    protocol={'status':'post-hoc sensitivity on previously evaluated V5 test trajectories; not a new confirmatory test','seeds':SEEDS,'equal_budget':241396,'equal_domain_targets':120698,'parameters':PARAMS,'weighting':'equal domain/corpus/family/parent mass','peer_control':'joint 14-vector permutation within corpus/family/sensor strata separately in train and test; negative control only','sources':{p:sha(ROOT/p) for p in list(SOURCES.values())+[TEST]}}
    (OUT/'control_protocol.json').write_text(json.dumps(protocol,indent=2))
    X,m=features(train,'train_features');T,tm=features(test,'test_features');assert len(X)==418549 and len(T)==270433 and tm.y.sum()==92459
    hist=np.flatnonzero(m.domain.eq('historical'));assert len(hist)==241396
    rows=[]
    for seed in SEEDS:
        idx=sample_equal(m,np.random.default_rng(seed),len(hist))
        # Balanced same-size comparison, full model seed sensitivity, and peer contribution controls on same full data.
        runs=[('historical_equal',X[hist],m.iloc[hist].reset_index(drop=True),T),
              ('combined_equal',X[idx],m.iloc[idx].reset_index(drop=True),T),
              ('combined_full',X,m,T),
              ('combined_local',X[:,:55],m,T[:,:55]),
              ('combined_peer_shuffled',shuffled(X,m,np.random.default_rng(seed+1000)),m,shuffled(T,tm,np.random.default_rng(seed+2000)))]
        for name,xx,mm,tt in runs:
            result=fit_one(name,seed,xx,mm,tt,tm);rows.append(result)
            pd.DataFrame(rows).to_csv(OUT/'control_metrics.csv',index=False)
            print(json.dumps(result),flush=True)
    print('COMPLETE',flush=True)
