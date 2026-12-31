"""V6 CPU development experiment. Uses only archived train and validation paths.
Run with --root /path/to/extracted/V5 --out /path/to/new/results.
No independent test file accessed, no V4/V5 files edited, no CARLA required.
"""
import argparse, concurrent.futures, hashlib, json, os, sys, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss, log_loss
from sklearn.linear_model import LogisticRegression
from scipy.special import expit

SOURCES = {
 "original":"Datasets/processed/research_dataset/dataset_manifest.csv",
 "v2_augmented":"Datasets/processed/v2_augmentation/augmentation_manifest.csv",
 "v4_diverse":"Datasets/processed/v4/diverse_faults/dataset_manifest.csv",
 "v5_mixed_motion":"Datasets/processed/v5/mixed_motion_faults/dataset_manifest.csv"}
WINDOWS=(10,30,60,120,300)
SEEDS=(42,43,44)
PARAMS=dict(learning_rate=.08,max_iter=100,max_leaf_nodes=15,min_samples_leaf=80,l2_regularization=2.,early_stopping=False)
H=20; START=59
SCRIPT=Path(__file__).resolve()
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda: f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()
def dump(path, obj): Path(path).write_text(json.dumps(obj,indent=2,allow_nan=False))
def add_paths(root):
    for d in ("Scripts","Scripts/v3","Scripts/v4"):
        sys.path.insert(0,str(root/d))
def rolling(a,w):
    a=np.asarray(a,dtype=float); n=len(a)
    ps=np.concatenate([np.zeros_like(a[:1]),np.cumsum(a,axis=0)],axis=0)
    ends=np.arange(1,n+1); starts=np.maximum(0,ends-w)
    return (ps[ends]-ps[starts])/(ends-starts).reshape((-1,)+(1,)*(a.ndim-1))
def age(a, cap=600):
    t=np.arange(len(a))
    last=np.maximum.accumulate(np.where(a,t,-cap))
    return np.minimum(t-last,cap)
def extras(x):
    from recurrence_memory import observable_faults
    f=observable_faults(x).astype(bool)
    on=f & ~np.vstack([np.zeros((1,3),bool),f[:-1]])
    matrices=[]
    names=[]
    for s in range(3):
        p=[i for i in range(3) if i!=s]
        peer=f[:,p].any(axis=1); both=f[:,p].all(axis=1); pon=on[:,p].any(axis=1)
        recent_peer_on=(rolling(pon,10)>0); recent_target_on=(rolling(on[:,s],10)>0)
        signals={
            'joint_target_peer': f[:,s]&peer, 'peer_healthy_target_fault': f[:,s]&~peer,
            'peer_fault_target_healthy': ~f[:,s]&peer, 'both_peers_fault':both,
            'onset_target_after_peer':on[:,s]&recent_peer_on,
            'onset_peer_after_target':pon&recent_target_on,
        }
        vals=[]; local_names=[]
        for name,a in signals.items():
            for w in WINDOWS:
                vals.append(rolling(a,w)); local_names.append(f'{name}_{w}')
        vals.extend([np.log1p(age(pon)),np.log1p(age(peer&f[:,s])),np.log1p(age(both))])
        local_names.extend(['peer_onset_age_log','joint_fault_age_log','both_peer_fault_age_log'])
        # Current/past quality trend; masks prevent interpreting absent data as valid quality.
        for channel in [1,2]:
            q=x[:,:,channel]; good=(x[:,:,0]>=.5)&(x[:,:,3]>=.5)
            def masked_mean(w):
                return rolling(q*good,w)/np.maximum(rolling(good,w),1e-6)
            m10=masked_mean(10); m60=masked_mean(60); diff=m10-m60
            vals.extend([diff[:,s],diff[:,p].min(axis=1),diff[:,p].max(axis=1)])
            local_names.extend([f'channel_{channel}_target_trend',f'channel_{channel}_peer_min_trend',f'channel_{channel}_peer_max_trend'])
        matrices.append(np.column_stack(vals).astype(np.float32))
        names=local_names
    return np.stack(matrices,axis=1),names
def get_entry(arg):
    root,e=arg; root=Path(root); add_paths(root)
    from recurrence_hazard_features import encode_features
    from recurrence_memory import observable_faults
    for k in ('observation_path','label_path'):
        rel=Path(e[k])
        assert not any('test' in a.lower() or 'independent' in a.lower() for a in rel.parts)
        expected=e.get(k.replace('_path','_sha256'))
        if expected is not None and pd.notna(expected): assert sha(root/rel)==expected
    with np.load(root/e['observation_path'],allow_pickle=False) as d: x=d['x']
    with np.load(root/e['label_path'],allow_pickle=False) as d:
        y=d['recurrence_target']; active=d['failure_active'].astype(bool); onset=d['failure_onset'].astype(bool)
    assert x.shape==(1200,3,5)
    t,s=np.where(y>=0); assert not len(t) or t.min()>=START
    # All causal frames for validation replay; only labelled targets for training.
    if e['split']=='validation':
        tt=np.repeat(np.arange(START,len(x)),3); ss=np.tile(np.arange(3),len(x)-START)
    else: tt,ss=t,s
    a,names=extras(x)
    X=encode_features(x,tt,ss,'target_cross').astype(np.float32) if len(tt) else np.empty((0,69),np.float32)
    X=np.concatenate([X,a[tt,ss]],axis=1)
    assert np.isfinite(X).all()
    meta=pd.DataFrame(dict(episode_id=e['episode_id'],parent=e['parent_episode_id'],dataset=e['dataset'],domain=e['domain'],scenario=e['scenario'],frame=tt,sensor=ss,y=y[tt,ss]))
    return e, X, meta, (observable_faults(x),active,onset) if e['split']=='validation' else None, names
def weights(meta):
    keys=['domain','dataset','scenario','parent']
    c=meta.groupby('domain').dataset.transform('nunique')
    f=meta.groupby(keys[:2]).scenario.transform('nunique')
    p=meta.groupby(keys[:3]).parent.transform('nunique')
    n=meta.groupby(keys).y.transform('size')
    w=1/(c.to_numpy()*f.to_numpy()*p.to_numpy()*n.to_numpy()*meta.domain.nunique())
    return w*(len(w)/w.sum())
def calc(y,p):
    return dict(ap=float(average_precision_score(y,p)),auc=float(roc_auc_score(y,p)),
                brier=float(brier_score_loss(y,p)),logloss=float(log_loss(y,np.clip(p,1e-6,1-1e-6),labels=[0,1])))
def platt(p,cfg):
    if cfg['method']=='identity': return p
    p=np.clip(p,1e-6,1-1e-6)
    return expit(cfg['coefficient']*np.log(p/(1-p))+cfg['intercept'])
def fit_score(p,y,w):
    p=np.clip(p,1e-6,1-1e-6)
    return LogisticRegression(C=1.,max_iter=300).fit(np.log(p/(1-p))[:,None],y,sample_weight=w)
def apply_score(p,model):
    p=np.clip(p,1e-6,1-1e-6)
    return model.predict_proba(np.log(p/(1-p))[:,None])[:,1]
def prior_rolling(a):
    return np.vstack([np.zeros((1,a.shape[1]),bool),a[:-1]])
def future(on):
    f=np.zeros_like(on)
    for k in range(1,21): f[:-k]|=on[k:]
    return f
def replay(observed,active,onset,r4,r6,kind,cut=.2,dwell=5,margin=0.0):
    # Causal per-sensor state. All policies share observable fault override.
    n=len(observed); q=np.zeros(3,bool); run=np.zeros(3,int)
    Q=np.zeros_like(observed); R=Q.copy(); eligible=np.isfinite(r4)
    for t in range(n):
        obs=observed[t]; q|=obs; run=np.where(obs,0,run+1)
        ordinary=q & ~obs & (run>=dwell)&eligible[t] & (r4[t]<=cut)
        if kind=='v4': release=ordinary
        elif kind=='v6_only': release=q & ~obs & (run>=dwell)&np.isfinite(r6[t])&(r6[t]<=cut)
        else:
            # Preserve original V4 gate; selectively release at most one extra sensor in fallback.
            release=ordinary.copy()
            still=q & ~release
            if still.sum()>=2:
                # Extra restoration only with low V6 score and V4 score within fixed margin.
                candidates=still & ~obs & (run>=dwell)&np.isfinite(r6[t])&eligible[t]&(r6[t]<=cut)&(r4[t]<=cut+margin)
                if candidates.any():
                    idx=np.argmin(np.where(candidates,r6[t],np.inf))
                    release[idx]=True
        q &= ~release
        Q[t]=q; R[t]=release
    f=future(onset)
    assert not np.any(observed&~Q)
    return dict(frames=n,unsafe=int((active&~Q).sum()),withheld=int((~active&Q).sum()),
        premature=int((R[:-H]&f[:-H]).sum()),evaluable=int(R[:-H].sum()),
        normal=int((Q.sum(1)==0).sum()),fallback=int((Q.sum(1)>=2).sum()),
        observable_faults_trusted=int((observed&~Q).sum()))
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--root',type=Path,required=True); ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--workers',type=int,default=4)
    a=ap.parse_args(); root=a.root.resolve(); out=a.out.resolve()
    if out.exists(): raise SystemExit('Refusing to overwrite '+str(out))
    out.mkdir(parents=True); add_paths(root)
    from recurrence_hazard_features import feature_names
    from recovery_supervisor import RecoverySupervisor
    # Record analysis choices before loading outcomes. This is a development screen, not preregistration.
    proto=dict(scope="exploratory development only; prior validation results known",train_parents=24,validation_parents=16,
      features="69 original vs 108 original+39 causal extras",seeds=list(SEEDS),parameters=PARAMS,
      methods=['baseline69','enhanced108'],primary='validation AP (paired), secondary common-shock proxy scenario AP and Brier',
      policy_grid=[['v4',.2,5,0],['v6_only',.15,5,0],['v6_only',.2,5,0],['v6_only',.25,5,0],
                   ['rescue',.2,5,.05],['rescue',.2,5,.10],['rescue',.2,10,.10]],
      gate=">=1pp fallback reduction; no increase unsafe aggregate/parent/fault-domain, premature count/rate, withheld frames or broad-domain fallback; no normal-mode loss; all observable faults quarantined",
      not_independent_test=True,script_sha256=sha(SCRIPT))
    dump(out/'protocol.json',proto)
    entries=[]
    for dataset,rel in SOURCES.items():
        m=pd.read_csv(root/rel); m=m[m.split.isin(['train','validation'])].copy()
        m['dataset']=dataset; m['domain']='mixed_motion' if dataset=='v5_mixed_motion' else 'historical'
        entries.extend(m.to_dict('records'))
    train_parents={r['parent_episode_id'] for r in entries if r['split']=='train'}
    val_parents={r['parent_episode_id'] for r in entries if r['split']=='validation'}
    assert len(train_parents)==24 and len(val_parents)==16 and not train_parents&val_parents
    assert len(entries)==500
    print('Extracting 500 train/validation episodes only',flush=True)
    trainX=[];trainM=[];valX=[];valM=[];states={}
    with concurrent.futures.ProcessPoolExecutor(max_workers=a.workers) as ex:
        for i,(entry,X,m,state,names) in enumerate(ex.map(get_entry,[(str(root),e) for e in entries],chunksize=2),1):
            if entry['split']=='train':
                trainX.append(X);trainM.append(m)
            else:
                valX.append(X);valM.append(m);states[entry['episode_id']]=state
            if i%50==0: print(i,'/500 episodes',flush=True)
    tx=np.concatenate(trainX); tm=pd.concat(trainM,ignore_index=True); vx=np.concatenate(valX); vm=pd.concat(valM,ignore_index=True)
    del trainX,trainM,valX,valM
    mask=vm.y>=0
    assert len(tx)==418549 and mask.sum()==359569 and tx.shape[1]==69+len(names)
    train_y=tm.y.to_numpy(dtype=int); w=weights(tm)
    y=vm.loc[mask,'y'].to_numpy(dtype=int); meta=vm.loc[mask].reset_index(drop=True)
    dump(out/'feature_names.json',list(feature_names('target_cross'))+names)
    # Future invariance test of added features independent of labels.
    sample=next(e for e in entries if e['split']=='train')
    with np.load(root/sample['observation_path']) as f: x=f['x']
    f1,_=extras(x); alt=x.copy();alt[601:]=0; f2,_=extras(alt)
    np.testing.assert_allclose(f1[:601],f2[:601],rtol=0,atol=0)
    np.savez_compressed(out/'train_feature_audit.npz',shape=np.asarray(tx.shape),validation_shape=np.asarray(vx.shape))
    print('Training:',tx.shape,'Validation targets:',len(y),'Full timelines:',len(vx),flush=True)
    pred={}; full={}; models={}; rows=[]
    for seed in SEEDS:
        for name,nf in [('baseline69',69),('enhanced108',tx.shape[1])]:
            model=HistGradientBoostingClassifier(**PARAMS,random_state=seed)
            st=time.perf_counter(); model.fit(tx[:,:nf],train_y,sample_weight=w)
            p=model.predict_proba(vx[:,:nf])[:,1]; key=f'{name}_{seed}'
            full[key]=p; pred[key]=p[mask]
            models[key]=model
            joblib.dump(dict(model=model,feature_names=(list(feature_names('target_cross'))+names)[:nf],seed=seed),out/f'{key}.joblib')
            print(key,calc(y,p[mask]),'seconds',round(time.perf_counter()-st,1),flush=True)
            for group,idx in [('all',np.ones(len(meta),bool))]+[(f'domain:{k}',(meta.domain==k).to_numpy()) for k in meta.domain.unique()]+[(f'scenario:{k}',(meta.scenario==k).to_numpy()) for k in meta.scenario.unique()]+[(f'sensor:{k}',(meta.sensor==k).to_numpy()) for k in range(3)]:
                if np.unique(y[idx]).size==2: rows.append(dict(model=name,seed=seed,group=group,targets=int(idx.sum()),**calc(y[idx],p[mask][idx])))
    pd.DataFrame(rows).to_csv(out/'prediction_metrics.csv',index=False)
    # Reproduce archived predictions via original checkpoint on the exact same features; verify against CSV.
    matched=pd.read_csv(root/'Results/v5/mixed_motion_evaluation/matched_validation_predictions.csv.gz')
    keys=['episode_id','frame']; matched=matched.rename(columns={'sensor_index':'sensor'})
    match=meta.merge(matched[['episode_id','frame','sensor','v5_combined','frozen_v4','v4_deployment_calibrated','recovery_eligible','fold']],on=['episode_id','frame','sensor'],how='left',validate='one_to_one',sort=False)
    assert match.v5_combined.notna().all() and len(match)==len(meta)
    for col,path in [('frozen_v4','Models/v4/selected_predictor.joblib'),('archived_v5','Models/v5/mixed_motion/v5_combined.joblib')]:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            model=joblib.load(root/path)['model']
            p=model.predict_proba(vx[:,:69])[:,1]
        ref=match['frozen_v4' if col=='frozen_v4' else 'v5_combined'].to_numpy()
        err=float(np.max(np.abs(p[mask]-ref)))
        print('Archived score equivalence',col,err,flush=True)
        assert err<1e-5
        full[col]=p;pred[col]=p[mask]
    # Report paired seed-averaged cluster bootstrap AP at development level only.
    rng=np.random.default_rng(2029); ids=meta.parent.to_numpy(); parents=np.unique(ids)
    ix={g:np.flatnonzero(ids==g) for g in parents}
    by_domain={d:np.unique(meta.loc[meta.domain==d,'parent']) for d in meta.domain.unique()}
    def gain(ind):
        return float(np.mean([average_precision_score(y[ind],pred[f'enhanced108_{s}'][ind])-average_precision_score(y[ind],pred[f'baseline69_{s}'][ind]) for s in SEEDS]))
    # Unweighted AP; stratified parent bootstrap, fixed fitted models.
    g=gain(np.arange(len(y)))
    bs=[]
    for b in range(200):
        pick=np.concatenate([rng.choice(v,len(v),replace=True) for v in by_domain.values()])
        ind=np.concatenate([ix[j] for j in pick]);bs.append(gain(ind))
    stat=dict(mean_ap_gain=g,ci95=np.quantile(bs,[.025,.975]).tolist(),resamples=200,unit='parent; stratified by domain',model_seeds=list(SEEDS),interpretation='exploratory development, not fresh confirmation')
    dump(out/'prediction_paired_ci.json',stat);print('Paired AP',stat,flush=True)
    # Predeclared enhanced seed 42; capture all timelines and calibrate out-of-fold on development recovery targets.
    # No deployment calibrator is fitted or promoted.
    p6=full['enhanced108_42']; fold_map=dict(zip(match.parent,match.fold))
    folds=vm.parent.map(fold_map).to_numpy()
    rec=match.recovery_eligible.astype(bool).to_numpy()
    oof=np.full(len(vm),np.nan)
    for f in range(4):
        tr=(match.fold.to_numpy()!=f)&rec
        for sensor in range(3):
            sub=tr&(match.sensor.to_numpy()==sensor)
            model=fit_score(p6[mask][sub],y[sub],np.ones(sub.sum()))
            te=(folds==f)&(vm.sensor.to_numpy()==sensor); oof[te]=apply_score(p6[te],model)
    assert np.isfinite(oof).all()
    cal4=json.loads((root/'Models/v4/calibration.json').read_text())
    p4=platt(full['frozen_v4'],cal4)
    picked=pd.DataFrame({'episode_id':meta.episode_id,'parent':meta.parent,'frame':meta.frame,'sensor':meta.sensor,'y':y})
    for k,p in pred.items(): picked[k]=p
    picked['v6_oof_calibrated']=oof[mask]
    picked.to_csv(out/'paired_validation_predictions.csv.gz',index=False,compression='gzip')
    # Replay on validation; temporal decisions use no fault labels. Ground-truth only scores decisions.
    replayrows=[]
    for e in entries:
        if e['split']!='validation': continue
        ep=e['episode_id']; idx=np.flatnonzero(vm.episode_id.to_numpy()==ep)
        obs,active,on=states[ep]; n=len(obs)
        r4=np.full((n,3),np.nan); r6=r4.copy()
        r4[vm.frame.to_numpy()[idx],vm.sensor.to_numpy()[idx]]=p4[idx]
        r6[vm.frame.to_numpy()[idx],vm.sensor.to_numpy()[idx]]=oof[idx]
        for kind,cut,dwell,margin in proto['policy_grid']:
            name='frozen_v4' if kind=='v4' else f'{kind}_t{cut}_d{dwell}_m{margin}'
            res=replay(obs,active,on,r4,r6,kind,cut,dwell,margin)
            replayrows.append(dict(policy=name,episode_id=ep,parent=e['parent_episode_id'],dataset=e['dataset'],domain=e['domain'],scenario=e['scenario'],**res))
    epdf=pd.DataFrame(replayrows);epdf.to_csv(out/'recovery_episode_results.csv',index=False)
    sums=epdf.groupby('policy').sum(numeric_only=True)
    sums['availability']=100*sums.normal/sums.frames;sums['fallback_pct']=100*sums.fallback/sums.frames
    sums['premature_rate']=sums.premature/sums.evaluable.replace(0,np.nan)
    # Compare with exact archived frozen replay baseline.
    archive=pd.read_csv(root/'Results/v5/mixed_motion_recovery/episode_recovery_results.csv')
    print('Recovery archive columns',archive.columns.tolist(),flush=True)
    base=sums.loc['frozen_v4']; assert int(base.unsafe)==3293 and int(base.fallback)==37043, base.to_dict()
    bas=epdf[epdf.policy=='frozen_v4']
    gate=[]
    for name,r in sums.iterrows():
        if name=='frozen_v4': continue
        cur=epdf[epdf.policy==name]
        same=lambda key,metric: bool((cur.groupby(key)[metric].sum().sort_index()<=bas.groupby(key)[metric].sum().sort_index()).all())
        checks=dict(fallback=bool(base.fallback_pct-r.fallback_pct>=1.),aggregate=bool(r.unsafe<=base.unsafe),
            parent=same('parent','unsafe'),fault_domain=same(['dataset','scenario'],'unsafe'),
            withheld=bool(r.withheld<=base.withheld),premature=bool(r.premature<=base.premature),
            premature_rate=bool(r.premature_rate<=base.premature_rate),normal=bool(r.normal>=base.normal),
            broad_domain_fallback=same('domain','fallback'),observable_quarantine=bool(r.observable_faults_trusted==0))
        gate.append(dict(policy=name,passed=sum(checks.values()),feasible=all(checks.values()),**checks))
    sums.to_csv(out/'recovery_summary.csv');pd.DataFrame(gate).to_csv(out/'recovery_gate.csv',index=False)
    print(sums[['availability','fallback_pct','unsafe','withheld','premature','evaluable','premature_rate']].round(4).to_string(),flush=True)
    print(pd.DataFrame(gate).to_string(index=False),flush=True)
    dump(out/'verification.json',dict(training_targets=len(tx),validation_targets=len(y),parents_train=len(train_parents),
        parents_validation=len(val_parents),train_validation_disjoint=True,causal_features_verified=True,
        independent_test_loaded=False,prior_risk_predictions_equivalent=True,baseline_replay_reproduced=True,
        new_live_trials=0,feasible_recovery_candidates=sum(x['feasible'] for x in gate),training_seeds=list(SEEDS),
        archived_models_modified=False,scope='development only, no new independent CARLA data'))
    print('V6 DEVELOPMENT COMPLETE',flush=True)
if __name__=='__main__': main()
