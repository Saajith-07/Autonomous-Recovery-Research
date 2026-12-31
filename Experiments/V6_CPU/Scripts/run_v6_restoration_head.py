"""Development-only action-risk prediction and recovery replay.
Uses the companion run_v6_development.py. No final test or CARLA.
"""
import argparse, concurrent.futures, json, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from run_v6_development import (SOURCES, PARAMS, START, H, add_paths, extras, weights, platt,
     future, calc, dump, sha, replay, apply_score, fit_score)

def extract(arg):
    root,e=arg; root=Path(root); add_paths(root)
    from recurrence_hazard_features import encode_features,feature_names
    from recurrence_memory import observable_faults
    for k in ('observation_path','label_path'):
        path=Path(e[k]); assert not any('test' in v.lower() or 'independent' in v.lower() for v in path.parts)
        expected=e.get(k.replace('_path','_sha256'))
        if expected is not None and pd.notna(expected): assert sha(root/path)==expected
    with np.load(root/e['observation_path']) as f: x=f['x']
    with np.load(root/e['label_path']) as f: active=f['failure_active'].astype(bool);on=f['failure_onset'].astype(bool)
    obs=observable_faults(x); target=active|future(on)
    t=np.repeat(np.arange(START,len(x)),3);s=np.tile(np.arange(3),len(x)-START)
    X=encode_features(x,t,s,'target_cross').astype(np.float32)
    n=list(feature_names('target_cross'))
    elig=(X[:,n.index('observed_fault')]<.5)&(X[:,n.index('has_fault_history')]>.5)&(X[:,n.index('healthy_age_log')]>=np.log1p(5)-1e-6)&(t<len(x)-H)
    a,names=extras(x); X=np.concatenate([X,a[t,s]],axis=1)
    if e['split']=='train':
        X=X[elig];t=t[elig];s=s[elig];elig=elig[elig]
    m=pd.DataFrame(dict(episode_id=e['episode_id'],parent=e['parent_episode_id'],dataset=e['dataset'],domain=e['domain'],scenario=e['scenario'],frame=t,sensor=s,y=target[t,s].astype(int),eligible=elig))
    return e,X,m,(obs,active,on) if e['split']=='validation' else None

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--workers',type=int,default=3)
    a=ap.parse_args();root=a.root.resolve();out=a.out.resolve()
    if out.exists():raise SystemExit('Output exists; refusing overwrite')
    out.mkdir(parents=True);add_paths(root)
    # Predefined grids, no test access. V4 recovery comparator with observable overrides.
    cuts=[.10,.15,.20,.25,.30]
    grid=[('v4',t,5,0.) for t in cuts]+[('v6_only',t,5,0.) for t in cuts]+[('rescue',.2,5,.05),('rescue',.2,5,.10)]
    dump(out/'protocol.json',dict(scope='development only, exploratory; previous development outcomes known',target='active injected fault OR injected onset in next 20 frames',population='observably healthy, previous observed fault, at least 5 consecutive healthy frames, complete horizon; includes missed active faults',comparison='action-risk HGB 69 vs 108 features, V4 and V5 recurrence scores on same action targets',parameters=PARAMS,seed=42,grid=grid,
        acceptance='original 10 safety/availability constraints, min 1 pp fallback reduction, no promotion without fresh confirmation'))
    entries=[]
    for dataset,rel in SOURCES.items():
        m=pd.read_csv(root/rel);m=m[m.split.isin(['train','validation'])].copy()
        m['dataset']=dataset;m['domain']='mixed_motion' if dataset=='v5_mixed_motion' else 'historical';entries.extend(m.to_dict('records'))
    pt={e['parent_episode_id'] for e in entries if e['split']=='train'};pv={e['parent_episode_id'] for e in entries if e['split']=='validation'}
    assert len(pt)==24 and len(pv)==16 and not pt&pv
    tx=[];tm=[];vx=[];vm=[];states={}
    with concurrent.futures.ProcessPoolExecutor(max_workers=a.workers) as ex:
        for i,(e,x,m,state) in enumerate(ex.map(extract,[(str(root),e) for e in entries],chunksize=2),1):
            if e['split']=='train':tx.append(x);tm.append(m)
            else:vx.append(x);vm.append(m);states[e['episode_id']]=state
            if i%100==0:print('Action-target extraction',i,'/500',flush=True)
    X=np.concatenate(tx);T=pd.concat(tm,ignore_index=True);V=np.concatenate(vx);M=pd.concat(vm,ignore_index=True)
    del tx,tm,vx,vm
    mask=M.eligible.to_numpy(); y=M.y.to_numpy();yt=T.y.to_numpy()
    print('Action-risk targets',len(T),int(mask.sum()),'positives',int(yt.sum()),int(y[mask].sum()),flush=True)
    w=weights(T);pred={}
    for k,nf in [('action69',69),('action108',108)]:
        model=HistGradientBoostingClassifier(**PARAMS,random_state=42).fit(X[:,:nf],yt,sample_weight=w)
        pred[k]=model.predict_proba(V[:,:nf])[:,1]
        print(k,calc(y[mask],pred[k][mask]),flush=True)
        joblib.dump(dict(model=model,n_features=nf,scope='development only',target='active or onset within 20 frames'),out/f'{k}.joblib')
    for k,rel in [('v4','Models/v4/selected_predictor.joblib'),('v5','Models/v5/mixed_motion/v5_combined.joblib')]:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            model=joblib.load(root/rel)['model'];pred[k]=model.predict_proba(V[:,:69])[:,1]
        print(k,calc(y[mask],pred[k][mask]),flush=True)
    cal4=json.loads((root/'Models/v4/calibration.json').read_text());pred['v4_calibrated']=platt(pred['v4'],cal4)
    folds=json.loads((root/'Results/v5/mixed_motion_evaluation/parent_folds.json').read_text())
    F=M.parent.map(folds).to_numpy();assert np.isfinite(F).all()
    for name in ('action69','action108'):
        pp=np.full(len(M),np.nan)
        for f in range(4):
            train=(F!=f)&mask;hold=F==f
            assert not set(M.loc[train,'parent'])&set(M.loc[hold,'parent'])
            for s in range(3):
                tr=train&(M.sensor.to_numpy()==s);te=hold&(M.sensor.to_numpy()==s)
                model=fit_score(pred[name][tr],y[tr],np.ones(tr.sum()))
                pp[te]=apply_score(pred[name][te],model)
        assert np.isfinite(pp).all()
        pred[name+'_oof']=pp
    rows=[]
    groups={'all_action':mask}
    for s in range(3):groups[f'sensor_{s}']=mask&(M.sensor.to_numpy()==s)
    for d in M.domain.unique():groups[d]=mask&(M.domain.to_numpy()==d)
    for g,idx in groups.items():
        for name,p in pred.items():rows.append(dict(group=g,model=name,targets=int(idx.sum()),positive_rate=float(y[idx].mean()),**calc(y[idx],p[idx])))
    pd.DataFrame(rows).to_csv(out/'action_risk_metrics.csv',index=False)
    print(pd.DataFrame(rows).query("group=='all_action'").round(6).to_string(index=False),flush=True)
    R=[]
    p4=pred['v4_calibrated'];p6=pred['action108_oof']
    for i,e in enumerate([e for e in entries if e['split']=='validation']):
        ep=e['episode_id']; ii=np.flatnonzero(M.episode_id.to_numpy()==ep)
        obs,active,on=states[ep];r4=np.full((len(obs),3),np.nan);r6=r4.copy()
        r4[M.frame.to_numpy()[ii],M.sensor.to_numpy()[ii]]=p4[ii]
        r6[M.frame.to_numpy()[ii],M.sensor.to_numpy()[ii]]=p6[ii]
        for kind,cut,dwell,margin in grid:
            name=('frozen_v4' if cut==.2 else f'v4_{cut}') if kind=='v4' else f'{kind}_{cut}_m{margin}'
            R.append(dict(policy=name,episode_id=ep,parent=e['parent_episode_id'],dataset=e['dataset'],domain=e['domain'],scenario=e['scenario'],**replay(obs,active,on,r4,r6,kind,cut,dwell,margin)))
        if (i+1)%56==0:print('Recovery replay',i+1,'/224',flush=True)
    d=pd.DataFrame(R);d.to_csv(out/'recovery_episode_results.csv',index=False)
    s=d.groupby('policy').sum(numeric_only=True);s['availability']=100*s.normal/s.frames;s['fallback_pct']=100*s.fallback/s.frames;s['premature_rate']=s.premature/s.evaluable.replace(0,np.nan)
    b=s.loc['frozen_v4'];assert int(b.unsafe)==3293 and int(b.fallback)==37043
    bas=d[d.policy=='frozen_v4'];gate=[]
    for name,r in s.iterrows():
        if name=='frozen_v4':continue
        c=d[d.policy==name]; same=lambda keys,metric:bool((c.groupby(keys)[metric].sum().sort_index()<=bas.groupby(keys)[metric].sum().sort_index()).all())
        checks=dict(fallback=bool(b.fallback_pct-r.fallback_pct>=1),aggregate=bool(r.unsafe<=b.unsafe),parent=same('parent','unsafe'),
            fault_domain=same(['dataset','scenario'],'unsafe'),withheld=bool(r.withheld<=b.withheld),premature=bool(r.premature<=b.premature),
            premature_rate=bool(r.premature_rate<=b.premature_rate),normal=bool(r.normal>=b.normal),broad_domain_fallback=same('domain','fallback'),
            observable_quarantine=bool(r.observable_faults_trusted==0))
        gate.append(dict(policy=name,passed=sum(checks.values()),feasible=all(checks.values()),**checks))
    s.to_csv(out/'recovery_summary.csv');pd.DataFrame(gate).to_csv(out/'recovery_gate.csv',index=False)
    print(s[['availability','fallback_pct','unsafe','withheld','premature','evaluable','premature_rate']].round(5).to_string(),flush=True)
    print(pd.DataFrame(gate).to_string(index=False),flush=True)
    dump(out/'verification.json',dict(train_targets=len(T),validation_action_targets=int(mask.sum()),train_parents=len(pt),validation_parents=len(pv),
      baseline_reproduced=True,no_test_loaded=True,new_live_trials=0,feasible_new_policies=sum(g['feasible'] for g in gate if not g['policy'].startswith('v4_')),
      deployment_approved=False,fresh_confirmation_required=True))
    print('ACTION RISK DEVELOPMENT COMPLETE',flush=True)
if __name__=='__main__':main()
