"""Frozen supplementary replay on archived CARLA telemetry; no simulator or model fitting."""
import argparse, ast, hashlib, json, os, sys, warnings
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss
import sklearn
warnings.filterwarnings("ignore", category=UserWarning)
P=argparse.ArgumentParser()
P.add_argument('--root',type=Path,required=True)
P.add_argument('--v6models',type=Path,required=True)
P.add_argument('--out',type=Path,required=True)
args=P.parse_args()
ROOT=args.root.resolve(); OUT=args.out.resolve()
OUT.mkdir(parents=True,exist_ok=True)
for d in ('Scripts','Scripts/v3','Scripts/v4','Scripts/v5','Scripts/v6_live'):
    sys.path.insert(0,str(ROOT/d))
from recurrence_memory import observable_faults
from recurrence_hazard_features import encode_features
from risk_calibration import apply_calibration
from recovery_supervisor import RecoverySupervisor
from streaming108 import SensorPolicy
from run_v6_development import extras, SOURCES
SENSORS=['camera','lidar','radar']
FAMILIES=['rapid_dropout','long_dropout','gradual_degradation','staggered_shared']
SEEDS=[42,43,44]; POLICIES=['fixed_rule','short_history','v4','v5','v6']
H=20; START=59
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p): return json.loads(Path(p).read_text())
def save(p,d): Path(p).write_text(json.dumps(d,indent=2,allow_nan=False))
scaler=load(ROOT/'Datasets/processed/research_dataset/training_scaler.json')
# Extract only the actual archived preprocessing functions, avoiding script top-level execution.
ns=dict(np=np,pd=pd,SENSORS=SENSORS,scaler=scaler,observable_faults=observable_faults)
for rel,names in [('Scripts/v5/vehicle_recovery_worker.py',{'normalize'}),('Scripts/v5/generate_mixed_motion_dataset.py',{'normalize_episode'}),('Scripts/v4/generate_diverse_faults.py',{'apply_faults','labels'})]:
    tree=ast.parse((ROOT/rel).read_text())
    funcs=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
    assert len(funcs)==len(names)
    exec(compile(ast.Module(body=funcs,type_ignores=[]),rel,'exec'),ns)
modelpaths={'short':ROOT/'Models/baseline_prediction/gradient_boosting.joblib','v4':ROOT/'Models/v4/selected_predictor.joblib','v5':ROOT/'Models/v5/mixed_motion/v5_combined.joblib','action':ROOT/'Models/v6_live/action108.joblib'}
for seed in SEEDS:
    for name in ['baseline69','enhanced108']:
        modelpaths[f'{name}_{seed}']=args.v6models.resolve()/f'{name}_{seed}.joblib'
cfg4=load(ROOT/'Configs/v4/frozen_recovery_policy.json')
cfg6=load(ROOT/'Configs/v6_live/frozen_candidate.json')
oldcfg=load(ROOT/'Configs/recovery_policy.json')['policies']
assert sha(modelpaths['v4'])==cfg4['predictor_sha256']
assert sha(modelpaths['action'])==cfg6['model_sha256']
assert sha(ROOT/'Models/v4/calibration.json')==cfg4['calibrator_sha256']
assert sha(ROOT/'Configs/v6_live/deployment_calibration.json')==cfg6['calibrator_sha256']
cal4=load(ROOT/'Models/v4/calibration.json'); cal5=load(ROOT/'Models/v5/mixed_motion_calibration/v5_combined.json')['sensors']; cala=load(ROOT/'Configs/v6_live/deployment_calibration.json')['calibrators']
parents=load(ROOT/'Results/v5/independent_prediction_collection/verified_collection.json')
dev=pd.concat([pd.read_csv(ROOT/p)[['split','parent_episode_id']] for p in SOURCES.values()])
train=set(dev.loc[dev.split=='train','parent_episode_id']); val=set(dev.loc[dev.split=='validation','parent_episode_id'])
assert len(parents)==30 and not set(parents)&(train|val)
protocol=dict(provenance="Retrospective supplementary replay: all 30 archived V5 final parents reused, disjoint from training/validation. New synthetic schedules; no independent new vehicle telemetry, model fitting, threshold optimization or live vehicle control.",parent_count=30,training_parents=len(train),validation_parents=len(val),families=FAMILIES,schedule_seed="202612300 + 10*parent_seed + family_index",horizon_frames=20,history_frames=60,eligibility="Archived labels(): previous injected fault, current >=5 healthy frames, complete 20-frame horizon and 60-frame history.",schedule_spec={"rapid_dropout":"independent sensor schedules, durations 1-3 frames, gaps 8-70","long_dropout":"independent sensor schedules, durations 30-70 frames, gaps 15-80","gradual_degradation":"independent ramps 12-25 frames up/down, plateau 6-16, gaps 25-100, severity 0.1 to 1, active >=0.5","staggered_shared":"shared disturbances with shuffled sensor order, delays 0,16-25,26-35; durations 30-60, gaps 25-90, random dropout/degradation"},initial_event_frame="65-100",primary_prediction="mean of seed-matched AP gains enhanced108 vs baseline69; 1000 paired parent bootstrap draws; fixed models, not training variance",secondary_prediction="V5 vs V4 pooled AP and per-family results; report all seeds and metrics",replay="exact event-based quarantine emulation checked against archived online supervisors on first parent in all four regimes; frozen original thresholds; premature if active or next-20-frame onset, also report onset-only",bootstrap_seed=20261231,bootstrap_draws=1000,sensitivity="exclude prior collision-limited parent v5final_Town02_702; no selective exclusions from main results",script_sha256=sha(__file__),model_sha256={k:sha(p) for k,p in modelpaths.items()},source_sha256={p:sha(ROOT/p) for p in [*SOURCES.values(),'Scripts/v4/generate_diverse_faults.py','Scripts/v5/generate_mixed_motion_dataset.py','Scripts/v5/vehicle_recovery_worker.py','Scripts/v4/recurrence_hazard_features.py','Scripts/v6_live/run_v6_development.py','Scripts/v6_live/streaming108.py','Scripts/recovery_supervisor.py','Configs/v4/frozen_recovery_policy.json','Configs/v6_live/frozen_candidate.json','Configs/v6_live/deployment_calibration.json','Configs/recovery_policy.json','Models/v4/calibration.json','Models/v5/mixed_motion_calibration/v5_combined.json','Datasets/processed/research_dataset/training_scaler.json']},sklearn_version=sklearn.__version__)
save(OUT/'protocol.json',protocol)
models={k:joblib.load(p)['model'] for k,p in modelpaths.items()}
print("Frozen protocol written; model hashes verified; 30 parents disjoint from training and validation",flush=True)
def schedule(seed,fi,n):
    rng=np.random.default_rng(202612300+10*seed+fi)
    severity=np.zeros((n,3),np.float32); mode=np.zeros((n,3),np.int8)
    pick=lambda lo,hi:int(rng.integers(lo,hi+1))
    def put(s,t,v,m):
        z=min(n-t,len(v))
        if z>0:
            severity[t:t+z,s]=v[:z]; mode[t:t+z,s]=m
    if fi<3:
        for s in range(3):
            t=pick(65,100)
            while t<n:
                if fi==0:d=pick(1,3); v=np.ones(d); m=1; gap=pick(8,70)
                elif fi==1:d=pick(30,70); v=np.ones(d); m=1; gap=pick(15,80)
                else:
                    up=pick(12,25); down=pick(12,25); hold=pick(6,16)
                    v=np.r_[np.linspace(.1,1,up),np.ones(hold),np.linspace(1,.1,down)]
                    d=len(v);m=2;gap=pick(25,100)
                put(s,t,v,m);t+=d+gap
    else:
        t=pick(65,100)
        while t<n:
            ends=[]
            for s,delay in zip(rng.permutation(3),[0,pick(16,25),pick(26,35)]):
                d=pick(30,60);m=pick(1,2)
                v=np.ones(d) if m==1 else np.r_[np.linspace(.1,1,10),np.ones(d-20),np.linspace(1,.1,10)]
                put(s,t+delay,v,m);ends.append(delay+d)
            t+=max(ends)+pick(25,90)
    return severity,mode
def replay(f,p,dwell,threshold):
    q=f.copy(); r=np.zeros_like(f)
    for s in range(3):
        ix=np.flatnonzero(f[:,s])
        for a in np.flatnonzero(~f[:,s]&np.r_[False,f[:-1,s]]):
            i=np.searchsorted(ix,a); b=int(ix[i]) if i<len(ix) else len(f)
            c=min(a+int(dwell[s])-1,b)
            if threshold is not None:
                good=np.flatnonzero(np.isfinite(p[c:b,s])&(p[c:b,s]>=0)&(p[c:b,s]<=threshold[s]))
                c=c+int(good[0]) if len(good) else b
            q[a:c,s]=True
            if c<b:r[c,s]=True
    assert not (f&~q).any()
    return q,r
def policy_stats(name,f,active,future,p,pi,fi,verify):
    if name=='v6':
        d=[c['dwell'] for c in cfg6['configuration']];th=[c['threshold'] for c in cfg6['configuration']]
        sup=SensorPolicy(cfg6['configuration'])
    else:
        config={'fixed_rule':oldcfg['tuned_fixed_recovery'],'short_history':oldcfg['short_history_predictive'],'v4':cfg4['configuration']['parameters'],'v5':dict(dwell_frames=5,risk_threshold=.2)}[name]
        d=[config['dwell_frames']]*3;th=None if config['risk_threshold'] is None else [config['risk_threshold']]*3
        sup=RecoverySupervisor(**config)
    q,r=replay(f,p,d,th)
    if verify:
        for i in range(len(f)):
            z=sup.step(f[i],p[i]);assert np.array_equal(q[i],z['quarantined']) and np.array_equal(r[i],z['restored'])
    m=np.minimum(2,q.sum(axis=1));r[-H:]=False
    return dict(parent=pi,family=FAMILIES[fi],policy=name,normal=int((m==0).sum()),degraded=int((m==1).sum()),fallback=int((m==2).sum()),unsafe=int((active&~q).sum()),withheld=int((~active&q).sum()),restorations=int(r.sum()),premature=int((r&(active|future)).sum()),premature_onset=int((r&future).sum()),mode_switches=int((m[1:]!=m[:-1]).sum()))
def one_parent(task):
    pi,(pid,entry)=task
    folder=ROOT/'Datasets/raw/v5/final_independent_prediction'/pid
    path=folder/'sensor_telemetry.csv'
    assert sha(path)==entry['telemetry_sha256'] and sha(folder/'results.json')==entry['report_sha256']
    x0=ns['normalize_episode'](pd.read_csv(path)); n=len(x0)
    assert x0.shape==(1200,3,5)
    t=np.repeat(np.arange(START,n),3); s=np.tile(np.arange(3),n-START)
    mats=[]; rows=[]; audits=[]
    for fi in range(4):
        severity,mode=schedule(entry['seed'],fi,n)
        x=ns['apply_faults'](x0,severity,mode)
        a,on,y,oe,aligned,late=ns['labels'](severity,x)
        f=observable_faults(x);future=np.zeros_like(a)
        for h in range(1,H+1):future[:-h]|=on[h:]
        x69=encode_features(x,t,s,'target_cross'); x108=np.concatenate([x69,extras(x)[0][t,s]],axis=1)
        xs=encode_features(x,t,s,'legacy_short')
        assert x69.shape==(len(t),69) and x108.shape==(len(t),108) and xs.shape==(len(t),102)
        if pi==0:
            cut=600;mask=t<cut; alt=x.copy();alt[cut:,:,:3]=0
            alt69=encode_features(alt,t[mask],s[mask],'target_cross')
            np.testing.assert_allclose(alt69,x69[mask],atol=1e-6)
            np.testing.assert_allclose(extras(alt)[0][t[mask],s[mask]],x108[mask,69:],atol=1e-6)
            np.testing.assert_allclose(encode_features(alt,t[mask],s[mask],'legacy_short'),xs[mask],atol=1e-6)
        ps={}
        for k,m in models.items():
            xx=xs if k=='short' else x108 if k=='action' or k.startswith('enhanced') else x69
            pred=m.predict_proba(xx)[:,1]; assert np.isfinite(pred).all()
            ps[k]=pred
        sel=y[t,s]>=0; meta=dict(parent=np.full(sel.sum(),pi),family=np.full(sel.sum(),fi),frame=t[sel],sensor=s[sel],y=y[t[sel],s[sel]],aligned=aligned[t[sel],s[sel]])
        mats.append(pd.DataFrame({**meta,**{k:v[sel] for k,v in ps.items() if k!='action'}}))
        def timeline(v):
            p=np.full((n,3),np.nan);p[START:]=v.reshape(-1,3);return p
        p4=apply_calibration(ps['v4'],cal4);p5=ps['v5'].reshape(-1,3);pa=ps['action'].reshape(-1,3)
        p5=np.column_stack([apply_calibration(p5[:,j],cal5[sname]) for j,sname in enumerate(SENSORS)])
        pa=np.column_stack([apply_calibration(pa[:,j],cala[j]) for j in range(3)])
        p4=p4.reshape(-1,3)
        p6=np.column_stack([{'v4':p4[:,j],'action':pa[:,j],'both_max':np.maximum(p4[:,j],pa[:,j])}[c['head']] for j,c in enumerate(cfg6['configuration'])])
        risks={'fixed_rule':np.full((n,3),np.nan),'short_history':timeline(ps['short']),'v4':timeline(p4),'v5':timeline(p5),'v6':timeline(p6)}
        for name in POLICIES:rows.append(policy_stats(name,f,a,future,risks[name],pi,fi,pi==0))
        audits.append(dict(parent=pi,parent_id=pid,family=FAMILIES[fi],map=entry['map'],weather=entry['weather'],seed=202612300+10*entry['seed']+fi,telemetry_sha256=sha(path),schedule_sha256=hashlib.sha256(severity.tobytes()+mode.tobytes()).hexdigest(),frames=n,active_frames=int(a.sum()),targets=int(sel.sum()),positives=int(y[t[sel],s[sel]].sum()),observed_eligible=int(oe.sum()),active_or_future_positives=int(((a|future)&oe).sum())))
    return pd.concat(mats,ignore_index=True),rows,audits
def calc(g,k):
    y=g.y.to_numpy();p=g[k].to_numpy()
    return dict(samples=len(g),prevalence=y.mean(),AP=average_precision_score(y,p),AUC=roc_auc_score(y,p),Brier=brier_score_loss(y,p))
def ap_boot(arg):
    k,y,p,parent,counts=arg
    idx=np.argsort(-p,kind='stable');p=p[idx];yy=y[idx];parent=parent[idx]
    ends=np.r_[np.flatnonzero(p[1:]!=p[:-1]),len(p)-1]
    def weighted_ap(c):
        w=c[parent];t=np.cumsum(w*yy,dtype=np.int64)[ends];n=np.cumsum(w,dtype=np.int64)[ends]
        return np.sum(np.diff(t,prepend=0)*t/np.maximum(n,1))/max(1,t[-1])
    assert np.isclose(weighted_ap(np.ones(30,dtype=int)),average_precision_score(yy,p),atol=1e-12)
    return k,np.array([weighted_ap(c) for c in counts])
def ci(a):return np.quantile(a,[.025,.975]).tolist()
def summarize(r):
    n=r.normal+r.degraded+r.fallback
    return dict(availability_pct=100*r.normal/n,fallback_pct=100*r.fallback/n,unsafe=r.unsafe,withheld=r.withheld,restorations=r.restorations,premature=r.premature,premature_rate_pct=100*r.premature/r.restorations if r.restorations else np.nan,premature_onset=r.premature_onset,mode_switches=r.mode_switches)
if __name__=='__main__':
    allpred=[];allrows=[];allaudit=[]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for i,(pred,rows,audit) in enumerate(pool.map(one_parent,enumerate(sorted(parents.items()))),1):
            allpred.append(pred);allrows.extend(rows);allaudit.extend(audit)
            print(f'Completed parent {i}/30; {4*i} stress episodes',flush=True)
    g=pd.concat(allpred,ignore_index=True);r=pd.DataFrame(allrows);audit=pd.DataFrame(allaudit)
    g.to_csv(OUT/'predictions.csv.gz',index=False,compression='gzip')
    r.to_csv(OUT/'replay_episode_results.csv',index=False);audit.to_csv(OUT/'schedule_manifest.csv',index=False)
    keys=[k for k in models if k!='action']
    metrics=[]; replays=[]
    for pop in ['all','exclude_collision_parent']:
        excluded=next(i for i,(k,e) in enumerate(sorted(parents.items())) if k=='v5final_Town02_702')
        z=g if pop=='all' else g[g.parent!=excluded];rr=r if pop=='all' else r[r.parent!=excluded]
        for family in ['all']+FAMILIES:
            gg=z if family=='all' else z[z.family==FAMILIES.index(family)]
            rg=rr if family=='all' else rr[rr.family==family]
            for k in keys:metrics.append(dict(population=pop,family=family,model=k,**calc(gg,k)))
            for k in POLICIES:replays.append(dict(population=pop,family=family,policy=k,**summarize(rg[rg.policy==k].sum(numeric_only=True))))
    mt=pd.DataFrame(metrics);rt=pd.DataFrame(replays)
    mt.to_csv(OUT/'prediction_metrics.csv',index=False);rt.to_csv(OUT/'replay_summary.csv',index=False)
    print("PREDICTION METRICS\n",mt[(mt.population=='all')&(mt.family=='all')].to_string(index=False),flush=True)
    print("REPLAY SUMMARY\n",rt[(rt.population=='all')&(rt.family=='all')].to_string(index=False),flush=True)
    counts=np.random.default_rng(20261231).multinomial(30,np.full(30,1/30),size=1000)
    print("Computing 1000 paired parent-bootstrap confidence intervals...",flush=True)
    with ProcessPoolExecutor(max_workers=4) as pool:
        bs=dict(pool.map(ap_boot,[(k,g.y.to_numpy(dtype=np.int8),g[k].to_numpy(),g.parent.to_numpy(),counts) for k in keys]))
    ap={k:average_precision_score(g.y,g[k]) for k in keys}
    pairs=[('V5 minus V4','v5','v4'),('V5 minus short','v5','short')]+[(f'Enhanced minus baseline seed {s}',f'enhanced108_{s}',f'baseline69_{s}') for s in SEEDS]
    out=[]
    for name,k,b in pairs:out.append(dict(comparison=name,ap_gain=ap[k]-ap[b],ci_low=ci(bs[k]-bs[b])[0],ci_high=ci(bs[k]-bs[b])[1]))
    gain=np.mean([bs[f'enhanced108_{s}']-bs[f'baseline69_{s}'] for s in SEEDS],axis=0)
    out.append(dict(comparison='Mean seed-matched enhanced108 minus baseline69',ap_gain=float(np.mean([ap[f'enhanced108_{s}']-ap[f'baseline69_{s}'] for s in SEEDS])),ci_low=ci(gain)[0],ci_high=ci(gain)[1]))
    pd.DataFrame(out).to_csv(OUT/'prediction_paired_ci.csv',index=False)
    rec=[]
    for other in ['v4','v5','short_history','fixed_rule']:
        tables={}
        for k in ['v6',other]:tables[k]=r[r.policy==k].groupby('parent').sum(numeric_only=True).reindex(range(30))
        def calc_replay(mat):
            n=mat['normal']+mat['degraded']+mat['fallback']
            return {'availability_pp':100*mat['normal']/n,'fallback_pp':100*mat['fallback']/n,'unsafe_count':mat['unsafe'],'withheld_count':mat['withheld'],'premature_count':mat['premature'],'premature_rate_pp':100*mat['premature']/np.maximum(mat['restorations'],1)}
        def agg(k,w):return calc_replay({c:w@tables[k][c].to_numpy() for c in tables[k].columns})
        pa=agg('v6',np.ones(30));pb=agg(other,np.ones(30));ba=agg('v6',counts);bb=agg(other,counts)
        for key in pa:rec.append(dict(comparison='v6 minus '+other,metric=key,difference=pa[key]-pb[key],ci_low=ci(ba[key]-bb[key])[0],ci_high=ci(ba[key]-bb[key])[1]))
    pd.DataFrame(rec).to_csv(OUT/'replay_paired_ci.csv',index=False)
    save(OUT/'verification.json',dict(episode_count=len(audit),parent_count=len(parents),frame_count=int(audit.frames.sum()),sensor_frames=int(audit.frames.sum()*3),target_count=len(g),all_parent_telemetry_and_report_hashes_verified=True,causality_prefix_checks=4,online_supervisor_equivalence_checks=20,all_observed_faults_quarantined=True,training_modified=False,thresholds_modified=False,live_closed_loop=False,original_dynamic_simplex_reproduced=False))
    print(pd.DataFrame(out).to_string(index=False),flush=True)
    print(pd.DataFrame(rec).to_string(index=False),flush=True)
    print("COMPLETE",flush=True)
