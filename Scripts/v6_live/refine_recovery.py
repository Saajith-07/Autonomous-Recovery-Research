"""Development-only sensor-specific safety-constrained recovery search. No test loading."""
import argparse, concurrent.futures,json,sys,time,warnings,itertools
from pathlib import Path
import numpy as np,pandas as pd,joblib
from sklearn.linear_model import LogisticRegression
from scipy.special import expit
from run_v6_development import SOURCES,add_paths,extras,START,H,sha,platt,fit_score,apply_score,dump
from run_v6_restoration_head import extract

CUTS=[.10,.125,.15,.175,.20,.225,.25,.275,.30,.35];DWELLS=[5,8,10,15,20]

def state(observed,risk,dwell,threshold):
    n=observed.shape[1];t=np.arange(n)[None,:]
    lastfault=np.maximum.accumulate(np.where(observed,t,-1),axis=1)
    can=(~observed)&(lastfault>=0)&(t-lastfault>=dwell)&np.isfinite(risk)&(risk>=0)&(risk<=threshold)
    lastrelease=np.maximum.accumulate(np.where(can,t,-1),axis=1)
    q=(lastfault>=0)&(lastrelease<lastfault)
    restored=np.column_stack([np.zeros(len(q),bool),q[:,:-1]&~q[:,1:]])
    assert not (observed&~q).any()
    return q,restored

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);ap.add_argument('--model',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--workers',type=int,default=4);a=ap.parse_args(); root=a.root.resolve();out=a.out.resolve();out.mkdir(parents=True,exist_ok=False);add_paths(root)
    dump(out/'protocol.json',dict(scope='exploratory development only; prior development results available',selection='per-sensor no increase in unsafe frames vs V4 for every parent and every dataset/fault family; pool constraints unchanged; combine up to 8 ranked alternatives per sensor plus baseline',cut_grid=CUTS,dwell_grid=DWELLS,heads=['v4','action','both_max'],rank='withheld frames then premature then unsafe; pooled feasible options maximize fallback reduction, then premature and withheld',safety_gate='1pp fallback reduction; no increase in aggregate/parent/fault-domain unsafe, withheld, premature count/rate, broad-domain fallback; no loss normal availability; quarantine all observable faults',calibration='4 parent-disjoint OOF development folds; final calibrator fit on all development eligible action targets and frozen only for independent research trials; in-sample frozen calibration replay is not independent evidence',model_sha256=sha(a.model)))
    entries=[]
    for dataset,rel in SOURCES.items():
        m=pd.read_csv(root/rel);m=m[m.split=='validation'].copy();m['dataset']=dataset;m['domain']='mixed_motion' if dataset=='v5_mixed_motion' else 'historical';entries+=m.to_dict('records')
    assert len(entries)==224;parents=sorted({e['parent_episode_id'] for e in entries});assert len(parents)==16
    vx=[];vm=[];st=[]
    with concurrent.futures.ProcessPoolExecutor(max_workers=a.workers) as ex:
        for i,(e,x,m,s) in enumerate(ex.map(extract,[(str(root),e) for e in entries],chunksize=2),1):
            vx.append(x);vm.append(m);st.append(s)
            if i%56==0: print('Validation feature extraction',i,'/224',flush=True)
    X=np.concatenate(vx); M=pd.concat(vm,ignore_index=True);del vx,vm
    with warnings.catch_warnings():
        warnings.simplefilter('ignore');m4=joblib.load(root/'Models/v4/selected_predictor.joblib')['model'];ma=joblib.load(a.model)['model']
    p4=platt(m4.predict_proba(X[:,:69])[:,1],json.loads((root/'Models/v4/calibration.json').read_text()));pa=ma.predict_proba(X)[:,1]
    F=M.parent.map(json.loads((root/'Results/v5/mixed_motion_evaluation/parent_folds.json').read_text())).to_numpy();S=M.sensor.to_numpy();y=M.y.to_numpy();mask=M.eligible.to_numpy();assert mask.sum()==371308 and np.isfinite(F).all();oof=np.full(len(M),np.nan);final=np.full(len(M),np.nan);cal=[]
    for s in range(3):
        for f in range(4):
            tr=(F!=f)&mask&(S==s);te=(F==f)&(S==s);model=fit_score(pa[tr],y[tr],np.ones(tr.sum()));oof[te]=apply_score(pa[te],model)
        tr=mask&(S==s);model=fit_score(pa[tr],y[tr],np.ones(tr.sum()));te=S==s;final[te]=apply_score(pa[te],model);cal.append(dict(method='platt',coefficient=float(model.coef_[0,0]),intercept=float(model.intercept_[0]),fit_targets=int(tr.sum())))
    assert np.isfinite(oof).all() and np.isfinite(final).all()
    dump(out/'deployment_calibration.json',dict(sensor_order=['camera','lidar','radar'],calibrators=cal,fit_scope='all eligible development validation targets; no independent test used'))
    obs=np.stack([z[0] for z in st]);active=np.stack([z[1] for z in st]);on=np.stack([z[2] for z in st]);E,N,_=obs.shape;future=np.zeros_like(on)
    for h in range(1,21):future[:,:-h]|=on[:,h:]
    def expand(v):
        p=np.full(obs.shape,np.nan);p[:,START:,:]=v.reshape(E,N-START,3);return p
    p4=expand(p4);pa=expand(oof);pf=expand(final)
    pm=np.maximum(p4,pa)
    pgroup=pd.Categorical([e['parent_episode_id'] for e in entries]).codes;dgroup=pd.Categorical([e['dataset']+'|'+e['scenario'] for e in entries]).codes;bgroup=pd.Categorical([e['domain'] for e in entries]).codes
    def groups(v,g):return np.bincount(g,weights=v)
    def metrics(q,r,s):
        u=(active[:,:,s]&~q).sum(1);w=(~active[:,:,s]&q).sum(1);p=(r[:,:-20]&future[:,:-20,s]).sum(1);ev=r[:,:-20].sum(1)
        return dict(unsafe=u,withheld=w,premature=p,evaluable=ev)
    base=[];pool=[];rows=[]
    for s in range(3):
        q,r=state(obs[:,:,s],p4[:,:,s],5,.2);b=metrics(q,r,s);baseline=dict(head='v4',dwell=5,threshold=.2,q=q,r=r,**b);base.append(baseline);options=[baseline]
        for head,p in [('v4',p4),('action',pa),('both_max',pm)]:
            for dwell in DWELLS:
                for cut in CUTS:
                    if head=='v4' and dwell==5 and cut==.2:continue
                    q,r=state(obs[:,:,s],p[:,:,s],dwell,cut);v=metrics(q,r,s)
                    safe=bool((groups(v['unsafe'],pgroup)<=groups(b['unsafe'],pgroup)).all() and (groups(v['unsafe'],dgroup)<=groups(b['unsafe'],dgroup)).all())
                    totals={k:int(z.sum()) for k,z in v.items()};rows.append(dict(sensor=s,head=head,dwell=dwell,threshold=cut,safe_parent_and_fault_domain=safe,**totals))
                    if safe:options.append(dict(head=head,dwell=dwell,threshold=cut,q=q,r=r,**v))
        # Preserve all qualifying scalar rows, keep eight availability-oriented options plus baseline.
        options.sort(key=lambda v:(v['withheld'].sum(),v['premature'].sum(),v['unsafe'].sum(),v['head'],v['dwell'],v['threshold']))
        chosen=[x for x in options[:8] if x is not baseline]+[baseline]
        pool.append(chosen);print('sensor',s,'safe options',len(options),'kept',len(chosen),flush=True)
    pd.DataFrame(rows).to_csv(out/'sensor_grid.csv',index=False)
    def agg(o):
        q=np.stack([x['q'] for x in o],axis=2);r=np.stack([x['r'] for x in o],axis=2);v={k:sum(x[k] for x in o) for k in ['unsafe','withheld','premature','evaluable']};v['normal']=(q.sum(2)==0).sum(1);v['fallback']=(q.sum(2)>=2).sum(1);v['observable_trusted']=(obs&~q).sum(1).sum(1);return v
    B=agg(base);assert B['unsafe'].sum()==3293 and B['fallback'].sum()==37043 and B['premature'].sum()==445 and B['withheld'].sum()==92469
    def totals(v):return {k:int(x.sum()) for k,x in v.items()}
    def check(v):
        z=totals(v);b=totals(B)
        g=dict(fallback=100*(b['fallback']-z['fallback'])/(E*N)>=1,aggregate=z['unsafe']<=b['unsafe'],parent=bool((groups(v['unsafe'],pgroup)<=groups(B['unsafe'],pgroup)).all()),fault_domain=bool((groups(v['unsafe'],dgroup)<=groups(B['unsafe'],dgroup)).all()),withheld=z['withheld']<=b['withheld'],premature=z['premature']<=b['premature'],premature_rate=z['premature']*b['evaluable']<=b['premature']*z['evaluable'],normal=z['normal']>=b['normal'],broad_domain_fallback=bool((groups(v['fallback'],bgroup)<=groups(B['fallback'],bgroup)).all()),observable_quarantine=z['observable_trusted']==0)
        return g
    def config(o):return [dict(head=x['head'],dwell=x['dwell'],threshold=x['threshold']) for x in o]
    tab=[];best=None;bestkey=None;bestv=None
    for i,o in enumerate(itertools.product(*pool)):
        v=agg(o);z=totals(v);g=check(v);n=sum(g.values());row=dict(candidate=i,config=json.dumps(config(o)),passed=n,feasible=all(g.values()),**z,**{'gate_'+k:j for k,j in g.items()});tab.append(row)
        # prefer a gate-passing combination. If none, keep the best near-candidate but do not approve.
        key=(all(g.values()),n,-z['fallback'],-z['premature'],-z['withheld'])
        if bestkey is None or key>bestkey:bestkey=key;best=o;bestv=v
    assert best is not None
    pd.DataFrame(tab).to_csv(out/'combined_grid.csv',index=False)
    # Freeze calibration and configuration for future independent study; assess apparent full-dev replay separately.
    frozen=[]
    for s,x in enumerate(best):
        p={'v4':p4,'action':pf,'both_max':np.maximum(p4,pf)}[x['head']]
        q,r=state(obs[:,:,s],p[:,:,s],x['dwell'],x['threshold']);frozen.append(dict(q=q,r=r,**metrics(q,r,s)))
    frozenv=agg(frozen);g=check(bestv);fg=check(frozenv)
    episode=[]
    for label,v in [('frozen_v4',B),('selected_oof',bestv),('selected_frozen_calibration',frozenv)]:
        for i,e in enumerate(entries):episode.append(dict(policy=label,episode_id=e['episode_id'],parent=e['parent_episode_id'],dataset=e['dataset'],domain=e['domain'],scenario=e['scenario'],frames=N,**{k:int(x[i]) for k,x in v.items()}))
    pd.DataFrame(episode).to_csv(out/'episode_results.csv',index=False)
    result=dict(scope='development only',baseline=totals(B),selected_oof=totals(bestv),selected_frozen_calibration=totals(frozenv),oof_gate=g,frozen_apparent_gate=fg,selected=config(best),combinations=len(tab),feasible_oof=sum(r['feasible'] for r in tab),technical_baseline_exact=True,eligible_action_targets=int(mask.sum()),deployment_approved=False,independent_test_required=True)
    dump(out/'summary.json',result);print(json.dumps(result,indent=2),flush=True)
    np.savez_compressed(out/'validation_scores.npz',v4=p4,action_oof=pa,action_frozen=pf,observed=obs,active=active,onset=on)
if __name__=='__main__':main()
