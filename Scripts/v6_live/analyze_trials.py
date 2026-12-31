"""Analyze complete fresh matched trials only. Exploratory intervals conditional on frozen configuration."""
import json,argparse,itertools
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import average_precision_score,roc_auc_score,brier_score_loss
from run_v6_development import add_paths,extras,platt
from run_trials import verify_trial,verify_frozen
import joblib,sys,warnings

def main():
 p=argparse.ArgumentParser();p.add_argument('--draws',type=int,default=5000);a=p.parse_args();root=Path.cwd();prot=verify_frozen();tr=pd.read_csv(root/'Results/v6_live/protocol/trial_manifest.csv',dtype=str);tr=tr[tr.phase=='final'];out=root/'Results/v6_live/analysis';out.mkdir(parents=True,exist_ok=False)
 # No incomplete subset substitution or pilot inclusion.
 records=[verify_trial(e) for e in tr.to_dict('records')];d=pd.DataFrame(records);assert len(d)==288 and d.scenario_id.nunique()==48 and d.groupby('scenario_id').policy.nunique().eq(6).all() and d.groupby('scenario_id').route_hash.nunique().eq(1).all();d.to_csv(out/'verified_trials.csv',index=False)
 policies=list(prot['policies']);candidate='v6_sensor_specific';base=d[d.policy==candidate].sort_values('scenario_id');parents=base.scenario_id.to_numpy();rng=np.random.default_rng(66091);fam=base.fault_family.to_numpy();strata=[np.flatnonzero(fam==k) for k in np.unique(fam)];draws=np.concatenate([rng.choice(s,(a.draws,len(s)),replace=True) for s in strata],axis=1)
 cols=['route_progress','route_completed','collision_incident','collision_free_completion','normal_frames','fallback_frames','restricted_frames','unsafe_injected_sensor_frames','nominal_available_withheld_frames','premature_restorations','evaluable_restorations','roundtrip_p95_ms','control_steps','injected_sensor_frames']
 def calc(s):
  r,rc,ci,cf,n,fb,rs,u,w,pr,ev,lat,steps,inj=np.moveaxis(s,-1,0);k=len(parents);return np.stack([100*r/k,100*rc/k,100*ci/k,100*cf/k,100*n/steps,100*fb/steps,100*rs/steps,1000*u/(3*steps),1000*w/(3*steps),100*np.divide(pr,ev,out=np.full_like(pr,np.nan,dtype=float),where=ev>0),lat/k,100*np.divide(u,inj,out=np.full_like(u,np.nan,dtype=float),where=inj>0)],axis=-1)
 labels=['route_progress_pct','route_completion_pct','collision_incident_pct','collision_free_completion_pct','normal_pct','fallback_pct','restriction_pct','unsafe_per_1000_sensor_frames','nominal_withheld_per_1000_sensor_frames','premature_rate_pct','mean_trial_p95_latency_ms','unsafe_injected_pct']
 rows=[];summ=[];dist={};A=base[cols].to_numpy(float);AA=A[draws].sum(1);ap=calc(A.sum(0));collision=[]
 for name in policies:
  ref=d[d.policy==name].set_index('scenario_id').loc[parents];B=ref[cols].to_numpy(float);b=calc(B.sum(0));summ.append(dict(policy=name,**dict(zip(labels,b)),premature_count=int(ref.premature_restorations.sum()),evaluable_count=int(ref.evaluable_restorations.sum()),unsafe_count=int(ref.unsafe_injected_sensor_frames.sum()),collision_count=int(ref.collision_incident.sum())))
  if name==candidate:continue
  diffs=calc(AA)-calc(B[draws].sum(1));point=ap-b
  for i,k in enumerate(labels):
   z=diffs[:,i];finite=z[np.isfinite(z)];lo,hi=(np.quantile(finite,[.025,.975]) if len(finite) else [np.nan,np.nan]);rows.append(dict(candidate=candidate,comparator=name,metric=k,difference=point[i],ci95_lower=lo,ci95_upper=hi,paired_routes=48,valid_draws=len(finite)))
  c=base.collision_incident.to_numpy();o=ref.collision_incident.to_numpy();better=int(((c==0)&(o==1)).sum());worse=int(((c==1)&(o==0)).sum());n=better+worse;pval=float(binomtest(better,n,.5).pvalue) if n else 1.0;collision.append(dict(comparator=name,candidate_only_collision=worse,reference_only_collision=better,discordant_pairs=n,paired_exact_p=pval))
 pd.DataFrame(summ).to_csv(out/'policy_summary.csv',index=False);pd.DataFrame(rows).to_csv(out/'paired_live_ci.csv',index=False);pd.DataFrame(collision).to_csv(out/'paired_collision_exact.csv',index=False)
 # Fresh action-risk prediction benchmark: fixed-rule telemetry provides identical input to all heads, separately from feedback comparisons.
 add_paths(root)
 from recurrence_hazard_features import encode_features
 from recurrence_memory import observable_faults
 with warnings.catch_warnings():
  warnings.simplefilter('ignore');models={k:joblib.load(root/f)['model'] for k,f in [('v4','Models/v4/selected_predictor.joblib'),('v5','Models/v5/mixed_motion/v5_combined.joblib'),('v6_action','Models/v6_live/action108.joblib')]}
 preds=[]
 for e in tr[tr.policy=='fixed_rule'].to_dict('records'):
  lines=[json.loads(l) for l in (root/'Results/v6_live/trials'/e['trial_id']/'live_trace.jsonl').read_text().splitlines()];x=np.asarray([r['response']['normalized_observation'] for r in lines],np.float32);active=np.array([[s in r['injected_faults'] for s in ('camera','lidar','radar')] for r in lines],bool);on=active&~np.vstack([np.zeros((1,3),bool),active[:-1]]);future=np.zeros_like(active)
  for h in range(1,21):future[:-h]|=on[h:]
  obs=observable_faults(x);t,s=np.where(~obs);last=np.maximum.accumulate(np.where(obs,np.arange(len(x))[:,None],-1),axis=0);keep=(t>=59)&(t<len(x)-20)&(last[t,s]>=0)&(t-last[t,s]>=5);t=t[keep];s=s[keep];
  if not len(t):continue
  z=encode_features(x,t,s,'target_cross');q,_=extras(x);q=np.concatenate([z,q[t,s]],axis=1);v=pd.DataFrame(dict(scenario_id=e['scenario_id'],family=e['fault_family'],frame=t,sensor=s,y=(active|future)[t,s].astype(int)))
  for k,m in models.items():v[k]=m.predict_proba(q if k=='v6_action' else z)[:,1]
  preds.append(v)
 if preds:
  t=pd.concat(preds,ignore_index=True);t.to_csv(out/'matched_action_predictions.csv.gz',index=False);m=[]
  for name,g in [('all',t)]+list(t.groupby('family')):
   if g.y.nunique()<2:continue
   for k in models:m.append(dict(group=name,model=k,targets=len(g),parents=g.scenario_id.nunique(),prevalence=g.y.mean(),ap=average_precision_score(g.y,g[k]),auc=roc_auc_score(g.y,g[k]),brier=brier_score_loss(g.y,g[k]),constant_brier=g.y.mean()*(1-g.y.mean())))
  pd.DataFrame(m).to_csv(out/'matched_action_metrics.csv',index=False)
  # Primary matched AP paired parent bootstrap on common traces, conditional on frozen heads.
  n_parents,codes=np.unique(t.scenario_id,return_inverse=True);group=t[['scenario_id','family']].drop_duplicates().set_index('scenario_id').loc[n_parents,'family'].to_numpy();r=np.random.default_rng(66103);counts=np.zeros((1000,len(n_parents)))
  for fam in np.unique(group):
   ids=np.flatnonzero(group==fam);counts[:,ids]=r.multinomial(len(ids),np.full(len(ids),1/len(ids)),1000)
  y=t.y.to_numpy();arr={}
  for k in models:
   score=t[k].to_numpy();order=np.argsort(-score,kind='mergesort');p0=codes[order];y0=y[order];s0=score[order];idx=np.r_[0,np.flatnonzero(s0[1:]!=s0[:-1])+1]
   def weighted(w):
    w=w[p0];pos=np.add.reduceat(w*y0,idx);tot=np.add.reduceat(w,idx);cp=pos.cumsum();ct=tot.cumsum();return np.dot(pos,np.divide(cp,ct,out=np.zeros_like(cp),where=ct>0))/cp[-1] if cp[-1]>0 else np.nan
   arr[k]=np.array([weighted(w) for w in counts])
  ci=[]
  for k in ('v4','v5'):
   if t.y.nunique()<2:continue
   v=arr['v6_action']-arr[k];ci.append(dict(comparator=k,difference=average_precision_score(y,t.v6_action)-average_precision_score(y,t[k]),ci95_lower=np.nanquantile(v,.025),ci95_upper=np.nanquantile(v,.975),valid_draws=int(np.isfinite(v).sum())))
  pd.DataFrame(ci).to_csv(out/'matched_action_paired_ci.csv',index=False)
 (out/'verification.json').write_text(json.dumps(dict(completed_live_trials=len(records),matched_parents=48,original_dynamic_simplex_tested=False,all_complete=True,publication_claim_requires_review=True),indent=2));print('MATCHED EVALUATION COMPLETE; review CIs and adverse results before claiming improvement.')
if __name__=='__main__':main()
