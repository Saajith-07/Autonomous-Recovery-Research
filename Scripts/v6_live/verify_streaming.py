"""CPU test of 108-feature streaming/offline parity, probabilities, policy states, latency."""
import argparse,json,sys,time,warnings
from pathlib import Path
import numpy as np,pandas as pd,joblib
from run_v6_development import SOURCES,add_paths,extras,dump
from scipy.special import expit

def main():
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--model',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();root=a.root.resolve();add_paths(root);sys.path.insert(0,str(root/'Scripts/v5'))
 from streaming108 import Streaming108,SensorPolicy
 from recurrence_hazard_features import encode_features
 from recurrence_memory import observable_faults
 from refine_recovery import state
 with warnings.catch_warnings():warnings.simplefilter('ignore');model=joblib.load(a.model)['model']
 episodes=[]
 for dataset,rel in SOURCES.items():
  m=pd.read_csv(root/rel);m=m[m.split=='validation'];good=m[m.scenario!='healthy'];episodes.extend(good.sample(n=2,random_state=340).to_dict('records'))
 maxdiff=0.;maxpred=0.;timing=[];audits=[];config=[dict(dwell=5,threshold=.2)]*3
 for e in episodes:
  with np.load(root/e['observation_path'],allow_pickle=False) as z:x=z['x']
  N=len(x);t=np.repeat(np.arange(59,N),3);s=np.tile(np.arange(3),N-59);a0=encode_features(x,t,s,'target_cross');ex,_=extras(x);batch=np.concatenate([a0,ex[t,s]],axis=1);stream=Streaming108();parts=[];allrisk=np.full((N,3),np.nan)
  for i,v in enumerate(x):
   st=time.perf_counter();z=stream.update(v)
   if z is not None:
    allrisk[i]=model.predict_proba(z)[:,1];parts.append(z);timing.append((time.perf_counter()-st)*1000)
   else:assert i<59
  online=np.concatenate(parts);diff=float(np.max(np.abs(online-batch)));np.testing.assert_allclose(online,batch,rtol=1e-6,atol=1e-6);p=model.predict_proba(batch)[:,1];pdiff=float(np.max(np.abs(p-allrisk[59:].ravel())));np.testing.assert_allclose(p,allrisk[59:].ravel(),atol=1e-12,rtol=0);maxdiff=max(diff,maxdiff);maxpred=max(pdiff,maxpred)
  obs=observable_faults(x);policy=SensorPolicy(config);onlineq=[];onliner=[]
  for i in range(N):
   u=policy.step(obs[i],allrisk[i]);onlineq.append(u['quarantined']);onliner.append(u['restored'])
  for j in range(3):
   q,r=state(obs[None,:,j],allrisk[None,:,j],5,.2);np.testing.assert_array_equal(q[0],np.asarray(onlineq)[:,j]);np.testing.assert_array_equal(r[0],np.asarray(onliner)[:,j])
  audits.append(dict(episode=e['episode_id'],frames=N,feature_max_abs_diff=diff,probability_max_abs_diff=pdiff,exact_quarantine_restore_parity=True));print(e['episode_id'],diff,pdiff,flush=True)
 out=a.out;out.mkdir(parents=True,exist_ok=False);pd.DataFrame(audits).to_csv(out/'episodes.csv',index=False);dump(out/'verification.json',dict(episodes=len(episodes),observable_frames=sum(x['frames'] for x in audits),feature_max_abs_diff=maxdiff,probability_max_abs_diff=maxpred,quarantine_restoration_exact=True,latency_ms_median=float(np.median(timing)),latency_ms_p95=float(np.percentile(timing,95)),latency_scope='CPU streaming feature + HGB inference, excludes simulator, IPC and calibration',new_carla_trials=0,independent_test_loaded=False))
 print((out/'verification.json').read_text(),flush=True)
if __name__=='__main__':main()
