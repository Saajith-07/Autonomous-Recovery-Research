"""Paired, domain-stratified parent bootstrap for development replay. Exploratory only."""
import argparse
from pathlib import Path
import pandas as pd,numpy as np

def main():
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--draws',type=int,default=5000);a=p.parse_args();rng=np.random.default_rng(20261229)
 cols=['normal','fallback','frames','unsafe','withheld','premature','evaluable']
 for name in ['development','action_risk']:
  root=a.root/name;d=pd.read_csv(root/'recovery_episode_results.csv');g=d.groupby(['policy','domain','parent'])[cols].sum();base=g.loc['frozen_v4'].sort_index();n=len(base);assert n==16
  strata=[np.flatnonzero(base.index.get_level_values('domain')==v) for v in base.index.get_level_values('domain').unique()]
  draws=np.concatenate([rng.choice(z,(a.draws,len(z)),replace=True) for z in strata],axis=1)
  bw=base.to_numpy();B=bw[draws].sum(axis=1);results=[]
  def stat(m):
   normal,fallback,frames,unsafe,withheld,premature,evaluable=np.moveaxis(m,-1,0)
   return np.stack([100*normal/frames,100*fallback/frames,1000*unsafe/(3*frames),1000*withheld/(3*frames),100*premature/evaluable],axis=-1)
  for policy in g.index.get_level_values('policy').unique():
   if policy=='frozen_v4':continue
   c=g.loc[policy].reindex(base.index);assert not c.isna().any().any();cw=c.to_numpy();diff=stat(cw[draws].sum(axis=1))-stat(B);point=stat(cw.sum(axis=0))-stat(bw.sum(axis=0))
   for i,metric in enumerate(['availability_pp','fallback_pp','unsafe_per_1000_sensor_frames','withheld_per_1000_sensor_frames','premature_rate_pp']):
    lo,hi=np.quantile(diff[:,i],[.025,.975]);results.append(dict(policy=policy,metric=metric,candidate_minus_frozen_v4=float(point[i]),ci95_lower=lo,ci95_upper=hi,bootstrap_draws=a.draws,parents=n,scope='exploratory development; conditional on trained model'))
  pd.DataFrame(results).to_csv(root/'recovery_paired_ci.csv',index=False)
  print(name,pd.DataFrame(results)[pd.DataFrame(results).policy.isin(['v6_only_t0.2_d5_m0','v6_only_0.2_m0.0'])].round(4).to_string(index=False))
if __name__=='__main__':main()
