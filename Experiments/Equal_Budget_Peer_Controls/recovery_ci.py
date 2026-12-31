"""Post-hoc paired cluster bootstrap on archived validation replays (not safety certification)."""
import pandas as pd,numpy as np
from pathlib import Path
ROOT=Path('v5_review');OUT=Path('tmp/reviewer_controls')
d=pd.read_csv(ROOT/'Results/v5/mixed_motion_recovery/episode_recovery_results.csv')
assert d.episode_id.nunique()==224 and d.parent_episode_id.nunique()==16
assert d.groupby('policy').episode_id.nunique().eq(224).all()
metrics=['frames','normal_frames','fallback_frames','unsafe','withheld','premature','evaluable']
a=d.groupby(['domain','parent_episode_id','policy'])[metrics].sum().unstack('policy')
policies=list(a.columns.levels[1]); arr={p:a.xs(p,axis=1,level=1).to_numpy() for p in policies}
for p in policies:assert np.array_equal(arr[p][:,0],arr['frozen_v4'][:,0])
rng=np.random.default_rng(2027); B=5000
count=np.zeros((B,len(a)),int)
for domain in ['historical','mixed_motion']:
 i=np.flatnonzero(a.index.get_level_values(0)==domain)
 assert len(i)==8
 draws=rng.choice(i,(B,len(i)),replace=True)
 for j in range(len(i)):count[:,i[j]]=(draws==i[j]).sum(1)
def vals(t):
 f,n,fb,u,w,p,r=t.T
 return np.stack([100*n/f,100*fb/f,1000*u/(3*f),1000*w/(3*f),100*p/r],axis=-1)
base=arr['frozen_v4']; br=vals(count@base);bm=vals(base.sum(0,keepdims=True))[0]
res=[]
for p in policies:
 if p=='frozen_v4':continue
 v=arr[p]; delta=vals(v.sum(0,keepdims=True))[0]-bm; dist=vals(count@v)-br
 for j,metric in enumerate(['availability_pp','fallback_pp','unsafe_per_1000_sensor_frames','withheld_per_1000_sensor_frames','premature_rate_pp']):
  lo,hi=np.percentile(dist[:,j],[2.5,97.5])
  res.append(dict(policy=p,metric=metric,delta=delta[j],lower95=lo,upper95=hi))
rr=pd.DataFrame(res);rr.to_csv(OUT/'recovery_paired_ci.csv',index=False)
print(rr[rr.policy.isin(['v5_d8_r0.20','v5_d10_r0.20'])].to_string(index=False))
print('Oracle test-prevalence Brier', (92459/270433)*(1-92459/270433))
