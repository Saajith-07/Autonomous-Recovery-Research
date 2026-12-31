import os
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.metrics import average_precision_score
out=Path('tmp/reviewer_controls')
m=pd.read_csv(out/'test_features.csv.gz'); y=m.y.to_numpy()
parents,pi=np.unique(m.parent,return_inverse=True); assert len(parents)==30
# Independent parent resampling, paired across all three seeds and all controls.
rng=np.random.default_rng(2028);B=500
counts=np.stack([np.bincount(rng.integers(0,30,30),minlength=30) for _ in range(B)])
names=['historical_equal','combined_equal','combined_full','combined_local','combined_peer_shuffled']
seeds=[42,43,44];pred={}
for name in names:
 vals=[]
 for seed in seeds:
  p=np.load(out/f'{name}_{seed}_prob.npy')
  order=np.argsort(-p,kind='mergesort')
  pr=p[order];py=y[order];parent=pi[order]
  idx=np.r_[np.flatnonzero(pr[:-1]!=pr[1:])+1,len(pr)]-1
  scores=[]
  for c in counts:
   w=c[parent];pos=w*py;cum=np.cumsum(pos)[idx];total=np.cumsum(w)[idx]
   scores.append(np.sum(np.diff(np.r_[0,cum])*np.divide(cum,total,out=np.zeros_like(cum,dtype=float),where=total>0))/cum[-1])
  vals.append(scores)
 pred[name]=np.mean(vals,axis=0); print(name,flush=True)
metric=pd.read_csv(out/'control_metrics.csv').groupby('model').AP.mean()
rows=[]
for a,b in [('combined_equal','historical_equal'),('combined_full','combined_local'),('combined_full','combined_peer_shuffled'),('combined_full','combined_equal')]:
 dif=100*(pred[a]-pred[b]);lo,hi=np.percentile(dif,[2.5,97.5]);rows.append(dict(model=a,baseline=b,mean_gain_pp=100*(metric[a]-metric[b]),lower95=lo,upper95=hi,bootstrap_draws=B))
pd.DataFrame(rows).to_csv(out/'control_paired_ci.csv',index=False);print(pd.DataFrame(rows).to_string(index=False),flush=True)
