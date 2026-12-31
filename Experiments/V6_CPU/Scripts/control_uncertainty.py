"""Parent-stratified AP bootstrap for development-only matched predictions."""
from pathlib import Path
import argparse,json,numpy as np,pandas as pd
from sklearn.metrics import average_precision_score

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);ap.add_argument('--draws',type=int,default=200);a=ap.parse_args()
 d=pd.read_csv(a.root/'control_predictions.csv.gz');parents,codes=np.unique(d.parent,return_inverse=True);assert len(parents)==16
 y=d.y.to_numpy(dtype=float);dom=d[['parent','domain']].drop_duplicates().set_index('parent').loc[parents,'domain'].to_numpy();rng=np.random.default_rng(20261230)
 counts=np.zeros((a.draws,len(parents)))
 for group in np.unique(dom):
  inds=np.flatnonzero(dom==group);counts[:,inds]=rng.multinomial(len(inds),np.full(len(inds),1/len(inds)),a.draws)
 models=['historical69_equal','mixed69_equal','baseline69','enhanced108','target_local55','shuffled108'];A={};obs={}
 for model in models:
  vals=[];pts=[]
  for seed in [42,43,44]:
   score=d[f'{model}_{seed}'].to_numpy();order=np.argsort(-score,kind='mergesort');s=score[order];p=codes[order];yy=y[order];starts=np.r_[0,np.flatnonzero(s[1:]!=s[:-1])+1];
   def weighted_ap(weights):
    w=weights[p];positive=np.add.reduceat(w*yy,starts);all_=np.add.reduceat(w,starts);cum_pos=np.cumsum(positive);cum=np.cumsum(all_);return float(np.dot(positive,np.divide(cum_pos,cum,out=np.zeros_like(cum),where=cum>0))/cum_pos[-1])
   point=weighted_ap(np.ones(len(parents)));np.testing.assert_allclose(point,average_precision_score(y,score),rtol=1e-12,atol=1e-12);pts.append(point)
   vals.append(np.array([weighted_ap(w) for w in counts]));print('AP bootstrap',model,seed,flush=True)
  A[model]=np.mean(vals,axis=0);obs[model]=float(np.mean(pts))
 rows=[]
 for proposed,control in [('mixed69_equal','historical69_equal'),('baseline69','mixed69_equal'),('enhanced108','baseline69'),('enhanced108','target_local55'),('enhanced108','shuffled108')]:
  # Donor permutation can create cross-parent dependence; peer contrast remains exploratory conditional on one fixed mapping.
  lo,hi=np.quantile(A[proposed]-A[control],[.025,.975]);rows.append(dict(proposed=proposed,comparison=control,mean_ap_gain=obs[proposed]-obs[control],ci95_lower=lo,ci95_upper=hi,parent_draws=a.draws,parents=len(parents),seeds=3,scope='exploratory development; conditional on models and fixed donor mapping'))
 pd.DataFrame(rows).to_csv(a.root/'control_paired_ci.csv',index=False);print(pd.DataFrame(rows).to_string(index=False),flush=True)
if __name__=='__main__':main()
