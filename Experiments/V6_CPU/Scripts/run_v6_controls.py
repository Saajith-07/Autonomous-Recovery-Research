"""Equal-budget data-composition and shuffled-peer controls on development episodes only."""
import argparse,concurrent.futures,json,time
from pathlib import Path
import numpy as np,pandas as pd,joblib
from sklearn.ensemble import HistGradientBoostingClassifier
from run_v6_development import SOURCES,PARAMS,SEEDS,START,add_paths,extras,weights,calc,dump,sha

def extract(arg):
 root,e,donor=arg;root=Path(root);add_paths(root)
 from recurrence_hazard_features import encode_features,feature_names
 for record,labels in [(e,True),(donor,False)]:
  for k in ['observation_path']+(['label_path'] if labels else []):
   p=Path(record[k]);assert not any('test' in v.lower() or 'independent' in v.lower() for v in p.parts)
   h=record.get(k.replace('_path','_sha256'))
   if h is not None and pd.notna(h):assert sha(root/p)==h
 with np.load(root/e['observation_path'],allow_pickle=False) as f:x=f['x']
 with np.load(root/donor['observation_path'],allow_pickle=False) as f:d=f['x']
 with np.load(root/e['label_path'],allow_pickle=False) as f:y=f['recurrence_target']
 t,s=np.where(y>=0);assert not len(t) or t.min()>=START
 m=pd.DataFrame(dict(episode_id=e['episode_id'],parent=e['parent_episode_id'],dataset=e['dataset'],domain=e['domain'],scenario=e['scenario'],frame=t,sensor=s,y=y[t,s]))
 if not len(t):return e,np.empty((0,108),np.float32),np.empty((0,108),np.float32),m
 a=encode_features(x,t,s,'target_cross').astype(np.float32);b=encode_features(d,t,s,'target_cross').astype(np.float32)
 local=len(feature_names('target_local'));assert local==55
 z,_=extras(x);sh=np.empty((len(t),39),np.float32)
 # Preserve the exact target sensor trajectory and its 55 local features.
 # Replace both peer trajectories with corresponding sensors from another parent.
 # Pairing is within corpus, split and fault family, using a deterministic permutation.
 for sensor in range(3):
  hybrid=d.copy();hybrid[:,sensor,:]=x[:,sensor,:]
  v,_=extras(hybrid);mask=s==sensor;sh[mask]=v[t[mask],sensor]
 a=np.concatenate([a,z[t,s]],axis=1);b=np.concatenate([a[:,:local],b[:,local:],sh],axis=1)
 np.testing.assert_array_equal(a[:,:local],b[:,:local]);assert np.isfinite(a).all() and np.isfinite(b).all()
 return e,a,b,m

def main():
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--previous',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--workers',type=int,default=5);a=p.parse_args();root=a.root.resolve();out=a.out.resolve();out.mkdir(parents=True,exist_ok=False)
 entries=[]
 for dataset,rel in SOURCES.items():
  m=pd.read_csv(root/rel);m=m[m.split.isin(['train','validation'])].copy();m['dataset']=dataset;m['domain']='mixed_motion' if dataset=='v5_mixed_motion' else 'historical';entries.append(m)
 m=pd.concat(entries,ignore_index=True);assert len(m)==500
 assert not set(m.query("split=='train'").parent_episode_id)&set(m.query("split=='validation'").parent_episode_id)
 rng=np.random.default_rng(20261229);mapping={}
 for _,g in m.groupby(['dataset','split','scenario'],sort=True):
  ids=g.index.to_numpy();assert g.parent_episode_id.nunique()==len(ids)>1
  order=rng.permutation(ids);mapping.update(dict(zip(order,np.roll(order,1))))
 for i,j in mapping.items():assert m.loc[i,'parent_episode_id']!=m.loc[j,'parent_episode_id']
 pd.DataFrame([dict(target_episode=m.loc[i,'episode_id'],target_parent=m.loc[i,'parent_episode_id'],peer_episode=m.loc[j,'episode_id'],peer_parent=m.loc[j,'parent_episode_id'],split=m.loc[i,'split'],dataset=m.loc[i,'dataset'],scenario=m.loc[i,'scenario']) for i,j in mapping.items()]).to_csv(out/'peer_permutation.csv',index=False)
 dump(out/'protocol.json',dict(scope='exploratory development only',seeds=list(SEEDS),parameters=PARAMS,peer_shuffle='fixed random cycle within split/corpus/fault family, different parents; 55 target-local columns unchanged, 14 peer columns replaced and 39 extra features recomputed on crossed trajectories',equal_budget='Historical 241396 vs mixed-composition sample of 241396 drawn without replacement proportionate to episodes, seed-specific; same HGB and group weights; all mixed training models fit only train parents',script_sha256=sha(__file__)))
 records=m.to_dict('records');T=[];V=[];TS=[];VS=[];TM=[];VM=[]
 with concurrent.futures.ProcessPoolExecutor(max_workers=a.workers) as ex:
  for i,(e,x,s,t) in enumerate(ex.map(extract,[(str(root),r,records[mapping[j]]) for j,r in enumerate(records)],chunksize=2),1):
   if e['split']=='train':T.append(x);TS.append(s);TM.append(t)
   else:V.append(x);VS.append(s);VM.append(t)
   if i%50==0:print('Controls extraction',i,'/500',flush=True)
 tx=np.concatenate(T);ts=np.concatenate(TS);vx=np.concatenate(V);vs=np.concatenate(VS);tm=pd.concat(TM,ignore_index=True);vm=pd.concat(VM,ignore_index=True);del T,V,TS,VS,TM,VM
 assert len(tx)==418549 and len(vx)==359569
 hy=tm.domain.to_numpy()=='historical';budget=int(hy.sum());assert budget==241396
 y=vm.y.to_numpy(dtype=int);yt=tm.y.to_numpy(dtype=int);w=weights(tm);metrics=[];preds=vm.copy();budgets=[]
 def add(name,seed,p,nt):
  preds[f'{name}_{seed}']=p
  groups=[('all',np.ones(len(vm),bool))]+[(f'domain:{k}',vm.domain.to_numpy()==k) for k in vm.domain.unique()]+[(f'scenario:{k}',vm.scenario.to_numpy()==k) for k in vm.scenario.unique()]
  for g,mask in groups:
   if np.unique(y[mask]).size==2:metrics.append(dict(model=name,seed=seed,group=g,training_targets=nt,validation_targets=int(mask.sum()),**calc(y[mask],p[mask])))
  print(name,seed,calc(y,p),flush=True)
 for seed in SEEDS:
  for name in ['baseline69','enhanced108']:
   model=joblib.load(a.previous/f'{name}_{seed}.joblib')['model'];nf=69 if name=='baseline69' else 108
   add(name,seed,model.predict_proba(vx[:,:nf])[:,1],len(tx))
  # Proportional within-episode counts, balanced remainders with seed-independent apportionment.
  sizes=tm.groupby('episode_id',sort=True).size();q=sizes*budget/len(tm);counts=np.floor(q).astype(int);rem=budget-counts.sum();counts.loc[(q-counts).sort_values(ascending=False,kind='stable').index[:rem]]+=1
  rng=np.random.default_rng(seed);idx=np.concatenate([rng.choice(np.asarray(g),size=counts.loc[e],replace=False) for e,g in tm.groupby('episode_id',sort=True).indices.items()]);idx.sort();assert len(idx)==budget and len(np.unique(idx))==budget
  for name,ix in [('historical69_equal',np.flatnonzero(hy)),('mixed69_equal',idx)]:
   model=HistGradientBoostingClassifier(**PARAMS,random_state=seed).fit(tx[ix,:69],yt[ix],sample_weight=weights(tm.iloc[ix]));add(name,seed,model.predict_proba(vx[:,:69])[:,1],len(ix));joblib.dump(dict(model=model,n_features=69,seed=seed),out/f'{name}_{seed}.joblib')
   budgets.append(dict(model=name,seed=seed,rows=len(ix),parents=tm.iloc[ix].parent.nunique(),historical=int(hy[ix].sum()),mixed=int((~hy[ix]).sum())))
  model=HistGradientBoostingClassifier(**PARAMS,random_state=seed).fit(ts,yt,sample_weight=w);add('shuffled108',seed,model.predict_proba(vs)[:,1],len(ts));joblib.dump(dict(model=model,n_features=108,seed=seed),out/f'shuffled108_{seed}.joblib')
  # Local-only ablation on identical rows prevents attributing target trend benefits to peer evidence.
  model=HistGradientBoostingClassifier(**PARAMS,random_state=seed).fit(tx[:,:55],yt,sample_weight=w);add('target_local55',seed,model.predict_proba(vx[:,:55])[:,1],len(tx))
  pd.DataFrame(metrics).to_csv(out/'control_metrics.csv',index=False);pd.DataFrame(budgets).to_csv(out/'equal_budget_counts.csv',index=False)
 preds.to_csv(out/'control_predictions.csv.gz',index=False,compression='gzip');dump(out/'verification.json',dict(development_only=True,train_validation_parent_overlap=0,shuffle_target_local_identical=True,shuffle_same_split_corpus_scenario=True,shuffle_different_parent=True,equal_budget=budget,training_seeds=list(SEEDS),new_live_trials=0))
 print('CONTROL EXPERIMENTS COMPLETE',flush=True)
if __name__=='__main__':main()
