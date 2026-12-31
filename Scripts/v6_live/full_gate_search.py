"""Exact combinatorial search over all sensor-specific grid combinations, original gate unchanged."""
from pathlib import Path
import argparse,itertools,json,time
import numpy as np,pandas as pd
from refine_recovery import CUTS,DWELLS,state
from run_v6_development import SOURCES,dump

def main():
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--scores',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();root=a.root.resolve();out=a.out.resolve();out.mkdir(parents=True,exist_ok=False)
 e=[]
 for d,rel in SOURCES.items():
  m=pd.read_csv(root/rel);m=m[m.split=='validation'].copy();m['dataset']=d;m['domain']='mixed_motion' if d=='v5_mixed_motion' else 'historical';e+=m.to_dict('records')
 data=np.load(a.scores);obs=data['observed'];act=data['active'];on=data['onset'];v4=data['v4'];action=data['action_oof'];final=data['action_frozen'];E,N,_=obs.shape;assert E==224
 f=np.zeros_like(on)
 for h in range(1,21):f[:,:-h]|=on[:,h:]
 pg=pd.Categorical([x['parent_episode_id'] for x in e]).codes;dg=pd.Categorical([x['dataset']+'|'+x['scenario'] for x in e]).codes;bg=pd.Categorical([x['domain'] for x in e]).codes
 def groups(v,g):return np.bincount(g,weights=v).astype(np.int64)
 masks=[np.packbits(np.repeat(bg==b,N)) for b in np.unique(bg)]
 def count(x):return np.bitwise_count(x).sum(axis=-1,dtype=np.int64)
 def stat(q,r,s):
  u=(act[:,:,s]&~q).sum(axis=1);w=(~act[:,:,s]&q).sum(axis=1);pr=(r[:,:-20]&f[:,:-20,s]).sum(axis=1);ev=r[:,:-20].sum(axis=1)
  return np.r_[u.sum(),w.sum(),pr.sum(),ev.sum(),groups(u,pg),groups(u,dg)]
 def total_q(qs):
  q1,q2,q3=qs;fall=(q1&q2)|(q1&q3)|(q2&q3);normal=E*N-count(q1|q2|q3);return int(normal),int(count(fall)),np.array([count(fall&m) for m in masks])
 B=[];bq=[]; configs=[(h,d,c) for h in ['v4','action','both_max'] for d in DWELLS for c in CUTS];base_idx=configs.index(('v4',5,.2));arrays=[];bits=[]
 scores={'v4':v4,'action':action,'both_max':np.maximum(v4,action)}
 for s in range(3):
  stats=[];qbits=[]
  for h,d,c in configs:
   q,r=state(obs[:,:,s],scores[h][:,:,s],d,c);stats.append(stat(q,r,s));qbits.append(np.packbits(q.ravel()))
  arrays.append(np.stack(stats));bits.append(np.stack(qbits));B.append(stats[base_idx]);bq.append(qbits[base_idx])
  print('Sensor complete',s,flush=True)
 b=sum(B);bn,bf,bb=total_q(bq);assert tuple(b[:4])==(3293,92469,445,2779) and bf==37043 and bn==145949
 # Original strict additive constraints; compare all 150^3 combos, no per-sensor prefilter.
 C=arrays[2];valid_count=0;valid=0;best=None;bestkey=None;beststats=None;near=None;near_key=None
 gate_rows=[];total=len(configs)**3
 for i,j in itertools.product(range(len(configs)),repeat=2):
  data=arrays[0][i]+arrays[1][j]+C
  check=(data[:,0]<=b[0])&(data[:,1]<=b[1])&(data[:,2]<=b[2])&(data[:,2]*b[3]<=b[2]*data[:,3])&(data[:,4:]<=b[4:]).all(axis=1)
  idx=np.flatnonzero(check);valid_count+=len(idx)
  if not len(idx):continue
  q1,q2=bits[0][i],bits[1][j];q3=bits[2][idx];normal=E*N-count(q1|q2|q3);fall=(q1&q2)|(q1&q3)|(q2&q3);fc=count(fall);broad=np.stack([count(fall&m) for m in masks],axis=1);eligible=(normal>=bn)&(broad<=bb).all(axis=1)
  for loc in np.flatnonzero(eligible):
   k=idx[loc];z=data[k];key=(-int(fc[loc]),-int(z[2]),-int(z[1]),int(normal[loc]));combo=(i,j,int(k));ok=100*(bf-int(fc[loc]))/(E*N)>=1
   if near_key is None or key>near_key:near_key=key;near=(combo,z,int(normal[loc]),int(fc[loc]))
   if ok:
    valid+=1
    gate_rows.append(dict(camera=str(configs[i]),lidar=str(configs[j]),radar=str(configs[k]),unsafe=int(z[0]),withheld=int(z[1]),premature=int(z[2]),evaluable=int(z[3]),normal=int(normal[loc]),fallback=int(fc[loc])))
    if bestkey is None or key>bestkey:bestkey=key;best=(i,j,int(k));beststats=z
  if (i*len(configs)+j)%2500==0:print('Pair indices',i,j,'additive valid',valid_count,'all gate valid',valid,flush=True)
 sel=best if best is not None else near[0];assert sel is not None
 def eval_combo(selection,predict):
  qs=[];rs=[]
  for s,c in enumerate(selection):
   h,d,t=configs[c];q,r=state(obs[:,:,s],predict[h][:,:,s],d,t);qs.append(q);rs.append(r)
  q=np.stack(qs,axis=2);r=np.stack(rs,axis=2);u=(act&~q).sum((1,2));w=(~act&q).sum((1,2));pr=(r[:,:-20]&f[:,:-20]).sum((1,2));ev=r[:,:-20].sum((1,2));nm=(q.sum(2)==0).sum(1);fb=(q.sum(2)>=2).sum(1);ot=(obs&~q).sum((1,2));v=dict(unsafe=u,withheld=w,premature=pr,evaluable=ev,normal=nm,fallback=fb,observable_trusted=ot)
  z={k:int(vv.sum()) for k,vv in v.items()};g=dict(fallback=100*(bf-z['fallback'])/(E*N)>=1,aggregate=z['unsafe']<=b[0],parent=bool((groups(u,pg)<=b[4:4+len(np.unique(pg))]).all()),fault_domain=bool((groups(u,dg)<=b[4+len(np.unique(pg)):]).all()),withheld=z['withheld']<=b[1],premature=z['premature']<=b[2],premature_rate=z['premature']*b[3]<=b[2]*z['evaluable'],normal=z['normal']>=bn,broad_domain_fallback=bool((groups(fb,bg)<=bb).all()),observable_quarantine=z['observable_trusted']==0)
  return v,z,{k:bool(x) for k,x in g.items()}
 final_scores={'v4':v4,'action':final,'both_max':np.maximum(v4,final)}
 bv,bz,bgates=eval_combo([base_idx]*3,scores);ov,oz,og=eval_combo(sel,scores);fv,fz,fg=eval_combo(sel,final_scores)
 rows=[]
 for name,v in [('frozen_v4',bv),('selected_oof',ov),('selected_frozen_calibration',fv)]:
  for i,r in enumerate(e):rows.append(dict(policy=name,episode_id=r['episode_id'],parent=r['parent_episode_id'],dataset=r['dataset'],domain=r['domain'],scenario=r['scenario'],frames=N,**{k:int(z[i]) for k,z in v.items()}))
 pd.DataFrame(rows).to_csv(out/'episode_results.csv',index=False)
 result=dict(scope='exploratory development, exact finite parameter grid; original gate unchanged',combinations=total,additive_pass=valid_count,all_gate_pass=valid,selected=[dict(head=configs[s][0],dwell=configs[s][1],threshold=configs[s][2]) for s in sel],baseline=bz,selected_oof=oz,selected_frozen_calibration=fz,oof_gate=og,frozen_apparent_gate=fg,deployment_approved=False,independent_test_required=True)
 pd.DataFrame(gate_rows).to_csv(out/'feasible_candidates.csv',index=False)
 dump(out/'summary.json',result);print(json.dumps(result,indent=2),flush=True)
if __name__=='__main__':main()
