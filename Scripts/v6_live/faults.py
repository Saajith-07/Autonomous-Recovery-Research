"""Deterministic held-out fault schedule and shared range-hazard sensing helpers."""
import numpy as np
SENSORS=('camera','lidar','radar');N=600;WARM=60
FAMILIES=('healthy_control','isolated_dropout','recurrent_degradation','async_cascade','persistent_degradation','mixed_shared_bursts')
def generate(family,seed):
 r=np.random.default_rng(seed);mode=np.zeros((N,3),np.uint8);severity=np.zeros((N,3),float)
 def paint(s,t,length,k,sev):
  t=max(WARM,int(t));end=min(N,t+int(length));mode[t:end,s]=k;severity[t:end,s]=sev
 if family=='healthy_control':pass
 elif family=='isolated_dropout':
  s=int(r.integers(3));t=WARM+int(r.integers(5,45))
  while t<N:paint(s,t,r.integers(8,27),1,1.);t+=int(r.integers(45,110))
 elif family=='recurrent_degradation':
  for s in range(3):
   t=WARM+int(r.integers(5,55))
   while t<N:paint(s,t,r.integers(8,38),2,r.uniform(.50,1.0));t+=int(r.integers(40,110))
 elif family=='async_cascade':
  t=WARM+int(r.integers(0,20))
  while t<N:
   order=r.permutation(3);dur=int(r.integers(17,45));gaps=r.integers(4,17,size=3)
   for s,dt in zip(order,np.cumsum(gaps)):
    k=int(r.choice([1,2],p=[.25,.75]));paint(s,t+dt,dur+k*4,k,1. if k==1 else r.uniform(.5,.95))
   t+=int(r.integers(55,100))
 elif family=='persistent_degradation':
  s=int(r.integers(3));paint(s,WARM+int(r.integers(20,90)),r.integers(140,250),2,r.uniform(.6,.95));s2=(s+1)%3;paint(s2,int(r.integers(220,360)),r.integers(35,90),2,r.uniform(.55,.95));paint(s,int(r.integers(430,490)),r.integers(35,85),1,1.)
 elif family=='mixed_shared_bursts':
  t=WARM+int(r.integers(3,25))
  while t<N:
   for s in r.choice(3,size=int(r.integers(2,4)),replace=False):
    k=int(r.choice([1,2]));paint(s,t+int(r.integers(0,12)),r.integers(15,55),k,1. if k==1 else r.uniform(.50,1.0))
   t+=int(r.integers(55,100))
 else:raise ValueError(family)
 assert not mode[:WARM].any() and np.all((mode==0)==(severity==0))
 return mode,severity

def range_distance(name,points):
 if len(points)==0:return None
 if name=='lidar':
  # Sensor mounted at z=2.5 m, x forward; discard ground and off-lane returns.
  keep=(points[:,0]>1.5)&(np.abs(points[:,1])<1.3)&(points[:,2]>-2.2)&(points[:,2]<.5);depth=points[:,0]
 elif name=='radar':
  # CARLA radar raw float layout: velocity, azimuth, altitude, depth.
  keep=(np.abs(points[:,1])<.17)&(np.abs(points[:,2])<.25)&(points[:,3]>0.);depth=points[:,3]+2.0
 else:return None
 return float(np.min(depth[keep])) if np.any(keep) else None

def corrupt(name,raw,points,mode,severity,seed):
 """Return observable telemetry only. Mode and severity remain in the simulator evaluator."""
 z=dict(raw)
 if mode==1:return dict(received=0,raw_bytes=0,quality=None,finite=False,forward_distance_m=None)
 if mode==0 or not z['received'] or not z['finite']:return z
 frac=1-.8*severity
 if name=='camera':z['quality']=float(z['quality']*frac)
 else:
  k=int(np.floor(len(points)*frac));ix=np.random.default_rng(seed).choice(len(points),k,replace=False);q=points[ix];z['quality']=k;z['raw_bytes']=16*k;z['forward_distance_m']=range_distance(name,q)
 return z

def hazard_stop(telemetry,quarantined,speed):
 # Common research-only range heuristic for all arms, not a verified perception stack.
 limit=3.0+max(0.,speed)*.3+max(0.,speed)**2/(2*4.0)
 d=[telemetry[s].get('forward_distance_m') for i,s in enumerate(SENSORS) if s!='camera' and not quarantined[i] and telemetry[s]['received'] and telemetry[s]['finite']]
 d=[x for x in d if x is not None];return bool(d and min(d)<=limit)
