"""Online V6 features: causal prefix sums with existing validated 69 feature streamer."""
import numpy as np
from streaming_hazard import StreamingHazard
from recurrence_memory import observable_faults

class Streaming108:
    def __init__(self):
        self.base=StreamingHazard();self.t=-1;self.prev=np.zeros(3,bool)
        self.onset_prefix=[np.zeros(3,np.int64)];self.sig_prefix=[np.zeros((3,6),np.float64)]
        self.good_prefix=[np.zeros(3,np.float64)];self.q_prefix=[np.zeros((3,2),np.float64)]
        self.last=np.full((3,3),-600,dtype=int)
        self.peers=[[j for j in range(3) if j!=s] for s in range(3)]
    def window(self,ls,w):
        n=self.t+1;start=max(0,n-w);return (ls[-1]-ls[start])/(n-start)
    def update(self,x):
        x=np.asarray(x,dtype=np.float32);assert x.shape==(3,5) and np.isfinite(x).all();self.t+=1
        original=self.base.update(x);f=observable_faults(x[None])[0];on=f&~self.prev;self.prev=f.copy()
        self.onset_prefix.append(self.onset_prefix[-1]+on)
        recent=self.window(self.onset_prefix,10)>0
        signals=np.zeros((3,6),bool)
        # A peer onset in a ten-frame window equals any of its two recent onset flags.
        for s,p in enumerate(self.peers):
            peer=f[p].any();both=f[p].all();pon=on[p].any();signals[s]=[f[s]&peer,f[s]&~peer,~f[s]&peer,both,on[s]&recent[p].any(),pon&recent[s]]
            self.last[s]=np.where([pon,peer&f[s],both],self.t,self.last[s])
        self.sig_prefix.append(self.sig_prefix[-1]+signals)
        good=(x[:,0]>=.5)&(x[:,3]>=.5);self.good_prefix.append(self.good_prefix[-1]+good);self.q_prefix.append(self.q_prefix[-1]+x[:,1:3]*good[:,None])
        if original is None:return None
        ratios=np.stack([self.window(self.sig_prefix,w) for w in (10,30,60,120,300)],axis=2).reshape(3,30)
        age=np.log1p(np.minimum(self.t-self.last,600))
        m10=self.window(self.q_prefix,10)/np.maximum(self.window(self.good_prefix,10),1e-6)[:,None]
        m60=self.window(self.q_prefix,60)/np.maximum(self.window(self.good_prefix,60),1e-6)[:,None]
        diff=m10-m60;trend=np.column_stack([np.array([[diff[s,c],diff[p,c].min(),diff[p,c].max()] for s,p in enumerate(self.peers)]) for c in [0,1]])
        result=np.concatenate([original,ratios,age,trend],axis=1).astype(np.float32);assert result.shape==(3,108) and np.isfinite(result).all();return result

class SensorPolicy:
    def __init__(self,configuration):
        self.dwell=np.array([a['dwell'] for a in configuration]);self.threshold=np.array([a['threshold'] for a in configuration]);self.q=np.zeros(3,bool);self.run=np.zeros(3,int)
        assert self.dwell.shape==(3,) and (self.dwell>=1).all();assert np.isfinite(self.threshold).all() and ((self.threshold>=0)&(self.threshold<=1)).all()
    def step(self,faults,risk):
        faults=np.asarray(faults,bool);risk=np.asarray(risk,float);self.q|=faults;self.run=np.where(faults,0,self.run+1)
        restored=self.q&~faults&(self.run>=self.dwell)&np.isfinite(risk)&(risk>=0)&(risk<=self.threshold);self.q&=~restored
        assert not (faults&~self.q).any();return dict(mode=['normal','degraded','fallback'][min(2,int(self.q.sum()))],quarantined=self.q.copy(),restored=restored)
