"""Research-only JSONL prediction worker for matched CARLA trials; never receives fault labels."""
import sys,os,json,time,warnings
from pathlib import Path
import numpy as np,joblib
from scipy.special import expit
ROOT=Path.cwd()
for d in ('Scripts','Scripts/v3','Scripts/v4','Scripts/v5'):
 sys.path.insert(0,str(ROOT/d))
from streaming108 import Streaming108,SensorPolicy
from streaming_hazard import StreamingHazard
from streaming_recurrence import StreamingRecurrence
from recurrence_memory import observable_faults,build_features
from recovery_supervisor import RecoverySupervisor
from fallback_aware_supervisor import FallbackAwareSupervisor
from risk_calibration import apply_calibration
SENSORS=['camera','lidar','radar']
def load(path):return json.loads((ROOT/path).read_text())
def model(path):
 with warnings.catch_warnings():
  warnings.simplefilter('ignore');return joblib.load(ROOT/path)['model']
class Worker:
 def __init__(self,name):
  self.name=name;self.scaler=load('Datasets/processed/research_dataset/training_scaler.json');self.history=[];self.stepid=0;self.cal=None;self.stream=None
  cfg=load('Configs/recovery_policy.json')['policies']
  if name=='fixed_rule':self.supervisor=RecoverySupervisor(**cfg['tuned_fixed_recovery'])
  elif name=='short_history_predictive':self.supervisor=RecoverySupervisor(**cfg[name]);self.m=model('Models/baseline_prediction/gradient_boosting.joblib')
  elif name=='proposed_v3':
   c=load('Configs/v3/frozen_recovery_policy.json');self.supervisor=FallbackAwareSupervisor(**c['selected_policy']['parameters']);self.m=model('Models/proposed/history_aware_recurrence.joblib');self.stream=StreamingRecurrence();self.cal=load(c['calibrator_path'])
  elif name=='proposed_v4':
   c=load('Configs/v4/frozen_recovery_policy.json');self.supervisor=RecoverySupervisor(**c['configuration']['parameters']);self.m=model('Models/v4/selected_predictor.joblib');self.stream=StreamingHazard();self.cal=load('Models/v4/calibration.json')
  elif name=='v5_threshold_ref':
   self.supervisor=RecoverySupervisor(dwell_frames=5,risk_threshold=.2);self.m=model('Models/v5/mixed_motion/v5_combined.joblib');self.stream=StreamingHazard();self.cal=load('Models/v5/mixed_motion_calibration/v5_combined.json')['sensors']
  elif name=='v6_sensor_specific':
   c=load('Configs/v6_live/frozen_candidate.json');self.configuration=c['configuration'];self.supervisor=SensorPolicy(self.configuration);self.stream=Streaming108();self.m4=model('Models/v4/selected_predictor.joblib');self.ma=model('Models/v6_live/action108.joblib');self.c4=load('Models/v4/calibration.json');self.ca=load('Configs/v6_live/deployment_calibration.json')['calibrators']
  else:raise ValueError(name)
 def normalize(self,req):
  out=np.zeros((3,5),np.float32);sc=self.scaler;speed=(req['speed_kmh']-sc['speed']['median'])/sc['speed']['scale']
  for j,s in enumerate(SENSORS):
   d=req['sensors'][s];valid=bool(d['received']) and bool(d['finite']) and d['quality'] is not None;out[j,0]=bool(d['received']);out[j,3]=valid;out[j,4]=speed
   if valid:
    par=sc['sensor_parameters'][s];out[j,1]=(np.log1p(d['raw_bytes'])-par['bytes']['median'])/par['bytes']['scale'];out[j,2]=(np.log1p(d['quality'])-par['quality']['median'])/par['quality']['scale']
  assert np.isfinite(out).all();return out
 def decision(self,req):
  start=time.perf_counter();assert req['step']==self.stepid;self.stepid+=1;x=self.normalize(req);f=observable_faults(x[None])[0];p=np.full(3,np.nan);raw=p.copy();head4=p.copy();heada=p.copy();name=self.name
  if name=='short_history_predictive':
   self.history.append(x)
   if len(self.history)>=60:
    raw=self.m.predict_proba(build_features(np.asarray(self.history),np.full(3,len(self.history)-1),np.arange(3),include_memory=False))[:,1];p=raw.copy()
  elif self.stream is not None:
   z=self.stream.update(x)
   if z is not None:
    if name=='v6_sensor_specific':
     raw4=self.m4.predict_proba(z[:,:69])[:,1];rawa=self.ma.predict_proba(z)[:,1];head4=apply_calibration(raw4,self.c4);heada=np.array([apply_calibration(rawa[j:j+1],self.ca[j])[0] for j in range(3)]);p=np.array([{'v4':head4[j],'action':heada[j],'both_max':max(head4[j],heada[j])}[c['head']] for j,c in enumerate(self.configuration)]);raw=rawa
    else:
     raw=self.m.predict_proba(z)[:,1]
     if name=='v5_threshold_ref':p=np.array([apply_calibration(raw[j:j+1],self.cal[s])[0] for j,s in enumerate(SENSORS)])
     else:p=apply_calibration(raw,self.cal)
  a=self.supervisor.step(f,p);assert not np.any(f&~a['quarantined'])
  tolist=lambda v:[float(x) if np.isfinite(x) else None for x in v]
  return dict(status='ok',step=req['step'],mode=a['mode'],observed_faults=f.tolist(),quarantined=a['quarantined'].tolist(),restored=a['restored'].tolist(),risk=tolist(p),raw_risk=tolist(raw),v4_risk=tolist(head4),action_risk=tolist(heada),normalized_observation=x.tolist(),worker_latency_ms=(time.perf_counter()-start)*1000)
def main():
 def send(x):print(json.dumps(x,allow_nan=False),flush=True)
 try:
  w=Worker(os.environ['PAIR_POLICY']);send({'status':'ready'})
  for line in sys.stdin:
   req=json.loads(line)
   if req.get('command')=='shutdown':send({'status':'stopped'});break
   send(w.decision(req))
 except Exception as e:send({'status':'error','message':repr(e)});raise
if __name__=='__main__':main()
