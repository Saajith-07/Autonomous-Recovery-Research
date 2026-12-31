"""Run frozen paired CARLA 0.9.10 trials, resuming valid outcomes and preserving failures."""
import argparse,csv,fcntl,hashlib,json,os,subprocess,sys,time
from pathlib import Path
from datetime import datetime
from faults import SENSORS,N
ROOT=Path.cwd();OUT=ROOT/'Results/v6_live/trials';PRO=ROOT/'Results/v6_live/protocol'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def atomic(p,obj):
 q=p.with_suffix('.tmp');q.write_text(json.dumps(obj,indent=2));q.replace(p)
def verify_frozen():
 d=json.loads((PRO/'frozen_protocol.json').read_text())
 for rel,expected in d['protected_hashes'].items():assert sha(ROOT/rel)==expected,('Frozen file modified',rel)
 return d

def verify_trial(e):
 folder=OUT/e['trial_id'];report=json.loads((folder/'results.json').read_text());trace=folder/'live_trace.jsonl';rows=[json.loads(z) for z in trace.read_text().splitlines()];assert len(rows)==N
 for k in ('policy','map','weather','scenario_id','fault_schedule_sha256'):assert report[k]==e[k],k
 assert int(report['seed'])==int(e['seed'])
 for k in ('all_control_steps','aligned_observations','observable_faults_quarantined','fallback_braking_verified','no_callback_errors','cleanup_success'):assert report['checks'][k],k
 route=json.loads((folder/'route.json').read_text());expected=json.loads((OUT/'_routes'/(e['scenario_id']+'.json')).read_text());assert route==expected
 rh=hashlib.sha256(json.dumps(route,sort_keys=True).encode()).hexdigest();assert rh==report['route_hash']
 with (ROOT/e['fault_schedule_path']).open() as f:sched=list(csv.DictReader(f))
 assert len(sched)==N;assert sha(ROOT/e['fault_schedule_path'])==e['fault_schedule_sha256'];faults=[];unsafe=withheld=normal=fallback=hazard=restriction=0;restored=0;prem=0;injected=0
 for i,x in enumerate(rows):
  assert i==x['step'] and x['observation_delay_frames']==3;assert bool(x['obstacle_present'])==bool(int(e['obstacle']) and i<int(e['obstacle_clear_step']));fault=[int(sched[i][s+'_mode'])!=0 for s in SENSORS];assert x['fault_modes']==[int(sched[i][s+'_mode']) for s in SENSORS];assert set(x['injected_faults'])=={s for j,s in enumerate(SENSORS) if fault[j]};faults.append(fault);r=x['response'];assert len(r['quarantined'])==3 and not any(f and not q for f,q in zip(r['observed_faults'],r['quarantined']));assert all(x['control'][k]>=0 for k in ['throttle','brake'])
  normal+=r['mode']=='normal';fallback+=r['mode']=='fallback';hazard+=x['actual_command_mode']=='hazard_stop';restriction+=r['mode']!='normal';injected+=sum(fault)
  unsafe+=sum(f and not q for f,q in zip(fault,r['quarantined']));withheld+=sum(not fault[j] and SENSORS[j] not in x['natural_missing'] and r['quarantined'][j] for j in range(3))
  if x['actual_command_mode'] in ('fallback','collision_stop','goal_stop','hazard_stop'):assert x['control']['brake']==1. and x['control']['throttle']==0.
 for i,x in enumerate(rows[:-20]):
  for j,r in enumerate(x['response']['restored']):
   if r:restored+=1;prem+=int(faults[i][j] or any(faults[k][j] and not faults[k-1][j] for k in range(i+1,i+21)))
 return dict(trial_id=e['trial_id'],scenario_id=e['scenario_id'],phase=e['phase'],seed=int(e['seed']),map=e['map'],weather=e['weather'],fault_family=e['fault_family'],obstacle=int(e['obstacle']),policy=e['policy'],route_hash=rh,route_progress=report['route_progress'],route_completed=int(report['route_completed']),collision_incident=int(report['collision_incident']),collision_free_completion=int(report['collision_free_completion']),normal_frames=normal,fallback_frames=fallback,restricted_frames=restriction,hazard_stop_frames=hazard,unsafe_injected_sensor_frames=unsafe,nominal_available_withheld_frames=withheld,injected_sensor_frames=injected,premature_restorations=prem,evaluable_restorations=restored,roundtrip_p95_ms=report['p95_roundtrip_latency_ms'],mean_roundtrip_ms=report['mean_roundtrip_latency_ms'],control_steps=N,trace_sha256=sha(trace),results_sha256=sha(folder/'results.json'))

def main():
 p=argparse.ArgumentParser();p.add_argument('--phase',choices=['pilot','final'],required=True);p.add_argument('--max-new-trials',type=int,default=None);a=p.parse_args();assert a.max_new_trials is None or a.max_new_trials>0
 assert os.environ.get('WIN_HOST'), 'Set WIN_HOST for CARLA';assert Path(os.environ.get('V6_RESEARCH_PYTHON','missing')).is_file(),'Set V6_RESEARCH_PYTHON'
 prot=verify_frozen();OUT.mkdir(parents=True,exist_ok=True);lock=(OUT/'.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 if a.phase=='final':
  pilot=json.loads((OUT/'pilot_verification.json').read_text());assert pilot['technical_complete'] and pilot['completed']==6
 with (PRO/'trial_manifest.csv').open() as f:trials=[r for r in csv.DictReader(f) if r['phase']==a.phase]
 assert len(trials)==(6 if a.phase=='pilot' else 288)
 results=[];new=0
 def progress():
  file=OUT/(a.phase+'_summary.csv')
  if results:
   q=file.with_suffix('.tmp');with_file=q.open('w',newline='');w=csv.DictWriter(with_file,fieldnames=list(results[0]));w.writeheader();w.writerows(results);with_file.close();q.replace(file)
  atomic(OUT/(a.phase+'_verification.json'),dict(phase=a.phase,completed=len(results),planned=len(trials),technical_complete=len(results)==len(trials),independent_outcomes_measured=len(results),original_dynamic_simplex_tested=False,superiority_not_automatically_claimed=True))
 for e in trials:
  folder=OUT/e['trial_id']
  if folder.exists():
   try:r=verify_trial(e)
   except Exception as ex:
    target=OUT/'_technical_incomplete'/(e['trial_id']+'_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'));target.parent.mkdir(exist_ok=True);folder.rename(target);atomic(target/'technical_failure.json',dict(reason=str(ex)))
   else:results.append(r);progress();print('[RESUME]',e['trial_id'],flush=True);continue
  if a.max_new_trials is not None and new>=a.max_new_trials:break
  verify_frozen();env=os.environ.copy();env.update(PAIR_ID=e['trial_id'],PAIR_MAP=e['map'],PAIR_WEATHER=e['weather'],PAIR_SEED=e['seed'],PAIR_POLICY=e['policy']);print('[RUN]',e['trial_id'],flush=True)
  try:subprocess.run([sys.executable,'-u','Scripts/v6_live/vehicle_episode.py'],check=True,cwd=str(ROOT),env=env);r=verify_trial(e)
  except Exception as ex:
   # Do not discard a failed or adverse outcome. Stop; preserve partial evidence for diagnosis.
   atomic(OUT/'last_technical_failure.json',dict(trial_id=e['trial_id'],reason=repr(ex)));progress();raise
  results.append(r);new+=1;progress();print('[PASS]',len(results),'/',len(trials),flush=True)
 progress()
if __name__=='__main__':main()
