"""Freeze new matched scenario and artifact manifest before any CARLA trials."""
import argparse,csv,hashlib,itertools,json,random
from pathlib import Path
import numpy as np
from faults import generate,FAMILIES,SENSORS,N
POLICIES=('fixed_rule','short_history_predictive','proposed_v3','proposed_v4','v5_threshold_ref','v6_sensor_specific')
MAPS=('Town01','Town02','Town03','Town04','Town05');WEATHERS=('ClearNoon','CloudyNoon','WetNoon','HardRainNoon','WetCloudySunset','HardRainSunset')
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def route_hash(p):return hashlib.sha256(json.dumps(json.loads(p.read_text()),sort_keys=True).encode()).hexdigest()
def write_csv(p,rows):
 with p.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main():
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path.cwd());a=p.parse_args();root=a.root.resolve();out=root/'Results/v6_live/protocol';out.mkdir(parents=True,exist_ok=False);(out/'schedules').mkdir()
 prior_hashes=set();prior_seeds=set()
 for f in (root/'Results').rglob('*.csv'):
  if 'v6_live' in f.parts or 'manifest' not in f.name:continue
  try:
   with f.open() as z:
    for row in csv.DictReader(z):
     if row.get('seed'):prior_seeds.add(int(float(row['seed'])))
  except (ValueError,OSError):pass
 for f in (root/'Results').rglob('*.json'):
  if 'v6_live' in f.parts:continue
  if f.name=='route.json' or f.parent.name=='_routes':
   try:prior_hashes.add(route_hash(f))
   except (ValueError,OSError):pass
 (out/'prior_route_hashes.json').write_text(json.dumps(sorted(prior_hashes),indent=2));seeds=list(range(9501,9549));assert not set(seeds+[9590])&prior_seeds
 rng=np.random.default_rng(66192);parents=[];trials=[]
 def add(seed,fam,phase,map_,weather,obstacle):
  scenario=f'v6live_{phase}_{map_}_{seed}';fault_seed=950000+seed;m,s=generate(fam,fault_seed);sched=out/'schedules'/f'{scenario}.csv'
  rows=[]
  for i in range(N):
   row={'step':i}
   for j,n in enumerate(SENSORS):row[n+'_mode']=int(m[i,j]);row[n+'_severity']=f'{s[i,j]:.17g}'
   rows.append(row)
  write_csv(sched,rows);entry=dict(scenario_id=scenario,phase=phase,map=map_,weather=weather,seed=seed,fault_seed=fault_seed,fault_family=fam,fault_schedule_path=str(sched.relative_to(root)),fault_schedule_sha256=digest(sched),obstacle=int(obstacle),obstacle_clear_step=300,control_steps=N)
  parents.append(entry);order=list(POLICIES);random.Random(seed+900000).shuffle(order)
  trials.extend(dict(**entry,execution_order=i+1,policy=policy,trial_id=scenario+'_'+policy) for i,policy in enumerate(order))
 add(9590,'async_cascade','pilot','Town03','ClearNoon',True)
 blocks=[(fam,k) for fam in FAMILIES for k in range(8)];rng.shuffle(blocks)
 for i,(fam,k) in enumerate(blocks):add(seeds[i],fam,'final',MAPS[(i+2*k)%len(MAPS)],WEATHERS[(i+k)%len(WEATHERS)],k%2==0)
 write_csv(out/'parent_manifest.csv',parents);write_csv(out/'trial_manifest.csv',trials)
 assert len(trials)==294 and sum(r['phase']=='final' for r in trials)==288
 protected=[*list((root/'Scripts/v6_live').glob('*.py')),*list((root/'Configs/v6_live').glob('*.json')),root/'Models/v6_live/action108.joblib',root/'Configs/recovery_policy.json',root/'Configs/v3/frozen_recovery_policy.json',root/'Configs/v4/frozen_recovery_policy.json',root/'Datasets/processed/research_dataset/training_scaler.json',root/'Models/v4/selected_predictor.joblib',root/'Models/v4/calibration.json',root/'Models/v5/mixed_motion/v5_combined.joblib',root/'Models/v5/mixed_motion_calibration/v5_combined.json',root/'Models/proposed/history_aware_recurrence.joblib',root/'Models/baseline_prediction/gradient_boosting.joblib',root/json.loads((root/'Configs/v3/frozen_recovery_policy.json').read_text())['calibrator_path'],root/'Scripts/v5/streaming_hazard.py',root/'Scripts/v3/streaming_recurrence.py',root/'Scripts/v3/fallback_aware_supervisor.py',root/'Scripts/v3/risk_calibration.py',root/'Scripts/v4/recurrence_hazard_features.py',root/'Scripts/recurrence_memory.py',root/'Scripts/recovery_supervisor.py',*list(out.glob('*.csv')),*list((out/'schedules').glob('*.csv')),out/'prior_route_hashes.json']
 for f in protected:assert f.is_file(),f
 payload=dict(scope='new matched closed-loop simulated supervisory comparison; original Dynamic Simplex not included',pilot_trials=6,final_parents=48,final_trials=288,policies=POLICIES,technical_pilot_required=True,obstacle_parents=24,prior_route_exact_hashes=len(prior_hashes),prior_seed_disjoint=True,simulation_tick_seconds=.1,control_delay_steps=3,fault_horizon_steps=20,primary='paired route progress and collision incident rate, per-sensor premature restoration and unsafe trust, restriction/fallback and latency; independent uncertainty by scenario; superiority not declared automatically',statistical_note='use paired 5000 bootstrap draws and report uncertainty, compare with all references; agree safety non-inferiority margin and multiplicity treatment before observing final results; no noninferiority claim without approved margin',protected_hashes={str(z.relative_to(root)):digest(z) for z in protected},deployment_approved=False)
 (out/'frozen_protocol.json').write_text(json.dumps(payload,indent=2));print('FROZEN PROTOCOL:',len(parents),'parents,',len(trials),'trial entries. No simulator called.')
if __name__=='__main__':main()
