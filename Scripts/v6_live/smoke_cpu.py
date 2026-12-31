"""Technical CPU smoke test, not a CARLA run or performance evaluation."""
import argparse,json,os,sys
from pathlib import Path
import numpy as np
from faults import FAMILIES,generate,corrupt,range_distance,hazard_stop
from worker import Worker
from prepare_protocol import POLICIES
from run_trials import verify_frozen

def main():
 p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=Path('Results/v6_live/cpu_smoke.json'));a=p.parse_args();verify_frozen()
 for family in FAMILIES:
  m,s=generate(family,9500201);mm,ss=generate(family,9500201);np.testing.assert_array_equal(m,mm);np.testing.assert_array_equal(s,ss);assert m.shape==(600,3) and not m[:60].any()
 points=np.array([[5,0,0,1],[50,3,0,1],[5,0,-2.5,1]],np.float32);assert range_distance('lidar',points)==5
 raw={'received':1,'raw_bytes':48,'quality':3,'finite':True,'forward_distance_m':5.};assert corrupt('lidar',raw,points,1,1,0)['received']==0;assert corrupt('lidar',raw,points,2,.6,1)['raw_bytes']==16
 assert hazard_stop({'camera':{},'lidar':raw,'radar':{'received':0,'finite':False}},[False,False,True],5.0)
 rows=[]
 for name in POLICIES:
  w=Worker(name);count=0;restored=0
  for i in range(180):
   sensors={'camera':dict(received=1,raw_bytes=480000,quality=50,finite=True),'lidar':dict(received=1,raw_bytes=41600,quality=2600,finite=True),'radar':dict(received=1,raw_bytes=960,quality=60,finite=True)}
   if 70<=i<88 or 105<=i<125:sensors['camera']=dict(received=0,raw_bytes=0,quality=None,finite=False)
   if 75<=i<100:sensors['lidar']=dict(received=0,raw_bytes=0,quality=None,finite=False)
   if 140<=i<155:sensors['radar']=dict(received=0,raw_bytes=0,quality=None,finite=False)
   d=w.decision(dict(step=i,speed_kmh=13.,sensors=sensors));assert d['step']==i and not any(f and not q for f,q in zip(d['observed_faults'],d['quarantined']));restored+=sum(d['restored']);count+=1
  rows.append(dict(policy=name,observations=count,restoration_events=restored,observable_fault_override=True));print('PASS:',name,flush=True)
 a.out.write_text(json.dumps(dict(scope='CPU technical smoke only, no live simulator trials',all_policies_passed=True,policies=rows,deterministic_fault_schedule=True,range_heuristic_tests=True,protocol_integrity=True),indent=2));print('CPU SMOKE PASSED')
if __name__=='__main__':main()
