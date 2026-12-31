"""Check provenance and file availability; never execute externally obtained checkpoints."""
import argparse,hashlib,json,subprocess
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--repo',type=Path,required=True);p.add_argument('--lbc',type=Path);p.add_argument('--vae',type=Path);a=p.parse_args()
try:commit=subprocess.check_output(['git','-C',str(a.repo),'rev-parse','HEAD'],text=True).strip()
except Exception:commit=None
def info(f):
 if f is None or not f.is_file():return {'available':False}
 h=hashlib.sha256()
 with f.open('rb') as z:
  for x in iter(lambda:z.read(1024*1024),b''):h.update(x)
 return {'available':True,'path':str(f),'bytes':f.stat().st_size,'sha256':h.hexdigest(),'provenance_verified':False,'compatibility_verified':False}
r={'official_repo':'https://github.com/BaitingLuo/Dynamic_Simplex','expected_commit':'cd94fa4aa2cdfe4bf7fa1d67924e4291c4bf4cfb','local_commit':commit,'lbc':info(a.lbc),'vae':info(a.vae),'reproduction_established':False,'next':'Obtain checkpoints from author or authorized original source; verify author-provided hashes and compatibility in an isolated environment, then run matched scenarios. File presence alone is not reproduction.'}
print(json.dumps(r,indent=2))
