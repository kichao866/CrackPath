"""Finite matched-FP matrix for the ten distinct comparison nets plus SwinIR.
Use --wait for pending base evaluations, or run after the base matrix."""
from common import *
import sys,argparse
from fp_extension import bank,target,source
def queue(gpu,wait):
    sequence=[(k,s) for k in bank(42) if k!='extras' for s in (3407,42,2026)]
    assert len(sequence)==33
    while True:
        todo=[(k,s) for k,s in sequence if not (target(k,s)/'complete.json').is_file()]
        if not todo:break
        ready=[(k,s) for k,s in todo if (source(k,s)/'complete.json').is_file()]
        mem=int(subprocess.check_output(['nvidia-smi','--id='+str(gpu),'--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())
        ok=[(k,s) for k,s in ready if mem>=(12600 if k in ('geo','facs') else 8500)]
        if not ready and not wait:raise RuntimeError('Missing original experiment for '+str(todo))
        if not ok or shutil.disk_usage('.').free<11.0*2**30:
            time.sleep(30);continue
        k,s=ok[0]
        print('matched_fp',k,s,'remaining',len(todo),time.strftime('%FT%TZ',time.gmtime()),flush=True)
        cmd=[sys.executable,'-u','code/fp_extension.py',k,str(s)]
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),CP_PROTOCOL='2')
        env.pop('CP_LIMIT',None)
        subprocess.run(cmd,check=True,env=env)
        assert (target(k,s)/'complete.json').exists()
    print('all matched baselines complete',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('gpu',type=int);p.add_argument('--wait',action='store_true')
    a=p.parse_args();queue(a.gpu,a.wait)
