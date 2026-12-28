"""Serial bounded runner. GPU feature creation and CPU scoring have separate lifetimes."""
from common import *
from grid_eval import ORDER,location,lock
import sys,fcntl
def launch(gpu,opt,r,d,s):
    while True:
        free=int(subprocess.check_output(['nvidia-smi','--id='+str(gpu),'--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True))
        if (opt=='eval' or free>=(8500 if r==8 else 9300)) and shutil.disk_usage(ROOT).free>(11.0 if opt=='eval' else 13)*2**30:break
        time.sleep(30)
    print(time.strftime('%FT%TZ',time.gmtime()),gpu,opt,r,d,s,round(space(11.),2),flush=True)
    env=dict(os.environ,CP_PROTOCOL='2',CP_LIMIT='.20',CUDA_VISIBLE_DEVICES=str(gpu) if opt=='pairs' else '')
    subprocess.run([sys.executable,'-u','code/grid_eval.py',opt,str(r),d,str(s)],env=env,check=True)
def run(gpu,scales):
    tag=lock()
    for d in MODES[1:]:
        for r in scales:
            assert r in (2,8)
            for s in ORDER:
                dest=location(r,d,s)/'complete.json'
                if dest.is_file():
                    assert read_json(dest)['grid_lock']==tag
                    continue
                with Path('tmp',f'grid_{r}_{d}_{s}.lock').open('w') as f:
                    try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    except BlockingIOError:continue
                    if dest.is_file():continue
                    launch(gpu,'pairs',r,d,s)
                    launch(gpu,'eval',r,d,s)
                    assert read_json(dest)['grid_lock']==tag
    print('grid completed',scales,flush=True)
if __name__=='__main__':run(int(sys.argv[1]),[int(k) for k in sys.argv[2:]] or [2,8])
