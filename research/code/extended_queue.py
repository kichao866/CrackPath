"""Bounded extra calibration program. Run after each specified source folder has completed."""
from common import *
import sys
def run(gpu,groups):
    assert groups and all(k in ['guard','multi','native','complement'] for k in groups)
    for k in groups:
        for s in (3407,42,2026):
            where=Path('results/extended_fp')/k/str(s)/'complete.json'
            if where.exists():continue
            for job in (['prepare','score'] if k!='guard' else ['score']):
                need_cuda=job=='prepare'
                while True:
                    free=int(subprocess.check_output(['nvidia-smi','--id='+str(gpu),'--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True))
                    if (not need_cuda or free>=8200) and shutil.disk_usage(ROOT).free>=12*2**30:break
                    time.sleep(20)
                print(time.strftime('%FT%TZ',time.gmtime()),k,s,job,round(space(11),2),flush=True)
                env=dict(os.environ,CP_PROTOCOL='2',CP_LIMIT='.175',CUDA_VISIBLE_DEVICES=str(gpu) if need_cuda else '')
                subprocess.run([sys.executable,'-u','code/extended_fp.py',job,k,str(s)],env=env,check=True)
            assert where.exists()
    print('controls complete',groups,flush=True)
if __name__=='__main__':run(int(sys.argv[1]),sys.argv[2:] or ['guard','multi','native','complement'])
