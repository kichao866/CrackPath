"""Per-GPU continuation, avoiding overlap with the long development jobs."""
from common import *
import sys
def go(g):
    assert g in (0,1)
    os.environ.update(CP_PROTOCOL='2',CUDA_VISIBLE_DEVICES=str(g))
    if g==1:
        waitfor=[Path('runs/crackpath/2026/full/done.json')]
        cases=['no_state','no_I','matched']
    else:
        waitfor=[Path('runs/crackpath2/2026/full/done.json')]
        cases=['no_graph','plain']
    for seed in (3407,42,2026):
        for v in cases:
            done=Path(f'runs/crackpath2/{seed}/{v}/done.json')
            if done.exists():continue
            prerequisites=[*waitfor,Path(f'runs/crackpath2/{seed}/full/done.json')]
            while not all(f.is_file() for f in prerequisites):time.sleep(20)
            while int(subprocess.check_output(['nvidia-smi',f'--id={g}','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True))<4800:time.sleep(20)
            space(10)
            record('logs/schedule.jsonl',job='train_p2',gpu=g,variant=v,seed=seed)
            with open(f'logs/refine_{seed}_{v}.log','a') as stream:
                subprocess.run([sys.executable,'-u','code/learn.py',str(seed),'--variants',v],stdout=stream,stderr=subprocess.STDOUT,check=True)
            assert done.exists()
            print('complete',seed,v,flush=True)
if __name__=='__main__':go(int(sys.argv[1]))
