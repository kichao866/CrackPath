"""Finite dependency runner for the paired branch study. Reuses all primary models without writing them."""
from common import *
from pathlib import Path
import sys,fcntl,argparse
ROOT_DIR=Path('runs/branchstudy')
SEQUENCE=(3407,42,2026)
def wait_for(markers,strict):
    while not all(Path(f).exists() for f in markers):
        if strict:raise FileNotFoundError([str(f) for f in markers if not Path(f).exists()])
        time.sleep(30)
def run(gpu,wait,only_data=False):
    def step(script,*args,mem=0):
        while mem:
            free=int(subprocess.check_output(['nvidia-smi','--id='+str(gpu),'--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True))
            if free>=mem and shutil.disk_usage('.').free>12*2**30:break
            time.sleep(40)
        space(10.)
        cmd=[sys.executable,'-u','code/branch_'+script+'.py',*map(str,args)]
        print(time.strftime('%F %T'),'start',' '.join(cmd[2:]),flush=True)
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),CP_PROTOCOL='2')
        subprocess.run(cmd,env=env,check=True)
    step('data','fix')
    for s in SEQUENCE:
        wait_for([f'runs/finetune/{s}/done.json'],not wait)
        data=ROOT_DIR/str(s)/'pairs/done.json'
        if not data.exists():
            step('data','fit',s,mem=9000)
            step('data','supervise',s)
        if only_data:continue
        wait_for([f'runs/crackpath2/{n}/{name}/done.json' for n in SEQUENCE for name in ['no_I','no_state','matched','plain','no_graph']],not wait)
        step('fit',s,mem=8500)
        step('score','dev',s)
    if only_data:return
    step('score','seal')
    for s in SEQUENCE:
        wait_for([f'results/segmentation/finetune/{s}/complete.json',f'results/main/segformer_x4_plain_real/{s}/complete.json'],not wait)
        if not Path(f'results/branch_evaluation/{s}/complete.json').exists():
            step('data','test',s,mem=9000)
            step('score','test',s)
        info=read_json(f'results/branch_evaluation/{s}/complete.json')
        assert info['images']==5801 and info['ft_checked']==5801
        assert info['ft_changed_pixels']==0,info
        # Only remove this additive study's generated, reconstructable feature frames.
        cache=(ROOT/'cache'/'branchstudy'/str(s)).resolve()
        assert cache==ROOT/'cache'/'branchstudy'/str(s)
        for r in select():
            file=cache/(r['id']+'.zst')
            assert file.resolve().parent==cache
            if file.exists():file.unlink()
    step('stats')
    print('branch study finished',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('gpu',type=int);p.add_argument('--wait',action='store_true');p.add_argument('--only-data',action='store_true')
    a=p.parse_args()
    with Path('tmp/branchstudy.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(a.gpu,a.wait,a.only_data)
