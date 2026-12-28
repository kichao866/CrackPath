"""Finite execution of one matched-restorer trial, with admission checks on a shared GPU."""
from common import *
from journal_lock import lock_program,lock_weights,BASE,folder,ARMS,RAW
from runtime_suite import counters
import sys,argparse
def exercise(gpu,command,*args,mib=0):
    v=None
    if mib:
        while True:
            v=counters(gpu)
            if v['free_mib']>=mib and shutil.disk_usage(ROOT).free>=11.5*2**30:break
            time.sleep(15)
    space(11)
    child=dict(os.environ,CP_PROTOCOL='2',CUDA_VISIBLE_DEVICES=str(gpu) if mib else '')
    child.pop('CP_LIMIT',None)
    print('start',time.strftime('%T'),command,*args,'free',int(v['free_mib']) if mib else 'cpu',flush=True)
    subprocess.run([sys.executable,'-u','code/'+command+'.py',*map(str,args)],env=child,check=True)
    print('finish',time.strftime('%T'),command,*args,flush=True)
def run(gpu,steps,seeds):
    for step in steps:
        if step=='trial':
            for arm in ARMS:exercise(gpu,'journal_fit',arm,42,'--trial',mib=6800)
        elif step=='train':
            lock_program('joint')
            for seed in seeds:
                # Reverse arm order in the middle seed.
                for arm in (ARMS[::-1] if seed==3407 else ARMS):
                    if not (folder(arm,seed)/'done.json').exists():exercise(gpu,'journal_fit',arm,seed,mib=7300)
        elif step=='seal':
            print('sealed',lock_weights(True),flush=True)
        elif step=='evaluate':
            lock_weights()
            for seed in seeds:
                if not (RAW/str(seed)/'complete.json').exists():exercise(gpu,'journal_eval',seed,mib=6000)
        elif step=='statistics':
            exercise(gpu,'journal_stats')
            exercise(gpu,'component_audit','joint')
            exercise(gpu,'component_stats','joint')
            exercise(gpu,'journal_verify')
        else:raise ValueError(step)
    print('done',steps,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('gpu',type=int,choices=[0,1])
    p.add_argument('steps',nargs='*')
    p.add_argument('--seeds',nargs='+',type=int,choices=SEEDS,default=list(SEEDS))
    a=p.parse_args()
    run(a.gpu,a.steps or ['train','seal','evaluate','statistics'],a.seeds)
