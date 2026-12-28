"""Run fixed acquisition comparisons serially on a chosen visible card."""
from common import *
from journal_queue import exercise
from capture_lock import seal
import argparse
def run(gpu,parts,seeds):
    for task in parts:
        if task=='trial':
            exercise(gpu,'capture_eval',42,'--trial',mib=12700)
            exercise(gpu,'capture_large',42,'--trial',mib=5800)
        elif task in ['standard','whole']:
            seal()
            for s in seeds:
                if task=='standard':exercise(gpu,'capture_eval',s,mib=12700)
                else:exercise(gpu,'capture_large',s,mib=6100)
        elif task=='stats':
            exercise(gpu,'capture_stats')
            exercise(gpu,'capture_verify')
        else:raise ValueError(task)
    print('acquisition tasks complete',parts,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('gpu',type=int,choices=[0,1]);p.add_argument('parts',nargs='*')
    p.add_argument('--seeds',type=int,nargs='+',default=list(SEEDS),choices=SEEDS)
    a=p.parse_args()
    run(a.gpu,a.parts or ['standard','whole','stats'],a.seeds)
