"""Finite training/evaluation launches, limited by free VRAM and SSD headroom."""
from integral_lock import *
from journal_queue import exercise
import argparse
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('gpu',type=int,choices=[0,1])
    p.add_argument('action',choices=['trial','train','evaluate'])
    p.add_argument('--seeds',nargs='+',type=int,choices=SEEDS,default=list(SEEDS))
    p.add_argument('--arms',nargs='+',choices=TUNE,default=TUNE)
    a=p.parse_args()
    if a.action=='trial':
        for k in a.arms:
            exercise(a.gpu,'integral_fit',k,a.seeds[0],'--trial',mib=6900)
    elif a.action=='train':
        fit()
        for s in a.seeds:
            for k in (a.arms[::-1] if s==3407 else a.arms):
                if not (trained(s,k)/'done.json').exists():exercise(a.gpu,'integral_fit',k,s,mib=6900)
    else:
        seal()
        for s in a.seeds:
            if any(not (target(s,e)/'complete.json').exists() for e in (False,True)):
                exercise(a.gpu,'integral_eval',s,mib=6300)
    print('integral',a.action,'completed',a.seeds,a.arms)
if __name__=='__main__':main()
