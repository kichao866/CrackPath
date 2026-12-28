"""Finite steps with free-space and free-VRAM checks before each launch."""
from cross_lock import *
from journal_queue import exercise
import argparse
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('gpu',type=int,choices=[0,1])
    p.add_argument('step',choices=['smoke','source','examples','try','train','evaluate'])
    p.add_argument('--seeds',nargs='+',type=int,choices=SEEDS,default=list(SEEDS))
    p.add_argument('--jobs',nargs='+',choices=[f'{s}-{f}' for s,f in product(SEEDS,FOLDS)])
    p.add_argument('--arms',nargs='+',choices=ARMS,default=ARMS)
    p.add_argument('--modes',nargs='+',choices=MODES_X,default=MODES_X)
    opt=p.parse_args()
    gpu,step=opt.gpu,opt.step
    if step=='smoke':
        exercise(gpu,'cross_base',42,0,'--trial',mib=6300)
    if step=='source':
        base()
        for job in opt.jobs or [f'{s}-{f}' for s,f in product(opt.seeds,FOLDS)]:
            s,f=map(int,job.split('-'))
            if not (seg(f,s)/'done.json').is_file():exercise(gpu,'cross_base',s,f,mib=6300)
    elif step=='examples':
        labels()
        for s in opt.seeds:exercise(gpu,'cross_labels',s,mib=5100)
    elif step=='try':
        s=opt.seeds[0]
        exercise(gpu,'cross_labels',s,'--trial',mib=5100)
        for k in opt.modes:exercise(gpu,'cross_fit',s,'held',k,'--trial',mib=4100)
    elif step=='train':
        fit()
        for s in opt.seeds:
            for a in (opt.arms[::-1] if s==3407 else opt.arms):
                for m in (opt.modes[::-1] if s==2026 else opt.modes):
                    if not (head(s,a,m)/'done.json').is_file():exercise(gpu,'cross_fit',s,a,m,mib=4100)
    elif step=='evaluate':
        seal()
        for s in opt.seeds:
            if any(not (target(s,x)/'complete.json').is_file() for x in [False,True]):
                exercise(gpu,'cross_eval',s,mib=5300)
    print('cross',step,'completed',opt)
if __name__=='__main__':main()
