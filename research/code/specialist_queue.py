"""Run a finite list of additional transfers, e.g. python code/specialist_queue.py 0 geo:42 facs:42."""
from common import *
from specialist_lock import PLAN,BASE,DEST,MODELS,design,program,lock
from journal_queue import exercise
import argparse,sys
def run(gpu,targets):
    design();program()
    jobs=[(k,s) for k in MODELS for s in SEEDS]
    if targets:
        jobs=[(x,int(s)) for x,s in [v.split(':') for v in targets]]
    assert len(jobs)==len(set(jobs))
    for model,s in jobs:
        assert model in MODELS and s in SEEDS
        assert (BASE/model/str(s)/'complete.json').exists(),(model,s)
        stamp=lock(model,s,True)
        meta=DEST/model/str(s)/'complete.json'
        if not meta.exists():
            # Trial peaks under 1.8 GiB at these exact batch sizes.
            exercise(gpu,'specialist_eval',model,s,'--workers',5,mib=6100)
        q=read_json(meta)
        assert q['seal']==stamp and q['images']==6327
        print('verified',model,s,q['initial_pixels_changed'],flush=True)
    print('finished',jobs,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('gpu',type=int,choices=[0,1]);p.add_argument('targets',nargs='*')
    a=p.parse_args();run(a.gpu,a.targets)
