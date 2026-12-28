"""Freeze the inspection task independently from the models and the earlier bounds."""
from common import *
from certified_lock import OLD,NEW,INDEX
from journal_lock import sha,bind
import sys
AUDIT=Path('results/audit/inspection')
PLAN=read_json('code/inspection_plan.json')
METHODS=PLAN['comparators']
def sources():
    for ext,base in [('original',OLD),('acquisition',NEW)]:
        for s in SEEDS:yield ext,s,base/str(s)
def design(create=False):
    path=AUDIT/'design.json'
    if not path.exists():
        assert not list(AUDIT.glob('*.npz'))
        AUDIT.mkdir(exist_ok=True,parents=True)
    paths=[INDEX,'code/inspection_plan.json','code/inspection_lock.py','code/common.py','code/predictions.py',
           'code/paths.cpp','code/metrics.py','data/index/manifest.json','results/audit/certified/validated.json']
    for _,_,root in sources():
        paths.extend(root/k for k in ['complete.json','images.csv.gz','masks.zst','mask_index.csv.gz','routes.npz'])
    return bind(path,paths,'Minimum inspection regions, post-primary design',create)
def seal(create=False):
    design()
    path=AUDIT/'seal.json'
    if not path.exists():assert not list(AUDIT.glob('*.npz'))
    files=[AUDIT/'design.json']+['code/inspection'+ext for ext in ['.py','.cpp','_build.py','_eval.py','_stats.py']]
    return bind(path,files,'Minimum inspection regions, implementation',create)
if __name__=='__main__':
    for k in sys.argv[1:]:print(k,{'design':design,'seal':seal}[k](True))
