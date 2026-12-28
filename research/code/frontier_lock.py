"""Independent study of deterministic, label-informed opportunity bounds."""
from common import *
from journal_lock import bind,sha
import sys
AUD=Path('results/audit/frontier')
DESIGN=AUD/'plan.json'
SEAL=AUD/'seal.json'
EXH=Path('results/exhaustive')
OPS=Path('results/operations')
RAW=Path('results/main/segformer_x4_plain_real')
PLAN=read_json('code/frontier_plan.json')
def lock(create=False):
    items=['data/index/manifest.json','runs/crackpath2/release.json','results/audit/exhaustive.json']
    items+=[Path('code')/k for k in ('frontier_plan.json','frontier_lock.py','subset_paths.cpp','paths.cpp','metrics.py','exhaustive.py','common.py','analysis_tables.py','journal_lock.py','exhaustive_review.py','operation_review.py')]
    for seed in map(str,SEEDS):
        items+=[EXH/seed/f for f in ('decisions.csv.gz','utility.zst','utility_index.npz','images.csv.gz','paths.csv.gz')]
        items+=[OPS/seed/f for f in ('regions.zst','candidates.npz')]
        items+=[RAW/seed/'masks.zst']
    if create:AUD.mkdir(exist_ok=True,parents=True)
    return bind(DESIGN,items,'Exact subset feasibility relative to the initial mask',create)
def seal(create=False):
    lock()
    return bind(SEAL,[DESIGN]+[Path('code')/k for k in ['frontier_build.py','frontier_solve.cpp','frontier_eval.py','frontier_stats.py','frontier_read.py']],'Software for the exploration',create)
if __name__=='__main__':
    print(lock(True) if sys.argv[1]=='plan' else seal(True))
