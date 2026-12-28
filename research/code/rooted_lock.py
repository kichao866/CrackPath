"""Prediction-only variant following the nearest ceiling resolution."""
from nearest_lock import HERE,series,INDEX,sha,bind,Path
import sys
DIR=HERE/'rooted'
def plan(new=False):
    if new:DIR.mkdir(exist_ok=True)
    if not (DIR/'plan.json').exists():assert not list(DIR.glob('*.npz'))
    paths=['code/'+n for n in ['rooted_plan.json','rooted_lock.py','paths.cpp','metrics.py','predictions.py','common.py','negative_verify.py','inspection.py','nearest_stats.py']]
    paths+=[HERE/v for v in ['design.json','inventory.json','verified.json','resolution.json']]
    paths+=['data/index/manifest.json',INDEX,'results/stats/nearest_resolution.csv']
    return bind(DIR/'plan.json',paths,'Prediction-only search after exact nearest ceilings',new)
def freeze(new=False):
    plan()
    if not (DIR/'freeze.json').exists():assert not list(DIR.glob('*.npz'))
    return bind(DIR/'freeze.json',[DIR/'plan.json']+['code/rooted'+s+'.py' for s in ['','_unit','_run']],
                'Coverage-first search with fixed nearest labels',new)
if __name__=='__main__':
    for name in sys.argv[1:]:print(name,{'plan':plan,'freeze':freeze}[name](True))
