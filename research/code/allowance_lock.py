"""Finite per-frame referral limits. Immutable inputs from the prior inspection comparison."""
from common import *
from journal_lock import bind,sha
from inspection_lock import sources,seal as original,INDEX
import sys
AUD=Path('results/audit/allowance')
RAW=Path('results/allowance')
PRIOR=Path('results/audit/inspection')
PLAN=read_json('code/allowance_plan.json')
MODELS=PLAN['proposals'];CAPS=PLAN['caps']
assert PLAN['seeds']==list(SEEDS)
NAMES=['bicubic']+[m+'_'+str(k) for m in MODELS for k in CAPS]
def read_records(area):
    rows=read_json(INDEX) if area=='acquisition' else select(['val','dev','test','external'])
    assert len(rows)==(852 if area=='acquisition' else 6327)
    return rows
def codes(x):return [Path('code')/q for q in x.split()]
def design(new=False):
    p=AUD/'design.json'
    if not p.is_file():
        assert new and not list(RAW.glob('*/*/complete.json'))
        AUD.mkdir(exist_ok=True,parents=True)
    original()
    parts=[PRIOR/'seal.json',PRIOR/'validated.json',PRIOR/'workload.json',INDEX,Path('data/index/manifest.json')]
    for area,s,folder in sources():
        parts.extend(folder/k for k in ['complete.json','masks.zst','mask_index.csv.gz','images.csv.gz'])
        parts+=[PRIOR/(area+'_'+str(s)+'.npz')]
    parts.extend(codes('allowance_lock.py allowance_plan.json inspection.py inspection.cpp inspection_verify.py predictions.py raw.py common.py metrics.py paths.cpp'))
    return bind(p,parts,'Per-frame referral limits after workload comparisons',new)
def seal(new=False):
    design()
    p=AUD/'seal.json'
    if not p.is_file():assert new and not list(RAW.glob('*/*/complete.json'))
    return bind(p,[AUD/'design.json',AUD/'tests.json',*codes('allowance.py allowance.cpp allowance_build.py allowance_test.py allowance_eval.py allowance_stats.py allowance_check.py allowance_verify.py allowance_recompute.py audit_results.py recompute.py')],'Per-frame algorithm and numerical analysis',new)
if __name__=='__main__':
    for k in sys.argv[1:]:print(k,dict(design=design,seal=seal)[k](True))
