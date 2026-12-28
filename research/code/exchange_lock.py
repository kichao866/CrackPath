"""Locks independent of the previous test and acquisition definitions."""
from common import *
from journal_lock import bind,sha,MAIN
import sys
AUD=Path('results/audit/exchange')
DESIGN=AUD/'design.json'
SEAL=AUD/'algorithm.json'
LATER=AUD/'extra.json'
ORIGINAL=Path('results/exchange')
EXTRA=Path('results/acquisition/exchange')
CFG=read_json('code/exchange_plan.json')
NAMES=list(CFG['methods'])
def design(create=False):
    items=['code/exchange_plan.json','code/exchange_lock.py','results/audit/frontier/checks.json','runs/crackpath2/release.json',
        'results/audit/capture_design.json','code/crackpath.py','code/policy.py','code/operations.py','code/paths.cpp','code/metrics.py','code/journal_lock.py']
    for seed in SEEDS:
        items+=[MAIN/str(seed)/'complete.json',f'runs/crackpath2/{seed}/full/joint.pt',f'runs/segformer/{seed}/best.pt']
    if create:AUD.mkdir(exist_ok=True,parents=True)
    return bind(DESIGN,items,'Paired count prediction and preservation of foreground relations',create)
def seal(create=False):
    design()
    return bind(SEAL,[DESIGN]+[Path('code')/f for f in ('exchange.py','exchange.cpp','exchange_build.py','exchange_eval.py','exchange_test.py',
        'exchange_stats.py','exchange_verify.py','raw.py','paired.py','capture_eval.py','learn.py','examples.py')],'Executable choice and scoring',create)
def later(create=False):
    seal()
    return bind(LATER,[SEAL,'results/audit/capture_index.json','results/audit/capture_seal.json','results/audit/capture_screen.json'],
        'Separate new-collection application before additional scoring',create)
if __name__=='__main__':
    print(dict(design=design,seal=seal,later=later)[sys.argv[1]](True))
