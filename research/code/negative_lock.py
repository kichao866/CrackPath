"""Record a geometric corollary separately from experimental models and decision rules."""
from journal_lock import bind,sha
from common import *
import sys
DIR=Path('results/audit/negative')
PLAN=DIR/'design.json'
def plan(create=False):
    if not PLAN.exists():
        assert not list(Path('results/acquisition').glob('*/complete.json'))
        assert not list(Path('results/optical').glob('*/complete.json'))
        DIR.mkdir(parents=True,exist_ok=True)
    return bind(PLAN,['code/negative_plan.json','code/negative_lock.py','code/envelope.py','code/coherent_raster.py',
         'code/paths.cpp','code/metrics.py','results/audit/certified/envelope_seal.json','results/audit/closure/projection_patch.json',
         'results/audit/capture_index.json','data/index/manifest.json'],'Necessary bound for arbitrary potential negative pairs',create)
def freeze(create=False):
    plan()
    return bind(DIR/'implementation.json',[PLAN]+['code/'+s for s in ['negative.cpp','negative_build.py',
        'negative.py','negative_stats.py','negative_verify.py']],'Implementation of an analytic bound',create)
if __name__=='__main__':
    for key in sys.argv[1:]:print(key,{'plan':plan,'freeze':freeze}[key](True))
