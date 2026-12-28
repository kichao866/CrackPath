"""Matched mathematical morphology controls, after the first envelope result."""
from common import *
from certified_lock import AUD as PREVIOUS,OLD as PRIOR,NEW as SECOND,MAIN,ACQ,INDEX,sha,bind
import sys
AUD=Path('results/audit/closure')
OLD=PRIOR/'closing'
NEW=ACQ/'closing'
METHODS=tuple(read_json('code/closure_plan.json')['methods'])
def bind_stage(name,files,create):
    target=AUD/(name+'.json')
    if not target.exists():
        assert not list(ACQ.glob('*/complete.json')) and not list(OLD.glob('*/complete.json'))
    if create:AUD.mkdir(exist_ok=True,parents=True)
    return bind(target,files,'Matched morphological control '+name,create)
def plan(create=False):
    files=[INDEX,PREVIOUS/'seal.json',PREVIOUS/'envelope_seal.json']
    files+=[Path('code')/k for k in ('closure_plan.json','closure_lock.py','certified_lock.py','coherent_raster.py',
        'paths.cpp','metrics.py','certified_check.py','envelope.py','predictions.py','raw.py','analysis_tables.py')]
    for s in SEEDS:files.extend([PRIOR/str(s)/k for k in ['masks.zst','complete.json']]+[PREVIOUS/f'original_{s}.csv.gz'])
    return bind_stage('plan',files,create)
def seal(create=False):
    plan()
    return bind_stage('seal',[AUD/'plan.json','code/closure_score.py','code/closure_stats.py'],create)
if __name__=='__main__':
    for k in sys.argv[1:]:print(k,dict(plan=plan,seal=seal)[k](True))
