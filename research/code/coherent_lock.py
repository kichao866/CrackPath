"""Internal sequencing of the component-specific route audit. Earlier masks are immutable."""
from common import *
from journal_lock import bind,sha,MAIN
from frontier_lock import AUD as ORIGINAL,OPS
import sys
AUD=Path('results/audit/coherent')
PLAN=read_json('code/coherent_plan.json')
METHODS=tuple(PLAN['methods'])
def design(create=False):
    f=AUD/'plan.json'
    items=['code/coherent_plan.json','code/coherent_lock.py','results/audit/frontier/checks.json',
           'results/audit/frontier/seal.json','results/audit/frontier/plan.json','code/frontier_plan.json',
           'code/analysis_tables.py','code/paths.cpp','code/metrics.py','code/subset_paths.cpp','code/operation_review.py',
           'code/frontier_solve.cpp','code/frontier_eval.py','code/frontier_stats.py','code/frontier_read.py',
           'data/index/manifest.json','runs/crackpath2/release.json']
    if not f.exists():assert not list(AUD.glob('*.npz'))
    for seed in map(str,SEEDS):
        items.extend(MAIN/seed/k for k in ['images.csv.gz','masks.zst','complete.json'])
        items.extend(OPS/seed/k for k in ['regions.zst','candidates.npz'])
        items.extend(ORIGINAL/(seed+k) for k in ['.npz','.csv.gz'])
    if create:AUD.mkdir(exist_ok=True,parents=True)
    return bind(f,items,'Retrospective sensitivity to reassignment of nearest anchors and component support',create)
def seal(create=False):
    design()
    f=AUD/'seal.json'
    if not f.exists():assert not list(AUD.glob('*.npz'))
    return bind(f,[AUD/'plan.json']+[Path('code')/('coherent'+k) for k in ('.cpp','_build.py','_raster.py','_eval.py','_stats.py')],
        'Component-specific route outcomes and opportunities for fixed masks',create)
if __name__=='__main__':
    for k in sys.argv[1:]:print(k,{'plan':design,'seal':seal}[k](True))
