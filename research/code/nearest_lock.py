"""Additional geometric consequences for the nearest rule in isolation."""
from journal_lock import sha,bind
from common import *
import sys
PARENT=Path('results/audit/negative')
HERE=PARENT/'nearest'
INDEX=Path('results/audit/capture_index.json')
def series():
    for name,b in [('original','results/certified'),('extra','results/acquisition/certified')]:
        for s in SEEDS:yield name,s,Path(b)/str(s)
def design(create=False):
    if create:HERE.mkdir(exist_ok=True)
    if not (HERE/'design.json').exists():assert not (HERE/'pack.npz').exists()
    paths=['code/'+n for n in ('nearest_plan.json','nearest_lock.py','paths.cpp','metrics.py','predictions.py','negative_verify.py','relay.py','common.py')]
    paths+=['data/index/manifest.json',INDEX,PARENT/'sharp.json',PARENT/'relay.json',PARENT/'checks.json']
    for name,s,path in series():
        paths.extend([PARENT/f'{name}_{s}.csv.gz',PARENT/f'relay_{name}.csv.gz'])
        paths.extend(path/f for f in ('complete.json','mask_index.csv.gz','masks.zst','images.csv.gz'))
    return bind(HERE/'design.json',paths,'Nearest-only bound, post-primary',create)
def freeze(create=False):
    design()
    if not (HERE/'algorithm.json').exists():assert not (HERE/'pack.npz').exists()
    return bind(HERE/'algorithm.json',[HERE/'design.json']+['code/nearest'+k+'.py' for k in ['','_unit','_stats']],
                'Capacity and isolated additions',create)
if __name__=='__main__':
    for a in sys.argv[1:]:print(a,{'design':design,'freeze':freeze}[a](True))
