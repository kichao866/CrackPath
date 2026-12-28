"""Record the geometric constraint and proof checks before any additional-site scoring."""
from common import *
from journal_lock import sha,bind,MAIN
import sys
AUD=Path('results/audit/certified')
OLD=Path('results/certified')
ACQ=Path('results/acquisition')
NEW=ACQ/'certified'
INDEX=Path('results/audit/capture_index.json')
PLAN=read_json('code/certified_plan.json')
ARMS=tuple(PLAN['arms'])
BASE=tuple(PLAN['controls'])
ALL=BASE+ARMS
def stage(name,files,create):
    f=AUD/(name+'.json')
    if not f.is_file():
        assert not list(OLD.glob('*/complete.json')) and not list(ACQ.glob('*/complete.json'))
    if create:AUD.mkdir(exist_ok=True,parents=True)
    return bind(f,files,'Label-free route protection '+name,create)
def design(create=False):
    files=[INDEX,'runs/crackpath2/release.json','results/audit/coherent/checks.json','results/audit/capture_design.json',
           'data/index/manifest.json']
    files+=[Path('code')/s for s in ['certified_plan.json','certified_lock.py','coherent_raster.py','paths.cpp','metrics.py',
         'common.py','predictions.py','raw.py','journal_lock.py','capture_lock.py']]
    for s in SEEDS:files.extend(MAIN/str(s)/k for k in ['masks.zst','images.csv.gz','complete.json'])
    return stage('design',files,create)
def seal(create=False):
    design()
    return stage('seal',[AUD/'design.json']+[Path('code')/('certified'+k) for k in ['.cpp','_build.py','_check.py','_eval.py','_stats.py']],create)
if __name__=='__main__':
    for k in sys.argv[1:]:print(k,{'design':design,'seal':seal}[k](True))
