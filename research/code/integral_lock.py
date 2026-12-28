"""No tags from earlier studies are changed by this research extension."""
from common import *
from journal_lock import bind,sha,lock_weights,RAW,folder
from capture_lock import INDEX
import sys
DIR=Path('results/audit/integral')
OUT=Path('runs/integral')
PLAN=read_json('code/integral_plan.json')
ARMS=PLAN['arms']
TUNE=ARMS[1:]
NAMES=['bicubic']+[k+'_'+a for a in ARMS for k in PLAN['methods']]
assert len(NAMES)==21 and tuple(PLAN['seeds'])==SEEDS
def trained(s,arm):
    assert s in SEEDS and arm in ARMS
    return folder('joint',s) if arm=='pixel' else OUT/arm/str(s)
def prior(s,extra):return (Path('results/acquisition') if extra else RAW)/str(s)
def target(s,extra):return prior(s,extra).parent/'integral'/str(s)
def step(name,files,create):
    f=DIR/(name+'.json')
    if not f.is_file():
        assert create
        if name!='seal':assert not list(OUT.rglob('*.pt'))
        for s in SEEDS:
            for ex in [False,True]:assert not (target(s,ex)/'complete.json').exists()
        DIR.mkdir(exist_ok=True,parents=True)
    return bind(f,files,'Integrated route training '+name,create)
def code(text):return [Path('code')/k for k in text.split()]
def design(create=False):
    lock_weights()
    paths=code('integral_plan.json integral_lock.py paths.cpp metrics.py common.py journal_plan.json journal_fit.py journal_eval.py networks.py paired.py restore.py policy.py')
    paths+=['data/index/manifest.json',INDEX,'runs/journal/seal.json','runs/crackpath2/release.json',
            'results/audit/inspection/validated.json','results/audit/refit/design.json',
            'weights/realesr-general-x4v3.pth']
    paths+=list(Path('vendor/clDice/cldice_loss/pytorch').glob('*.py'))
    for s in SEEDS:
        paths+= [f'runs/segformer/{s}/best.pt',f'runs/crackpath2/{s}/full/joint.pt']
        for ex in [False,True]:
            paths.extend(prior(s,ex)/k for k in ['complete.json','images.csv.gz','mask_index.csv.gz','masks.zst'])
    return step('design',paths,create)
def fit(create=False):
    design()
    return step('fit',[DIR/'design.json']+code('integral.cpp integral_build.py integral_loss.py integral_test.py integral_fit.py'),create)
def seal(create=False):
    fit()
    paths=[DIR/'fit.json']+code('integral_eval.py integral_stats.py raw.py predictions.py')
    for a in ARMS:
        for s in SEEDS:
            d=trained(s,a)
            paths.extend(d/k for k in ['config.json','best.pt','done.json','hist.npz','epochs.jsonl'])
            if a!='pixel':paths.append(d/'training.npz')
    return step('seal',paths,create)
if __name__=='__main__':
    for k in sys.argv[1:]:print(k,{'design':design,'fit':fit,'seal':seal}[k](True))
