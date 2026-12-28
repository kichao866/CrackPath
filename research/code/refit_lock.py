"""Post-primary matched decision refits. Planning, training and evaluation records remain distinct."""
from common import *
from journal_lock import sha,bind,lock_weights,RAW,MAIN,folder
from capture_lock import INDEX
import sys
BASE=Path('runs/refit')
AUD=Path('results/audit/refit')
ACQ=Path('results/acquisition')
OUT=RAW/'refit'
NEW=ACQ/'refit'
PLAN=read_json('code/refit_plan.json')
STEPS=PLAN['fit']['stages']
MODES_REF=PLAN['modes']
NAMES=PLAN['masks']
ARMS=PLAN['pairs']
assert tuple(PLAN['seeds'])==SEEDS
def data(s,arm):return BASE/str(s)/arm/'pairs'
def net(s,arm,mode):return BASE/str(s)/arm/mode
def ready(s,arm):return BASE/str(s)/arm/'completion'
def codes(items):return [Path('code')/k for k in items.split()]
def indexed(s,arm,extra):return (NEW if extra else OUT)/arm/str(s)
def before(s,extra):return (ACQ if extra else RAW)/str(s)
def lock(title,label,files,create):
    f=AUD/(title+'.json')
    if not f.exists():
        assert not list(OUT.rglob('complete.json')) and not list(NEW.rglob('complete.json'))
        if title in ['design','labels']:assert not list(BASE.rglob('done.json'))
        if title=='fit':assert not list(BASE.rglob('*.pt'))
        if title=='completion':assert not list(BASE.rglob('forest.npz'))
    if create:AUD.mkdir(exist_ok=True,parents=True)
    return bind(f,files,'Post-primary re-pairing '+label,create)
def design(create=False):
    lock_weights()
    files=[INDEX,'runs/crackpath2/release.json','runs/journal/seal.json','results/audit/background/seal.json','results/audit/capture_seal.json']
    files+=codes('refit_lock.py refit_plan.json journal_lock.py journal_eval.py journal_fit.py branch_data.py common.py examples.py paired.py metrics.py paths.cpp operations.py learn.py policy.py crackpath.py background_algebra.py background_stats.py subset_paths.cpp')
    for s in SEEDS:
        files.extend([RAW/str(s)/'complete.json',f'runs/crackpath2/{s}/full/joint.pt',f'runs/segformer/{s}/best.pt',
                      f'runs/graph_data/{s}/paired_meta.json'])
    return lock('design','question and starting points',files,create)
def labels(create=False):
    design()
    return lock('labels','targets and timing',[AUD/'design.json']+codes('refit_cache.py refit_labels.py'),create)
def fit(create=False):
    labels()
    return lock('fit','matched training protocol',[AUD/'labels.json']+codes('refit_fit.py refit_loss.py'),create)
def completion(create=False):
    fit()
    return lock('completion','residual completion after local training',[AUD/'fit.json']+codes('refit_actions.py refit_forest.py'),create)
def seal(create=False):
    completion()
    files=[AUD/'completion.json']+codes('refit_eval.py refit_stats.py raw.py predictions.py')
    for s in SEEDS:
        for fresh in (False,True):
            parent=before(s,fresh)
            files.extend(parent/t for t in ['complete.json','images.csv.gz','masks.zst','mask_index.csv.gz'])
        for arm in ARMS:
            files.extend(data(s,arm)/k for k in ['done.json','train.npz','val.npz','cost.json'])
            for mode in MODES_REF:
                d=net(s,arm,mode)
                files.extend(d/k for k in ['config.json','done.json','records.jsonl','graph.pt','budget.pt','joint.pt'])
            files.extend(ready(s,arm)/k for k in ['done.json','forest.npz','training.npz'])
    return lock('seal','frozen weights and analysis before comparative scores',files,create)
if __name__=='__main__':
    for k in sys.argv[1:]:print(k,dict(design=design,labels=labels,fit=fit,completion=completion,seal=seal)[k](True))
