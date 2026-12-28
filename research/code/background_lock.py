"""Late validation of edit-score supervision. Previously evaluated images remain exploratory."""
from common import *
from journal_lock import bind,sha,MAIN
import sys
PLAN=read_json('code/background_plan.json')
ARMS=tuple(PLAN['arms'])
METHODS=PLAN['controls']+PLAN['raw']
AUD=Path('results/audit/background')
TRAIN=Path('runs/background')
OLD=Path('results/background')
NEW=Path('results/acquisition/background')
INDEX=Path('results/audit/capture_index.json')
def model(seed,k):return TRAIN/str(seed)/k
def design(create=False):
    f=AUD/'design.json'
    if not f.exists():
        assert not list(NEW.glob('*')) and not list(TRAIN.rglob('*.pt'))
        assert not list(Path('results/acquisition').glob('*/complete.json'))
    records=['code/background_plan.json','code/background_lock.py','code/operations.py',
        'code/subset_paths.cpp','code/paths.cpp','code/metrics.py','code/paired.py','code/examples.py',
        'code/learn.py','code/crackpath.py','code/common.py','runs/crackpath2/release.json',
        'data/index/manifest.json',INDEX,'results/audit/capture_design.json']
    for s in SEEDS:
        records.extend([f'runs/graph_data/{s}/train.npz',f'runs/graph_data/{s}/paired_meta.json',
                        f'runs/segformer/{s}/best.pt'])
    return bind(f,records,'Design after earlier empirical interaction analysis, before acquisition scores',create)
def fit_lock(create=False):
    design()
    f=AUD/'fit.json'
    if not f.exists():assert not list(TRAIN.rglob('*.pt'))
    records=[AUD/'design.json','code/background_fit.py','code/background_labels.py','code/background_algebra.py']
    for s in SEEDS:records.extend([AUD/f'{s}.npz',AUD/f'{s}.json'])
    return bind(f,records,'Product-measure targets and fixed paired training recipe',create)
def seal(create=False):
    fit_lock()
    f=AUD/'seal.json'
    if not f.exists():
        assert not list(OLD.glob('*/complete.json'))
        assert not list(Path('results/acquisition').glob('*/complete.json'))
    records=[AUD/'fit.json','code/background_eval.py','code/background_stats.py','code/raw.py','code/predictions.py',
        'code/capture_eval.py','code/exchange_eval.py','code/policy.py','code/journal_lock.py']
    for s in SEEDS:
        records.append(f'runs/crackpath2/{s}/full/joint.pt')
        for arm in ARMS:
            z=model(s,arm)
            assert read_json(z/'done.json')['epoch']==18
            records.extend(z/t for t in ['done.json','final.pt','epochs.jsonl','config.json'])
    return bind(f,records,'Freeze models, original and new-site inference and statistics',create)
if __name__=='__main__':
    for label in sys.argv[1:]:
        print(label,{'design':design,'fit':fit_lock,'seal':seal}[label](True))
