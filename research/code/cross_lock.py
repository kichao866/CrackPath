"""Study of out-of-fold predictions for downstream disagreement labels."""
from common import *
from journal_lock import sha,bind,MAIN
from paired import directory
from collections import defaultdict,Counter
from itertools import product
import sys
DIR=Path('results/audit/cross')
BASE=Path('runs/cross')
PLAN=read_json('code/cross_plan.json')
ARMS=tuple(PLAN['arms'])
MODES_X=tuple(PLAN['targets'])
FOLDS=(0,1,2)
STEPS=PLAN['training']['stages']
INDEX=Path('results/audit/capture_index.json')
def seg(f,s):return BASE/f'source{f}'/str(s)
def data(s,arm):return BASE/'data'/str(s)/arm
def val(s):return BASE/'data'/str(s)/'validation'
def head(s,arm,mode):return BASE/'heads'/str(s)/arm/mode
def target(s,more):return Path('results/acquisition/cross' if more else 'results/cross')/str(s)
def codes(names):return [Path('code')/v for v in names.split()]
def stage(k,files,new=False):
    if new:DIR.mkdir(parents=True,exist_ok=True)
    return bind(DIR/(k+'.json'),files,'Downstream predictions '+k,new)
def design(new=False):
    docs=select('train')
    if not (DIR/'design.json').is_file():assert not list(BASE.glob('source*/*/done.json'))
    paths=codes('cross_plan.json cross_lock.py train.py common.py networks.py operations.py examples.py paired.py learn.py crackpath.py policy.py refit_fit.py refit_labels.py refit_loss.py refit_plan.json protocol.py metrics.py paths.cpp')
    paths+=['data/index/manifest.json',INDEX,'runs/crackpath2/release.json','weights/mit-b0/config.json','weights/mit-b0/pytorch_model.bin','weights/realesr-general-x4v3.pth','results/audit/negative/nearest/rooted/completion/certificate.json']
    for s in SEEDS:
        root=Path('runs/segformer')/str(s)
        paths+=[root/k for k in ('best.pt','config.json','done.json')]
        paths+=[directory('segformer',s)/'cost_ms.json',Path(f'runs/crackpath2/{s}/full/joint.pt')]
        paths+=[Path(f'runs/graph_data/{s}/{split}.npz') for split in ('train','val')]
    return stage('design',paths,new)
def split():
    seen=set();by=defaultdict(list);cnt=Counter();local=Counter();groups=Counter()
    for row in select('train'):
        by[row['group']].append(row)
    out={};idset={}
    def order(v):
        g,items=v
        ds=items[0]['ds']
        assert all(x['ds']==ds for x in items) and ds in DOMAINS
        return ds,-len(items),digest(f'cross:45:{g}'),g
    for g,items in sorted(by.items(),key=order):
        ds=items[0]['ds']
        i=min(FOLDS,key=lambda j:(local[ds,j],cnt[j],groups[j],j))
        cnt[i]+=len(items);local[ds,i]+=len(items);groups[i]+=1
        for r in items:
            assert r['id'] not in out
            out[r['id']]=i
            assert idset.setdefault(r['group'],i)==i
    assert len(out)==2431 and not set(by)&{v['group'] for v in select() if v['split']!='train'}
    return dict(fold=out,sizes=[cnt[k] for k in FOLDS],groups=[groups[k] for k in FOLDS],
                domains={ds:[local[ds,k] for k in FOLDS] for ds in DOMAINS})
def base(new=False):
    design()
    assignment=split()
    f=DIR/'splits.json'
    if new and not f.exists():write_json(f,assignment)
    assert read_json(f)==assignment
    if not (DIR/'base.json').is_file():assert not list(BASE.glob('source*/*/done.json'))
    return stage('base',[DIR/'design.json',f,*codes('cross_base.py')],new)
def labels(new=False):
    base()
    paths=[DIR/'base.json',*codes('cross_labels.py subset_paths.cpp background_algebra.py')]
    if not (DIR/'labels.json').is_file():assert not list(BASE.glob('data/*/*/done.json'))
    for f,s in product(FOLDS,SEEDS):
        paths.extend(seg(f,s)/k for k in ('done.json','epochs.jsonl','config.json','best.pt'))
    return stage('labels',paths,new)
def fit(new=False):
    labels()
    if not (DIR/'fit.json').is_file():assert not list(BASE.glob('heads/*/*/*/done.json'))
    paths=[DIR/'labels.json',*codes('cross_fit.py background_fit.py')]
    for s in SEEDS:
        for root in [val(s)]+[data(s,a) for a in ARMS]:
            paths.append(root/'done.json')
    return stage('fit',paths,new)
def seal(new=False):
    fit()
    if not (DIR/'seal.json').is_file():assert not list(Path('results/cross').glob('*/complete.json'))
    paths=[DIR/'fit.json',*codes('cross_eval.py cross_stats.py raw.py predictions.py')]
    for s,a,v in product(SEEDS,ARMS,MODES_X):
        paths+=[head(s,a,v)/f for f in ['done.json','joint.pt','records.jsonl']]
    return stage('seal',paths,new)
if __name__=='__main__':
    for command in sys.argv[1:]:
        print(command,{'design':design,'base':base,'labels':labels,'fit':fit,'seal':seal}[command](True))
        if command=='base':
            d=split();d.pop('fold');print(d)
