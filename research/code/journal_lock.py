"""Internal locks for two later studies. They do not provide external time certification."""
from common import *
import sys
PLAN=read_json('code/journal_plan.json')
BASE=Path('runs/journal')
ARMS=PLAN['design']['grid']
MAIN=Path('results/main/segformer_x4_plain_real')
RAW=Path('results/joint_sr')
def folder(arm,s):return BASE/arm/str(s)
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def bind(p,items,step,create=False):
    files={str(f):sha(f) for f in sorted(set(map(Path,items)))}
    if not p.is_file():
        assert create,p
        write_json(p,dict(experiment=step,revision='post-primary',time_utc=time.strftime('%FT%TZ',time.gmtime()),files=files))
    assert files==read_json(p)['files'],p
    return sha(p)
def lock_study(create=False):
    what=['code/journal_plan.json','code/journal_lock.py','runs/crackpath2/release.json','data/index/manifest.json']
    what+=['code/'+k for k in ['networks.py','common.py','restore.py','metrics.py','paths.cpp','operations.py','examples.py','policy.py','branch_data.py','train.py']]
    for s in SEEDS:
        what.extend([MAIN/str(s)/f for f in ['complete.json','images.csv.gz','masks.zst']])
        what.append(Path('runs/segformer')/str(s)/'best.pt')
    what.append('weights/realesr-general-x4v3.pth')
    return bind(BASE/'plan.json',what,'Questions and contrasts',create)
def lock_program(name,create=False):
    lock_study()
    match name:
        case 'topology':keys=['component_audit.py','component_stats.py','event_cost.py']
        case 'joint':keys=['journal_fit.py','journal_eval.py','journal_stats.py']
        case _:raise ValueError(name)
    return bind(BASE/(name+'.json'),[BASE/'plan.json']+[Path('code')/k for k in keys],name+' code',create)
def lock_weights(create=False):
    h=lock_program('joint')
    what=[BASE/'joint.json']
    for arm in ARMS:
        for s in SEEDS:
            d=folder(arm,s)
            assert read_json(d/'config.json')['lock']==h
            assert read_json(d/'done.json')['epochs']==PLAN['design']['epochs']
            what.extend(d/name for name in ['best.pt','epochs.jsonl','done.json','config.json','hist.npz'])
    return bind(BASE/'seal.json',what,'Matched weights and calibration before scoring',create)
if __name__=='__main__':
    for step in sys.argv[1:]:
        sig=lock_study(True) if step=='plan' else lock_weights(True) if step=='seal' else lock_program(step,True)
        print(step,sig)
