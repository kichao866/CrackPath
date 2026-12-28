"""Separate observations and outcome access for an external laser survey transfer check."""
from common import *
from journal_lock import sha,bind
import sys
AUD=Path('results/audit/laser')
TMP=Path('tmp/laser')
DATA=Path('data/laser')
INDEX=AUD/'index.json'
RAW=Path('results/laser')
PLAN=read_json('code/laser_plan.json')
SENSORS=PLAN['sensors'];GRIDS=PLAN['grids'];METHODS=PLAN['methods']
assert PLAN['seeds']==list(SEEDS)
def out(s,grid):return RAW/grid/str(s)
def scripts(s):return [Path('code')/k for k in s.split()]
def lock(stage,files,new):
    f=AUD/(stage+'.json')
    if not f.is_file():
        assert new and not list(RAW.glob('*/*/complete.json'))
        if stage=='design':assert not INDEX.exists() and not list(DATA.glob('*/*png'))
        AUD.mkdir(exist_ok=True,parents=True)
    return bind(f,files,'Field laser transfer '+stage,new)
def design(new=False):
    files=scripts('laser_plan.json laser_fetch.py laser_lock.py common.py sensor_scale.py infer.py deployment.py operations.py policy.py crackpath.py learn.py protocol.py networks.py paired.py restore.py examples.py paths.cpp metrics.py predictions.py raw.py coherent_raster.py rooted.py nearest.py confirm_data.py dam_screen.py group_register.py group_screen.py')
    files+=['weights/realesr-general-x4v3.pth','data/index/manifest.json','results/audit/capture_index.json',
        'results/audit/negative/nearest/rooted/completion/certificate.json','results/audit/dam_manifest.json',
        'results/audit/confirmation.json','data/index/uav_unlabeled.json']
    root=Path('runs/crackpath2')
    files.extend(root/k for k in ['release.json','replay_choice.json','gate.json','search.json'])
    for s in SEEDS:
        files.append(Path('runs/segformer')/str(s)/'best.pt')
        files.extend(root/str(s)/'full'/k for k in ['joint.pt','direct.pt'])
        if read_json(root/'replay_choice.json')['adopt']:files.extend(root/str(s)/'full/replay'/k for k in ['budget.pt','direct.pt'])
    return lock('design',files,new)
def screen(new=False):
    design()
    if not (AUD/'screen.json').exists():assert not INDEX.exists()
    return lock('screen',[AUD/'design.json',*scripts('laser_data.py prepare.py')],new)
def seal(new=False):
    screen()
    return lock('seal',[AUD/'screen.json',INDEX,AUD/'registration.json',AUD/'source.json',
            *scripts('laser_eval.py laser_stats.py laser_vectors.py laser_check.py laser_recompute.py audit_results.py recompute.py')],new)
if __name__=='__main__':
    for word in sys.argv[1:]:print(word,{'design':design,'screen':screen,'seal':seal}[word](True))
