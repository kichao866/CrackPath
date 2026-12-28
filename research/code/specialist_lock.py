"""An additional intervention on frozen models. Keep each lock separate from the earlier programme."""
from common import *
from journal_lock import bind,sha
import sys
AUD=Path('results/audit/specialist')
DESIGN=AUD/'design.json'
PROGRAM=AUD/'program.json'
BASE=Path('results/segmentation')
DEST=Path('results/specialist')
PLAN=read_json('code/specialist_plan.json')
NAMES=PLAN['methods']
MODELS=PLAN['models']
def design(create=False):
    if create:AUD.mkdir(exist_ok=True,parents=True)
    parts=['code/specialist_plan.json','code/specialist_lock.py','code/networks.py','code/baseline_eval.py','code/operations.py',
        'code/paired.py','code/policy.py','code/journal_lock.py','data/index/manifest.json','runs/crackpath2/release.json',
        'results/audit/exchange/algorithm.json','weights/realesr-general-x4v3.pth','vendor/CrackGeoFM/crackgeofm/model.py',
        'vendor/FACS/facs/model.py','cache/torch/hub/checkpoints/dinov2_vitl14_pretrain.pth']
    for s in SEEDS:parts.append(f'runs/crackpath2/{s}/full/joint.pt')
    return bind(DESIGN,parts,'Supplementary transfer of full policy to independently trained segmentation models',create)
def program(create=False):
    if create:design()
    return bind(PROGRAM,[DESIGN]+[Path('code')/f for f in ['specialist_eval.py','specialist_stats.py','specialist_verify.py',
         'exchange.py','exchange.cpp','raw.py','analysis_tables.py','metrics.py','paths.cpp','learn.py','examples.py','common.py',
         'memory.py','reflect.py','predictions.py','exchange_test.py','protocol.py']],'Full transfer scoring and reporting',create)
def lock(name,s,create=False):
    assert name in MODELS and s in SEEDS
    program()
    p=Path('runs')/name/str(s)
    ref=BASE/name/str(s)
    return bind(AUD/(name+'_'+str(s)+'.json'),[PROGRAM,p/'best.pt',p/'done.json',p/'epochs.jsonl',
       ref/'complete.json',ref/'masks.zst',ref/'mask_index.csv.gz',ref/'images.csv.gz'],'Pair of input and graph checkpoints before transfer',create)
if __name__=='__main__':
    print(design(True) if sys.argv[1]=='design' else program(True) if sys.argv[1]=='program' else lock(sys.argv[1],int(sys.argv[2]),True))
