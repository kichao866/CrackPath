"""Record study decisions, tested files and earlier model artifacts without touching published locks."""
from common import *
from journal_lock import bind,sha,lock_weights,MAIN
import sys
AUD=Path('results/audit')
INDEX=AUD/'capture_index.json'
LOCK=AUD/'capture_design.json'
SEAL=AUD/'capture_seal.json'
CFG=read_json('code/capture_plan.json')
DEST=Path('data/capture')
TEMP=Path('tmp/capture')
def plan(create=False):
    items=['code/capture_lock.py','code/capture_plan.json','code/journal_plan.json','code/confirm_data.py','code/group_screen.py','code/group_register.py','code/sensor_scale.py','code/deployment.py','code/paths.cpp','code/common.py','code/raw.py','runs/crackpath2/release.json','data/index/manifest.json','results/audit/dam_manifest.json','results/audit/confirmation.json']
    if not LOCK.exists():assert not INDEX.exists() and not list(DEST.rglob('*.jpg'))
    return bind(LOCK,items,'Additional real acquisition settings',create)
def seal(create=False):
    plan();lock_weights()
    inputs=[LOCK,INDEX,'runs/journal/seal.json',AUD/'capture_download.json',AUD/'capture_screen.json']
    for f in ['capture_fetch','capture_data','capture_eval','capture_large','capture_stats','journal_fit','journal_eval',
              'learn','policy','operations','networks','paired','metrics','examples','group_register','fusion']:
        inputs.append('code/'+f+'.py')
    for s in SEEDS:
        for v in ('segformer','unet','unetpp','fpn','deeplab','facs','geo','cldice','scnp','finetune','upper_hr','fusion'):
            inputs.append(f'runs/{v}/{s}/best.pt')
        inputs.extend([f'runs/crackpath2/{s}/full/joint.pt',f'runs/crackpath2/{s}/full/budget.pt'])
    return bind(SEAL,inputs,'All acquisition evaluation weights, index and code before scoring',create)
if __name__=='__main__':
    label=sys.argv[1]
    assert label in ['plan','seal']
    print(label,plan(True) if label=='plan' else seal(True))
