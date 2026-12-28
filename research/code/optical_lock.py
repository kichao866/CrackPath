"""Locks for a further within-source diagnostic of actual sampling differences."""
from common import *
from journal_lock import bind,sha
from capture_lock import INDEX,AUD
import sys
PLAN=read_json('code/optical_plan.json')
STORE=AUD/'optical'
DESIGN=STORE/'plan.json'
GEOMETRY=STORE/'geometry_code.json'
GEOM=STORE/'geometry.json'
LOCK=STORE/'before_scoring.json'
RAW=Path('results/optical')
TMP=Path('tmp/optical')
def design(create=False):
    inputs=['code/optical_plan.json','code/optical_lock.py',INDEX,AUD/'capture_design.json',AUD/'capture_screen.json',AUD/'capture_download.json',
        AUD/'exchange/algorithm.json','code/group_register.py','code/registration_audit.py','code/journal_lock.py','runs/crackpath2/release.json']
    for s in SEEDS:inputs.extend([f'runs/segformer/{s}/best.pt',f'runs/crackpath2/{s}/full/joint.pt'])
    inputs.append('weights/realesr-general-x4v3.pth')
    if create:STORE.mkdir(exist_ok=True,parents=True)
    return bind(DESIGN,inputs,'Paired actual camera sampling, same local field',create)
def geometry(create=False):
    design()
    return bind(GEOMETRY,[DESIGN,'code/optical_pairs.py','code/optical_images.py'],'Geometry only, no access to model predictions or label fields in registration',create)
def seal(create=False):
    geometry()
    what=[GEOMETRY,GEOM,STORE/'geometry_check.json']+[Path('code')/(k+'.py') for k in ['optical_eval','optical_stats','optical_recompute','optical_verify',
         'exchange','infer','learn','networks','common','paired','metrics','predictions','raw','recompute','operations','examples','analysis_tables']]
    return bind(LOCK,what,'Fixed matching and controls before photometric and route evaluation',create)
if __name__=='__main__':print(dict(plan=design,geometry=geometry,seal=seal)[sys.argv[1]](True))
