"""Register before unpacking DamCrack. The record is local and timestamped, not an external preregistration."""
from common import *
from confirm_fetch import fingerprint
HOME=Path('results/audit')
PLAN=HOME/'dam_plan.json'
INDEX=HOME/'dam_manifest.json'
SCREEN=HOME/'dam_screen.json'
SEAL=HOME/'dam_seal.json'
DESIGN=read_json('code/dam_plan.json')
def utc():return time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())
def lock():
    fixed=['code/dam_plan.json','code/dam_lock.py','code/dam_fetch.py','code/confirm_data.py',
            'code/group_screen.py','code/group_register.py','runs/complement/plan.json','runs/multiscale/seal.json',
            'runs/guard/seal.json','runs/crackpath2/release.json','runs/support/selected.json']
    p=dict(hashes={k:fingerprint(k) for k in fixed},design=DESIGN)
    if PLAN.is_file():
        z=read_json(PLAN);z.pop('locked_utc');assert z==p
    else:
        assert not INDEX.exists() and not SEAL.exists() and not list(Path('results/dam').glob('*/*/complete.json'))
        write_json(PLAN,dict(locked_utc=utc(),**p))
    return fingerprint(PLAN)
if __name__=='__main__':print(lock())
