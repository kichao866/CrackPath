"""Record one export assertion fix without touching any frozen source or statistic."""
from closure_lock import AUD,ACQ,seal,bind
from pathlib import Path
import sys
def patch(create=False):
    seal()
    f=AUD/'projection_patch.json'
    files=[Path('code')/k for k in ['closure_stats.py','closure_stats2.py','closure_patch.py','closure_verify.py']]
    if not f.exists():assert not list(ACQ.glob('*/complete.json')) and not (AUD/'checks.json').exists()
    old,new=[k.read_bytes() for k in files[:2]]
    assert old.count(b'assert y[keys].equals(units)')==1
    assert old.replace(b'assert y[keys].equals(units)',b'assert y[keys].equals(units[keys])')==new
    return bind(f,[AUD/'seal.json']+files,
            'The second projection iteration checked 6 metadata fields against 10 columns. Restrict both sides to the same 6 fields. No change to scoring or inference.',create)
if __name__=='__main__':print(patch('--write' in sys.argv))
