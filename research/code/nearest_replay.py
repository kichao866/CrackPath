"""Finish and replay the locked nearest calculation after an I/O interface mismatch.
The first invocation saved tests, routes and packed arrays. Passing Path to a generic
CSV reader expecting a string stopped the subsequent check before summary or receipt.
Preserve those files, convert reader arguments to str, then rerun the locked algorithm.
"""
from nearest_lock import HERE,freeze,sha
import negative_verify,nearest,json,sys
from nearest_stats import build,REPORT
from pathlib import Path
def run(write=False):
    lock=freeze()
    assert lock=='7a4e350a04e27b8fc26e23be842efef012e8c97a0b40279dbbad75d6bf7f0bb4'
    original=negative_verify.source
    negative_verify.source=lambda f:original(str(f))
    files=[HERE/k for k in ('pack.npz','tests.json','routes.csv.gz')]
    table,counts=build(write and not Path(REPORT).exists())
    record=dict(seal=lock,counts=counts,files={str(f):sha(f) for f in files+[table]})
    file=HERE/'inventory.json'
    if write and not file.is_file():file.write_text(json.dumps(record,indent=2)+'\n',encoding='utf8')
    assert json.loads(file.read_text(encoding='utf8'))==record
    try:nearest.run(False)
    finally:negative_verify.source=original
    proof=dict(seal=lock,archive=sha(file),check=sha('code/nearest_replay.py'),unchanged=record['files'],
        change='Convert Path to str in calls to negative_verify.source. Recheck all data and summary with unchanged computation.')
    note=HERE/'io_replay.json'
    if write and not note.is_file():note.write_text(json.dumps(proof,indent=2)+'\n',encoding='utf8')
    assert json.loads(note.read_text(encoding='utf8'))==proof
if __name__=='__main__':run('--write' in sys.argv)
