"""Pixel, mask, path and label replay from the source frames for both laser grids."""
from laser_lock import *
from laser_eval import freeze
from audit_results import pixel_check,path_check
from concurrent.futures import ProcessPoolExecutor
import recompute as rec
import sys,tempfile,pandas as pd
def one(task):
    root,folder,trial,grid,mark=task
    rows=read_json(TMP/'trial.json' if trial else INDEX)
    rec.REFERENCE={r['id']:r for r in rows}
    rec.read_pair=lambda row,native=False:read_pair(row,native=grid=='native')
    rec.STORE=root/'recomputed';rec.STORE.mkdir(exist_ok=True,parents=True)
    rec.STAMP=rec.source_stamp();rec.STAMP.update({v:sha(Path('code')/v) for v in ['laser_eval.py','laser_vectors.py','laser_recompute.py','laser_decode.py','audit_results.py']})
    src=TMP/'trial.json' if trial else INDEX
    rec.STAMP.update(index=sha(src),grid=grid)
    cfg=read_json(folder/'complete.json')
    assert cfg['frozen']==mark and cfg['trial']==trial and cfg['grid']==grid
    x=pd.read_csv(folder/'images.csv.gz')
    assert x.id.tolist()==np.repeat(list(rec.REFERENCE),len(METHODS[grid])).tolist()
    assert x.method.tolist()==METHODS[grid]*len(rows)
    info=dict(folder=str(folder),checked_rows=pixel_check(x),images=len(rows),
        sha256={z.name:sha(z) for z in sorted(folder.glob('*')) if z.is_file() and z.suffix in ['.gz','.npz','.json','.zst']},**path_check(folder,x))
    assert cfg['stored_masks']==info['unique_masks']
    name=root/'integrity'/(grid+'_'+folder.name+'.json')
    write_json(name,info)
    out=rec.single((name,0))
    print('laser replay',grid,folder.name,out['rows'],out['paths'],flush=True)
    return dict(**out,proof=sha(name),replay=sha(rec.STORE/name.name))
def go(trial=False):
    mark='trial' if trial else freeze()
    original=read_json(TMP/'trial.json' if trial else INDEX)
    if not trial:
        assert sha(INDEX)==read_json(AUD/'registration.json')['subset_sha256']
        for ancestor in read_json(AUD/'source.json').values():
            if isinstance(ancestor,dict):
                for f in ancestor['files']:assert sha(f['name'])==f['sha256']
        for v in original:
            x,y=read_pair(v,True)
            assert hashlib.sha256(y).hexdigest()==v['binary_sha256']
            assert hashlib.sha256(x).hexdigest()==v['rgb_sha256']
    with tempfile.TemporaryDirectory(prefix='laser_replay_',dir='results') as temp:
        base=Path(temp)/'raw' if trial else RAW
        root=Path(temp)/'audit' if trial else AUD
        if trial:shutil.copytree(TMP/'rehearsal',base)
        jobs={grid+'_'+str(s):(root,base/grid/str(s),trial,grid,mark) for grid in GRIDS for s in (SEEDS[:1] if trial else SEEDS)}
        with ProcessPoolExecutor(min(len(jobs),6)) as pool:
            stats=dict(zip(jobs,pool.map(one,jobs.values()),strict=True))
        for g in GRIDS:assert len({r['truth_digest'] for k,r in stats.items() if k.startswith(g)})==1
        total={k:sum(q[k] for q in stats.values()) for k in ['images','rows','paths','unique_masks']}
        if not trial:write_json(root/'replay.json',dict(frozen=mark,details=stats,**total))
        print('laser grids checked',total,flush=True)
if __name__=='__main__':go('--trial' in sys.argv)
