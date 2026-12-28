"""Decode every selected mask and reconstruct scalar and per-route rows at the deployed operating point."""
from allowance_lock import *
from allowance_eval import sample,TRIAL
import recompute as rec
from audit_results import pixel_check,path_check
import tempfile,pandas as pd
from concurrent.futures import ProcessPoolExecutor
def replay(task):
    root,grid,folder,trial,mark=task
    docs=sample(grid,trial)
    rec.REFERENCE={r['id']:r for r in docs}
    rec.STORE=root/'recomputed';rec.STORE.mkdir(exist_ok=True,parents=True)
    rec.STAMP=rec.source_stamp()
    rec.STAMP.update({k:sha('code/'+k) for k in ('allowance_recompute.py','audit_results.py','allowance_eval.py')})
    rec.STAMP.update(inputs=sha(INDEX if grid=='acquisition' else 'data/index/manifest.json'))
    cfg=read_json(folder/'complete.json')
    assert cfg['trial']==trial and cfg['seal']==mark and cfg['methods']==NAMES
    x=pd.read_csv(folder/'images.csv.gz')
    assert x.id.tolist()==np.repeat(list(rec.REFERENCE),len(NAMES)).tolist() and x.method.tolist()==len(docs)*NAMES
    info=dict(folder=str(folder),checked_rows=pixel_check(x),images=len(docs),
        sha256={z.name:sha(z) for z in sorted(folder.glob('*')) if z.is_file() and z.suffix in ['.gz','.npz','.json','.zst']},**path_check(folder,x))
    assert cfg['stored_masks']==info['unique_masks'] and cfg['facts']==info['sha256']['facts.npz']
    name=root/'integrity'/(grid+'_'+folder.name+'.json')
    write_json(name,info)
    out=rec.single((name,0))
    print('allowance replay',grid,folder.name,out['rows'],out['paths'],flush=True)
    return dict(**out,proof=sha(name),replay=sha(rec.STORE/name.name))
def run(trial=False):
    mark='trial' if trial else seal()
    with tempfile.TemporaryDirectory(prefix='allowance_replay_',dir='results') as stage:
        base=Path(stage)/'observations' if trial else RAW
        root=Path(stage)/'audit' if trial else AUD
        tasks={}
        for grid,s,_ in sources():
            dest=base/grid/str(s)
            if trial:shutil.copytree(TRIAL/grid/str(s),dest)
            tasks[grid+'_'+str(s)]=(root,grid,dest,trial,mark)
        with ProcessPoolExecutor(3 if trial else 5) as pool:
            out=dict(zip(tasks,pool.map(replay,tasks.values()),strict=True))
        for grid in ('original','acquisition'):
            assert len({q['truth_digest'] for k,q in out.items() if k.startswith(grid)})==1
        total={k:sum(v[k] for v in out.values()) for k in ['images','rows','paths','unique_masks']}
        if not trial:write_json(root/'replay.json',dict(seal=mark,details=out,**total))
        print('verified quota masks and routes',total,flush=True)
if __name__=='__main__':run('--trial' in sys.argv)
