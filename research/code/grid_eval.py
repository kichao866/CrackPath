"""Complete the 3 resolution x 7 degradation grid as a separate extension.
Reuse the frozen primary decision code. Never add these cross-products to
results/transfer, which has a narrower, prespecified 14-condition matrix.
"""
from common import *
from paired import build,directory,cachekey,model_hash
from eval_graph import init_cpu,one
from protocol import PROTOCOL,search_file
from raw import Output
from predictions import Writer
from concurrent.futures import ProcessPoolExecutor
from confirm_fetch import fingerprint
import sys,torch,cv2
ORDER=(3407,42,2026)
SCALES=(2,4,8)
PLAN=Path('results/audit/grid_plan.json')
GRID=Path('results/factor_grid')
METHODS=('bicubic','real','crackpath')
STRATEGIES=('random','direct_gain','budget')
def label(r,d):return f'segformer_x{r}_{d}_real'
def primary(r,d):return r==4 or d=='plain'
def location(r,d,s):
    pre=Path('results/main' if r==4 and d=='plain' else 'results/transfer')
    return (pre if primary(r,d) else GRID)/label(r,d)/str(s)
def lock():
    assert PROTOCOL==2
    files=['code/grid_eval.py','code/grid_stats.py','code/grid_run.py','code/common.py','code/eval_graph.py',
        'code/raw.py','code/paired.py','code/policy.py','code/budgets.py','code/analysis_tables.py',
        'runs/crackpath2/release.json','runs/crackpath2/gate.json',str(search_file()),'data/index/manifest.json',
        'data/index/generated_first.csv.gz','data/index/generated_second.csv.gz']
    base=read_json('runs/crackpath2/release.json')
    assert base['protocol']==2 and base['search']==read_json(search_file())
    for s in ORDER:
        for r in SCALES:
            for m in MODES:
                if primary(r,m):
                    p=location(r,m,s)/'complete.json'
                    assert p.exists() and read_json(p)['condition']==label(r,m)
                    files.append(str(p))
        files.extend([f'runs/segformer/{s}/best.pt',f'runs/crackpath2/{s}/full/joint.pt',f'runs/crackpath2/{s}/full/direct.pt'])
    design=dict(hashes={p:fingerprint(p) for p in files},seeds=list(ORDER),methods=list(METHODS),half=list(STRATEGIES),
        reference=[label(r,m) for r in SCALES for m in MODES if primary(r,m)],
        extension=[label(r,m) for r in SCALES for m in MODES if not primary(r,m)],
        design='Post-primary descriptive robustness check. All 12 missing two-factor cells. Reuse the 9 existing cells. No changes to any model, threshold, degradation or dataset.',
        contrasts='Graph minus same-condition bicubic, graph minus Real, half budget minus random and direct gain. Test for interaction by subtracting the same gain contrast at plain observation and then the analogous contrast at x4. No pooling of the same photo across conditions.',
        note='The seed for motion and noise depends on scale and degradation. These are distinct deterministic draws within a photo, not a single physical camera across scales.')
    assert len(design['extension'])==12 and len(design['reference'])==9
    if PLAN.exists():
        saved=read_json(PLAN);saved.pop('locked_utc');assert saved==design
    else:
        assert not list(GRID.glob('*/*/complete.json'))
        write_json(PLAN,dict(locked_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**design))
    return fingerprint(PLAN)
def rows(trial):return select('val')[:32] if trial else select(['test','external'])
def compute(r,d,s,cmd,trial=False,workers=5):
    assert r in SCALES and d in MODES and s in ORDER and (not primary(r,d) or trial)
    tag='trial' if trial else lock()
    target=location(r,d,s) if not trial else Path('tmp/grid_test')/label(r,d)/str(s)
    if not trial and (target/'complete.json').is_file():
        assert read_json(target/'complete.json')['grid_lock']==tag
        return
    records=rows(trial)
    assert all(t['split'] in (['val'] if trial else ['test','external']) for t in records)
    path=directory('segformer',s,r,d,'real')
    t0=time.monotonic()
    if cmd=='pairs':
        assert not trial or not primary(r,d)
        torch_setup(s,.20)
        build('segformer',s,records,r,d,'real',8)
        assert all((path/cachekey(t)).is_file() for t in records)
        print('paired',r,d,s,round(time.monotonic()-t0,1),round(torch.cuda.max_memory_allocated()/2**20),flush=True)
        return
    assert cmd=='eval'
    torch.set_num_threads(1);cv2.setNumThreads(0)
    meta=read_json(path/'meta.json')
    assert meta['checkpoint']==model_hash('segformer',s)
    assert (meta['scale'],meta['mode'],meta['restore'])==(r,d,'real')
    assert all((path/cachekey(t)).is_file() for t in records)
    cfg=read_json(search_file())
    with Output(target) as output,ProcessPoolExecutor(workers,initializer=init_cpu,initargs=(path,s,cfg,'transfer')) as pool:
        if output.masks is None:output.masks=Writer(target,output.stack)
        for i,v in enumerate(pool.map(one,records,chunksize=4),1):
            assert [z['method'] for z in v[0]]==list(METHODS)
            output.write(v)
            if i%1000==0:print('scored',r,d,s,i,len(records),round(time.monotonic()-t0,1),round(space(10.5),2),flush=True)
        assert output.count==len(records) and output.nrows==3*len(records)
        output.finish(dict(grid_lock=tag,trial=trial,condition=label(r,d),seed=s,model='segformer',params=cfg,
                      protocol=2,seconds=time.monotonic()-t0,threshold=meta['thr'],scale=r,mode=d,checkpoint=meta['checkpoint']))
    if not primary(r,d):
        assert path.resolve().parent==(ROOT/'cache/pairs').resolve() and path.name==f'segformer_{s}_x{r}_{d}_real'
        for row in records:
            f=path/cachekey(row)
            assert f.resolve().parent==path.resolve() and not f.is_symlink()
            f.unlink()
    print('scored',r,d,s,len(records),'finished',flush=True)
if __name__=='__main__':
    if sys.argv[1]=='lock':print(lock())
    else:
        cmd,r,d,s=sys.argv[1:5]
        compute(int(r),d,int(s),cmd,'--trial' in sys.argv)
