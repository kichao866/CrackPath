"""Specialized post-SR pairs used only by the separately labelled 2x2 experiment."""
from common import *
import sys,gzip,csv,datetime
from concurrent.futures import ProcessPoolExecutor,ThreadPoolExecutor
from paired import directory,unpack,cachekey,pack,model_hash,encode
from networks import checkpoint
from examples import one,collate
from baseline_eval import view
from protocol import PROTOCOL
import torch,cv2
STUDY=Path('runs/branchstudy')
CONFIG=Path('code/branch_plan.json')
def sha(file):
    with open(file,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def stamp():return datetime.datetime.now(datetime.UTC).isoformat(timespec='seconds')
def target(seed):return STUDY/str(seed)/'pairs'
def folder(seed):return Path('cache/branchstudy')/str(seed)
def fix():
    assert PROTOCOL==2
    root=STUDY/'plan.json'
    data=dict(plan=read_json(CONFIG),source=sha(CONFIG),base_release=sha('runs/crackpath2/release.json'),
              index=sha('data/index/manifest.json'),files={s:sha('code/'+s) for s in ['branch_data.py','branch_fit.py','branch_score.py']})
    if root.exists():
        spec=read_json(root)
        assert {k:spec[k] for k in data}==data,'The study design differs from its recorded version'
    else:
        write_json(root,dict(time=stamp(),**data))
    return read_json(root)['plan']
def transfer_lut(t0,t1):
    # Exact split at t1 (post branch) becomes the common split at t0.
    assert 1<t0<255 and 1<t1<255
    lut=np.r_[np.linspace(0,t0-1,t1),np.linspace(t0,255,256-t1)].round().astype(np.uint8)
    a=np.arange(256)
    assert np.array_equal(lut>=t0,a>=t1) and np.all(np.diff(lut.astype(int))>=0)
    return lut
def get_pre(row):
    return view(row,'finetune')
@torch.inference_mode()
def pairs(seed,split='fit',trial=False):
    assert split in ['fit','test']
    if not trial:
        fix()
        if split=='test':assert (STUDY/'seal.json').is_file()
    torch_setup(seed,.16)
    original=directory('segformer',seed)
    base=read_json(original/'meta.json')
    assert base['checkpoint']==model_hash('segformer',seed)
    out=(Path('tmp/branch_try')/str(seed)) if trial else folder(seed)
    out.mkdir(parents=True,exist_ok=True)
    post=Path('runs/finetune')/str(seed)
    assert (post/'done.json').exists()
    model,blob=checkpoint('segformer',seed,run=post)
    model.to(memory_format=torch.channels_last)
    lut=transfer_lut(base['thr'],blob['thr'])
    meta=dict(**base,second=model_hash('finetune',seed),post_threshold=blob['thr'],post_epoch=blob['epoch'],
              mapping=lut.tolist(),bs=8)
    if (out/'meta.json').exists():assert read_json(out/'meta.json')==meta
    else:write_json(out/'meta.json',meta)
    fit=select('train')
    val=select(['val','dev'])
    # Baseline FT evaluation processes val, dev, test and external together.
    # Include only val/dev inputs when preparing for fitting. Pad the tail to
    # match the 8-example evaluation batch. Only group-normalized/eval layers.
    if trial:sets=[val[:64]]
    elif split=='fit':sets=[fit,val]
    else:
        assert (Path('results/main/segformer_x4_plain_real')/str(seed)/'complete.json').is_file()
        all_rows=select(['val','dev','test','external'])
        is_hold=lambda r:r['split'] in ['test','external']
        # Preserve actual batching even if a new manifest interleaves splits.
        sets=[all_rows]
    count=0;t0=time.monotonic()
    with ThreadPoolExecutor(4) as pool,ThreadPoolExecutor(3) as writer:
        backlog=[]
        for rows in sets:
            for i in range(0,len(rows),128):
                space(11)
                block=rows[i:i+128]
                if split=='test' and not any(is_hold(r) for r in block):continue
                def missing(r):
                    return (split=='fit' or is_hold(r)) and not (out/cachekey(r)).is_file()
                if not any(missing(r) for r in block):continue
                it=pool.map(get_pre,block)
                for j in range(0,len(block),8):
                    group=block[j:j+8];x=[next(it) for _ in group]
                    if not any(missing(r) for r in group):continue
                    if split=='fit' and len(x)<8 and rows is val:x+=[x[-1]]*(8-len(x))
                    q,g=encode(model,torch.as_tensor(np.stack(x),device='cuda'))
                    q,g=q.cpu().numpy(),g.cpu().numpy()
                    for k,r in enumerate(group):
                        if not missing(r):continue
                        p,_,f,_=unpack(original/cachekey(r))
                        backlog.append(writer.submit(pack,out/cachekey(r),p,lut[q[k]],f,g[k]))
                        if len(backlog)>20:backlog.pop(0).result()
                        count+=1
                if i%512==0:print('pairs',seed,split,count,round(time.monotonic()-t0,2),flush=True)
        for w in backlog:w.result()
    rows=select(['train','val','dev'] if split=='fit' else ['test','external'])
    if not trial:
        assert all((out/cachekey(r)).exists() for r in rows)
        write_json(out/(split+'.json'),dict(count=len(rows),generated=count,seconds=time.monotonic()-t0,meta=sha(out/'meta.json')))
    print('specialized pairs',seed,split,count,round(time.monotonic()-t0,2),flush=True)
def build(seed,trial=False):
    if not trial:fix()
    torch.set_num_threads(1)
    cv2.setNumThreads(0)
    orig=directory('segformer',seed)
    src=Path('tmp/branch_try')/str(seed) if trial else folder(seed)
    out=src/'training' if trial else target(seed)
    out.mkdir(exist_ok=True,parents=True)
    meta=read_json(src/'meta.json')
    costs=read_json(orig/'cost_ms.json')
    if not trial:assert (src/'fit.json').is_file()
    write_json(out/'paired_meta.json',meta)
    for split in (['trial'] if trial else ['train','val','dev']):
        if (out/(split+'.npz')).exists():continue
        rows=select(['val','dev'])[:64] if trial else select(split)
        t=time.monotonic();graphs=[];npaths=0
        with gzip.open(out/(split+'_paths.csv.gz'),'wt',compresslevel=4) as f,ProcessPoolExecutor(6) as pool:
            w=csv.writer(f);w.writerow('image path_id start_index end_index length negative state max_gap_before max_gap_after'.split())
            for g,paths in pool.map(one,[(r,src,meta,costs[r['id']]) for r in rows],chunksize=4):
                graphs.append(g);w.writerows(paths);npaths+=len(paths)
        d=collate(graphs);ids=np.array([r['id'] for r in rows])
        if not trial:
            with np.load(Path('runs/graph_data')/str(seed)/(split+'.npz')) as base:
                for k in ['pre','raw','base','support']:
                    np.testing.assert_array_equal(d[k],base[k])
                np.testing.assert_array_equal(d['labels'][:,5],base['labels'][:,5])
                np.testing.assert_array_equal(ids,base['id'])
        assert np.isfinite(d['rewards']).all() and np.array_equal(d['base'],d['rewards'][:,0])
        np.savez_compressed(out/'partial.npz',id=ids,**d)
        (out/'partial.npz').replace(out/(split+'.npz'))
        record(out/'summary.jsonl',seed=seed,split=split,images=len(ids),paths=npaths,nodes=int(d['n'].sum()),edges=int(d['e'].sum()),
               sets=int(d['s'].sum()),pos_neg_counts=d['state_counts'].sum(0).tolist(),elapsed=time.monotonic()-t)
    if not trial:write_json(out/'done.json',dict(ok=True,checked_pre_only=True,proxy_cost=sha(orig/'cost_ms.json')))
if __name__=='__main__':
    key=sys.argv[1]
    if key=='fix':fix()
    elif key=='trial':pairs(3407,'fit',True);build(3407,True)
    elif key in ['fit','test']:pairs(int(sys.argv[2]),key)
    elif key=='supervise':build(int(sys.argv[2]))
    else:raise ValueError(key)
