"""Pair the frozen pre-branch with each added post model; only the selected post-model fits new heads."""
from common import *
from complement_train import CP,ORDER,CFG,ARMS,folder,now,stamp,sha
from paired import encode,unpack,pack,cachekey,directory,model_hash,batch_restore
from branch_data import transfer_lut
from protocol import PROTOCOL
from networks import checkpoint
from restore import restore_model
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack,contextmanager
from unittest.mock import patch
import torch,cv2,sys
AUDIT=Path('results/audit/confirmation.json')
WHICH=CP/'choice.json'
def dest(arm,s):return CP/'graphs'/arm/str(s)
def data(arm,s):return Path('cache/complement')/arm/str(s)
def available(part):
    if part=='confirm':return read_json(AUDIT)
    return select(dict(screen=['val','dev'],fit=['train'],test=['test','external'],dev=['val','dev'])[part])
def root(stage,s):return Path('results/complement_'+stage)/str(s)
def selected():
    tag=read_json(WHICH)['choice']
    assert tag in ARMS[1:]
    return tag
def initial_lock():
    assert PROTOCOL==2
    names=['complement_pairs.py','complement_eval.py','complement_pick.py','multi_graph.py','branch_data.py','policy.py',
           'examples.py','operations.py','metrics.py','paths.cpp','paired.py','learn.py','crackpath.py','predictions.py','raw.py']
    files=[Path('code')/name for name in names]+[AUDIT]
    for s in ORDER:
        files.append(directory('segformer',s)/'cost_ms.json')
        for arm in ARMS:
            d=folder(arm,s)
            assert read_json(d/'done.json')['epochs']==6
            files.extend([d/'best.pt',d/'config.json',d/'done.json'])
    spec=dict(plan=stamp(),files={str(k):sha(k) for k in files},stages=[18,12,6,12])
    out=CP/'fit_lock.json'
    if out.exists():
        current=read_json(out);current.pop('locked_utc');assert spec==current
    else:
        assert not WHICH.is_file() and not any(CP.glob('graphs/*/*/*.pt'))
        assert not any(root('screen',s).joinpath('complete.json').exists() for s in ORDER)
        write_json(out,dict(locked_utc=now(),**spec))
    return sha(out)
def graph_lock():
    j=read_json(WHICH)
    assert j['fit_lock']==initial_lock() and selected() in ARMS[1:]
    for k,h in j['hashes'].items():assert sha(k)==h
    return sha(WHICH)
def seal():
    a=selected()
    spec=dict(choice=graph_lock(),files={})
    files=[Path('code')/k for k in ['complement_stats.py','complement_run.py','budgets.py','analysis_tables.py']]
    for s in ORDER:
        d=dest(a,s)
        for v in ['train','val','dev']:files.append(d/(v+'.npz'))
        complete=read_json(d/'done.json')
        assert complete['plan']==spec['choice']
        cfg=read_json(d/'config.json')
        assert cfg['epochs']==[18,12,6,12] and cfg['n']==2431 and cfg['val']==408
        for k,h in complete['weights'].items():
            f=d/(k+'.pt');assert sha(f)==h;files.append(f)
        files.extend([d/'done.json',d/'config.json',d/'paired_meta.json'])
        assert read_json(d/'paired_meta.json')['second']==sha(folder(a,s)/'best.pt')
    spec['files']={str(k):sha(k) for k in files}
    f=CP/'seal.json'
    if f.exists():
        old=read_json(f);old.pop('locked_utc');assert old==spec
    else:
        assert not any(root(t,s).joinpath('complete.json').exists() for t in ('dev','test','confirm') for s in ORDER)
        write_json(f,dict(locked_utc=now(),**spec))
    return sha(f)
def view(t):
    r,active,new=t
    if not active:return None
    if new:
        x,_=read_pair(r)
        return degrade(x,r['id'])
    p=Path('cache/sr/real')/(r['id']+'.png')
    return cv2.cvtColor(cv2.imread(str(p)),cv2.COLOR_BGR2RGB)
def space_path(arm,s,trial):
    return Path('tmp/complement')/arm/str(s) if trial else data(arm,s)
@torch.inference_mode()
def generate(s,part,trial=False):
    assert part in ['fit','screen','test','confirm'] and (not trial or part=='screen')
    if not trial:
        if part=='screen':initial_lock()
        elif part=='fit':graph_lock()
        else:seal()
    torch_setup(s,.17);cv2.setNumThreads(0)
    new=part=='confirm'
    original=Path('cache/confirmation')/str(s) if new else directory('segformer',s)
    meta=read_json(original/'meta.json')
    assert meta['checkpoint']==model_hash('segformer',s)
    post={}
    arms=[selected()] if part=='fit' else ARMS
    for a in arms:
        d=folder('regular' if trial else a,s)
        assert (d/'done.json').is_file()
        m,b=checkpoint('segformer',s,run=d)
        lut=transfer_lut(meta['thr'],b['thr'])
        out=space_path(a,s,trial)
        cfg=dict(plan='trial' if trial else sha(CP/'fit_lock.json'),seed=s,arm=a,thr=meta['thr'],post_threshold=b['thr'],
            scale=4,mode='plain',restore='real',checkpoint=meta['checkpoint'],second=sha(d/'best.pt'),mapping=lut.tolist(),bs=8)
        f=out/'meta.json'
        if not f.exists() or trial:write_json(f,cfg)
        else:assert read_json(f)==cfg
        if part=='fit':write_json(dest(a,s)/'paired_meta.json',cfg)
        post[a]=(m.to(memory_format=torch.channels_last),lut,out)
    ext=restore_model('real') if new else None
    act=available(part)
    if trial:act=act[:64]
    ids=set(r['id'] for r in act)
    # Preserve the original FT evaluation's batch index. Inactive positions never
    # load an image. All normalization modules are in evaluation mode.
    order=select(['val','dev','test','external']) if part in ('test','screen') and not trial else act
    t=time.monotonic();count=0;todo=[]
    def missing(r):
        return r['id'] in ids and (trial or any(not (d/cachekey(r)).exists() for _,_,d in post.values()))
    with ThreadPoolExecutor(4) as readers,ThreadPoolExecutor(3) as writers:
        for i in range(0,len(order),128):
            block=order[i:i+128]
            if not any(missing(r) for r in block):continue
            space(11)
            inp=readers.map(view,[(r,r['id'] in ids,new) for r in block])
            for j in range(0,len(block),8):
                g=block[j:j+8];seq=[next(inp) for r in g]
                if not any(missing(r) for r in g):continue
                source=next(x for x in seq if x is not None)
                x=torch.as_tensor(np.stack([v if v is not None else source for v in seq]),device='cuda')
                if new:x=batch_restore(ext,'real',x)
                pre={}
                for l,r in enumerate(g):
                    if r['id'] in ids:
                        p,_,f,_=unpack(original/cachekey(r))
                        pre[l]=(r,p,f)
                for a,(net,lut,d) in post.items():
                    q,h=encode(net,x);q=q.cpu().numpy();h=h.cpu().numpy()
                    for l,(r,p,f) in pre.items():
                        file=d/cachekey(r)
                        if not trial and file.exists():continue
                        todo.append(writers.submit(pack,file,p,lut[q[l]],f,h[l]))
                        if len(todo)>20:todo.pop(0).result()
                        count+=1
            if i%640==0:print(part,s,'paired',count,round(time.monotonic()-t,1),round(space(),2),flush=True)
        for z in todo:z.result()
    assert all((d/cachekey(r)).exists() for r in act for _,_,d in post.values())
    print(part,'complete',s,len(act),len(post),count,flush=True)
def clean(s,part):
    assert part in ['fit','screen','test','confirm']
    a=selected()
    if part=='fit':
        assert read_json(dest(a,s)/'done.json')['ok']
    else:
        actual='dev' if part=='screen' else part
        assert read_json(root(actual,s)/'complete.json')['seal']==seal()
    for k in ([a] if part=='fit' else ARMS):
        base=data(k,s)
        assert base.resolve().is_relative_to(ROOT/'cache/complement')
        for r in available(part):
            f=base/cachekey(r)
            assert f.resolve().parent==base.resolve() and not f.is_symlink()
            f.unlink(missing_ok=True)
@contextmanager
def graph_storage():
    # Reuse the exact multiscale graph learner on a different source of pairs.
    import multi_graph as graph
    with ExitStack() as stack:
        for name,fn in [('data_folder',dest),('cache_path',data),('graph_lock',graph_lock)]:
            stack.enter_context(patch.object(graph,name,fn))
        yield graph
def load(s):
    a=selected()
    with graph_storage() as learner:return learner.load(a,s)
if __name__=='__main__':
    cmd=sys.argv[1]
    if cmd=='lock':print(initial_lock())
    elif cmd=='seal':print(seal())
    else:
        s=int(sys.argv[2]);assert s in ORDER
        if cmd=='trial':generate(s,'screen',True)
        elif cmd in ['fit','screen','test','confirm']:generate(s,cmd)
        elif cmd=='labels':
            with graph_storage() as learner:learner.prepare(selected(),s)
        elif cmd=='train':
            with graph_storage() as learner:learner.fit(selected(),s)
            clean(s,'fit')
        else:raise KeyError(cmd)
