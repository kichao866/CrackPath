"""Frozen-deployment replay of in- and out-of-fold trained downstream models."""
from cross_lock import *
from refit_fit import restore
from refit_eval import group
from learn import load_heads
from operations import budget_inputs,apply
from examples import inputs_from_arrays
from policy import choose,to_inputs,ranked_value
from protocol import PROTOCOL
from networks import checkpoint
from paired import encode,unpack,pack,cachekey
from restore import restore_model,restore_rgb
from capture_eval import source
from predictions import Writer,Reader
from raw import Output,evaluate_rows
from metrics import reference,transitions
from concurrent.futures import ProcessPoolExecutor,ThreadPoolExecutor
import tempfile,torch,cv2
cv2.setNumThreads(0)
KEYS=[a+'_'+m for a,m in product(ARMS,MODES_X)]
ACTIONS=['graph','independent','half']
BASELINES=['bicubic','union','crackpath']
NAMES=BASELINES+[k+'_'+w for k,w in product(KEYS,ACTIONS)]
assert len(NAMES)==21 and len(set(NAMES))==21
def prior(s,extra):
    return Path('results/acquisition/certified' if extra else 'results/certified')/str(s)
def rows(extra,trial):
    r=read_json(INDEX) if extra else select(['val','dev','test','external'])
    return [v for v in r if extra or v['split']=='val'][:16] if trial else r
@torch.inference_mode()
def stage(s,tmp,trial):
    torch_setup(s,.21)
    net,b=checkpoint('segformer',s)
    sr=restore_model('real')
    assert b['thr']==read_json(directory('segformer',s)/'meta.json')['thr']
    items=rows(True,trial)
    start=time.monotonic()
    with ThreadPoolExecutor(4) as reads,ThreadPoolExecutor(3) as saves:
        wait=[]
        for j in range(0,len(items),80):
            assert shutil.disk_usage(tmp).free>2*2**30
            block=items[j:j+80];it=reads.map(source,block)
            for i in range(0,len(block),8):
                sub=block[i:i+8]
                _,xs,bi=zip(*(next(it) for _ in sub))
                p,f=encode(net,torch.as_tensor(np.stack(bi),device='cuda'))
                output=restore_rgb(sr,'real',torch.as_tensor(np.stack(xs),device='cuda'))
                q,h=encode(net,output)
                for r,*arr in zip(sub,*[o.cpu().numpy() for o in (p,q,f,h)],strict=True):
                    wait.append(saves.submit(pack,tmp/cachekey(r),*arr))
                    if len(wait)>30:wait.pop(0).result()
        for task in wait:task.result()
    print('cache',s,len(items),round(time.monotonic()-start,2),flush=True)
def init(cache,s,extra,trial):
    global MODELS,RANKS,PRIOR,CACHE,THR,CFG,WEIGHTS,GRAPH
    cv2.setNumThreads(0);torch.set_num_threads(1)
    CACHE=cache
    THR=read_json(directory('segformer',s)/'meta.json')['thr']
    rel=read_json('runs/crackpath2/release.json')
    CFG=rel['search'];WEIGHTS=rel['gate']['weights']
    assert WEIGHTS==[0.,.005,.002,0.]
    PRIOR=Reader(prior(s,extra))
    GRAPH=load_heads(s,replay=False)[0]
    MODELS={};RANKS={}
    for a,m in product(ARMS,MODES_X):
        k=a+'_'+m
        arm='held' if trial else a
        folder=Path('tmp/cross_fit')/str(s)/arm/m if trial else head(s,a,m)
        MODELS[k],RANKS[k]=restore(s,arm,m,folder)
def inputs(r):
    return *unpack(CACHE/cachekey(r)),source(r)[1]
@torch.inference_mode()
def rank_heads(p,f,lr,cut,rankers,weights):
    pre,raw=budget_inputs(lr,p,f,cut)
    x=torch.from_numpy(pre.astype(np.float16))[None]
    y=torch.from_numpy(raw)[None]
    return {k:float(ranked_value(model(x,y),weights)[0]) for k,model in rankers.items()}
def priorities(r):
    p,_,f,_,lr=inputs(r)
    return rank_heads(p,f,lr,THR,RANKS,WEIGHTS)
def allocate(items,ranks):
    groups=defaultdict(list)
    for r in items:groups[group(r)].append(r['id'])
    assert len(items)==len(ranks)
    decisions={v:{} for v in ranks}
    for ids in groups.values():
        for k in KEYS:
            order=sorted(ids,key=lambda v:(-ranks[v][k],v))
            for j,v in enumerate(order):
                assert math.isfinite(ranks[v][k])
                t=decisions[v];t['rank_'+k]=ranks[v][k]
                t['order_'+k]=j;t['selected_'+k]=int(j<(len(ids)+1)//2)
    return decisions
@torch.inference_mode()
def edits(net,batch,cfg):
    z=net.encode(**{k:batch[k] for k in ('x','edge','pair','n','e')})
    for k,style in [('graph','multi'),('independent','independent')]:
        u,v=choose(net,batch,cfg,z,style)
        yield k,int(u.item()),float(v.item())
def predict(p,q,f,h,lr,ranks):
    g,reg,a,b=inputs_from_arrays(p,q,f,h,lr,THR)
    batch=to_inputs([g])
    bits,score=choose(GRAPH,batch,CFG)
    m={'bicubic':a,'union':a|b,'crackpath':apply(a,reg,int(bits.item()))}
    n=len(g['nodes'])
    meta=dict(n=n,e=len(g['edges']),s=len(g['sets']),diff=int(np.sum(a^b)),
              bits_crackpath=int(bits.item()),score_crackpath=float(score.item()))
    for k,net in MODELS.items():
        for style,key,v in edits(net,batch,CFG):
            assert 0<=key<1<<n and math.isfinite(v)
            name=k+'_'+style
            meta['bits_'+name]=key;meta['score_'+name]=v
            m[name]=apply(a,reg,key)
        m[k+'_half']=m[k+'_graph'] if ranks['selected_'+k] else a
    assert list(m)==NAMES
    return m,meta,b,reg,g
def score(pair):
    r,ranks=pair
    masks,rec,post,reg,g=predict(*inputs(r),ranks)
    uid=r['id']
    rec=dict(id=uid,group=r['group'],ds=r['ds'],stratum=group(r),**ranks,**rec)
    for k,m in [*((k,masks[k]) for k in BASELINES),('real',post)]:
        assert np.array_equal(PRIOR.read(uid,k),m),(uid,k)
    rgb,y=read_pair(r)
    # Match the training-library oracle. Evaluate only after all masks and choices are fixed.
    ref=reference(y);before,old=ref.quick(masks['bicubic']);after,new=ref.quick(post)
    a=transitions(old,new,ref.paths());npath=int(ref.details()[5])
    rewards=np.float32(ref.actions(masks['bicubic'],reg,g['sets']))[:,0]
    n,e=rec['n'],rec['e']
    diff=rewards[1:1+n]-rewards[0]
    inter=rewards[1+n:1+n+e]-rewards[0]-diff[g['pairs']].sum(1)
    v=dict(n=n,e=e,s=rec['s'],before=np.float32(before),after=np.float32(after),
           states=np.int32([np.bincount(a[:npath],minlength=4),np.bincount(a[npath:],minlength=4)]),
           maxgain=rewards.max()-rewards[0],positive=int((inter>1e-5).sum()),negative=int((inter<-1e-5).sum()))
    return evaluate_rows(r,rgb,y,masks,'bicubic',meta=rec),v
def run(s,extra,trial,cache):
    sig='trial' if trial else seal()
    dst=Path('tmp/cross_eval')/('extra' if extra else 'main') if trial else target(s,extra)
    if not trial and (dst/'complete.json').exists():
        assert read_json(dst/'complete.json')['seal']==sig
        return
    items=rows(extra,trial)
    assert len(items)==(16 if trial else 852 if extra else 6327)
    space(11.1)
    if extra:subprocess.run([sys.executable,'-u',__file__,'_pairs',str(s),str(cache),str(int(trial))],check=True)
    else:cache=directory('segformer',s)
    t=time.monotonic()
    with ProcessPoolExecutor(2 if trial else 7,initializer=init,initargs=(cache,s,extra,trial)) as pool:
        rankmap=dict(zip([r['id'] for r in items],pool.map(priorities,items,chunksize=8),strict=True))
        split=allocate(items,rankmap)
        print('allocation',s,extra,len(split),round(time.monotonic()-t,1),flush=True)
        with Output(dst) as out:
            if out.masks is None:out.masks=Writer(dst,out.stack)
            details=[]
            for i,(result,v) in enumerate(pool.map(score,[(r,split[r['id']]) for r in items],chunksize=4),1):
                out.write(result);details.append(v)
                if i%600==0:print('masks',s,extra,i,round(time.monotonic()-t,1),round(space(10.7),1),flush=True)
            assert out.count==len(items) and out.nrows==out.count*len(NAMES)
            fact=dst/'facts.npz'
            np.savez_compressed(fact,id=np.asarray([r['id'] for r in items]),**{k:np.stack([v[k] for v in details]) for k in details[0]})
            out.finish(dict(facts=sha(fact),seed=s,extra=extra,seal=sig,trial=trial,methods=NAMES,seconds=time.monotonic()-t,
                       prior=sha(prior(s,extra)/'complete.json'),mask_checks=4*len(items)))
    print('complete',s,extra,len(items),round(time.monotonic()-t,1),flush=True)
if __name__=='__main__':
    if sys.argv[1]=='_pairs':stage(int(sys.argv[2]),Path(sys.argv[3]),bool(int(sys.argv[4])))
    else:
        s=int(sys.argv[1]);trial='--trial' in sys.argv
        assert s in SEEDS and PROTOCOL==2
        shm=Path('/dev/shm')
        assert shm.is_dir() and shutil.disk_usage(shm).free>4*2**30
        with tempfile.TemporaryDirectory(prefix='CrackPath_cross_test_',dir=shm) as name:
            for extra in (True,False):run(s,extra,trial,Path(name))
