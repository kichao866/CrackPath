"""Decision refits at full and half quota. The half-quota metrics replay previously cached branches."""
from common import *
from refit_lock import seal,sha,ARMS,MODES_REF,ready,indexed,before,NAMES,data
from refit_cache import location,records
from refit_fit import restore
from refit_actions import decision,rank,forest_read,forest,commit,choose,budget_inputs
from policy import to_inputs
from operations import apply
from examples import inputs_from_arrays
from learn import load_heads
from paired import unpack,cachekey
from predictions import Reader,Writer
from raw import Output,evaluate_rows
from concurrent.futures import ProcessPoolExecutor
from capture_eval import source
import torch,cv2,sys
cv2.setNumThreads(0)
def group(r):
    return r['ds']+'_'+r['original_split'] if r['ds'] in ('LSU','Concrete400') else r['ds']+'_'+r['split']
def allocate(rows,priority):
    from collections import defaultdict
    per=defaultdict(list)
    for r in rows:per[group(r)].append(r['id'])
    assert len(priority)==len(rows)
    result={id:{} for id in priority}
    for items in per.values():
        for j,mode in enumerate(MODES_REF):
            order=sorted(items,key=lambda uid:(-priority[uid][j],uid))
            for ix,uid in enumerate(order):
                v=priority[uid][j]
                assert math.isfinite(v)
                result[uid]['rank_'+mode]=v
                result[uid]['order_'+mode]=ix
                result[uid]['selected_'+mode]=int(ix<(len(items)+1)//2)
    return result
def init(s,arm,extra,trial):
    global GRAPH,MODELS,RANKS,FOREST,PRIOR,PATH,CFG,THR,BRANCH,TRY
    torch.set_num_threads(1);cv2.setNumThreads(0)
    BRANCH=arm;TRY=trial
    PATH=location(s,arm,'try' if trial else 'extra' if extra else 'main')
    THR=read_json(PATH/'ready.json')['thr']
    CFG=read_json('runs/crackpath2/release.json')['search']
    PRIOR=Reader(before(s,extra))
    GRAPH=load_heads(s,replay=False)[0]
    MODELS={};RANKS={}
    for mode in MODES_REF:
        MODELS[mode],RANKS[mode]=restore(s,arm,mode,Path('tmp/refit_fit')/mode if trial else None)
    FOREST=forest_read((Path('tmp/refit_forest') if trial else ready(s,arm))/'forest.npz')
def inputs(r):
    p,q,f,h=unpack(PATH/cachekey(r))
    x=source(r)[1]
    return p,q,f,h,x
def priorities(r):
    p,_,f,_,lr=inputs(r)
    return [rank(RANKS[k],p,f,lr,THR) for k in MODES_REF]
@torch.inference_mode()
def predict(p,q,f,h,lr,thr,search,graph,nets,trees):
    g,reg,a,b=inputs_from_arrays(p,q,f,h,lr,thr)
    m,features,rec,batch=decision(g,reg,a,b,p,q,nets['context'],search)
    for k,head in [('transfer',graph),('isolated',nets['isolated'])]:
        bits,v=choose(head,batch,search)
        bits=int(bits.item());assert 0<=bits<1<<len(g['nodes'])
        rec['bits_'+k]=bits;rec['score_'+k]=float(v.item())
        m[k]=apply(a,reg,bits)
    delta=forest(trees,features)
    commit(m,rec,delta)
    return m,rec,features,reg
def score(pair):
    r,ranks=pair
    masks,rec,features,reg=predict(*inputs(r),THR,CFG,GRAPH,MODELS,FOREST)
    uid=r['id']
    rec=dict(id=uid,group=r['group'],ds=r['ds'],stratum=group(r),**ranks,**rec)
    for final in ('isolated','context','endpoint_gate'):
        suffix='context' if final=='endpoint_gate' else final
        masks[final+'50']=masks[final] if ranks['selected_'+suffix] else masks['bicubic']
    assert set(masks)==set(NAMES)
    if not TRY or r['split']=='val':
        for k,old in [('bicubic','bicubic'),('post','sr_'+BRANCH),('union','union_'+BRANCH),('transfer','transfer_'+BRANCH)]:
            assert np.array_equal(masks[k],PRIOR.read(uid,old)),(uid,k,int(np.sum(masks[k]^PRIOR.read(uid,old))))
    # The published masks and the reference are used only after every decision is made.
    rgb,y=read_pair(r)
    values=evaluate_rows(r,rgb,y,{k:masks[k] for k in NAMES},'bicubic',meta=rec)
    packed=hashlib.blake2b(reg.tobytes(),digest_size=16).hexdigest()
    return values,features,packed
def run(s,arm,extra,trial):
    mark='trial' if trial else seal()
    path=Path('tmp/refit_eval') if trial else indexed(s,arm,extra)
    if not trial and (path/'complete.json').exists():
        assert read_json(path/'complete.json')['seal']==mark
        return
    phase='try' if trial else 'extra' if extra else 'main'
    prior=before(s,extra)
    src=location(s,arm,phase)
    meta=read_json(src/'ready.json')
    assert (meta['seed'],meta['arm'],meta['phase'])==(s,arm,phase)
    if not trial:
        old=read_json(data(s,arm)/'cost.json')
        assert all(old[k]==meta[k] for k in ('lock','thr','post','arm','seed'))
    rows=records(phase)
    assert len(rows)==(16 if trial else 852 if extra else 6327)
    assert len(rows)==meta['images'] and len(set(r['id'] for r in rows))==len(rows)
    space(11.0)
    tic=time.monotonic()
    with ProcessPoolExecutor(2 if trial else 6,initializer=init,initargs=(s,arm,extra,trial)) as pool:
        rankmap=dict(zip([r['id'] for r in rows],pool.map(priorities,rows,chunksize=12),strict=True))
        what=allocate(rows,rankmap)
        print('quota',arm,s,phase,len(what),round(time.monotonic()-tic,2),flush=True)
        with Output(path) as out:
            if out.masks is None:out.masks=Writer(path,out.stack)
            features=[];hashes=[]
            iterator=pool.map(score,[(r,what[r['id']]) for r in rows],chunksize=4)
            for j,(v,x,h) in enumerate(iterator,1):
                out.write(v)
                features.append(x);hashes.append(h)
                if j%800==0:print('score',s,arm,phase,j,round(time.monotonic()-tic,1),round(space(10.8),2),flush=True)
            assert out.count==len(rows) and out.nrows==len(rows)*len(NAMES)
            f=path/'forest_inputs.npz'
            np.savez_compressed(f,id=np.array([r['id'] for r in rows]),features=np.stack(features),operation_hash=np.array(hashes))
            out.finish(dict(seed=s,arm=arm,acquisition=extra,seal=mark,trial=trial,methods=NAMES,
                seconds=time.monotonic()-tic,prior=sha(prior/'complete.json'),features=sha(f),post=meta['post'],thr=meta['thr']))
    print('scored',s,arm,phase,len(rows),flush=True)
if __name__=='__main__':
    s=int(sys.argv[1]);arm=sys.argv[2];trial='--trial' in sys.argv
    assert s in SEEDS and arm in ARMS
    for extra in ([False] if trial else [False,True]):run(s,arm,extra,trial)
