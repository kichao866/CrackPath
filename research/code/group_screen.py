"""Exhaustive descriptor voting within each collection, then pixel registration.
For overlap grouping only. No masks, model scores or GT are inputs to this stage.
"""
from common import *
from registration_audit import gray,local_features,fit
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
from itertools import islice
import cv2,sys
cv2.setNumThreads(1)
def source_rows():
    f=Path('data/index/before_registration.json')
    rs=read_json(f) if f.exists() else select()
    return rs+[dict(r,split='whole',ds='CRACK500') for r in read_json('data/index/whole.json')]
def get_feature(r):
    y=gray(r,1550 if r['split']=='whole' else 484)
    n=1248 if r['split']=='whole' else 176
    return local_features(y,n)[1][:n].astype('float16')
def features(sets):
    t=time.time()
    base=Path('tmp/votes')
    base.mkdir(exist_ok=True)
    for ds in sets:
        rows=[r for r in source_rows() if r['ds']==ds]
        with ThreadPoolExecutor(6) as pool:feat=list(pool.map(get_feature,rows))
        size=[len(x) for x in feat]
        ids=np.array([r['id'] for r in rows])
        np.savez(base/(ds+'.part.npz'),ids=ids,n=np.int32(size),feat=np.vstack(feat))
        (base/(ds+'.part.npz')).replace(base/(ds+'.npz'))
        print('ready',ds,len(rows),sum(size),round(time.time()-t,2),flush=True)
def votes(ds):
    import torch
    torch_setup(3407,.20)
    t=time.time()
    source=Path('tmp/votes')/(ds+'.npz')
    while not source.exists():time.sleep(2)
    with np.load(source) as tmp:
        ids=tmp['ids'].tolist();size=tmp['n'];v=tmp['feat']
    rows=[r for r in source_rows() if r['ds']==ds]
    assert ids==[r['id'] for r in rows]
    indices=np.repeat(np.arange(len(ids)),size)
    mapping=torch.tensor(indices,device='cuda',dtype=torch.int32)
    x=torch.as_tensor(v,device='cuda')
    byid={r['id']:j for j,r in enumerate(rows)}
    pairs=Counter()
    def retrieve(flip=False):
        # A reflected gradient window can be screened by reversing rows and orientation bins.
        if flip:
            operand=x.reshape(-1,4,4,8).flip(1)[:,:,:,torch.tensor([0,7,6,5,4,3,2,1],device=x.device)].reshape(-1,128).contiguous()
        else:operand=x
        # Each shard is an independent second-nearest reference, improving recall when a
        # heavily overlapping training pair could suppress a cross-split match.
        for j in range(0,len(indices),36000):
            b=min(j+36000,len(indices))
            gal=x[j:b]
            if len(gal)<2:continue
            for i in range(0,len(indices),3072):
                a=min(i+3072,len(indices))
                score=operand[i:a]@gal.T
                # Drop exact self matches but allow adjacent crops in the same capture.
                l0,h0=max(i,j),min(a,b)
                if h0>l0:
                    k=torch.arange(l0,h0,device=x.device)
                    score[k-i,k-j]=-2.
                best,hit=score.max(1)
                score.scatter_(1,hit[:,None],-2.)
                nxt=score.max(1).values
                match=((1-best.float())<.56*(1-nxt.float())) & (best>.83)
                u=mapping[i:a];w=mapping[j+hit]
                keep=match & (u!=w)
                counts=(torch.minimum(u,w)*len(ids)+torch.maximum(u,w))[keep].cpu().tolist()
                pairs.update(counts)
                del score
                if i and i%98304==0:space(10)
    retrieve()
    normal=pairs.copy()
    if ds in DOMAINS:retrieve(True)
    output=[]
    for k,number in sorted(pairs.items()):
        i,j=divmod(k,len(ids))
        if number<6 or rows[i]['group']==rows[j]['group']:continue
        if rows[i]['split']=='whole':i,j=j,i
        output.append([ids[i],ids[j],normal[k],number-normal[k]])
    write_json('tmp/votes/'+ds+'_retrieval.json',output)
    print('retrieved',ds,len(ids),len(output),round(time.time()-t,2),round(torch.cuda.max_memory_allocated()/1e6),flush=True)
if __name__=='__main__':
    if sys.argv[1]=='extract':features(sys.argv[2:])
    elif sys.argv[1]=='votes':
        for ds in sys.argv[2:]:votes(ds)
