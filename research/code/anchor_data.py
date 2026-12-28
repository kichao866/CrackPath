"""Exploratory 2 by 2 study of observable connectivity and analytic area effects.
Only the source data and CFD are materialised for learning/development.
"""
from common import *
from paired import directory,cachekey,unpack
from operations import MAX_N,MAX_E,make_graph
from _anchor_links import signatures
from examples import example_path
from concurrent.futures import ProcessPoolExecutor
import cv2,sys
cv2.setNumThreads(0)
SIDE=24
C=7
LOCAL=12
GLOBAL=10
D_X=56+GLOBAL+LOCAL
D_E=14+2*LOCAL
ROOT_A=Path('runs/observed')
CACHE=Path('cache/observed')
ORDER=[3407,42,2026]
ARMS=['plain_score','local_score','plain_counts','local_counts']
def boxes(gray,p,q,a,b,regions,n):
    # Include every changed pixel of each proposal, with contextual padding.
    output=np.zeros((MAX_N,C,SIDE,SIDE),np.uint8)
    maps=[p,q,a*255,b*255,None,gray,None]
    for i in range(n):
        ys,xs=np.where(regions==i+1)
        x1,x2=int(xs.min()),int(xs.max())+1
        y1,y2=int(ys.min()),int(ys.max())+1
        rim=max(8,int(round(.18*max(x2-x1,y2-y1))))
        sl=np.s_[max(0,y1-rim):min(gray.shape[0],y2+rim),max(0,x1-rim):min(gray.shape[1],x2+rim)]
        patch=gray[sl].astype(np.float32)
        residual=np.clip(127.5+45.*(patch-patch.mean())/max(patch.std(),5.),0,255).astype(np.uint8)
        mask=(regions[sl]==i+1).astype(np.uint8)*255
        for k,m in enumerate(maps):
            v=mask if k==4 else residual if k==6 else m[sl]
            output[i,k]=cv2.resize(v,(SIDE,SIDE),interpolation=cv2.INTER_AREA)
    return output
def features(p,q,lr,g,ops,a,b):
    # No reference or image identifier may be supplied to this function.
    n=len(g['nodes']);e=len(g['pairs'])
    z=signatures(a,ops,g['sets'][:1+n+e],n)
    assert z.shape==(1+n+e,LOCAL) and not z[0].any()
    xx=np.zeros((MAX_N,LOCAL),np.float32)
    xx[:n]=z[1:1+n]
    ee=np.zeros((MAX_E,LOCAL*2),np.float32)
    both=z[1+n:]
    ee[:e]=np.concatenate([both,both-xx[g['pairs']].sum(1)],1)
    pos=(ops==0)&(a==1);neg=(ops==0)&(a==0)
    f,d=int(pos.sum()),int(neg.sum())
    gr=cv2.resize(cv2.cvtColor(lr,cv2.COLOR_RGB2GRAY),a.shape[::-1],interpolation=cv2.INTER_CUBIC)
    gl=np.array([np.log1p(f),np.log1p(d),p[pos].sum()/max(1.,f*255.),np.log1p(p[neg].sum()/255.),
                 q[pos].sum()/max(1.,f*255.),np.log1p(q[neg].sum()/255.),np.log1p(a.sum()),np.log1p(b.sum()),
                 np.log1p((a!=b).sum()),float((a&b).sum()/max(1,(a|b).sum()))],dtype=np.float32)
    patch=boxes(gr,p,q,a,b,ops,n)
    return dict(gl=gl,ax=xx,ae=ee,patch=patch)
def targets(ops,a,y,n):
    # Pixel ownership is a training target, never passed to encode or choose.
    ids=ops.ravel()
    area=np.bincount(ids,minlength=MAX_N+1)[1:]
    true=np.bincount(ids,weights=y.ravel(),minlength=MAX_N+1)[1:]
    assert not area[n:].any() and (area[:n]>0).all() and np.all(true<=area)
    pos=(ops==0)&(a==1);neg=(ops==0)&(a==0)
    ft=int(y[pos].sum());miss=int(y[neg].sum())
    assert int(y.sum())==ft+miss+int(true.sum())
    return np.float32([ft,miss,*true])
def one(job):
    r,folder,thr=job
    assert r['split'] in ['train','val','dev']
    p,q,f,u=unpack(folder/cachekey(r))
    img,y=read_pair(r);lr=degrade(img,r['id'])
    g,o,a,b=make_graph(p,q,f,u,lr,thr)
    x=features(p,q,lr,g,o,a,b)
    x['truth']=targets(o,a,y,len(g['nodes']))
    return x,g['nodes'],g['pairs'],g['edges']
def produce(seed,split,small=False):
    assert split in ['train','val','dev']
    folder=directory('segformer',seed)
    thr=read_json(folder/'meta.json')['thr']
    data=np.load(example_path(seed)/(split+'.npz'))
    dest=CACHE/str(seed)
    path=dest/(split+'.npz')
    if not small and path.exists():return
    space(11.);dest.mkdir(parents=True,exist_ok=True)
    rows=select(split)
    if small:rows=rows[:18]+rows[-16:]
    lookup={v:i for i,v in enumerate(data['id'])}
    X,P,E=[data[k] for k in ('x','pair','edge')]
    t=time.monotonic()
    with ProcessPoolExecutor(5) as pool:
        out=[]
        for i,(v,x,p,e) in enumerate(pool.map(one,[(r,folder,thr) for r in rows],chunksize=5)):
            j=lookup[rows[i]['id']]
            np.testing.assert_array_equal(x,X[j,:len(x)])
            np.testing.assert_array_equal(p,P[j,:len(p)])
            np.testing.assert_array_equal(e,E[j,:len(e)])
            out.append(v)
            if (i+1)%500==0:print(seed,split,i+1,len(rows),round(time.monotonic()-t,2),flush=True)
    fields={k:np.stack([d[k] for d in out]) for k in out[0]}
    assert all(np.isfinite(v).all() for v in fields.values())
    a=fields['ax'][:,:,0:2];b=fields['ae'][:,:,LOCAL:LOCAL+2]
    stats=dict(split=split,images=len(rows),connection_nodes=int((a>0).sum()),contact_edges=int((abs(b)>.0001).sum()),
               valid_nodes=int(data['n'].sum()),valid_edges=int(data['e'].sum()))
    if not small:
        tmp=dest/(split+'.partial.npz')
        np.savez_compressed(tmp,id=np.array([r['id'] for r in rows]),**fields)
        tmp.replace(path)
        stats['seconds']=time.monotonic()-t
        stats['size']=path.stat().st_size
        (ROOT_A/str(seed)).mkdir(exist_ok=True,parents=True)
        write_json(ROOT_A/str(seed)/(split+'_data.json'),stats)
    print(seed,stats,flush=True)
def run():
    for opt in sys.argv[1:]:
        if opt=='trial':produce(3407,'train',True)
        else:
            for split in ('train','val','dev'):produce(int(opt),split)
if __name__=='__main__':run()
