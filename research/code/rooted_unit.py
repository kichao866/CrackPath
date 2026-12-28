"""Exhaustive test through direct distance matrices and connected components."""
from rooted import fill
import cv2,numpy as np,math,json,itertools

def maps(shape):
    grid=np.array(list(np.ndindex(shape)))
    delta=grid[:,None]-grid[None,:]
    d=(delta**2).sum(2)
    halo=(abs(delta[:,:,0])<=2)&(abs(delta[:,:,1])<=2)&((abs(delta[:,:,0])<2)|(delta[:,:,1]==0))
    m=len(grid)
    patterns=np.arange(1<<m,dtype=np.int64)
    weights=1<<np.arange(m,dtype=np.int64)
    flat=((patterns[:,None]&weights)>0).astype('u1')
    hit=(flat@halo>0).sum(1)
    order=d.argsort(axis=1,kind='stable')
    owner=[];count=[]
    for x in flat:
        n,l=cv2.connectedComponents(x.reshape(shape),connectivity=8)
        ok=x[order] & (np.take_along_axis(d,order,axis=1)<=16)
        chosen=order[np.arange(m),ok.argmax(1)]
        label=np.where(ok.any(1),l.ravel()[chosen],0)
        # Canonical partition by the first *grid anchor* with this label.
        # No assumption about component labelling order.
        key=np.zeros(m+1,dtype=np.int32)
        for k in range(1,n):key[k]=np.flatnonzero(label==k)[0]+1
        owner.append(tuple(key[label]));count.append(n-1)
    return patterns,flat,weights,hit,owner
def small(shape):
    patterns,flat,bit,hit,owner=maps(shape)
    ids={};code=np.array([ids.setdefault(z,len(ids)) for z in owner])
    counts=valid=branched=limited=opt=extras=0
    example=None
    g=np.random.default_rng(721)
    for ix,x in enumerate(flat):
        a=x.reshape(shape);possible=patterns[(patterns&ix)==ix]
        ok=possible[code[possible]==code[ix]]
        counts+=len(possible);valid+=len(ok)
        masks=[None]
        if ix%13==0:masks.extend([g.integers(0,2,shape,dtype='u1') for _ in range(2)])
        for allow in masks:
            choices=ok if allow is None else ok[(ok&~(ix|int(allow.ravel()@bit)))==0]
            actual,relax,z=fill(a,allow,0)
            best=max(map(int,choices),key=lambda v:(int(hit[v]),v.bit_count(),v))
            union=int(np.bitwise_or.reduce(choices));lo=int(actual.ravel()@bit);up=int(relax.ravel()@bit)
            assert (lo&~union)==0 and (union&~up)==0 and (lo==best) and z['exact']
            assert z['dominates']==int(hit[up]==hit[lo]) and z['gain']==hit[lo]-hit[ix]
            assert z['possible']==hit[up]-hit[ix] and z['added']==int(flat[lo].sum()-x.sum())
            opt+=1;extras+=int(allow is not None)
            if z['branched']:
                branched+=1
                m,u,q=fill(a,allow,1)
                assert int(m.ravel()@bit) in choices
                limited+=int(not q['exact'])
                if example is None:example=(a.tolist(),actual.tolist(),z)
    assert counts==3**len(bit)
    return dict(shape=list(shape),ordered=counts,valid=valid,runs=opt,extra=extras,branch=branched,limit=limited,example=example)
def unit():
    q=[small(shape) for shape in ((1,11),(2,5),(3,3))]
    rng=np.random.default_rng(77561);n=hard=0
    # Larger patterns, including border points and multiple disconnected blocks.
    for h,w in ((1,37),(4,18),(9,11),(24,41),(19,19)):
        for p in (0,.025,.07,.20,.45,.90,1.):
            for _ in range(2):
                a=np.uint8(rng.random((h,w))<p)
                m,u,z=fill(a,cap=20)
                assert (a<=m).all() and (m<=u).all()
                if z['exact'] and z['conflicts']:
                    k,_,_=fill(a,cap=1);assert (a<=k).all()
                n+=1;hard+=int(z['branched']>0)
    return json.loads(json.dumps(dict(small=q,larger=n,search=hard)))
if __name__=='__main__':print(unit())
