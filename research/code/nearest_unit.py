"""Small-grid enumeration for the bound using only the nearest matching rule."""
import math
import numpy as np
import cv2
from nearest import EL,DISC,regions,cost,pay
def pattern(shape):
    def pos(k):return np.minimum(np.arange(1,k+1,3),k-1)
    a=np.zeros(shape,np.uint8)
    a[np.ix_(*(pos(k) for k in shape))]=1
    return a
def blank(shape):
    empty=np.zeros(shape,np.uint8)
    allowed=math.ceil(shape[0]/3)*math.ceil(shape[1]/3)
    label,tab=regions(empty)
    assert tab.max()==allowed and tab[1].sum()==empty.size
    sparse=pattern(shape)
    assert sparse.sum()==allowed
    r,c=np.nonzero(sparse)
    assert cv2.connectedComponents(sparse,connectivity=8)[0]==allowed+1
    # A Cartesian product grid allows row and column nearest sites to be chosen independently.
    uf=[]
    for positions,n in [(np.unique(r),shape[0]),(np.unique(c),shape[1])]:
        d=np.abs(np.arange(n)[:,None]-positions)
        ids=np.argmin(d,axis=1)
        assert d.min(1).max()<=1 and np.bincount(ids).max()<=3
        uf.append(positions[ids])
    assert sparse[uf[0][:,None],uf[1][None,:]].all()
    assert cv2.dilate(sparse,EL).all()
    sample=np.unique(np.linspace(0,empty.size-1,31,dtype=np.int32))
    assert np.all(cost(empty,sample)[:,0]==allowed)
    return int(allowed)
def small(shape):
    h,w=shape;m=h*w;n=1<<m
    grid=np.array(list(np.ndindex(shape)),dtype='i4')
    d=np.sum((grid[:,None]-grid[None,:])**2,axis=-1)
    pairs=np.where(np.triu((d>=9)&(d<=96**2),1))
    ids=np.arange(n,dtype='<u8')
    bits=1<<np.arange(m,dtype='<u8')
    flat=np.uint8((ids[:,None]&bits)>0)
    order=np.argsort(d,axis=1,kind='stable')
    owner=[];cc=[];count=[];counts=[];relations=[];amount=[];prices=[]
    assert len(pairs[0])<64
    for x in flat:
        a=x.reshape(shape)
        k,l=cv2.connectedComponents(a,connectivity=8)
        have=x[order]&(np.take_along_axis(d,order,axis=1)<=16)
        selected=order[np.arange(m),np.argmax(have,axis=1)]
        nearest=np.where(have.any(axis=1),l.ravel()[selected],0)
        owner.append(nearest);cc.append(l.ravel());count.append(k-1)
        relations.append(int(np.uint64((nearest[pairs[0]]>0)&(nearest[pairs[0]]==nearest[pairs[1]]))@(np.uint64(1)<<np.arange(len(pairs[0]),dtype=np.uint64))))
        lab,v=regions(a)
        assert np.array_equal(nearest==0,lab.ravel()>0)
        costs=pay(np.arange(m),lab,v)
        assert np.array_equal(cv2.erode(cv2.dilate(a,DISC),DISC).ravel(),costs[:,0]==0)
        prices.append(costs[:,0])
        counts.append([np.where(lab.ravel()==j)[0] for j in range(1,len(v))])
        amount.append([int(v[j].max()) for j in range(1,len(v))])
    count=np.array(count);rel=np.array(relations,np.uint64);prices=np.stack(prices)
    owners=np.stack(owner);cc=np.stack(cc)
    valid=changed=0
    for i,a in enumerate(flat):
        ix=np.flatnonzero((rel&~rel[i])==0)
        valid+=len(ix)
        own=owners[ix];labels=cc[ix];x=flat[ix]
        paid=(x>a).sum(axis=1);lim=np.minimum(paid,count[ix])
        assert (np.max(prices[i]*x,axis=1)<=lim).all()
        new=(owners[i]==0)&(own>0)
        changed+=int(new.any(1).sum())
        for v,price in zip(counts[i],amount[i],strict=True):
            assert np.all(new[:,v].any(1)==new[:,v].all(1))
            assert np.all(lim[new[:,v].any(1)]>=price)
        # Any owner touching an originally unmatched point is contained in a 5x5 window about it.
        for j in np.where(owners[i]==0)[0]:
            selected=np.flatnonzero(new[:,j])
            if not len(selected):continue
            members=labels[selected,:]==own[selected,j,None]
            assert not np.any(members&((d[j]>=9)|(a>0)))
            assert np.all(members.any(1))
    return dict(shape=[h,w],tested=n*n,valid=valid,activated=changed)
def unit():
    sizes=[[k,v,blank((k,v))] for k,v in [(1,1),(2,5),(3,3),(5,7),(23,16),(511,513),(512,512)]]
    checks=[small(shape) for shape in [(1,11),(2,5)]]
    assert sum(x['tested'] for x in checks)==5242880 and sizes[-1][-1]==29241
    return dict(tiles=sizes,exhaustive=checks)
if __name__=='__main__':print(unit())
