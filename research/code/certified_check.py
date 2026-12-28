"""Read-only raster certificate, independent of the greedy traversal in certified.cpp.
Check a bijection between component labels and all three geometric invariants.
"""
import cv2,numpy as np
from functools import lru_cache
from _certified import protect
cv2.setNumThreads(0)
DISC=np.uint8(np.sum((np.indices((9,9))-4)**2,axis=0)<=16)
ELLIPSE=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5))
@lru_cache(32)
def offsets(w):
    coordinates=sorted((int(y*y+x*x),int(y),int(x)) for y,x in np.argwhere(DISC)-4)
    jumps=np.array([y*(w+8)+x for _,y,x in coordinates],np.int64)
    small=np.array([max(abs(y),abs(x))<=2 and ELLIPSE[y+2,x+2] for _,y,x in coordinates],bool)
    assert small.sum()==ELLIPSE.sum()
    return jumps,small
def extended(x):return np.pad(x,4).ravel()
def rays(indices,w,step=3072):
    off,_=offsets(w)
    for j in range(0,len(indices),step):
        y,x=np.divmod(indices[j:j+step],w)
        yield ((y+4)*(w+8)+x+4)[:,None]+off
def winner(labels):
    return labels[np.arange(len(labels)),(labels>0).argmax(1)]
def pairs(a,scale):
    # Ordered pairs of (row in this chunk, label), duplicates removed.
    return np.unique(a.astype(np.int64)+np.arange(len(a),dtype=np.int64)[:,None]*scale)
class Evidence:
    def __init__(self,a):
        self.mask=a.copy()
        self.h,self.w=a.shape
        self.k,self.ids=cv2.connectedComponents(a,connectivity=8,ltype=cv2.CV_32S)
        self.padded=extended(self.ids)
    def verify(self,m):
        assert m.dtype==np.uint8 and m.shape==self.mask.shape and m.max()<=1
        if np.array_equal(m,self.mask):return 0
        k,new=cv2.connectedComponents(m,connectivity=8,ltype=cv2.CV_32S)
        assert k==self.k
        # Correspondence forced by the original nearest component of each output pixel.
        fg=np.flatnonzero(m)
        a=self.ids.ravel()[fg]
        added=fg[a==0]
        if len(added):
            a[a==0]=np.concatenate([winner(self.padded[ix]) for ix in rays(added,self.w)])
        assert np.all(a>0)
        rev=np.zeros(k,np.int32)
        b=new.ravel()[fg]
        rev[b]=a
        assert np.array_equal(rev[b],a) and np.array_equal(np.sort(rev),np.arange(k))
        candidate=extended(rev[new])
        # Outside this dilation all neighbours, memberships and distances are unchanged.
        points=np.flatnonzero(cv2.dilate(m^self.mask,DISC))
        _,small=offsets(self.w)
        for ix in rays(points,self.w):
            old=self.padded[ix];now=candidate[ix]
            assert np.array_equal(winner(old),winner(now))
            # Label 0 is background. Add it to every row before comparing sets.
            old4=np.pad(old,((0,0),(0,1)));new4=np.pad(now,((0,0),(0,1)))
            assert np.array_equal(pairs(old4,k),pairs(new4,k))
            x=pairs(old[:,small],k);y=pairs(now[:,small],k)
            assert np.isin(x[x%k!=0],y,assume_unique=True).all()
        return len(points)
def brute(a,m):
    """Direct full-image dilation of every component, and a Python scan of every anchor."""
    def nearest(labels):
        H,W=labels.shape
        fg=np.flatnonzero(labels)
        targets=[]
        for i in range(H*W):
            y,x=divmod(i,W)
            d=(fg//W-y)**2+(fg%W-x)**2
            targets.append(0 if not len(d) or d.min()>16 else int(labels.ravel()[fg[d.argmin()]]))
        return np.array(targets)
    n,b=cv2.connectedComponents(a,connectivity=8)
    k,c=cv2.connectedComponents(m,connectivity=8)
    assert n==k
    f=nearest(b);g=nearest(c)
    h=np.zeros(k,np.int32)
    h[g]=f
    assert np.array_equal(h[g],f) and np.array_equal(np.sort(h),np.arange(n)) and h[0]==0
    for j in range(1,k):
        p=np.uint8(b==h[j]);q=np.uint8(c==j)
        assert np.array_equal(cv2.dilate(p,DISC),cv2.dilate(q,DISC))
        assert np.all(cv2.dilate(p,ELLIPSE)<=cv2.dilate(q,ELLIPSE))
def unit():
    rng=np.random.default_rng(92631)
    cuts=adds=anchors=cases=0
    for i in range(104):
        shape=tuple(map(int,rng.integers(1,23,size=2)))
        a=(rng.uniform(size=shape)<rng.uniform()).astype(np.uint8)
        b=(rng.uniform(size=shape)<rng.uniform()).astype(np.uint8)
        if i==0:
            a=np.ones((16,16),np.uint8);b=a.copy();b[4:9,5:9]=0
        if i==1:
            b=np.ones((17,17),np.uint8);a=b.copy();a[7,7]=0
        if i==2:
            a=np.zeros((9,17),np.uint8);a[4,2:8]=1;a[4,9:15]=1;b=a.copy();b[4,8]=1
        req=np.stack([a,b,a|b,a&b,np.ones_like(a),np.zeros_like(a),b])
        s=protect(a,req,[0,0,0,0,0,0,1])
        assert np.array_equal(s[0],a)
        if i==1:assert np.array_equal(s[1],b)
        if i==2:assert np.array_equal(s[1],a)
        witness=Evidence(a)
        for before,m in zip(req,s,strict=True):
            assert not ((m^a)&~(before^a)).any()
            witness.verify(m);brute(a,m)
            adds+=int((m&(1-a)).sum());cuts+=int((a&(1-m)).sum())
            anchors+=a.size;cases+=1
    assert adds>0 and cuts>0
    return dict(masks=cases,added=adds,removed=cuts,anchors=anchors)
if __name__=='__main__':print(unit())
