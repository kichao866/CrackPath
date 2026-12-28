"""A necessary geometric bound. No feasible decision is inferred from this superset."""
from certified_check import DISC,ELLIPSE,Evidence,extended,rays,winner
from coherent_raster import Raster
import cv2,numpy as np
def envelope(a):
    """Owner-restricted closing per original component on a finite image."""
    count,k,stats,_=cv2.connectedComponentsWithStats(a,connectivity=8,ltype=cv2.CV_32S)
    H,W=a.shape
    near=cv2.dilate(a,DISC)
    pos=np.flatnonzero(near^a)
    owner=k.copy()
    if len(pos):
        padded=extended(k)
        owner.flat[pos]=np.concatenate([winner(padded[ix]) for ix in rays(pos,W)])
    extra=owner.copy()
    # All possible points carrying label v lie within its four-pixel halo.
    for v in np.unique(owner.flat[pos]):
        assert 0<v<count
        x,y,w,h=stats[v,:4]
        sl=np.s_[max(y-8,0):min(y+h+8,H),max(x-8,0):min(x+w+8,W)]
        foreground=np.uint8(k[sl]==v)
        support=cv2.dilate(foreground,DISC,borderType=cv2.BORDER_CONSTANT,borderValue=0)
        allowed=cv2.erode(support,DISC,borderType=cv2.BORDER_CONSTANT,borderValue=1)
        extra[sl][(owner[sl]==v)&(allowed==0)]=0
    assert np.array_equal(extra[a>0],k[a>0])
    return k,extra
def explicit(a):
    count,k=cv2.connectedComponents(a,connectivity=8)
    d4={v:cv2.dilate((k==v).astype('uint8'),DISC) for v in range(1,count)}
    y,x=np.nonzero(a)
    h,w=a.shape
    out=np.zeros_like(k)
    for r,c in np.ndindex(a.shape):
        g=(r-y)**2+(c-x)**2
        if not len(g) or g.min()>16:continue
        j=int(g.argmin());v=k[y[j],x[j]]
        p=np.zeros_like(a);p[r,c]=1
        if np.all(cv2.dilate(p,DISC)<=d4[v]):out[r,c]=v
    return out
def bounds(ids,extra,raster):
    """Report upper connectivity flags and the bits with eligible endpoints."""
    labels=ids.ravel()
    owners={};discs={}
    for k,d in raster.discs.items():
        h=labels[d];h=h[h>0]
        owners[k]=int(h[0]) if len(h) else 0
        discs[k]=set(h)
    whole=cv2.dilate((extra>0).astype('uint8'),ELLIPSE).ravel()
    first=joint=near=common=0
    per={}
    for a,b,bit,p in raster.routes:
        if p is None:continue
        if owners[a] and owners[a]==owners[b]:
            first|=bit
            if 10*np.count_nonzero(whole[p])>=7*len(p):near|=bit
        both=discs[a]&discs[b]
        if both:
            joint|=bit
            for k in both:
                if k not in per:per[k]=cv2.dilate((extra==k).astype('uint8'),ELLIPSE).ravel()
                if 10*np.count_nonzero(per[k][p])>=7*len(p):common|=bit;break
    return first,joint,near,common
def unit():
    rng=np.random.default_rng(429785)
    cases=0;added=0
    for shape in [(1,1),(3,17),(8,19),(21,18),(13,16)]:
        for q in [0,.02,.05,.1,.5,.8,1]:
            for i in range(3):
                a=(rng.uniform(size=shape)<q).astype(np.uint8)
                ids,e=envelope(a)
                assert np.array_equal(explicit(a),e)
                added+=int(((e>0)&(ids==0)).sum());cases+=1
    assert added>0
    return dict(cases=cases,admissible_new_pixels=added)
if __name__=='__main__':print(unit())
