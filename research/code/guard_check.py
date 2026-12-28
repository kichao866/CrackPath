"""Exhaustive 3x3 nested masks plus random grids. Independent check via all-pairs coordinates."""
from common import *
from scipy.ndimage import label
from itertools import product
from _guard import apply,verify
import cv2,sys
cv2.setNumThreads(0)
STENCIL=np.ones((3,3),'uint8')
MODE=['drop','forest','guard','fixed']
@lru_cache(maxsize=128)
def geom(shape):
    x=np.indices(shape).reshape(2,-1).T.astype('int16')
    return ((x[:,None]-x[None])**2).sum(axis=2,dtype=np.int16)
def original(mask):
    labs,n0=label(mask,STENCIL)
    a=mask.ravel()>0
    labs=labs.ravel()
    if not n0:return labs,np.zeros_like(labs),n0
    distances=geom(mask.shape)[:,a]
    best=distances.argmin(1)
    near=labs[a][best]
    near[distances.min(1)>16]=0
    return labs,near,n0
def exercise(a,e,p,q,counts):
    old,reach,n=original(a)
    for i,mode in enumerate(MODE):
        result=apply(a,e,p,q,mode)
        original_count,nout,_,new_reach=verify(a,result,mode)
        assert ((a<=result)&(result<=e)).all() and result.dtype==np.uint8
        shape,now,k=original(result)
        assert n==original_count and k==nout and k>=n
        owners=np.zeros(k+1,dtype='int32')
        owners[shape[old>0]]=old[old>0]
        assert (owners[shape[old>0]]==old[old>0]).all()
        if mode in ['guard','fixed']:
            assert np.all((reach==0)|(owners[now]==reach))
            assert ((reach==0)&(now>0)).sum()==new_reach
            if mode=='fixed':assert new_reach==0
        counts[i]+=int(result.sum()-a.sum())
        assert np.array_equal(result,apply(a,e,p,q,mode))
def run(short=False):
    start=time.monotonic()
    rng=np.random.default_rng(140042)
    counts=np.zeros(4,int);examples=0
    score=np.ones((3,3),np.uint8)*60
    for j,cell in enumerate(product(range(3),repeat=9)):
        if short and j%113:continue
        z=np.array(cell,dtype=np.uint8).reshape(3,3)
        exercise((z==2).astype(np.uint8),(z>0).astype(np.uint8),score,score,counts)
        examples+=1
    nr=64 if short else 1600
    for i in range(nr):
        shape=tuple(rng.integers(1,26,size=2))
        a=(rng.random(shape)<rng.uniform(0,.42)).astype(np.uint8)
        e=(a|(rng.random(shape)<rng.uniform(0,.65))).astype(np.uint8)
        x,y=rng.integers(0,256,size=(2,*shape),dtype=np.uint8)
        exercise(a,e,x,y,counts)
    assert (counts>0).all()
    # Show that the independent postcondition check rejects a merged bridge and a new island.
    src=np.zeros((10,28),'uint8');src[4,1]=src[4,25]=1
    bridge=src.copy();bridge[4,1:26]=1
    island=src.copy();island[8,13]=1
    caught=0
    for candidate,mode in [(bridge,'guard'),(bridge,'forest'),(island,'fixed')]:
        try:verify(src,candidate,mode)
        except ValueError:caught+=1
    assert caught==3
    result=dict(grid_3x3=examples,random_cases=nr,methods=MODE,outputs=4*(examples+nr),
         accepted=dict(zip(MODE,map(int,counts))),negative_tests=caught,time_s=time.monotonic()-start)
    if not short:write_json('results/audit/guard_check.json',result)
    print(result)
if __name__=='__main__':run('--trial' in sys.argv)
