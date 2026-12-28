"""Independent tests for the label-free partition condition and the scalar decision."""
from common import *
from exchange import admissible,best,rank,codes,totals
from operations import choose_ops,skeleton_fields,apply
from scipy.ndimage import label
import cv2,itertools
cv2.setNumThreads(0)
def components(a):
    return label(a,np.ones((3,3),np.uint8))[0]
def preservation(x,y):
    common=(x!=0)&(y!=0)
    a=x[common].astype('int64');b=y[common].astype('int64')
    pairs=np.unique((a<<32)|b)
    n1=len(np.unique(a));n2=len(np.unique(b))
    return len(pairs)==n1==n2
def evaluate(a,ops,n):
    before=components(a)
    status=admissible(a,ops,n)
    for b,yes in enumerate(status):
        after=components(apply(a,ops,b))
        assert bool(yes)==preservation(before,after),(b,a,ops)
    return status
def unit():
    # Three possibilities at each pixel: inactive, permanent, signed toggle (either sign).
    checked=0;sets=0
    from itertools import product
    for t in product(range(4),repeat=6):
        rows=np.array(t).reshape(2,3)
        a=np.uint8(rows%2)
        change=(rows>1)
        ops=np.where(change,np.cumsum(change).reshape(2,3),0).astype(np.int32)
        status=evaluate(a,ops,int(change.sum()))
        checked+=1;sets+=len(status)
    p0=(np.array([[1,1,1],[0,0,0]],np.uint8))
    op=np.array([[0,1,0],[0,2,0]],np.int32)
    assert evaluate(p0,op,2).tolist()==[1,0,1,1]
    assert evaluate(apply(p0,op,1),op,2).tolist()==[1,0,0,0]
    g=np.random.default_rng(49931)
    cases=0;expanded=0;deterministic=0
    for i in range(140):
        shape=tuple(map(int,g.integers(11,48,2)))
        def draw():
            x=np.zeros(shape,np.uint8)
            for u,v in g.integers((0,0),shape[::-1],size=(int(g.integers(0,6)),2,2)):
                cv2.line(x,u,v,1,int(g.integers(1,4)))
            return x
        a,r=draw(),draw()
        ops,_=choose_ops(a,r,skeleton_fields(a),skeleton_fields(r))
        ops[ops>7]=0
        n=int(ops.max())
        good=evaluate(a,ops,n);expanded+=len(good);cases+=1
    for n in range(15):
        idx,k=codes(n)
        for j in range(15):
            d=totals(g.integers(-4,5,n));b=totals(g.integers(-4,5,n))
            allow=g.integers(0,2,len(idx),dtype=np.uint8);allow[0]=1
            for constraint in (True,False):
                def key(i):return (int(b[i])-(abs(int(d[i])) if constraint else 0),int(b[i]),-int(i).bit_count(),-i)
                reference=sorted((i for i,v in enumerate(allow) if v and key(i)[0]>0),key=key,reverse=True)
                assert best(b,d,allow,k,constraint)==(reference[0] if len(reference) else 0)
                assert rank(b,d,allow,k,constraint).tolist()==reference
                deterministic+=1
    for a,ops,n in [(np.zeros((1,3),np.uint8),np.array([[1,0,1]]),1),
                  (np.array([[1,0]],np.uint8),np.array([[1,1]]),1),
                  (np.zeros((3,1),np.uint8),np.array([[1],[0],[0]]),2)]:
        try:admissible(a,ops,n)
        except ValueError:pass
        else:raise AssertionError('accepted malformed move')
    return dict(pixel_grids=checked,grids_subsets=sets,random_grids=cases,random_subsets=expanded,ranking_cases=deterministic,negative_cases=3)
if __name__=='__main__':
    print(unit())
