"""Test the enumerator against the frozen slow path. Includes empty masks, ties and disconnected branches."""
from common import *
from metrics import reference
from _subset_paths import utility
from operations import skeleton_fields,choose_ops
import cv2
def check(y,base,op,name):
    n=int(op.max());ref=reference(y)
    fixed=utility(base,op,y,ref.paths(),ref.coords(),n)
    ids=np.arange(1<<n,dtype=np.int32)
    slow=np.asarray(ref.actions(base,op.astype(np.int32),ids))[:,[0,1,2,3,4,5,7,8]]
    np.testing.assert_allclose(fixed,slow,rtol=0,atol=2.e-14)
    return dict(name=name,shape=list(y.shape),n=n,sets=len(fixed),paths=len(ref.paths()),error=float(np.max(abs(fixed-slow))))
def unit():
    a=np.zeros((24,32),np.uint8);r=[]
    r.append(check(a,a,a,'empty'))
    x=a.copy();x[3,0:11]=1;x[3,16:32]=1
    y=x.copy();y[6,0:16]=1
    b=x.copy();b[3,:]=1;b[6,:]=1
    g=a.copy();g[3,11:16]=1;g[6,0:16]=2;g[6,16:]=3;g[3,:7]=4
    r.append(check(y,b,g,'ties'))
    r.append(check(x,a,g,'empty prediction'))
    r.append(check(a,b,g,'empty truth'))
    r.append(check(y,x,g,'border'))
    rng=np.random.default_rng(20263407)
    for j in range(128):
        shape=(int(rng.integers(21,64)),int(rng.integers(21,64)))
        def scene():
            m=np.zeros(shape,np.uint8)
            points=rng.integers([0,0],list(reversed(shape)),size=(int(rng.integers(1,7)),2,2))
            for p,q in points:cv2.line(m,p,q,1,int(rng.integers(1,4)))
            return m
        gt=scene();base=scene();alt=scene()
        op,_=choose_ops(base,alt,skeleton_fields(base),skeleton_fields(alt))
        op[op>8]=0
        r.append(check(gt,base,op,'case_'+str(j)))
    result=dict(images=len(r),subsets=sum(v['sets'] for v in r),max_error=max(v['error'] for v in r),tests=r)
    print(result['images'],result['subsets'],result['max_error'])
    write_json('results/audit/subset_check.json',result)
if __name__=='__main__':unit()
