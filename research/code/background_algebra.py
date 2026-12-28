"""Product-measure finite differences and deterministic maximization. No learning dependencies."""
from functools import lru_cache
import numpy as np
UNIT=1<<40  # max change of any coefficient by 0.5 / UNIT; p has denominator four
def transform(u,p):
    """Tensor product of [[1-p,p],[-1,1]], indexed by bit mask."""
    t=np.array(u,np.float64,copy=True)
    m=len(t);n=m.bit_length()-1
    assert m==1<<n and t.shape==(m,) and 0<=p<=1
    for j in range(n):
        a=t.reshape(-1,2,1<<j)
        a[:,1]-=a[:,0]
        a[:,0]+=p*a[:,1]
    return t
@lru_cache(40)
def design_matrix(n):
    codes=np.arange(1<<n)
    x=(codes[:,None]>>np.arange(n))&1
    return codes,x.astype(np.int8),x.sum(1)
def direct(u,n,k,p):
    """Independent integration of the mixed difference k, summing alternating signs."""
    codes,x,size=design_matrix(n)
    idx=codes[(codes&k)==0]
    other=n-int(k).bit_count()
    weight=np.power(p,size[idx])*np.power(1.-p,other-size[idx])
    assert abs(weight.sum()-1.)<1.e-13
    val=np.zeros(len(idx))
    mask=int(k)
    while True:
        val+=(-1 if (k^mask).bit_count()%2 else 1)*u[idx|mask]
        if not mask:break
        mask=(mask-1)&k
    return (weight*val).sum()
def encode(v):
    assert np.isfinite(v).all() and np.max(np.abs(v),initial=0)<4
    return np.rint(np.asarray(v,dtype=np.float64)*UNIT).astype(np.int64)
def poly(a,b,ij,p):
    """Vector of changes from the empty set. Each score is in units of 1/(4*UNIT)."""
    n=len(a)
    assert p in (0.,.25,.5) and len(ij)==len(b) and n<=14
    s,t=encode(a),encode(b)
    matrix=np.zeros((n,n),np.int64)
    u,v=ij.T
    i=np.minimum(u,v);j=np.maximum(u,v)
    assert ((i>=0)&(j<n)&(i<j)).all() and len(np.unique(i*n+j))==len(b)
    matrix[j,i]=4*t
    h=s*4
    np.add.at(h,i,-int(4*p)*t);np.add.at(h,j,-int(4*p)*t)
    y=np.zeros(1<<n,np.int64)
    for j in range(n):
        d=1<<j
        q=y[d:2*d]
        q[:]=y[:d]+h[j]
        for i in np.flatnonzero(matrix[j]):
            q.reshape(-1,2,1<<int(i))[:,1]+=matrix[j,i]
    linear=sum(1<<int(k) for k in np.flatnonzero(s>0))
    return linear,y
def check(u,n,ij,p):
    coeff=transform(u,p)
    val=(1<<np.arange(n))
    keys=(1<<ij[:,0])|(1<<ij[:,1])
    for k in [0,*val,*keys]:
        assert abs(direct(u,n,int(k),p)-coeff[k])<2.e-12
    a=coeff[val];b=coeff[keys]
    codes,x,_=design_matrix(n)
    s,y=poly(a,b,ij,p)
    assert s==np.argmax(x@encode(a))
    centred=x.astype('float64')-p
    left,right=ij.T
    pair=centred[:,left]*centred[:,right]
    exact=centred@a+pair@b
    assert np.allclose(exact-exact[0],y/(4*UNIT),rtol=0,atol=5.e-11)
    if p>0:
        w=np.where(x==1,p,1.-p).prod(1)
        r=(u-coeff[0]-exact)*w
        assert abs(sum(r))<1.e-11
        assert np.max(np.abs(r@centred),initial=0.)<1.e-11
        assert np.max(np.abs(r@pair),initial=0.)<1.e-11
    s=encode(a);t=encode(b)
    q=4*x@ s+((4*x[:,left]*x[:,right])-(x[:,left]+x[:,right])*int(4*p))@t
    assert np.array_equal(q,y)
def tests():
    rng=np.random.default_rng(279104)
    checks=0
    for n in [*range(10),11,13,14]:
        ij=np.array(np.triu_indices(n,k=1),dtype=np.int64).T
        for d in [0,len(ij)//2,min(42,len(ij))]:
            g=rng.permutation(ij)[:d]
            if d:g[::2]=g[::2,::-1]
            u=rng.uniform(-.2,1.,size=1<<n)
            for p in (0.,.25,.5):check(u,n,g,p);checks+=1
    u=np.zeros(8);u[7]=1.
    for p in (0.,.25,.5):
        np.testing.assert_array_equal(transform(u,p),[p**(3-x.bit_count()) for x in range(8)])
    # A pure two-edit synergy gives the same polynomial for all three contexts.
    for p in (0.,.25,.5):
        a,b=poly(np.array([p,p]),np.array([1.]),np.array([[1,0]]),p)
        assert b.tolist()==[0,0,0,4*UNIT]
    return checks
if __name__=='__main__':print(tests(),'direct, orthogonality and exact search checks')
