"""Direct hybrid and block enumeration on small images, independent of the compiled zone finder."""
import itertools,sys
from allowance import solve,compute,feasible,lower,bits,edit
from scipy.ndimage import label
import numpy as np
def components(x):return label(x,np.ones((3,3),int))
def parts(a,m,p,g):
    u,n=components(a|m);u=u.ravel()
    possible=[set([i]) for i in range(n+1)]
    def join(v):
        allvals=set().union(*(possible[j] for j in v))
        for j in allvals:possible[j]=allvals
    for i,dist in enumerate(p):
        disc=np.flatnonzero((dist<=16)&(u>0))
        ids=sorted(set(u[disc]));wins=set()
        if len(ids)<2:continue
        anysupport=set();always=True
        # A joint assignment witnesses an owner iff it wins at some hybrid.
        for choice in itertools.product((0,1),repeat=len(ids)):
            mask=np.zeros_like(u)
            for j,b in zip(ids,choice):
                mask[u==j]=(m if b else a).ravel()[u==j]
            sites=disc[mask[disc]>0]
            if len(sites):wins.add(u[sites[np.argmin(dist[sites])]])
            providers=sites[g[i,sites]]
            anysupport.update(u[providers])
            if not len(providers):always=False
        join(wins)
        if not always:join(anysupport)
    indexed={};zones=np.zeros_like(u)
    for i in np.flatnonzero(a!=m):
        group=min(possible[u[i]])
        zones[i]=indexed.setdefault(group,len(indexed)+1)
    return zones.reshape(a.shape)
def geometry(mask,disk,ellipse):
    comp=components(mask)[0].ravel();hit=np.flatnonzero(comp)
    ref=np.zeros(len(comp),'i4')
    if len(hit):
        at=hit[np.argmin(disk[:,hit],axis=1)]
        ref[range(len(at))]=np.where(disk[np.arange(len(at)),at]<=16,comp[at],0)
    q=(ref[:,None]!=0)&(ref[:,None]==ref[None,:]);np.fill_diagonal(q,0)
    support=ellipse[:,hit].any(1)
    return q,support
def brute(f,cost,limits):
    candidates=[None]*(limits+1)
    for take in range(1<<len(cost)):
        value=sum(cost[j] for j in bits(take))
        for m in range(1<<limits):
            if not f(take,m):continue
            v=(-value,m.bit_count(),take,m)
            k=m.bit_count()
            if candidates[k] is None or v<candidates[k]:candidates[k]=v
    ans=[]
    for k in range(limits+1):
        v=min(a for a in candidates[:k+1] if a is not None)
        ans.append((-v[0],v[2],v[3]))
    return ans
def raw(a,m,nr,nc,exhaust):
    rc=np.array(list(np.ndindex(*a.shape)))
    diff=np.abs(rc[:,None,:]-rc[None,:,:]);disk=(diff**2).sum(-1)
    ellipse=((diff[:,:,0]<=1)&(diff[:,:,1]<=2))|((diff[:,:,0]==2)&(diff[:,:,1]==0))
    blocks=(rc[:,0]*nr//a.shape[0])*nc+rc[:,1]*nc//a.shape[1]
    n=nr*nc
    z,values,rules,answers,covers,_=compute(a,m,nr,nc)
    if exhaust:assert np.array_equal(z,parts(a,m,disk,ellipse))
    assert values==np.bincount(z.ravel())[1:].tolist()
    same,old=geometry(a,disk,ellipse)
    if len(values)>9:return 0,0
    cache={}
    for subset in range(1<<len(values)):
        b=edit(a,z,subset);relation,new=geometry(b,disk,ellipse)
        i,j=np.where(same^relation)
        conflicts=set((1<<int(u))|(1<<int(v)) for u,v in zip(blocks[i],blocks[j],strict=True))
        conflicts.update(1<<int(k) for k in blocks[old&~new])
        cache[subset]=conflicts
    def ok(t,k):
        feasible_raw=all(r&k for r in cache[t])
        assert feasible_raw==feasible(t,k,rules)
        return feasible_raw
    assert answers==brute(ok,values,n)
    greedy,naive=lower(values,covers,n)
    assert all(v>=max(g,a0) for (v,_,_),g,a0 in zip(answers,greedy,naive))
    return len(cache),len(cache)*(1<<n)
def tests():
    r=np.random.default_rng(263248)
    out=dict(images=0,hybrids=0,feasibility=0,programs=0,integer_cases=0)
    small=np.array([[j>>i&1 for i in range(6)] for j in range(64)],dtype='u1').reshape(-1,2,3)
    for a,m in itertools.product(small,repeat=2):
        z,q=raw(a,m,2,3,True);out['images']+=1;out['hybrids']+=z;out['feasibility']+=q
    for it in range(160):
        side=int(r.integers(3,14)),int(r.integers(4,19))
        a=np.uint8(r.random(side)<r.uniform(.01,.35))
        m=a^np.uint8(r.random(side)<r.uniform(.01,.18))
        z,q=raw(a,m,2,3,components(a|m)[1]<=6)
        assert z
        out['images']+=1;out['hybrids']+=z;out['feasibility']+=q
    for it in range(384):
        n=int(r.integers(3,8));p=int(r.integers(1,7))
        req=[];cost=[]
        for z in range(p):
            cost.append(int(r.integers(1,50)))
            force=sum((1<<i) for i in range(n) if r.random()<.15)
            edges=tuple((i,j) for i in range(n) for j in range(i) if r.random()<.3 and not (((force>>i)|(force>>j))&1))
            req.append((force,edges))
        ans,covers,info=solve(cost,req,n)
        assert ans==brute(lambda s,k:feasible(s,k,req),cost,n)
        out['programs']+=1;out['integer_cases']+=1<<(n+p)
    return out
if __name__=='__main__':
    d=tests()
    if '--write' in sys.argv:
        from allowance_lock import design,AUD,write_json
        design()
        write_json(AUD/'tests.json',d)
    print(d)
