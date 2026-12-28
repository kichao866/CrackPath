"""Post hoc exclusion certificates on the ten native CVM residuals.
Use --compact for NumPy-only verification from archived traces and starting masks.
Add --raw to compare these masks with the full prediction stores, and --source
to recompute all counts in the ten traces from the authors' CVM files.
--build constructs certificates for this archive, never changes any prediction.
"""
from journal_verify import ROOT,SEEDS,read,sha,rows
import os,sys,math,base64,json,hashlib,zlib
from functools import lru_cache
from collections import Counter
from contextlib import nullcontext
import numpy as np
AUD='results/audit/laser/'
OUT=AUD+'resolution.json'
CODE='code/laser_resolve.py'
W,H=512,624
N=W*H
D=sorted([(i,j) for i in range(-4,5) for j in range(-4,5) if i*i+j*j<=16],key=lambda p:(sum(v*v for v in p),p))
E=[(i,j) for i in range(-2,3) for j in range(-2,3) if abs(i)<2 or not j]
def d(p,q):return (p//W-q//W)**2+(p%W-q%W)**2
def around(p,steps):
    y,x=divmod(int(p),W)
    return tuple((y+i)*W+x+j for i,j in steps if 0<=y+i<H and 0<=x+j<W)
@lru_cache(30000)
def disk(p):return around(p,D)
def oval(p):return around(p,E)
def touching(p):return around(p,D[:9])
def owners(m):
    """Independent component flood, followed by the original tie order."""
    labels=np.zeros(N,'i4');count=0
    for p in np.flatnonzero(m).tolist():
        if labels[p]:continue
        count+=1;stack=[p];labels[p]=count
        while stack:
            v=stack.pop()
            for t in touching(v):
                if m[t] and not labels[t]:labels[t]=count;stack.append(t)
    grid=np.pad(labels.reshape(H,W),4)
    z=np.zeros((H,W),'i4')
    for i,j in reversed(D):
        q=grid[4+i:4+i+H,4+j:4+j+W]
        np.copyto(z,q,where=q>0)
    return z.ravel()
def ceiling(labels):
    grid=np.pad((labels!=0).reshape(H,W),4,constant_values=True)
    g=np.ones((H,W),bool)
    for v,w in D:g&=grid[4+v:4+v+H,4+w:4+w+W]
    return g.ravel()
def encode(m):
    return base64.b64encode(zlib.compress(np.packbits(m,bitorder='little').tobytes(),9)).decode('ascii')
def decode(b):
    a=zlib.decompress(base64.b64decode(b,validate=True))
    assert len(a)==N//8
    return np.unpackbits(np.frombuffer(a,np.uint8),bitorder='little')
def small(group):
    u=[divmod(p,W) for p in group]
    return all(max(x)-min(x)<=4 for x in zip(*u))
def search(a,lab,g,samples,need):
    """Construct a proof by direct exclusions, then component extensions.
    Trim to the ancestors of one lost required coverage witness."""
    pool=g.copy()
    decisions={}
    deps={}
    def rule(group,t):
        nb=set().union(*(touching(p) for p in group))
        forced={}
        for p in sorted(group):
            for u in disk(p):
                if u in forced:continue
                skip=set()
                for v in disk(u):
                    if v==p:
                        for w in sorted(forced):
                            if lab[w]!=lab[u] and d(w,u)>=9:
                                return [u,w],skip|forced[w]
                        forced[u]=skip
                        break
                    if g[v] and v not in nb:
                        if pool[v]:break
                        skip.add(v)
        if t<=0 or any(a[x] for x in group) or not small(group):return None
        boundary={v for v in nb-group if g[v]}
        dep={v for v in boundary if not pool[v]}
        moves={}
        for v in sorted(boundary-dep):
            nxt=rule(group|{v},t-1)
            if nxt is None:return None
            moves[str(v)],extra=nxt
            dep.update(extra)
        return moves,dep
    def attempt(p,depth):
        if not pool[p] or a[p]:return
        found=rule({p},depth)
        if found is not None:
            tree,anc=found
            assert anc<=set(deps)
            decisions[p]=tree;pool[p]=False
            deps[p]={p}|set().union(*(deps[z] for z in anc))
    def trim():
        assert sum(any(g[t] for t in oval(q)) for q in samples)==need
        choices=[]
        for i,u in enumerate(samples):
            sites={t for t in oval(u) if g[t]}
            if sites and sites<=set(deps):
                keep=set().union(*(deps[v] for v in sites))
                choices.append((len(keep),i,u,keep))
        if not choices:return None
        size,i,u,keep=min(choices)
        return dict(index=i,site=u,steps=[[p,pr] for p,pr in decisions.items() if p in keep])
    candidates=np.flatnonzero(g&~a.astype(bool)).tolist()
    while True:
        n=len(decisions)
        for p in candidates:attempt(p,0)
        if (proof:=trim()) is not None:return proof
        if len(decisions)==n:break
    for p in sorted(set().union(*(oval(q) for q in samples if not any(a[v] for v in oval(q))))):
        attempt(p,5)
        if (proof:=trim()) is not None:return proof
    raise ValueError('Undecided')
def check_exclusion(a,lab,g,proof):
    """Check universal quantifiers directly, without running search."""
    cap=g.copy();data=Counter()
    def verify(group,tree):
        if isinstance(tree,list):
            u,v=tree
            assert all(type(t) is int and 0<=t<N for t in [u,v])
            assert 9<=d(u,v)<=96**2 and lab[u]!=lab[v]
            for t in (u,v):
                # The first selected point exists within the radius. Any better
                # allowed winner is adjacent to that same connected set.
                for better in disk(t):
                    if better in group:break
                    if cap[better]:
                        assert any(d(better,q)<=2 for q in group)
                else:raise AssertionError('missing foreground witness')
            data['pairs']+=1
        else:
            assert isinstance(tree,dict) and not any(a[p] for p in group)
            assert small(group)
            border={q for p in group for q in touching(p) if q not in group and cap[q]}
            assert set(tree)=={str(q) for q in border}
            data['splits']+=1;data['cases']+=len(border)
            for q in sorted(border):verify(group|{q},tree[str(q)])
    for p,tree in proof['steps']:
        assert type(p) is int and 0<=p<N and cap[p] and not a[p]
        verify({p},tree)
        cap[p]=False;data['excluded_pixels']+=1
    u=proof['site']
    assert type(u) is int and 0<=u<N
    assert any(g[v] for v in oval(u)) and not any(cap[v] for v in oval(u))
    return data
def count(m,pts):return sum(any(m[t] for t in oval(p)) for p in pts)
def audit(build=False,raw=False,source=False):
    assert not source or raw
    if raw:from predictions import Reader
    if build:assert source and not (ROOT/OUT).exists()
    old=None if build else read(OUT)
    idx=read(AUD+'index.json')
    hashes={q['name']:q['sha256'] for q in read(AUD+'source.json')['Georgia']['files']}
    signatures={p:sha(p) for p in (CODE,AUD+'index.json',AUD+'source.json',AUD+'verified.json',AUD+'precision.json')}
    cases={};totals=Counter();occupied=set()
    for s in SEEDS:
        base=f'results/laser/native/{s}/'
        f=base+'vectors.npz'
        signatures[f]=sha(f)
        assert signatures[f]==read(AUD+f'integrity/native_{s}.json')['sha256']['vectors.npz']
        with np.load(ROOT/f,allow_pickle=False) as z, (Reader(ROOT/base) if raw else nullcontext()) as reader:
            trace=z['trace'];out=z['routes']
            assert len(trace)==6675 and list(z['methods'][[0,-1]])==['bicubic','rooted']
            assert list(z['id'])==[t['id'] for t in idx]
            active=trace[:,5].astype(bool)
            missed=active&(out[:,0,2]==0)
            eligible=missed&(trace[:,8]>0)
            assert not np.any((out[:,-1,2]>0)&missed&~eligible)
            assert not np.any((out[:,0,2]>0)&(out[:,-1,2]==0))
            totals['missed']+=int(missed.sum())
            totals['bound']+=int(eligible.sum())
            for j in np.flatnonzero(eligible).tolist():
                key=f'{s}_{j}'
                item=None if build else old['observations'][key]
                ix,b,u,v,n,valid,start,possible,cap=map(int,trace[j])
                rec=idx[ix];uid=rec['id']
                assert rec['ds']=='3DCrack' and (s,uid) not in occupied
                occupied.add((s,uid))
                path=rec['cvm'];pred=out[j]
                need=(n*7+9)//10
                assert (valid,start,cap)==(1,1,1) and d(u,v)>=9 and possible>=need
                assert pred[0,0]==pred[-1,0]==1 and pred[0,1]<need
                hit=bool(pred[-1,2])
                assert hit==(pred[-1,1]>=need)
                result=dict(seed=s,image=uid,branch=b,trace=j,length=n,required=need,
                            before=int(pred[0,1]),upper=possible,filled=int(pred[-1,1]),recovered=hit,cvm=hashes[path])
                if source:
                    assert sha(path)==hashes[path]
                    xy=read(path)['features'][b]['geometry']['coordinates']
                    assert len(xy)==n and all(0<=i<H and 0<=k<W for i,k in xy)
                    pts=[i*W+k for i,k in xy]
                    assert (u,v)==(pts[0],pts[-1])
                masks=[]
                for m in ['bicubic','rooted']:
                    blob=encode(reader.read(uid,m)) if build else item[m]
                    predmask=decode(blob)
                    if raw:assert np.array_equal(predmask,reader.read(uid,m).ravel())
                    masks.append(predmask);result[m]=blob
                a,r=masks
                lab=owners(a);after=owners(r);g=ceiling(lab)
                assert lab[u]!=0 and lab[u]==lab[v]
                assert (a<=r).all() and (r<=g).all()
                conv=np.zeros(int(after.max())+1,'i4')
                conv[after[a>0]]=lab[a>0]
                assert np.array_equal(np.sort(conv),np.arange(int(lab.max())+1))
                assert np.array_equal(conv[after],lab)
                if source:
                    assert [count(t,pts) for t in [a,r,g]]==[result['before'],result['filled'],possible]
                if hit:totals['attained']+=1
                else:
                    assert possible==need
                    proof=search(a,lab,g,pts,need) if build else item['proof']
                    assert 0<=proof['index']<n
                    if source:assert proof['site']==pts[proof['index']]
                    stats=check_exclusion(a,lab,g,proof)
                    result['proof']=proof;result['counts']=dict(stats)
                    totals.update(stats)
                    totals['impossible']+=1
                    print('excluded',s,uid,b,'sample',proof['index'],divmod(proof['site'],W),dict(stats),flush=True)
                cases[key]=result
    assert (totals['missed'],totals['bound'],totals['attained'],totals['impossible'])==(10357,10,5,5)
    result=dict(claim='Post hoc proof on native CVM observations. Under the nearest condition and no wholly new component fitting a 5x5 box, five is sharp. No re-selection of masks.',
        source='Zhang et al., 3DCrack, doi:10.21227/2etq-xh36 (https://zenodo.org/records/23681508). Selected vertex positions converted to zero-based row-major indices. See https://creativecommons.org/licenses/by/4.0/.',
        scope='Only the native 3DCrack Test vector inventory. Coordinates in original CVM files, their hashes and counts are the input facts. Add --source to reconstruct the ten traces.',
        files=signatures,observations=cases,totals=dict(totals))
    if not build:assert old==result
    print('CVM ceiling',dict(totals),'original masks:',raw,'source coordinates:',source,flush=True)
    return result
if __name__=='__main__':
    if not __debug__:raise ValueError('Enable assertions')
    build='--build' in sys.argv
    source=build or '--source' in sys.argv
    raw=source or '--raw' in sys.argv
    data=audit(build,raw,source)
    if build:
        target=ROOT/OUT
        if '--dry-run' not in sys.argv:
            with target.open('x',encoding='utf8',newline='\n') as f:json.dump(data,f,indent=2,allow_nan=False)
            audit()
