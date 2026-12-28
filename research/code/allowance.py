"""Retain as many proposed edit pixels as a per-frame inspection cap permits.
No images or labels beyond the two input masks. Each output marks blocks to review.
Compile once with allowance_build.py. The combinatorial solver needs only the Python standard library.
"""
from functools import lru_cache
from fractions import Fraction
from pathlib import Path
import argparse,hashlib,json,time
def bits(m):
    m=int(m)
    while m:
        x=m&-m;yield x.bit_length()-1;m-=x
def unite(arr):
    r=0
    for x in arr:r|=int(x)
    return r
def minimal(s,t):return min(s,t,key=lambda k:(k.bit_count(),k))
def compact(graph,loss=0):
    # Remove loops and edges that a forced vertex already resolves.
    must=int(loss)
    for i,row in enumerate(graph):
        if int(row)>>i&1:must|=1<<i
    edges=[]
    for i,row in enumerate(graph):
        if must>>i&1:continue
        for j in bits(int(row)&~must&~((2<<i)-1)):edges.append((i,j))
    return must,tuple(edges)
def decode(pair):
    force,edges=pair
    g={}
    for i,j in edges:
        g[i]=g.get(i,0)|(1<<j);g[j]=g.get(j,0)|(1<<i)
    return int(force),g
def zone_options(problem,shared):
    """Every nondominated cover is represented by its shared bits and cheapest private completion."""
    force,g=decode(problem)
    @lru_cache(None)
    def solve(live):
        active=0
        for i in bits(live):
            if g[i]&live:active|=1<<i
        if not active:return (0,)
        pool=active&shared or active
        v=max(bits(pool),key=lambda x:(g[x]&active).bit_count())
        mine=1<<v;nei=g[v]&active
        take=[u|mine for u in solve(active^mine)]
        leave=[u|nei for u in solve(active&~(nei|mine))]
        if not active&shared:return (minimal(take[0],leave[0]),)
        keep={}
        for u in take+leave:
            ix=u&shared;keep[ix]=minimal(u,keep.get(ix,u))
        return tuple(keep.values())
    result=tuple(v|force for v in solve(sum(1<<i for i in g)))
    solve.cache_clear()
    return result
def costs(problems):
    seen=shared=0;vertices=[]
    for f,edges in problems:
        a=f|unite((1<<i)|(1<<j) for i,j in edges)
        shared|=seen&a;seen|=a;vertices.append(a)
    options=[zone_options(z,b&shared) for z,b in zip(problems,vertices,strict=True)]
    return options,vertices,shared
def solve(weights,problems,n=64):
    """Return the exact skyline of (retained pixels, selected zones, selected blocks) at all caps."""
    assert len(weights)==len(problems) and all(v>0 for v in weights)
    opts,vertices,shared=costs(problems)
    order=sorted(range(len(weights)),key=lambda i:(vertices[i].bit_length(),i))
    future=[0]
    for i in reversed(order):future.append(future[-1]|vertices[i])
    future.pop()
    # For the same paid count and same occupied frontier, every continuation
    # adds the same cost. Future zones have disjoint zone ids. Differences
    # between previous block masks lie strictly outside the frontier.
    live={(0,0):(0,0,0)};peak=1
    for i in order:
        frontier=future.pop()
        updated={}
        for gain,already,mark in live.values():
            for a in (None,*opts[i]):
                if a is None:value,pick,active=gain,already,mark
                else:value,pick,active=gain+weights[i],already|(1<<i),mark|a
                key=active.bit_count(),active&frontier
                prev=updated.get(key)
                if prev is None or value>prev[0] or (value==prev[0] and (pick,active)<prev[1:]):
                    updated[key]=(value,pick,active)
        live=updated
        peak=max(peak,len(live))
    best=(0,0,0);ans=[]
    for k in range(n+1):
        choice=live.get((k,0))
        if choice is not None and choice[0]>best[0]:best=choice
        ans.append(best)
    assert ans[-1][:2]==(sum(weights),(1<<len(weights))-1)
    canonical=[min(w,key=lambda m:(m.bit_count(),m)) for w in opts]
    return ans,canonical,dict(shared=shared.bit_count(),states=peak,options=sum(map(len,opts)))
def lower(weights,covers,n=64):
    """Greedy actual union and ordinary additive-cost knapsack, for objective comparison only."""
    prices=[v.bit_count() for v in covers]
    order=sorted(range(len(prices)),key=lambda j:(int(prices[j]>0),-Fraction(weights[j],max(prices[j],1)) if prices[j] else 0,j))
    greedy=[];naive=[0]*(n+1)
    for p,v in zip(prices,weights,strict=True):
        for k in range(n,p-1,-1):naive[k]=max(naive[k],naive[k-p]+v)
    for k in range(n+1):
        total=occupied=0
        for j in order:
            candidate=occupied|covers[j]
            if candidate.bit_count()<=k:occupied=candidate;total+=weights[j]
        greedy.append(total)
    return greedy,naive
def feasible(select,marks,problems):
    for j in bits(select):
        f,edges=problems[j]
        if f&~marks:return False
        if any(not ((marks>>i|marks>>v)&1) for i,v in edges):return False
    return True
def compute(initial,suggested,nr=8,nc=8):
    import numpy as np
    from _allowance import zones
    changes,weights,graph,loss=zones(initial,suggested,nr,nc)
    req=[compact(g,f) for g,f in zip(graph,loss,strict=True)]
    trace,covers,info=solve(weights,req,nr*nc)
    assert int((initial!=suggested).sum())==sum(weights)
    return changes,weights,req,trace,covers,info
def edit(initial,changes,which):
    import numpy as np
    toggle=np.zeros(int(changes.max())+1,'u1')
    for j in bits(which):toggle[j+1]=1
    return initial^toggle[changes]
def allocate(initial,suggested,cap):
    """Return the restricted mask and the minimum set of referral blocks (bit zero is top left)."""
    import numpy as np
    if initial.shape!=suggested.shape or initial.ndim!=2 or min(initial.shape)<8 or not 0<=cap<=64:raise ValueError('Expected matching grids at least 8x8 and budget 0..64')
    if any(not ((a==0)|(a==1)).all() for a in [initial,suggested]):raise ValueError('Use binary masks')
    initial=np.asarray(initial,'u1');suggested=np.asarray(suggested,'u1')
    changes,weights,req,answers,_,info=compute(initial,suggested)
    val,which,marks=answers[cap]
    assert feasible(which,marks,req) and marks.bit_count()<=cap
    after=edit(initial,changes,which)
    assert int((initial^after).sum())==val
    return after,marks,dict(cap=cap,proposed=sum(weights),retained=val,zones=len(weights),
        selected_zones=list(bits(which)),curve=[dict(allowed=k,required=q.bit_count(),pixels=v) for k,(v,z,q) in enumerate(answers)],**info)

def main():
    import numpy as np
    import tempfile
    from inspection import read,show,inspect,png
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('base',type=Path,nargs='?');p.add_argument('proposal',type=Path,nargs='?')
    p.add_argument('output',type=Path);p.add_argument('--blocks',type=int,default=2)
    p.add_argument('--demo',action='store_true')
    opt=p.parse_args()
    target=opt.output
    if target.exists():raise FileExistsError(target)
    if opt.demo:
        if opt.base or opt.proposal:p.error('demo takes only an output directory')
        a=np.zeros((512,512),np.uint8);raw=a.copy()
        for i,d in enumerate([4,9,16,12]):
            y=31+i*119;x=91+i*64
            a[y,x-20:x]=a[y,x+d:x+26]=1
            raw[y,x-20:x+26]=1
    else:
        if not opt.base or not opt.proposal:p.error('Supply two 8-bit binary masks')
        a,raw=read(opt.base),read(opt.proposal)
    t=time.perf_counter();m,marks,stats=allocate(a,raw,opt.blocks)
    seconds=time.perf_counter()-t
    answer,values=inspect(a,m)
    assert marks==answer['selected']
    report=dict(shape=list(a.shape),seconds=seconds,required=answer['selected'].bit_count(),
        grid='8 x 8. Index = floor(8*y/height)*8 + floor(8*x/width), origin top left',
        objective='Cover all changed nearest links between distinct anchors, plus all losses of sample coverage',
        interpretation='View both endpoints in the full frame. This is a referral map and does not assess physical continuity.',
        colours='Warm background marks selected blocks, darker for forced. Dark lines retained, teal added, red deleted.',
        masks={k:hashlib.sha256(x.tobytes()).hexdigest() for k,x in [('base',a),('proposed',m)]},
        sets={k:list(bits(x)) for k,x in answer.items() if not k.endswith('fails')},
        naive_fails=bool(answer['naive_fails']),margin_fails=bool(answer['margin_fails']))
    target.parent.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as stage:
        d=Path(stage)/'payload';d.mkdir()
        show(d,a,m,answer,values);png(d/'unrestricted.png',raw*255)
        (d/'review.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
        (d/'quota.json').write_text(json.dumps(stats,indent=2),encoding='utf-8')
        if target.exists():raise FileExistsError(target)
        d.rename(target)
    print('Blocks',report['required'],'cap',stats['cap'],'pixels',stats['retained'],'of',stats['proposed'])
if __name__=='__main__':main()
