"""Exact or bounded search for additive masks preserving every nearest component.
No annotations, probabilities, external models or restoration calls. Usage:

    python code/rooted.py input_binary.png output_binary.png
    python code/rooted.py base.png output.png --allowed proposal.png

A returned mask always passes the nearest test. 'exact' reports optimality for
the stated grid-coverage objective. It does not certify the physical crack.
"""
import argparse,json,os,sys
from collections import deque
from pathlib import Path
import numpy as np
import cv2
cv2.setNumThreads(1)
B=np.uint8(np.sum((np.indices((9,9))-4)**2,axis=0)<=16)
H=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5))
ORDER=sorted((i*i+j*j,i,j) for i in range(-4,5) for j in range(-4,5) if i*i+j*j<=16)
REV=np.array([ORDER.index((d,-i,-j)) for d,i,j in ORDER])
assert len(ORDER)==49 and H.sum()==17
def sets_union(groups):
    s=set()
    for g in groups:s.update(g)
    return s
def links(a,b):
    """Stored labels of both masks in the input coordinate system."""
    k,l=cv2.connectedComponents(a,connectivity=8)
    n,r=cv2.connectedComponents(b,connectivity=8)
    if k!=n or (a>b).any():raise ValueError('Output is not a rooted expansion')
    owner=np.zeros(k,'i4');owner[r[a>0]]=l[a>0]
    if not np.array_equal(np.sort(owner),np.arange(k)):raise ValueError('Merged or isolated component')
    def nearest(lab):
        y,x=a.shape
        m=np.zeros_like(lab);p=np.pad(lab,4)
        for _,v,u in reversed(ORDER):
            block=p[4+v:4+v+y,4+u:4+u+x]
            np.copyto(m,block,where=block!=0)
        return m
    return nearest(l),nearest(owner[r])
class System:
    """Sets use flats of a grid with four extra rows and columns on each side."""
    def __init__(self,a,permission=None):
        h,w=a.shape
        old=cv2.connectedComponents(a,connectivity=8)[1]
        cover=cv2.dilate(a,H)
        active=cv2.dilate(a,B)
        pool=(cv2.erode(active,B,borderType=cv2.BORDER_CONSTANT,borderValue=1)^a)
        if permission is not None:pool&=permission
        pad=lambda x,n=0:np.pad(x,4,constant_values=n).ravel()
        self.shape=a.shape;self.start=int(cover.sum())
        old=pad(old);sites=pad(pool);covered=pad(cover,1)
        owner=old.copy();rank=np.zeros_like(old)
        order=np.array([i*(w+8)+j for _,i,j in ORDER])
        near=order[1:9]
        small=order[[max(abs(i),abs(j))<=2 and H[i+2,j+2]!=0 for _,i,j in ORDER]]
        pending=np.flatnonzero(pad(active^a))
        for level,step in enumerate(order[1:],1):
            if not len(pending):break
            label=old[pending+step];yes=label>0
            owner[pending[yes]]=label[yes];rank[pending[yes]]=level
            pending=pending[~yes]
        if len(pending):raise AssertionError('Unmatched point in disc')
        self.side={};self.prohibit={};self.dep={};self.bonus={}
        self.seed=set();self.reject=set()
        keys=np.flatnonzero(sites)
        for v in keys.tolist():
            lab=owner[v]
            t=v+near;original=old[t]>0
            if np.any(original & (owner[t]!=lab)):self.reject.add(v)
            if np.any(old[t]==lab):self.seed.add(v)
            t=t[sites[t]>0]
            self.side[v]=set(t[owner[t]==lab].tolist())
            self.prohibit[v]=set(t[owner[t]!=lab].tolist())
            q=v+small
            self.bonus[v]=set(q[covered[q]==0].tolist())
            self.dep[v]=[]
        # A wrong-owner candidate at s must be beaten by a better same-owner
        # candidate there if the original foreground alone cannot protect s.
        for block in range(0,len(keys),4096):
            t=keys[block:block+4096];anchor=t[:,None]+order
            i,j=np.where((owner[anchor]!=owner[t,None]) & (REV[None,:]<rank[anchor]))
            for x,y in zip(i,j,strict=True):
                v=int(t[x]);s=int(anchor[x,y]);u=s+order[:REV[y]]
                win=set(u[(owner[u]==owner[s]) & (sites[u]>0)].tolist())
                if not win:self.reject.add(v)
                else:self.dep[v].append(win)
        self.allowed=set(self.side)-self.reject
    def close(self,choices):
        """Greatest relaxed solution. The only omitted condition is a pair conflict."""
        while choices:
            ok={v for v in choices if all(not req.isdisjoint(choices) for req in self.dep[v])}
            got=self.seed & ok
            work=list(got)
            while work:
                v=work.pop()
                for w in self.side[v]:
                    if w in ok and w not in got:got.add(w);work.append(w)
            if len(got)==len(choices):return frozenset(got)
            choices=got
        return frozenset()
    def pieces(self,space):
        # Connect constraints, paths to foreground and any shared increments to the objective.
        e={v:set() for v in space};used={}
        for v in space:
            nbr=self.side[v]|self.prohibit[v]|sets_union(self.dep[v])
            for p in self.bonus[v]:nbr.add(used.setdefault(p,v))
            for j in nbr & space:
                e[v].add(j);e[j].add(v)
        live=set(space)
        for v in sorted(space):
            if v not in live:continue
            group={v};live.remove(v);work=[v]
            while work:
                x=work.pop();local=e[x]&live
                group.update(local);work.extend(local);live-=local
            yield frozenset(group)
    def score(self,s):
        return (len(sets_union(self.bonus[v] for v in s)),len(s),tuple(sorted(s,reverse=True)))
    def pair(self,s):
        return max(((len(self.prohibit[v]&s),-v) for v in s),default=(0,0))
    def optimise(self,block,cap):
        stack=[block];seen=set();best=(0,0,());solution=frozenset()
        while stack:
            s=stack.pop()
            if s in seen:continue
            value=self.score(s)
            if value<=best:continue
            if cap and len(seen)>=cap:return solution,len(seen),False
            seen.add(s)
            degree,t=self.pair(s)
            if degree==0:
                solution=s;best=value
            else:
                # Every feasible choice omits v or omits all its opponents.
                v=-t
                todo={self.close(s-{v}),self.close(s-self.prohibit[v])}
                stack.extend(sorted(todo,key=self.score))
        return solution,len(seen),True
    def solve(self,a,cap=4096):
        if cap<0:raise ValueError('State cap must be nonnegative')
        bound=self.close(self.allowed)
        used=set();exact=True;blocks=states=hard=0
        conflicts=sum(len(self.prohibit[v]&bound) for v in bound)//2
        if conflicts:
            for block in self.pieces(bound):
                x,n,ok=self.optimise(block,cap)
                used.update(x);states+=n;blocks+=1;exact&=ok
                hard+=int(n>1)
        else:
            used.update(bound)
        assert self.close(used)==used and self.pair(used)[0]==0
        def change(s):
            out=np.pad(a,4)
            if s:out.ravel()[list(s)]=1
            return np.ascontiguousarray(out[4:-4,4:-4])
        delta=self.score(used)[0];possible=self.score(bound)[0]
        m=change(used)
        assert int(cv2.dilate(m,H).sum())==self.start+delta
        return m,change(bound),dict(candidates=len(self.side),relaxed=len(bound),
                  conflicts=conflicts,blocks=blocks,branched=hard,states=states,exact=int(exact),
                  covered=self.start,possible=possible,gain=delta,dominates=int(delta==possible),added=len(used))
def fill(a,allowed=None,cap=4096):
    a=np.asarray(a)
    if a.ndim!=2 or not a.size or not np.all((a==0)|(a==1)):raise ValueError('Binary image expected')
    a=np.ascontiguousarray(a,dtype=np.uint8)
    if allowed is not None:
        if allowed.shape!=a.shape or not np.all((allowed==0)|(allowed==1)):raise ValueError('Invalid whitelist')
        allowed=np.uint8(allowed)
    m,upper,info=System(a,allowed).solve(a,cap)
    x,y=links(a,m)
    if not np.array_equal(x,y):raise ValueError('Nearest label changed')
    return m,upper,info
def read(path):
    a=cv2.imdecode(np.fromfile(path,np.uint8),cv2.IMREAD_UNCHANGED)
    if a is None or a.ndim!=2 or not set(np.unique(a)).issubset({0,1,255}):raise ValueError(path)
    return np.uint8(a>0)
if __name__=='__main__':
    if not __debug__:raise ValueError('Use assertions')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('base',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--allowed',type=Path,help='whitelist for additions only')
    p.add_argument('--limit',type=int,default=4096,help='maximum states per block, 0 is unrestricted')
    opt=p.parse_args()
    if opt.output.suffix.lower()!='.png':p.error('Output must be a fresh PNG file')
    mask,bound,record=fill(read(opt.base),read(opt.allowed) if opt.allowed else None,opt.limit)
    ok,data=cv2.imencode('.png',mask*255)
    if not ok:raise ValueError('PNG export failed')
    with opt.output.open('xb') as stream:stream.write(data.tobytes())
    print(json.dumps(record,indent=2))
