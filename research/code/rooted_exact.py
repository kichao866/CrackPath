"""Uncapped completion of the coverage-first rooted fill.

Apply to a binary mask with Python 3.11+, NumPy and OpenCV. No image, model
or annotation is read. Worst-case exponential search. Use rooted.py if a
strict budget of branch states per block is required.
"""
from rooted import System,read,links,np,cv2,sets_union,H,Path,argparse,json
from functools import lru_cache

class Exact(System):
    def parts(self,opt,core):
        const=sets_union(self.bonus[v] for v in core)
        rooted=self.seed|{v for v in opt if self.side[v]&core}
        edge={v:set() for v in opt}
        taken={}
        for v in opt:
            nbr=self.prohibit[v]&opt
            if v in rooted:nbr|=(self.side[v]&opt)-rooted
            else:nbr|=self.side[v]&opt
            for g in self.dep[v]:
                if not g&core:nbr|=g&opt
            for a in self.bonus[v]-const:nbr.add(taken.setdefault(a,v))
            for k in nbr-{v}:edge[k].add(v);edge[v].add(k)
        live=set(opt)
        for v in sorted(opt):
            if v not in live:continue
            group={v};live.remove(v);todo=[v]
            while todo:
                w=todo.pop();z=edge[w]&live
                live-=z;group|=z;todo.extend(z)
            yield frozenset(group)
    def run(self,a):
        self.states=0;self.pruned=0;self.splits=0
        @lru_cache(maxsize=8192)
        def choose(s):
            self.states+=1
            while True:
                hot={v for v in s if self.prohibit[v]&s}
                if not hot:return s
                # Any solution including v must survive removal of all its opponents.
                bad={v for v in hot if v not in self.close(s-self.prohibit[v])}
                if not bad:break
                self.pruned+=len(bad)
                s=self.close(s-bad)
            # Largest rooted subset with no conflict against any remaining pixel.
            # Union with this subset can only improve the lexicographic objective.
            core=self.close(s-hot)
            free=s-core
            chunks=list(self.parts(free,core))
            if len(chunks)>1:
                self.splits+=1
                return frozenset(sets_union(choose(self.close(g|core)) for g in chunks))
            degree=max(len(self.prohibit[v]&s) for v in hot)
            ties=sorted(v for v in hot if len(self.prohibit[v]&s)==degree)
            v=ties[len(ties)//2]
            branch=[self.close(s-self.prohibit[v]),self.close(s-{v})]
            low,high=sorted(branch,key=self.score)
            best=choose(high)
            if self.score(best)<self.score(low):
                best=max(best,choose(low),key=self.score)
            return best
        try:
            space=self.close(self.allowed)
            chosen=set()
            for b in self.pieces(space):chosen.update(choose(b))
        finally:choose.cache_clear()
        assert self.close(chosen)==chosen and self.pair(chosen)[0]==0
        out=np.pad(a,4)
        if chosen:out.ravel()[list(chosen)]=1
        m=np.ascontiguousarray(out[4:-4,4:-4])
        before,after=links(a,m)
        if not np.array_equal(before,after):raise ValueError('Nearest owner changed')
        gain=self.score(chosen)[0]
        assert gain==int(cv2.dilate(m,H).sum())-self.start
        return m,dict(states=self.states,splits=self.splits,rejected=self.pruned,
                      added=len(chosen),gain=gain,possible=self.score(space)[0])
def maximise(a,allowed=None):
    a=np.ascontiguousarray(a)
    if a.ndim!=2 or not a.size or a.dtype!=np.uint8 or a.max()>1:raise ValueError('Expected binary uint8')
    if allowed is not None and (allowed.shape!=a.shape or allowed.dtype!=np.uint8 or allowed.max()>1):
        raise ValueError('Bad whitelist')
    return Exact(a,allowed).run(a)
def unit():
    from rooted import fill
    from rooted_unit import small
    import rooted_unit as tests
    def rerun(a,allowed,cap):
        m,u,z=fill(a,allowed,cap)
        v,stats=maximise(a,allowed)
        if z['exact']:assert np.array_equal(m,v)
        return m,u,z
    try:
        tests.fill=rerun
        n=sum(small(s)['runs'] for s in [(1,11),(2,5),(3,3)])
    finally:tests.fill=fill
    rng=np.random.default_rng(275)
    added=equal=split=0
    for h,w in [(7,8),(10,12),(15,17)]:
        for p in [.03,.06,.14,.21,.31]:
            for _ in range(6):
                a=np.uint8(rng.random((h,w))<p)
                v,t=maximise(a)
                m,u,z=fill(a,cap=2500)
                f=lambda x:(int(cv2.dilate(x,H).sum()),int(x.sum()),tuple(np.flatnonzero(x)[::-1]))
                assert f(v)>=f(m)
                if z['exact']:
                    assert np.array_equal(m,v);equal+=1
                added+=1;split+=int(t['splits']>0)
    return dict(tiny=n,larger=added,comparable=equal,decomposed=split)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('base',type=Path,nargs='?')
    p.add_argument('output',type=Path,nargs='?')
    p.add_argument('--allowed',type=Path)
    p.add_argument('--test',action='store_true')
    a=p.parse_args()
    if a.test:print(unit())
    else:
        if not a.base or not a.output or a.output.suffix.lower()!='.png':p.error('Specify input and new output PNG')
        m,info=maximise(read(a.base),read(a.allowed) if a.allowed else None)
        ok,payload=cv2.imencode('.png',m*255)
        if not ok:raise ValueError('PNG export failed')
        with a.output.open('xb') as f:f.write(payload.tobytes())
        print(json.dumps(info,indent=2))
