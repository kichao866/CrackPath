"""Construct additional nearest-only feasible masks. These are post hoc witnesses.
Model-free integer feasibility for a handful of reference paths. Using the targets
makes the witnesses non-deployable. Optimality of the numerical solver is not
needed. The final proof uses the saved pixels alone and an independent checker.
"""
from nearest_stats import ROOT,D,source,get
from pathlib import Path
import json,math,sys,itertools
from collections import defaultdict
import numpy as np
import cv2
from inspection import raster
from nearest import DISC,EL
from scipy.optimize import milp,Bounds,LinearConstraint
from scipy.sparse import coo_matrix
N=512
OFF=sorted([(y,x) for y,x in itertools.product(range(-4,5),repeat=2) if y*y+x*x<=16],key=lambda t:(sum(k*k for k in t),t))
ELPOS=[(int(y)-2,int(x)-2) for y,x in np.argwhere(EL)]
def around(p,zone=OFF):
    y,x=divmod(p,N)
    for v,u in zone:
        if 0<=y+v<N and 0<=x+u<N:yield int((y+v)*N+x+u)
def example():
    source_rows=list(source(D+'routes.csv.gz'))
    wanted=get(D+'verified.json')['residuals']
    with np.load(ROOT/(D+'pack.npz')) as archive:
        names=archive['id'].tolist()
        masks=archive['masks'];x=archive['x']
    left=[]
    for j in wanted:
        panel,seed,k,r=j
        found=[int(a['case']) for a in source_rows if a['panel']==panel and int(a['seed'])==seed and a['id']==k and int(a['route'])==r]
        assert len(found)==1
        left+=found
    for i in sorted(set(left)):
        a=np.unpackbits(masks[i,0],axis=-1,bitorder='little')
        chosen=[]
        for r in source_rows:
            if int(r['case'])!=i or int(r['price'])!=0:continue
            off=int(r['offset']);n=int(r['samples'])
            assert names[i]==r['id']
            chosen.append((int(r['route']),x[off:off+n].tolist(),int(r['need'])))
        yield i,a,chosen
class Task:
    def __init__(self,a,goals):
        initial=a.ravel()
        lab,covered=raster(a)
        closed=cv2.erode(cv2.dilate(a,DISC),DISC)
        cells=np.flatnonzero((closed>a).ravel()).tolist()
        index={q:i for i,q in enumerate(cells)}
        self.nextvar=len(index);self.a=a;self.index=index;self.cells=cells
        self.constraints=set()
        for x,j in index.items():
            group=lab[x];assert group
            for p in around(x,OFF[1:9]):
                if group==lab[p] or not initial[p]:continue
                self.add([j],[],0)
            for p in around(x,OFF[1:9]):
                if group==lab[p] or p not in index:continue
                self.add([j,index[p]],[],1)
            # If x would have the wrong label at s, it must be beaten by
            # an earlier point with the original winner's label there.
            for s in around(x):
                if lab[s]==group:continue
                assert lab[s]>0
                win=[]
                for p in around(s):
                    if p==x:
                        self.add([j],win,0);break
                    if lab[p]==lab[s]:
                        if initial[p]:break
                        if p in index:win.append(index[p])
        self.targets=[]
        for r,line,n in goals:
            already=sum(int(covered.ravel()[y]) for y in line)
            assert already<n
            terms=[]
            for p in line:
                if covered.ravel()[p]:continue
                allowed=[index[u] for u in around(p,ELPOS) if u in index]
                if allowed:
                    new=self.nextvar;self.nextvar+=1
                    self.add([new],allowed,0);terms.append(new)
            assert len(terms)+already>=n
            self.add([],terms,already-n)
            self.targets.append((r,line,n))
    def add(self,lhs,rhs,b):
        self.constraints.add((tuple(sorted(lhs)),tuple(sorted(rhs)),int(b)))
    def solve(self,maximise=False):
        for step in range(300):
            ri=[];ci=[];z=[];bound=[]
            for i,(l,r,upper) in enumerate(sorted(self.constraints)):
                ri.extend([i]*(len(l)+len(r)));ci.extend(l+r)
                z.extend([1]*len(l)+[-1]*len(r));bound.append(upper)
            lhs=coo_matrix((z,(ri,ci)),shape=(len(bound),self.nextvar),dtype=np.float64).tocsc()
            assert lhs.shape[1]>=len(self.cells)
            weight=np.zeros(self.nextvar)
            weight[:len(self.cells)]=-1 if maximise else 1
            result=milp(weight,integrality=1,bounds=Bounds(0.,1.),constraints=LinearConstraint(lhs,-np.inf,bound),options={'time_limit':60.})
            if result.x is None:return dict(reason=result.message,step=step)
            x=np.uint8(result.x>.5)
            assert np.all(lhs@x<=bound)
            pts=np.asarray(self.cells)[x[:len(self.cells)]>0]
            b=self.a.copy();b.ravel()[pts]=1
            k,l=cv2.connectedComponents(b,connectivity=8)
            captured=np.unique(l[self.a>0])
            orphan=set(range(1,k))-set(captured)
            if not orphan:
                old,_=raster(self.a);new,cover=raster(b)
                map_to=np.zeros(k,int)
                map_to[new[self.a.ravel()>0]]=old[self.a.ravel()>0]
                assert np.array_equal(old,map_to[new]) and np.array_equal(np.sort(map_to),np.arange(k))
                progress=[]
                for j,line,n in self.targets:
                    t=int(cover.ravel()[line].sum());assert t>=n
                    progress.append([j,n,t])
                return dict(added=pts.tolist(),step=step,coverage=progress)
            # Each selected connected set disjoint from A must use a neighbouring candidate
            # to reach A in any feasible continuation, or lose the selected pixel.
            prev=len(self.constraints)
            for j in orphan:
                comp=np.flatnonzero(l.ravel()==j).tolist()
                hits={self.index[v] for p in comp for v in around(p,OFF[1:9]) if v in self.index and l.ravel()[v]!=j}
                for p in comp:self.add([self.index[p]],hits,0)
            assert len(self.constraints)>prev
        raise AssertionError('Connectivity cuts exceeded trial cap')
def main():
    full={}
    for i,a,targets in example():
        trial=Task(a,targets)
        out=trial.solve()
        print(i,len(trial.cells),len(trial.constraints),{k:(len(v) if k=='added' else v) for k,v in out.items()},flush=True)
        full[str(i)]=out
        if '--max' in sys.argv:
            alt=Task(a,targets)
            ans=alt.solve(True)
            print('endpoint',len(ans.get('added',[])),ans.get('step'),flush=True)
    if '--write' in sys.argv:
        # Retain failed optimiser attempts too. Failure has no role in the upper-bound proof.
        assert len(full)==5
        path=ROOT/(D+'additions.json')
        if not path.exists():path.write_text(json.dumps(full,indent=2)+'\n',encoding='utf-8')
        else:raise FileExistsError('Witness masks already exist. Use nearest_resolution.py to check them.')
if __name__=='__main__':main()
