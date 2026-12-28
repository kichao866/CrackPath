"""Alternative contact optimum by MaxSAT with interval constraints and component cuts."""
import time,threading,json
from collections import Counter,defaultdict
from check_pixels import *
from contact_cost import verify
from contact_sets import mandatory,reach
from verify_pixel_bounds import clauses
from pysat.formula import WCNF
from pysat.examples.rc2 import RC2
class Intervals(Verify):
 def separate(self,j):
  if j in self.tags:raise AssertionError
  self.tags.add(j)
  # One binary value on each live vertex. Otherwise the interval is [0,1].
  ends={}
  def get(t):
   if t not in ends:
    l=self.var();u=l
    if t in self.on:
     u=self.var()
     self.row([(u,1),(l,-1),(self.on[t],1)],lo=1,hi=1)
     self.row([(l,1),(u,-1)],hi=0)
    ends[t]=l,u
   return ends[t]
  for i,k in self.adj:
   a,b=get(i);c,d=get(k)
   self.row([(a,1),(d,-1)],hi=0);self.row([(c,1),(b,-1)],hi=0)
  anchors={}
  for x,vs in self.anchor.items():
   t=anchors[x]=self.var()
   for v,z in vs.items():
    h=get(self.map.flat[v])[0]
    self.row([(t,1),(h,-1),(z,1)],hi=1)
    self.row([(h,1),(t,-1),(z,1)],hi=1)
  for i in self.pos:
   p,q,_=self.d['anchors'][i]
   self.row([(anchors[p],1),(anchors[q],-1)],lo=0,hi=0)
  p,q,_=self.d['anchors'][j]
  self.row([(anchors[p],1)],lo=1)
  self.row([(anchors[q],1)],hi=0)
  # Each matched terminal must reach A in its own component. At each
  # layer in the unmodified graph, a possible path contains an active
  # vertex of the correct sign or has already reached a compatible A.
  self.frontier(get,p,q)
  # If an addition touches an old pixel along a live path, the first such old
  # pixel is a boundary neighbour of the potential addition component.
  # Active labels must be among those of occupied boundary neighbours.
  added=self.m&~self.a
  G=components(added)
  for lab in range(1,int(G.max())+1):
   part=G==lab
   outside=nd.binary_dilation(part,structure=NBR)&self.a
   roots=[get(u) for u in np.unique(self.map[outside])]
   for v in np.unique(self.map[part]):
    l,h=get(v)
    self.row([(l,1)]+[(q,-1) for q,_ in roots],hi=0)
    self.row([(h,1)]+[(q,-1) for _,q in roots],lo=1-len(roots))

 def frontier(self,get,p,q):
  adj=defaultdict(set)
  for i,j in self.adj:adj[i].add(j);adj[j].add(i)
  root=set(np.unique(self.map[self.a]))
  for source,sgn in [(p,1),(q,-1)]:
   linked={source}
   while True:
    before=len(linked)
    for i in self.pos:
     u,v,_=self.d['anchors'][i]
     if u in linked or v in linked:linked|={u,v}
    if before==len(linked):break
   for t in linked:
    rays=self.anchor[t]
    seen=set();cur=set(self.map.flat[list(rays)])
    hits=set()
    for _ in range(128):
     if not cur:break
     choices=hits|cur
     terms=[(j,-1) for j in rays.values()]
     if sgn==1:self.row(terms+[(get(v)[0],1) for v in choices],lo=0)
     else:self.row(terms+[(get(v)[1],-1) for v in choices],lo=-len(choices))
     seen|=cur;hits|=cur&root
     cur=set().union(*(adj[v] for v in (cur-root)))-seen

def rows(q):
 # Use independent pseudo-Boolean inequalities, compiled to hard clauses.
 top=len(q.ub)
 for j,(a,b) in enumerate(zip(q.lb,q.ub)):
  if a==1:yield [j+1]
  if b==0:yield [-(j+1)]
 pos=0
 for i,(a,b) in enumerate(zip(q.lower,q.upper)):
  z=Counter()
  while pos<len(q.r) and q.r[pos]==i:
   z[q.c[pos]+1]+=q.v[pos];pos+=1
  assert all(abs(v)<=1 for v in z.values())
  L=[j*int(v) for j,v in z.items() if v];neg=sum(t<0 for t in L)
  if a!=-np.inf:
   cs,top=clauses([-x for x in L],len(L)-neg-int(a),top)
   yield from cs
  if b!=np.inf:
   cs,top=clauses(L,int(b)+neg,top)
   yield from cs
 assert pos==len(q.r)
def optimise(d,a,m,force,upper,deadline,algorithm='g42'):
 q=Intervals(d,a,m,None,False)
 # Every negative demand is present from the start. Component reachability
 # of positive paths and contact need only be imposed when violated.
 for j in q.neg:
  if j not in q.tags:q.separate(j)
 for p in np.flatnonzero(force):q.row([(q.x[p],1)],hi=0)
 wcnf=WCNF()
 for c in rows(q):wcnf.append(c)
 for site,h in q.x.items():
  wcnf.append([h+1 if m.flat[site] else -h-1],weight=1)
 K=0;added=0
 with RC2(wcnf,solver=algorithm,adapt=False,exhaust=False,trim=1,minz=False) as solver:
  for loop in range(5000):
   left=deadline-time.monotonic()
   if left<0:return None,K,loop,added
   timer=threading.Timer(max(.2,left),solver.interrupt)
   timer.daemon=True;timer.start()
   try:sol=solver.compute(expect_interrupt=True)
   finally:timer.cancel()
   if sol is None:return None,K,loop,added
   K=int(solver.cost)
   assert K<=upper
   if K==upper:return [],K,loop+1,added
   model=np.array(sol)
   b=q.fixed.copy()
   for p,j in q.x.items():b.flat[p]=model[j]>0
   idx=np.flatnonzero((m!=b).ravel()).tolist()
   assert len(idx)==K
   out,site,L=evaluate(d,b)
   bad=np.flatnonzero(q.req&(out==d['anchors'][:,2]))
   islands=set(np.unique(L))-set(np.unique(L[a.ravel()]))-{0}
   if not islands and not bad.size:return idx,K,loop+1,added
   def boundary(z):
    present=(L==z).reshape(b.shape)
    border=nd.binary_dilation(present,structure=NBR)&~b&(a|m)
    return [q.x[v]+1 for v in np.flatnonzero(border)]
   for j in bad:
    p,t,neg=d['anchors'][j]
    assert not neg
    u,v=site[p],site[t]
    assert u is not None and v is not None and L[u]!=L[v]
    for k in (u,v):
     solver.add_clause(boundary(L[k])+[-q.anchor[p][u]-1,-q.anchor[t][v]-1]);added+=1
   for z in islands:
    ext=boundary(z)
    for v in np.flatnonzero(L==z):
     solver.add_clause(ext+[-q.x[v]-1]);added+=1
 return None,K,5000,added
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--fresh',action='store_true');ap.add_argument('--seconds',type=float,default=30);ap.add_argument('--solver',default='g42');ap.add_argument('--only',nargs='*')
 opt=ap.parse_args()
 f=pd.read_csv(ROOT/'contact_cost.csv')
 v=pd.read_csv(ROOT/'pixel_checks.csv')
 dest=ROOT/'contact_maxsat.csv'
 saved={} if opt.fresh or not dest.exists() else {(q['cohort'],q['sample']):q for q in pd.read_csv(dest).to_dict('records')}
 for row in f.itertuples(index=False):
  key=row.cohort,row.sample
  if key==('six','s42_023'):
   print('Use cycle_bounds.py and check_cycle.py for',key,flush=True)
   continue
  if key in saved or (opt.only and row.sample not in opt.only):continue
  folder=ROOT/('Pave' if row.cohort=='Pave' else '')
  p=folder/'data'/(row.sample+'.npz')
  one,=v[(v.cohort==row.cohort)&(v['sample']==row.sample)].itertuples(index=False)
  assert one.minimum==row.unconstrained and one.status=='pass'
  assert one.source_sha256==hashlib.sha256(p.read_bytes()).hexdigest()
  with np.load(p,allow_pickle=False) as z:d=dict(z)
  a,m=reference(d)
  force=mandatory(a,m)
  idx=json.loads(row.indices)
  verify(d,idx);assert len(idx)==row.high
  start=time.monotonic()
  print('start',key,row.low,row.high,force.sum(),flush=True)
  if row.unconstrained==row.high or force.sum()==row.high:
   ans,k,n,c=idx,row.high,0,0
  else:ans,k,n,c=optimise(d,a,m,force,row.high,start+opt.seconds,opt.solver)
  if ans is None:
   print('pending',key,k,n,c,flush=True);continue
  if not ans:ans=idx
  verify(d,ans)
  assert row.low<=k<=row.high and k==len(ans),(row,k)
  saved[key]=dict(cohort=key[0],sample=key[1],minimum=row.unconstrained,contact=k,forced=int(force.sum()),detached_in_selected=int((m&~reach(m,a)).sum()),rounds=n,cuts=c,status='pass',indices=json.dumps(ans,separators=(',',':')))
  tmp=dest.with_suffix('.part')
  pd.DataFrame(saved.values()).to_csv(tmp,index=False);tmp.replace(dest)
  print(len(saved),'minimum',k,'rounds',n,c,round(time.monotonic()-start,3),flush=True)
if __name__=='__main__':main()
