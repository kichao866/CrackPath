"""Secondary exact implementation for difficult contact minima.

For each separated terminal, follow its occupied path to the first pixel
shared by the initial mask. A path must cross every intervening graph
distance layer in the graph of possible additions. For each possible first
contact, condition on its side and on occupied vertices in those layers.
Incompatible neighbours of fixed components can be pruned in an explicit
case split on their sides.
"""
from collections import deque
from contact_cost import *
from pysat.formula import WCNF
from pysat.examples.rc2 import RC2
import threading
class Layered(Limited):
 def add_layers(self,attr,u,v):
  fixed=set(int(t) for t in np.unique(self.vertices[self.fixed!=0]))
  roots=set(int(t) for t in np.unique(self.vertices[self.A!=0]))
  incident=defaultdict(set)
  for a,b in self.edges:
   incident[a].add(b);incident[b].add(a)
  def bit(k):
   if k not in attr:attr[k]=self.new()
   return attr[k]
  patterns={}
  def side(k,sg):
   if k in fixed:return sg*bit(k)
   if (k,sg) not in patterns:
    w=patterns[k,sg]=self.new()
    self.add(-w,k);self.add(-w,sg*bit(k));self.add(w,-k,-sg*bit(k))
   return patterns[k,sg]
  def bfs(starts,omit):
   queue=deque(t for t in starts if t not in omit)
   d={t:0 for t in queue};groups=defaultdict(list)
   while queue:
    k=queue.popleft();groups[d[k]].append(k)
    if k in roots:continue
    for i in incident[k]:
     if i not in d and i not in omit:d[i]=d[k]+1;queue.append(i)
   return d,groups
  for t,s in [(u,1),(v,-1)]:
   # Endpoints of a required positive path have identical membership and sign.
   need={int(t)}
   while True:
    new=need|{i for p,q in self.positive if p in need or q in need for i in (p,q)}
    if new==need:break
    need=new
   for x in sorted(need):
    starts={int(self.vertices.flat[j]) for j in self.rays[x]}
    on=self.any_lit(list(self.rays[x].values()))
    d,g=bfs(starts,set())
    near=sorted({k for k in d if k in fixed})
    if len(near)>4:near=sorted(near,key=lambda i:d[i])[:2]
    filters=[set()]
    if len(near)<=4:filters=[set(j for j,k in zip(near,flags) if k) for flags in itertools.product((0,1),repeat=len(near))]
    for opp in filters:
     cond=[-on]+[s*bit(k) for k in opp]
     omit=set(opp)
     for k in opp:omit|=incident[k]
     if opp:d,g=bfs(starts,omit)
     else:d,g=bfs(starts,set())
     targets=sorted(set(d)&roots)
     self.add(*cond,*(side(k,s) for k in targets))
     far=max([d[j] for j in targets]+[0])
     # A walk may reach A early. Otherwise it includes a live vertex of
     # its own sign at every intermediate distance.
     active=sorted((d[k],side(k,s)) for k in targets)
     for i in range(1,min(far,240)+1):
      self.add(*cond,*(p for a,p in active if a<i),*(side(k,s) for k in g[i]))
 def colour(self,u,v):
  super().colour(u,v)
  self.add_layers(self.colours[-1],u,v)
def solve(d,upper,deadline,algo='g42'):
 start=monotonic();q=Layered(d)
 q.Lm=connected(q.M);q.start()
 w=WCNF()
 for c in q.clauses:w.append(c)
 for t in q.preference:w.append([int(t)],weight=1)
 with RC2(w,solver=algo,trim=1) as solver:
  print('model',q.n,len(q.clauses),q.top,flush=True)
  timer=threading.Timer(max(0.2,deadline-monotonic()),solver.interrupt)
  timer.daemon=True;timer.start()
  try:
   for iteration in range(3000):
    if monotonic()>deadline:return None
    sol=solver.compute(expect_interrupt=True)
    if sol is None:return None
    k=int(solver.cost)
    if iteration%50==0:print(' iteration',iteration,k,'of',upper,'elapsed',round(monotonic()-start,2),flush=True)
    assert k<=upper
    if k==upper:return k,None,iteration
    b=q.fixed.copy()
    b.flat[q.idx]=np.asarray(sol)[1:q.n+1]>0
    assert np.count_nonzero(b!=q.M)==k
    n=len(q.clauses);q.refine(b,True)
    if len(q.clauses)==n:
     idx=np.flatnonzero((b!=q.M).ravel()).tolist()
     verify(d,idx)
     return k,idx,iteration
    for c in q.clauses[n:]:solver.add_clause(c)
  finally:timer.cancel()
 return None
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--seconds',type=float,default=180)
 ap.add_argument('--solver',default='g42');ap.add_argument('--all',action='store_true')
 ap.add_argument('--only',nargs='*')
 args=ap.parse_args();path=ROOT/'contact_cost.csv'
 tab=pd.read_csv(path)
 for i,row in tab.iterrows():
  if args.only and row['sample'] not in args.only:continue
  if not args.all and row.status=='pass':continue
  key=row.cohort,row['sample'];start=monotonic()
  if key==('six','s42_023'):
   print('Use cycle_bounds.py --record for',key,flush=True)
   continue
  print('solving',key,row.low,row.high,flush=True)
  with np.load(ROOT/('Pave' if key[0]=='Pave' else '')/'data'/(key[1]+'.npz'),allow_pickle=False) as z:d=dict(z)
  verify(d,json.loads(row.indices))
  ans=solve(d,row.high,start+args.seconds,args.solver)
  if ans is None:print('pending',key,flush=True);continue
  k,idx,n=ans
  if idx is None:idx=json.loads(row.indices)
  assert row.low<=k<=row.high and len(idx)==k
  verify(d,idx)
  print('proved',key,k,n,round(monotonic()-start,2),flush=True)
  if row.status=='pass':continue
  tab.loc[i,['low','high','indices','status']]=[k,k,json.dumps(idx,separators=(',',':')),'pass']
  tmp=path.with_suffix('.part');tab.to_csv(tmp,index=False);tmp.replace(path)
if __name__=='__main__':main()
