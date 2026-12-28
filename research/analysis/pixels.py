"""Exact rollback on pixels changed by the selected plan. See Pixel_test.md.
Requires python-sat, OpenCV, pandas and NumPy. No network or model weights.
"""
import sys,os,argparse,time,hashlib,itertools,json
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
import cv2
from pysat.solvers import Solver
from pysat.card import CardEnc,EncType
ROOT=Path(__file__).resolve().parent
cv2.setNumThreads(1)
DISC=sorted((x*x+y*y,y,x) for y in range(-4,5) for x in range(-4,5) if y*y+x*x<=16)
NEAR=[(y,x) for _,y,x in DISC]
FOOT=[(y,x) for y in range(-2,3) for x in range(-2,3) if abs(y)<=1 or x==0]
def neighbours(p,offset,h,w):
 y,x=divmod(int(p),w)
 for dy,dx in offset:
  if 0<=y+dy<h and 0<=x+dx<w:yield (y+dy)*w+x+dx
def chosen_mask(d):
 n=len(d['delta_tp'])
 take=((int(d['chosen'])>>np.arange(n))&1).astype('uint8')
 return d['base']^np.r_[np.uint8(0),take][d['regions']]
def load(row,path):
 f=path/'data'/(row.sample+'.npz')
 assert hashlib.sha256(f.read_bytes()).hexdigest()==row.sha256
 with np.load(f,allow_pickle=False) as z:return dict(z)
def connected(mask):return cv2.connectedComponents(np.ascontiguousarray(mask,dtype=np.uint8),connectivity=8)[1]
def rootless(mask,A):
 L=connected(mask)
 return len(set(np.unique(L[mask!=0]))-set(np.unique(L[A!=0])))
def upper_graph(fixed,inds):
 # Collapsing fixed 8-components cannot change reachability under any assignment.
 h,w=fixed.shape
 fixed_cc=connected(fixed)
 n=len(inds)
 vertex=np.where(fixed_cc>0,n+1+fixed_cc,0)
 vertex.flat[inds]=np.arange(2,n+2)
 y,x=np.unravel_index(inds,(h,w))
 a=np.pad(vertex,1);src=vertex[y,x]
 edges=[]
 for dy,dx in itertools.product(range(3),repeat=2):
  if dy==dx==1:continue
  dest=a[y+dy,x+dx]
  use=dest>src
  edges.extend((int(u),int(v)) for u,v in zip(src[use],dest[use]))
 return vertex,sorted(set(edges))
class Rollback:
 def __init__(self,d,M=None):
  self.d=d
  self.A=np.array(d['base'],dtype='uint8')
  self.M=chosen_mask(d) if M is None else M
  self.h,self.w=self.A.shape
  self.idx=np.flatnonzero((self.M!=self.A).ravel())
  self.n=len(self.idx)
  self.src=self.M.ravel()[self.idx]
  self.direct=np.arange(2,self.n+2,dtype=int)
  self.preference=np.where(self.src==1,self.direct,-self.direct).tolist()
  self.flip=[-int(x) for x in self.preference]
  self.fixed=(self.A&self.M).astype('uint8')
  self.vertices,self.edges=upper_graph(self.fixed,self.idx)
  self.touch={int(u):int(j) for u,j in zip(self.idx,self.direct)}
  self.fg=np.where(self.fixed,1,-1).astype(np.int32).ravel()
  self.fg[self.idx]=self.direct
  self.top=self.n+1
  self.clauses=[[1]] # literal 1 is true
  self.rays={};self.or_cache={}
  self.coloured=set()
  self.colours=[];self.grounding=False
  self.positive=[];self.negative=[]
  self.rounds=0;self.calls=0;self.cuts=0
  self.limit=4000
  self.root_certificate={}
  self.timing=0.
  self.req=(d['a']!=d['anchors'][:,2])|(d['m']!=d['anchors'][:,2])
  for r in np.flatnonzero(self.req):
   u,v,n=map(int,d['anchors'][r])
   for p in (u,v):
    if p not in self.rays:self.rays[p]=self.ray(p)
   if n:
    if (u,v) not in self.negative:self.negative.append((u,v))
   else:
    self.positive.append((u,v))
    self.add(*self.rays[u].values());self.add(*self.rays[v].values())
    self.cover(d['pix'][d['ptr'][r]:d['ptr'][r+1]])
 def new(self):
  self.top+=1;return self.top
 def add(self,*args):
  if 1 in args:return
  self.clauses.append([int(v) for v in args if v!=-1])
 def ray(self,p):
  # Ray candidates in (distance squared, row, column) order.
  # One literal represents selection of this pixel as the nearest witness.
  out={};prev=[]
  for q in neighbours(p,NEAR,self.h,self.w):
   x=int(self.fg[q])
   if x==-1:continue
   if not prev:z=x
   else:
    z=self.new()
    self.add(-z,x)
    for v in prev:self.add(-z,-v)
    self.add(z,-x,*prev)
   out[q]=z
   if x==1:break
   prev.append(x)
  return out
 def any_lit(self,terms):
  if 1 in terms:return 1
  key=tuple(sorted(set(map(int,terms))-{-1}))
  if not key:return -1
  if len(key)==1:return key[0]
  if key not in self.or_cache:
   k=self.new();self.add(-k,*key)
   for v in key:self.add(-v,k)
   self.or_cache[key]=k
  return self.or_cache[key]
 def cover(self,sites):
  # One variable per nonconstant occurrence, even for repeated skeleton pixels.
  need=(7*len(sites)+9)//10
  pool=[]
  for q in sites:
   v=self.any_lit([self.fg[t] for t in neighbours(q,FOOT,self.h,self.w)])
   if v==1:need-=1
   elif v!=-1:pool.append(v)
  if need<=0:return
  if len(pool)<need:self.add();return
  if len(pool)==need:
   for t in set(pool):self.add(t)
   return
  lits=[]
  for t in pool:
   occ=self.new();self.add(-occ,t);self.add(occ,-t);lits.append(occ)
  c=CardEnc.atleast(lits,bound=int(need),top_id=self.top,encoding=EncType.cardnetwrk)
  self.clauses.extend(c.clauses);self.top=max(self.top,c.nv)
 def tie_roots(self,attr):
  # Before a path through additions first touches A, it stays within one
  # 8-component of the possible additions. Its real contact must share colour.
  potential=connected((self.M!=0)&(self.A==0))
  for j in range(1,int(potential.max())+1):
   inside=potential==j
   active=self.direct[inside.ravel()[self.idx]]
   border=cv2.dilate(np.uint8(inside),np.ones((3,3),np.uint8))
   contacts=sorted(set(map(int,self.vertices[(border>0)&(self.A>0)])))
   for sign in [1,-1]:
    options=[]
    for r in contacts:
     assert r>0
     if r not in attr:attr[r]=self.new()
     if r>self.n+1:options.append(sign*attr[r])
     else:
      c=self.new()
      self.add(-c,r);self.add(-c,sign*attr[r])
      self.add(c,-r,-sign*attr[r]);options.append(c)
    for v in active:
     v=int(v)
     if v not in attr:attr[v]=self.new()
     self.add(-v,-sign*attr[v],*options)
 def colour(self,u,v):
  # On each negative pair the first selected site is black and the second white.
  # Adjacent active vertices must share a colour. This is exact, even if one is absent.
  key=(u,v)
  assert key not in self.coloured
  self.coloured.add(key)
  attr={}
  def bit(i):
   if i not in attr:attr[i]=self.new()
   return attr[i]
  for p,sgn in [(u,1),(v,-1)]:
   for q,z in self.rays[p].items():
    self.add(-z,sgn*bit(int(self.vertices.flat[q])))
  # A required connected route has endpoints of the same colour in every
  # such separation. This redundant link avoids enumerating alternative paths
  # when two obligations are already inconsistent at fixed components.
  ends={}
  for a,b in self.positive:
   for p in (a,b):
    if p in ends:continue
    g=ends[p]=self.new()
    for q,z in self.rays[p].items():
     j=bit(int(self.vertices.flat[q]))
     self.add(-z,-g,j);self.add(-z,g,-j)
   self.add(-ends[a],ends[b]);self.add(ends[a],-ends[b])
  for i,j in self.edges:
   cond=[-i] if j>self.n+1 else [-i,-j]
   a,b=bit(i),bit(j)
   self.add(*cond,a,-b);self.add(*cond,b,-a)
  self.colours.append(attr)
  if self.grounding:self.tie_roots(attr)
 def sites(self,f):
  return {p:next(((q,z) for q,z in vs.items() if f[q]),None) for p,vs in self.rays.items()}
 def refine(self,mask,rooted):
  L=connected(mask);lf=L.ravel()
  st=self.sites(mask.ravel())
  bad=[]
  for u,v in self.negative:
   x=st[u];y=st[v]
   if x and y and lf[x[0]]==lf[y[0]]:self.colour(u,v)
  for u,v in self.positive:
   x=st[u];y=st[v]
   assert x and y
   if lf[x[0]]!=lf[y[0]]:bad.append((x,y))
  islands=(set(np.unique(lf[lf>0]))-set(np.unique(L[self.A>0]))) if rooted else set()
  if not bad and not islands:return
  fringe={}
  def boundary(z):
   if z not in fringe:
    a=cv2.dilate((L==z).astype('uint8'),np.ones((3,3),np.uint8))
    fringe[z]=self.direct[(a.ravel()[self.idx]>0)&(mask.ravel()[self.idx]==0)].tolist()
   return fringe[z]
  for first,second in bad:
   for pair in (first,second):
    # If these two snap witnesses persist, some inactive vertex bordering the
    # old reachable set must be switched on for a path to leave it.
    self.add(-first[1],-second[1],*boundary(lf[pair[0]]));self.cuts+=1
  for comp in sorted(islands):
   edge=boundary(comp)
   for v in self.direct[lf[self.idx]==comp]:
    self.add(-int(v),*edge);self.cuts+=1
 def search(self,max_flips=None,rooted=False,solver='cadical195'):
  # Cardinality clauses are private to a particular solve. Subsequent separation
  # constraints receive fresh numbers and remain valid when the bound changes.
  if os.environ.get('CP_DIAG'): print('search',max_flips,rooted,'rounds',self.rounds,flush=True)
  extra=[]
  if max_flips is not None and max_flips<self.n:
   if max_flips==0:extra=[[v] for v in self.preference]
   else:
    method=EncType.seqcounter if max_flips<=5 else EncType.cardnetwrk
    c=CardEnc.atmost(self.flip,bound=int(max_flips),top_id=self.top,encoding=method)
    extra=c.clauses;self.top=max(self.top,c.nv)
  self.calls+=1
  with Solver(name=solver,bootstrap_with=self.clauses) as s:
   # Register trailing free variables, even when all mandatory sites are fixed.
   s.add_clause([self.n+1,-(self.n+1)])
   if extra:s.append_formula(extra)
   step=0
   while True:
    step+=1
    self.rounds+=1
    if self.rounds>self.limit:raise RuntimeError('iteration limit')
    s.set_phases(self.preference)
    if not s.solve():return None
    assignment=s.get_model()
    values=np.asarray(assignment[1:self.n+1])>0
    assert len(values)==self.n
    m=self.fixed.copy();m.flat[self.idx]=values
    if max_flips is not None:assert np.count_nonzero(m!=self.M)<=max_flips
    start=len(self.clauses)
    self.refine(m,rooted)
    if len(self.clauses)==start:return m
    s.append_formula(self.clauses[start:])
 def solve(self):
  # The fixed-contact proof can detect unbounded exclusions before optimisation.
  from fixed_support import solve as fixed_exclusion
  if fixed_exclusion(self.d,self.M):
   assert self.search() is None
   return None,None
  hi=None;low=0
  for k in [1,2,4,8,16,32,None]:
   hi=self.search(k)
   if hi is not None:break
   if k is not None:low=k
  if hi is None:return None,None
  high=int(np.count_nonzero(hi!=self.M))
  nxt=(low+high)//2
  while high-low>1:
   c=self.search(nxt)
   if c is None:
    low=nxt;nxt=min(high-1,2*low) if 3*low<high else (low+high)//2
   else:
    hi=c;high=int(np.count_nonzero(hi!=self.M));nxt=(low+high)//2
  assert high>=1
  if rootless(hi,self.A)==0:anchor=hi
  else:
   # A grounded candidate is cheap to verify.
   grounded=hi.copy()
   labels=connected(hi)
   grounded[~np.isin(labels,np.unique(labels[self.A>0]))]=0
   if self.h==512 and self.w==512:
    states=dense_check(self.d,grounded)
    if (states[self.req]!=self.d['anchors'][self.req,2]).all():return hi,grounded
   from root_logic import proof,witnesses
   self.root_certificate=proof(self.d,self.M)
   if self.root_certificate:return hi,None
   if self.h==512 and self.w==512:
    for candidate in witnesses(self.d,self.M):
     states=dense_check(self.d,candidate)
     if (states[self.req]!=self.d['anchors'][self.req,2]).all():return hi,candidate
   self.preference=np.where(grounded.ravel()[self.idx],self.direct,-self.direct).tolist()
   # Components disjoint from A even in the maximal mask cannot be left on.
   L=connected(self.A|self.M)
   detached=~np.isin(L.ravel()[self.idx],np.unique(L[self.A>0]))
   for t in self.direct[detached]:self.add(-t)
   self.grounding=True
   for tag in self.colours:self.tie_roots(tag)
   anchor=self.search(rooted=True)
  return hi,anchor
def dense_check(d,mask):
 # Reference pixel evaluator with the OpenCV ellipse and direct endpoint search.
 from separate import dense
 q=dict(d);q['regions']=np.zeros_like(mask);q['base']=mask;q['delta_tp']=np.empty(0)
 states,_=dense(q,0)
 return states
def one(job):
 cohort,path,row=job
 t=time.monotonic();d=load(row,path)
 q=Rollback(d)
 info=dict(cohort=cohort,sample=row.sample,ds=row.ds,id=row.id,seed=row.seed,group=row.group,
           mutable=q.n,cut_ok=int(row.feasible>0),unrestricted_reference=int(row.free_n))
 assert not row.free_n
 hi,anchor=q.solve()
 for name,m in [('pixel',hi),('rooted',anchor)]:
  info[name]=int(m is not None)
  idx=[]
  if m is not None:
   assert np.all((m==q.M)|(m==q.A))
   states=dense_check(d,m)
   assert (states[q.req]!=d['anchors'][q.req,2]).all(),row.sample
   idx=np.flatnonzero((m!=q.M).ravel()).tolist()
   if name=='rooted':assert not rootless(m,q.A)
  info[name+'_changes']=len(idx) if m is not None else -1
  info[name+'_indices']=json.dumps(idx,separators=(',',':'))
 if row.feasible:assert hi is not None
 info.update(root_certificate=json.dumps(q.root_certificate,separators=(',',':')),calls=q.calls,rounds=q.rounds,cuts=q.cuts,negative_encodings=len(q.coloured),
             seconds=round(time.monotonic()-t,4))
 return info
def jobs():
 for cohort,sub in [('six',''),('Pave','Pave')]:
  base=ROOT/sub
  tab=pd.read_csv(base/'separation.csv')
  cuts=pd.read_csv(base/'cuts.csv')
  tab=tab[tab.free_n==0].merge(cuts[['sample','feasible']],on='sample',validate='one_to_one')
  for row in tab.itertuples(index=False):yield cohort,base,row
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--fresh',action='store_true')
 ap.add_argument('--only',nargs='*');ap.add_argument('--output',default='exact.csv')
 args=ap.parse_args()
 out=ROOT/args.output
 df=pd.DataFrame() if args.fresh or not out.exists() else pd.read_csv(out)
 done={(r.cohort,r.sample):r._asdict() for r in df.itertuples(index=False)}
 for j in jobs():
  c,path,r=j;key=(c,r.sample)
  if key in done or (args.only and r.sample not in args.only):continue
  print('start',c,r.sample,flush=True)
  try:result=one(j)
  except RuntimeError as e:
   if str(e)!='iteration limit':raise
   print('pending',key,str(e),flush=True);continue
  done[key]=result
  tmp=out.with_suffix('.part')
  pd.DataFrame(done.values()).to_csv(tmp,index=False)
  tmp.replace(out)
  print(len(done),r.sample,'min',result['pixel_changes'],'rooted',result['rooted'],'rounds',result['rounds'],'time',result['seconds'],flush=True)
if __name__=='__main__':main()
