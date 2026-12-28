"""Independent pixel-rollback checks. The solver under test uses SAT and OpenCV.
This file uses SciPy component labels, integer geometry and a separate MILP formulation.
The cheaper lower_bound.py certificate is also checked when it is tight.
"""
import hashlib,json,warnings,argparse,time
from pathlib import Path
import pandas as pd,numpy as np
from scipy import ndimage as nd
from scipy.optimize import milp,Bounds,LinearConstraint
from scipy.sparse import coo_matrix
from itertools import product
ROOT=Path(__file__).resolve().parent
NBR=np.ones((3,3),bool)
COVER=np.array([[0,0,1,0,0],[1,1,1,1,1],[1,1,1,1,1],[1,1,1,1,1],[0,0,1,0,0]],bool)
def components(x):return nd.label(x,structure=NBR)[0]
def reference(d):
 keys=np.nonzero(d['regions'])
 y,x=keys
 w=(int(d['chosen'])>>np.array(d['regions'][keys]-1,int))&1
 a=(d['base']!=0);m=a.copy()
 m[keys]=np.logical_xor(a[keys],w)
 return a,m
def ray(p,shape):
 h,w=shape
 y,x=divmod(int(p),w);pairs=[]
 for i in range(max(0,y-4),min(h,y+5)):
  for j in range(max(0,x-4),min(w,x+5)):
   q=(i-y)**2+(j-x)**2
   if q<=16:pairs.append((q,i*w+j))
 return [z for _,z in sorted(pairs)]
def evaluate(d,b):
 L=components(b).ravel();hits=nd.binary_dilation(b,structure=COVER).ravel()
 site={p:next((i for i in ray(p,b.shape) if L[i]),None) for p in np.unique(d['anchors'][:,:2])}
 answers=[]
 for k,(p,q,neg) in enumerate(d['anchors']):
  a=site[p];c=site[q]
  link=a is not None and c is not None and L[a]==L[c]
  if not neg:
   coords=d['pix'][d['ptr'][k]:d['ptr'][k+1]]
   link=bool(link and int(hits[coords].sum())>=(7*len(coords)+9)//10)
  answers.append(link)
 return np.array(answers,dtype=bool),site,L
class Verify:
 def __init__(self,d,a,m,limit,ground):
  self.d=d;self.a=a;self.m=m;self.limit=limit;self.ground=ground
  self.req=((d['a']!=d['anchors'][:,2])|(d['m']!=d['anchors'][:,2]))
  self.pos=np.where(self.req&(d['anchors'][:,2]==0))[0]
  self.neg=np.where(self.req&(d['anchors'][:,2]!=0))[0]
  self.mutable=np.flatnonzero((a!=m).ravel())
  self.ub=[];self.lb=[];self.ints=[]
  self.r=[];self.c=[];self.v=[];self.upper=[];self.lower=[]
  self.x={p:self.var(True) for p in self.mutable}
  self.one=self.var(False,1.,1.)
  self.fixed=a&m
  lookup=components(self.fixed)
  self.fixed_n=int(lookup.max())
  # Vertex number in the possible foreground graph, independently contracted.
  lookup.ravel()[self.mutable]=np.arange(len(self.mutable))+1+self.fixed_n
  self.map=lookup
  self.on={int(lookup.flat[p]):v for p,v in self.x.items()}
  self.adj=set()
  for dy,dx in [(0,1),(1,-1),(1,0),(1,1)]:
   l=lookup[max(dy,0):lookup.shape[0]+min(dy,0),max(dx,0):lookup.shape[1]+min(dx,0)]
   g=lookup[max(-dy,0):lookup.shape[0]+min(-dy,0),max(-dx,0):lookup.shape[1]+min(-dx,0)]
   ok=(l!=g)&(l!=0)&(g!=0)
   self.adj.update((int(min(i,j)),int(max(i,j))) for i,j in zip(l[ok],g[ok]))
  self.tags=set()
  self.anchor={}
  endpoints=set(d['anchors'][self.pos,:2].ravel())
  for p in np.unique(d['anchors'][self.req,:2]):
   choices={}
   for i in ray(p,a.shape):
    if not (m.flat[i] or a.flat[i]):continue
    z=self.x.get(i,self.one);s=self.var()
    choices[i]=s
    # A choice can only use a live site. When a live site is encountered,
    # the accumulated probability at or before that site must already be one.
    self.row([(s,1),(z,-1)],hi=0)
    self.row([(v,1) for v in choices.values()]+[(z,-1)],lo=0)
    if z==self.one:break
   self.row([(v,1) for v in choices.values()],hi=1,lo=int(p in endpoints))
   self.anchor[int(p)]=choices
  sure=nd.binary_dilation(self.fixed,structure=COVER)
  for j in self.pos:
   loc=d['pix'][d['ptr'][j]:d['ptr'][j+1]]
   need=(len(loc)*7+9)//10-int(sure.ravel()[loc].sum())
   if need<=0:continue
   coverage=[]
   for i in loc[~sure.ravel()[loc]]:
    yy,xx=divmod(int(i),a.shape[1]);options=[]
    for aa,bb in np.argwhere(COVER)-2:
     y=yy+aa;x=xx+bb
     if 0<=y<a.shape[0] and 0<=x<a.shape[1]:
      f=int(y*a.shape[1]+x)
      if f in self.x:options.append(self.x[f])
    if options:
     z=self.var();coverage.append(z)
     self.row([(z,1)]+[(v,-1) for v in options],hi=0)
   self.row([(z,1) for z in coverage],lo=need)
  if limit is not None:
   nominal=m.ravel()[self.mutable]
   self.row([(v,-1 if m.flat[p] else 1) for p,v in self.x.items()],hi=limit-int(nominal.sum()))
  if ground:self.flow()
  for j in self.neg:
   if d['m'][j]:self.separate(j)
 def var(self,integer=False,lo=0.,hi=1.):
  self.ub.append(hi);self.lb.append(lo);self.ints.append(int(integer))
  return len(self.ub)-1
 def row(self,terms,lo=-np.inf,hi=np.inf):
  self.r.extend([len(self.lower)]*len(terms));self.c.extend(k for k,_ in terms)
  self.v.extend(x for _,x in terms)
  self.lower.append(lo);self.upper.append(hi)
 def flow(self):
  # Every accepted addition consumes one unit. Only live original sites
  # can supply it. Positive demand in a detached component is infeasible.
  sources={int(self.map.flat[p]) for p in self.mutable if self.a.flat[p]}
  new=set(self.on)-sources
  h=len(new)
  incoming={j:[] for j in new};outgoing={j:[] for j in new}
  for p,q in self.adj:
   for i,j in ((p,q),(q,p)):
    if j not in new:continue
    v=self.var(hi=h);incoming[j].append(v)
    if i in new:outgoing[i].append(v)
    elif i in self.on:self.row([(v,1),(self.on[i],-h)],hi=0)
  for j in new:
   a=[(e,1) for e in incoming[j]]
   self.row(a+[(self.on[j],-h)],hi=0)
   self.row(a+[(e,-1) for e in outgoing[j]]+[(self.on[j],-1)],lo=0,hi=0)
 def separate(self,j):
  if j in self.tags:raise AssertionError('violated encoded separation')
  self.tags.add(j)
  # A retained vertex represents a point, a deleted one can be the interval
  # [0,1]. Adjacent intervals intersect. Two occupied endpoints with distinct
  # prescribed values therefore cannot be connected.
  bounds={}
  def pair(k):
   if k in bounds:return bounds[k]
   a=self.var();b=self.var() if k in self.on else a
   if a!=b:
    self.row([(a,1),(b,-1)],hi=0)
    self.row([(b,1),(a,-1),(self.on[k],1)],hi=1)
   bounds[k]=(a,b);return a,b
  for u,v in self.adj:
   a,b=pair(u);c,e=pair(v)
   self.row([(a,1),(e,-1)],hi=0);self.row([(c,1),(b,-1)],hi=0)
  chosen={}
  for p,choices in self.anchor.items():
   k=chosen[p]=self.var()
   for t,s in choices.items():
    w=pair(int(self.map.flat[t]))[0]
    self.row([(k,1),(w,-1),(s,1)],hi=1)
    self.row([(k,-1),(w,1),(s,1)],hi=1)
  for i in self.pos:
   a,b,_=self.d['anchors'][i]
   self.row([(chosen[a],1),(chosen[b],-1)],lo=0,hi=0)
  u,v,_=self.d['anchors'][j]
  self.row([(chosen[u],1)],lo=1)
  self.row([(chosen[v],1)],hi=0)
 def impossible(self):
  for i in range(250):
   mat=coo_matrix((np.asarray(self.v,float),(self.r,self.c)),shape=(len(self.lower),len(self.ub))).tocsc()
   coef=np.zeros(len(self.ub))
   for p,k in self.x.items():coef[k]=-1. if self.m.flat[p] else 1.
   with warnings.catch_warnings():
    warnings.filterwarnings('ignore',message='Unrecognized options detected.*')
    res=milp(coef,integrality=self.ints,bounds=Bounds(self.lb,self.ub),
             constraints=LinearConstraint(mat,self.lower,self.upper),
             options={'mip_rel_gap':0.,'time_limit':55.,'threads':1})
   if res.status==2:return True,i+1
   if res.status!=0:return None,i+1
   b=self.fixed.copy()
   for p,k in self.x.items():b.flat[p]=res.x[k]>.5
   count=int(np.count_nonzero(b!=self.m))
   assert self.limit is None or count<=self.limit
   outcomes,sites,L=evaluate(self.d,b)
   if self.ground:assert set(L)-set(L[self.a.ravel()])<={0}
   bad=np.flatnonzero((outcomes==self.d['anchors'][:,2])&self.req)
   if not len(bad):
    self.witness=b
    return False,i+1
   for j in bad:
    p,q,neg=self.d['anchors'][j]
    if neg:self.separate(j);continue
    z=sites[p];w=sites[q]
    assert z is not None and w is not None and L[z]!=L[w]
    for y in (z,w):
     left=nd.binary_dilation((L==L[y]).reshape(b.shape),structure=NBR)&~b
     border=[(k,1) for s,k in self.x.items() if left.flat[s]]
     self.row(border+[(self.anchor[p][z],-1),(self.anchor[q][w],-1)],lo=-1)
  return None,i+1
def check(row,d,always=False):
 a,m=reference(d)
 for mask,state in ((a,'a'),(m,'m')):
  assert np.array_equal(evaluate(d,mask)[0],d[state])
 req=((d['a']!=d['anchors'][:,2])|(d['m']!=d['anchors'][:,2]))
 for typ in ('pixel','rooted'):
  if not getattr(row,typ):continue
  idx=json.loads(getattr(row,typ+'_indices'))
  assert len(set(idx))==len(idx)==getattr(row,typ+'_changes')
  b=m.copy();b.ravel()[idx]=a.ravel()[idx]
  assert np.count_nonzero(b!=m)==len(idx)
  states,_,L=evaluate(d,b)
  assert (states[req]!=d['anchors'][req,2]).all()
  if typ=='rooted':assert set(np.unique(L))-set(L[a.ravel()])<={0}
 k=int(row.pixel_changes)
 lower=int(row.bound)
 if lower==-1:assert k==-1
 if k>0:assert k>=max(1,lower)
 if row.forced:assert not row.pixel
 if row.grounded:assert not row.rooted
 cert='MILP';loops=0
 if k==1:cert='recorded mask fails'
 elif k<0 and row.forced:cert='compulsory contacts'
 elif k==lower and k>=1:cert='vertex cut'
 if cert=='MILP' or always:
  ok,loops=Verify(d,a,m,None if k<0 else k-1,False).impossible()
  if ok is False:raise RuntimeError('a smaller assignment exists')
  if ok is None:return None
  cert='MILP'
 mode='checked witness' if row.rooted else 'compulsory contacts' if row.grounded else 'inherits exclusion' if not row.pixel else 'MILP'
 if not row.rooted and (mode=='MILP' or always):
  ok,it=Verify(d,a,m,None,True).impossible()
  if ok is False:raise RuntimeError('a grounded assignment exists')
  if ok is None:return None
  mode='MILP';loops+=it
 return dict(cohort=row.cohort,sample=row.sample,minimum=k,rooted=row.rooted,certificate=cert,root_check=mode,milp_iterations=loops,status='pass')
def main():
 ap=argparse.ArgumentParser()
 ap.add_argument('--all-milp',action='store_true')
 ap.add_argument('--fresh',action='store_true')
 ap.add_argument('--only',nargs='*')
 opt=ap.parse_args()
 df=pd.read_csv(ROOT/'exact.csv').merge(pd.read_csv(ROOT/'fixed_support.csv'),on=['cohort','sample','ds','id','seed'],validate='one_to_one').merge(pd.read_csv(ROOT/'cut_bound.csv'),on=['cohort','sample'],validate='one_to_one')
 dest=ROOT/('milp_all.csv' if opt.all_milp else 'milp_recheck.csv')
 done={} if opt.fresh or not dest.exists() else {(r['cohort'],r['sample']):r for r in pd.read_csv(dest).to_dict('records')}
 for row in df.itertuples(index=False):
  key=(row.cohort,row.sample)
  if key in done or (opt.only and row.sample not in opt.only):continue
  path=ROOT/('Pave' if row.cohort=='Pave' else '')/'data'/(row.sample+'.npz')
  with np.load(path,allow_pickle=False) as z:d=dict(z)
  out=check(row,d,opt.all_milp)
  if out is None:print('pending',key,flush=True);continue
  done[key]=out
  tmp=dest.with_suffix('.part');pd.DataFrame(done.values()).to_csv(tmp,index=False);tmp.replace(dest)
  print(len(done),key,out['certificate'],out['milp_iterations'],flush=True)
if __name__=='__main__':main()
