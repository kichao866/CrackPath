"""Independent decision version of the rollback question.
Re-use only the geometry of the MILP audit. The interval constraints admit a binary
extension: take the exact connected-component side assignment, set gaps to [0,1],
and choose a single witness for every snapped anchor. Encode the integer rows with
an independent cardinality engine. Cross-check threshold infeasibility at optimum-1.
"""
from pathlib import Path
from collections import Counter
from itertools import groupby
import json,hashlib,sys,time
import numpy as np,pandas as pd
from pysat.solvers import Solver
from pysat.card import CardEnc,EncType
from check_pixels import Verify,reference,evaluate,ROOT,NBR
from scipy import ndimage
def clauses(vars,limit,top):
 if limit<0:return [[]],top
 if limit>=len(vars):return [],top
 if limit==0:return [[-v] for v in vars],top
 if limit+1==len(vars):return [[-v for v in vars]],top
 if limit==1 and len(vars)<9:
  return [[-s,-t] for i,s in enumerate(vars) for t in vars[:i]],top
 enc=EncType.seqcounter if limit<=32 or len(vars)-limit<=32 else EncType.kmtotalizer
 m=CardEnc.atmost(vars,bound=limit,top_id=top,encoding=enc)
 return m.clauses,max(top,m.nv)
def binary(q):
 top=len(q.ub)
 with Solver(name='g42') as s:
  for j,(a,b) in enumerate(zip(q.lb,q.ub)):
   if a==1:s.add_clause([j+1])
   if b==0:s.add_clause([-(j+1)])
  pos=0
  for i,(a,b) in enumerate(zip(q.lower,q.upper)):
   z=Counter()
   while pos<len(q.r) and q.r[pos]==i:
    z[q.c[pos]+1]+=q.v[pos];pos+=1
   assert all(abs(v)<=1 for v in z.values())
   L=[j*int(v) for j,v in z.items() if v]
   neg=sum(x<0 for x in L)
   if a!=-np.inf:
    cs,top=clauses([-x for x in L],len(L)-neg-int(a),top)
    if cs:s.append_formula(cs)
   if b!=np.inf:
    cs,top=clauses(L,int(b)+neg,top)
    if cs:s.append_formula(cs)
  assert pos==len(q.r)
  s.set_phases([(i+1 if q.m.flat[k] else -i-1) for k,i in q.x.items()])
  if not s.solve():return None
  model=np.array(s.get_model())
  v=q.fixed.copy()
  for p,k in q.x.items():v.flat[p]=model[k]>0
  return v
def threshold(d,a,m,k):
 # No smaller plan may satisfy the obligations. A constructive solution at k
 # is tested separately by dense re-evaluation. A negative k asks feasibility.
 if k<0:
  from terminal_test import exclusion
  if exclusion(d):return 0
 q=Verify(d,a,m,None if k<0 else int(k)-1,False)
 for i in range(1000):
  b=binary(q)
  if b is None:return i+1
  assert k<0 or np.count_nonzero(b!=m)<k
  out,sites,L=evaluate(d,b)
  bad=np.where(q.req&(out==d['anchors'][:,2]))[0]
  assert len(bad)>0,'smaller plan exists'
  for j in bad:
   p,t,neg=d['anchors'][j]
   if neg:q.separate(j);continue
   x,y=sites[p],sites[t]
   assert x is not None and y is not None and L[x]!=L[y]
   for u in (x,y):
    border=ndimage.binary_dilation((L==L[u]).reshape(b.shape),structure=NBR)&~b
    q.row([(v,1) for z,v in q.x.items() if border.flat[z]]+[(q.anchor[p][x],-1),(q.anchor[t][y],-1)],lo=-1)
 raise RuntimeError('no conclusion after iteration limit')
def validate_row(row,d):
 a,m=reference(d)
 req=(d['a']!=d['anchors'][:,2])|(d['m']!=d['anchors'][:,2])
 for mask,y in [(a,'a'),(m,'m')]:assert np.array_equal(evaluate(d,mask)[0],d[y])
 assert (a!=m).sum()==row.mutable
 for name in ['pixel','rooted']:
  if not getattr(row,name):continue
  idx=json.loads(getattr(row,name+'_indices'));b=m.copy()
  b.ravel()[idx]=a.ravel()[idx]
  assert len(idx)==getattr(row,name+'_changes')==np.count_nonzero(b!=m)
  out,_,L=evaluate(d,b)
  assert (out[req]!=d['anchors'][req,2]).all()
  if name=='rooted':assert set(np.unique(L))-set(np.unique(L[a.ravel()]))<={0}
 assert not (row.rooted and not row.pixel)
 assert row.pixel==(row.pixel_changes>0)
 return threshold(d,a,m,row.pixel_changes)
def main():
 src=ROOT/'exact.csv'
 out=ROOT/'pixel_checks.csv'
 df=pd.read_csv(src)
 done={} if '--fresh' in sys.argv or not out.exists() else {(r['cohort'],r['sample']):r for r in pd.read_csv(out).to_dict('records')}
 for row in df.itertuples(index=False):
  key=(row.cohort,row.sample)
  if key in done:continue
  base=ROOT/('Pave' if key[0]=='Pave' else '')
  f=base/'data'/(key[1]+'.npz')
  with np.load(f,allow_pickle=False) as z:d=dict(z)
  print('check',key,'min',row.pixel_changes,flush=True)
  tries=validate_row(row,d)
  done[key]=dict(cohort=row.cohort,sample=row.sample,status='pass',minimum=row.pixel_changes,
                 rooted=row.rooted,rounds=tries,method='terminal enumeration' if tries==0 else 'Glucose intervals',source_sha256=hashlib.sha256(f.read_bytes()).hexdigest())
  tmp=out.with_suffix('.part')
  pd.DataFrame(done.values()).to_csv(tmp,index=False)
  tmp.replace(out);print('validated',len(done),'rounds',tries,flush=True)
if __name__=='__main__':main()
