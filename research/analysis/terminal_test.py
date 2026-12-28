"""Independent exclusion by conditioning on two nearest sites, without a search over masks."""
import itertools
import numpy as np
from scipy import ndimage
from check_pixels import ray,reference,evaluate,ROOT,NBR
import pandas as pd,json

def exclusion(d):
 A,M=reference(d);F=A&M;U=A|M;H,W=A.shape
 r=d['anchors'];good=(d['a']!=r[:,2])|(d['m']!=r[:,2])
 pos_ids=np.flatnonzero(good&(r[:,2]==0));neg_ids=np.flatnonzero(good&(r[:,2]==1))
 positive=set(r[pos_ids,:2].ravel())
 def choices(p):
  out=[];off=[]
  for s in ray(p,A.shape):
   if not U.flat[s]:continue
   out.append((s,tuple(off)))
   if F.flat[s]:return out
   off.append(s)
  if p not in positive:out.append((-1,tuple(off)))
  return out
 def options(p,low,high):
  out=[]
  for s in ray(p,A.shape):
   if not high.flat[s]:continue
   out.append(s)
   if low.flat[s]:break
  return out
 for j in neg_ids:
  p,q,_=map(int,r[j])
  if p not in positive and q not in positive:continue
  proof=[]
  for (s,u),(t,v) in itertools.product(choices(p),choices(q)):
   # Force the guessed pair and forbid each site which would steal the assignment.
   ans=dict(s=s,t=t)
   if s in v or t in u:proof.append(dict(**ans,why='inconsistent'));continue
   low,high=F.copy(),U.copy()
   if s!=-1:low.flat[s]=True
   if t!=-1:low.flat[t]=True
   high.flat[list(u+v)]=False
   L=ndimage.label(low,structure=NBR)[0]
   if s!=-1 and t!=-1 and L.flat[s]==L.flat[t]:
    proof.append(dict(**ans,why='fixed connection'));continue
   # An obligatory path from one terminal cannot touch the other's fixed component.
   # Take all remaining sites, an optimistic superset of every admissible path.
   reason=None
   for idx,opp,here in [(p,t,s),(q,s,t)]:
    if here==-1:continue
    optimistic=high.copy()
    if opp!=-1:optimistic[ndimage.binary_dilation(L==L.flat[opp],structure=NBR)]=False
    active=ndimage.label(optimistic,structure=NBR)[0]
    for i in pos_ids:
     a,b,_=map(int,r[i])
     if idx not in (a,b):continue
     cand=options(b if idx==a else a,low,high)
     if not active.flat[here] or active.flat[here] not in set(active.flat[cand]):
      reason=dict(**ans,why='no path',positive=int(i));break
    if reason:break
   if not reason:break
   proof.append(reason)
  else:
   return dict(negative=int(j),anchors=[p,q],proof=proof)
 return {}
def main():
 f=pd.read_csv(ROOT/'exact.csv');z={}
 for row in f[f.pixel==0].itertuples(index=False):
  folder=ROOT/('Pave' if row.cohort=='Pave' else '')
  with np.load(folder/'data'/(row.sample+'.npz')) as d:res=exclusion(dict(d))
  if res:z[row.cohort+'_'+row.sample]=res
  print(row.cohort,row.sample,len(res.get('proof',[])),flush=True)
 (ROOT/'terminal_proofs.json').write_text(json.dumps(z,indent=2)+'\n',encoding='utf8')
if __name__=='__main__':main()
