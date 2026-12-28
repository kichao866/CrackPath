"""Exhaustive small-grid cross-checks, including additions, deletions and border effects."""
from pathlib import Path
from scipy import ndimage
import numpy as np,itertools,pandas as pd
from check_pixels import ray,evaluate,COVER
from pixels import Rollback,rootless
from lower_bound import lower
from verify_support import valid
ROOT=Path(__file__).resolve().parent
def problem(rng,h,w,n):
 # Draw clustered foreground with gaps and singleton pixels, then toggle a random subset.
 base=ndimage.gaussian_filter(rng.uniform(size=(h,w)),.65)>.563
 idx=rng.choice(h*w,n,replace=False)
 m=base.copy();m.flat[idx]=~m.flat[idx]
 pts=rng.choice(h*w,10,replace=False)
 anchors=[];pixels=[];ptr=[0]
 for j in range(12):
  a,b=rng.choice(pts,2,replace=False)
  i,k=divmod(a,w);r,s=divmod(b,w)
  neg=int(j>=6)
  anchors.append([a,b,neg])
  if not neg:
   length=1+max(abs(i-r),abs(k-s))
   y=np.rint(np.linspace(i,r,length)).astype(int)
   x=np.rint(np.linspace(k,s,length)).astype(int)
   pixels.extend((y*w+x).tolist())
  ptr.append(len(pixels))
 d=dict(base=base.astype(np.uint8),anchors=np.array(anchors),ptr=np.array(ptr),pix=np.array(pixels))
 for c,z in [('a',base),('m',m)]:d[c]=evaluate(d,z)[0].astype(np.uint8)
 neg=d['anchors'][:,2];previous=d['a']!=neg;final=d['m']!=neg
 if not ((previous&~final).any() and (final&~previous).any()):return None
 return d,m.astype('uint8')
def brute(d,m):
 base=d['base'];idx=np.flatnonzero((base!=m).ravel());h,w=m.shape
 neg=d['anchors'][:,2];need=((d['a']!=neg)|(d['m']!=neg))
 loc={}
 for p in d['anchors'][:,:2].ravel():
  if p not in loc:loc[p]=ray(p,m.shape)
 pts=[]
 for j in np.where(need)[0]:
  p,q,k=d['anchors'][j]
  pts.append((loc[p],loc[q],k,d['pix'][d['ptr'][j]:d['ptr'][j+1]]))
 best=None;root=False
 for word in range(1<<len(idx)):
  mask=m.copy();take=(word>>np.arange(len(idx)))&1
  mask.ravel()[idx]^=np.uint8(take)
  l=ndimage.label(mask,structure=np.ones((3,3)))[0]
  hit=ndimage.binary_dilation(mask,structure=COVER).ravel()
  L=l.ravel()
  for first,second,k,px in pts:
   a=next((L[y] for y in first if L[y]),0)
   b=next((L[y] for y in second if L[y]),0)
   link=a and b==a
   if not k:link=link and int(hit[px].sum())*10>=7*len(px)
   if bool(link)==bool(k):break
  else:
   count=int(take.sum())
   best=count if best is None else min(count,best)
   if not (set(L)-set(l[base>0])-{0}):root=True
 return -1 if best is None else best,int(root)
def main():
 rng=np.random.default_rng(20261220)
 rows=[];attempts=0
 while len(rows)<160:
  attempts+=1
  h,w=rng.integers(10,19,2);n=int(rng.integers(4,10))
  result=problem(rng,h,w,n)
  if result is None:continue
  d,m=result
  q=Rollback(d,m)
  aa,bb=q.solve()
  first=-1 if aa is None else int(np.count_nonzero(m!=aa))
  expected,rooted=brute(d,m)
  assert first==expected and int(bb is not None)==rooted,(attempts,first,expected,bb is not None,rooted)
  for i,mask in enumerate([aa,bb]):
   if mask is not None:
    states,_snap,_cc=evaluate(d,mask)
    assert (states[q.req]!=d['anchors'][q.req,2]).all()
    if i:assert rootless(mask,d['base'])==0
  bound=lower(d,m)
  if first>0:assert not bound['unsat'] and first>=bound['bound']
  rows.append(dict(draw=attempts,height=h,width=w,mutable=n,states=2**n,minimum=first,rooted=rooted,lower=bound['bound'],status='pass'))
  if len(rows)%20==0:print('validated',len(rows),flush=True)
 f=pd.DataFrame(rows)
 f.to_csv(ROOT/'toy_checks.csv',index=False)
 print('states',f.states.sum(),'feasible',(f.minimum>0).sum(),'grounded',f.rooted.sum())
if __name__=='__main__':main()
