"""Sufficient exclusions for arbitrary rollback using only compulsory contacts.
All components are 8-connected. Each contact and every route index can be replayed.
"""
from collections import deque,defaultdict
from pathlib import Path
from scipy import ndimage as ndi
import numpy as np
import pandas as pd
import itertools,json,hashlib
ROOT=Path(__file__).resolve().parent
def prepare(d):
 r=d['regions'].astype('int32')
 A=d['base']>0
 diff=(r>0)&((int(d['chosen'])>>np.maximum(0,r-1))%2==1)
 M=A^diff
 return A,M
def solve(d,M=None,rooted=False):
 if M is None:A,M=prepare(d)
 else:A=d['base']>0;M=(M>0)
 L,k=ndi.label(A&M,structure=np.ones((3,3),int))
 allpx=A|M
 H,W=A.shape
 # Under a grounding requirement every retained added site has a path
 # through its possible added region to at least one original foreground site.
 inherited={}
 blobs=None
 if rooted:
  blobs,nblobs=ndi.label(M&~A,np.ones((3,3)))
  for j in range(1,nblobs+1):
   frontier=ndi.binary_dilation(blobs==j,structure=np.ones((3,3)))&A
   contacts=[]
   for a,b in zip(*np.where(frontier)):
    near=L[max(0,a-1):a+2,max(0,b-1):b+2]
    contacts.append({int(t) for t in near.ravel() if t})
   if not contacts:allpx[blobs==j]=False
   else:inherited[j]=set.intersection(*contacts)
 n=d['anchors'][:,2]
 keep_pos=np.flatnonzero((n==0)&((d['a']==1)|(d['m']==1)))
 keep_neg=np.flatnonzero((n==1)&((d['a']==0)|(d['m']==0)))
 graph=defaultdict(dict);present=set();options={};fixed={}
 def edge(u,v,k):graph[u][v]=k;graph[v][u]=k
 for j in keep_pos:
  a,b,_=list(map(int,d['anchors'][j]))
  present.update([a,b]);edge(a,b,'positive '+str(j))
 # Every possible nearest site appears no later than the first compulsory site.
 for p in map(int,np.unique(d['anchors'][:,:2])):
  i,j=divmod(p,W)
  sites=sorted(((t-i)**2+(x-j)**2,t,x) for t in range(max(0,i-4),min(H,i+5)) for x in range(max(0,j-4),min(W,j+5)) if allpx[t,x] and (t-i)**2+(x-j)**2<=16)
  neighbourhoods=[];z=[]
  for _,a,b in sites:
   z.append((a,b))
   neighbours=L[max(0,a-1):a+2,max(0,b-1):b+2]
   adjacent=set(int(v) for v in neighbours.ravel() if v)
   if rooted and blobs[a,b]:adjacent|=inherited[int(blobs[a,b])]
   neighbourhoods.append(adjacent)
   if L[a,b]:present.add(p);break
  if p in present:
   if not neighbourhoods:
    # A required positive anchor has lost every potential snap witness.
    return [dict(negative=-1,path=[p],reasons=['unsupported anchor'],sites={p:[]})]
   fixed[p]=sorted(set.intersection(*neighbourhoods))
   options[p]=z
   for comp in fixed[p]:edge(p,-comp,'contact')
 for a,b in itertools.combinations(sorted(present),2):
  # Any choices within one 8-neighbourhood must be joined.
  if all(max(abs(i-y),abs(j-x))<=1 for (i,j),(y,x) in itertools.product(options[a],options[b])):
   edge(a,b,'adjacent')
 out=[]
 for j in keep_neg:
  a,b,_=list(map(int,d['anchors'][j]))
  if a not in present or b not in present:continue
  prev={a:None};q=deque([a])
  while q and b not in prev:
   p=q.popleft()
   for r in sorted(graph[p]):
    if r not in prev:prev[r]=p;q.append(r)
  if b not in prev:continue
  proof=[b]
  while proof[-1]!=a:proof.append(prev[proof[-1]])
  proof.reverse()
  out.append(dict(negative=int(j),path=proof,reasons=[graph[u][v] for u,v in zip(proof,proof[1:])],sites={p:options[p] for p in proof if p>=0}))
 return out
def main():
 rows=[];full={};second={}
 for name,ext in [('six',''),('Pave','Pave')]:
  root=ROOT/ext;idx=pd.read_csv(root/'separation.csv')
  sub=idx[idx.free_n==0].copy()
  for row in sub.itertuples(index=False):
   src=root/'data'/(row.sample+'.npz')
   assert hashlib.sha256(src.read_bytes()).hexdigest()==row.sha256
   with np.load(src,allow_pickle=False) as z:d=dict(z)
   ans=solve(d)
   rc=solve(d,rooted=True)
   second[name+'_'+row.sample]=rc
   best=min(ans,key=lambda t:len(t['path'])) if ans else dict(negative=-1,path=[],reasons=[])
   full[name+'_'+row.sample]=ans
   rows.append(dict(cohort=name,sample=row.sample,ds=row.ds,id=row.id,seed=row.seed,forced=len(ans),grounded=len(rc),negative=best['negative'],chain=json.dumps(best['path']),edges=json.dumps(best['reasons'])))
 f=pd.DataFrame(rows)
 f.to_csv(ROOT/'fixed_support.csv',index=False)
 (ROOT/'fixed_support.json').write_text(json.dumps(full,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
 (ROOT/'fixed_rooted.json').write_text(json.dumps(second,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
 print(f.assign(excluded=f.forced>0,extra=f.grounded>0).groupby(['cohort','excluded','extra']).size())
 print(f[f.forced>0].groupby('edges').size().to_string()[:900])
if __name__=='__main__':main()
