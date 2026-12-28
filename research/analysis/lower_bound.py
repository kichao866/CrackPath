"""Independent lower bounds for a pixel veto via unit vertex cuts in the edited mask.
A lower bound never certifies attainment without an explicitly checked mask.
"""
from collections import defaultdict
from itertools import product
from pathlib import Path
import numpy as np,pandas as pd,hashlib,json
from scipy import ndimage as ndi
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_flow
from fixed_support import prepare
ROOT=Path(__file__).resolve().parent
def build(d,M=None):
 if M is None:A,M=prepare(d)
 else:A=d['base']>0;M=M>0
 H,W=A.shape
 # Contract fixed components. All remaining vertices in M are deletable unit sites.
 V,n=ndi.label(A&M,np.ones((3,3)))
 Y,X=np.where(M&~A);size=len(Y);V[Y,X]=n+1+np.arange(size)
 aidx={int(p):n+size+i+1 for i,p in enumerate(np.unique(d['anchors'][:,:2]))}
 cap=len(aidx)+size+n+1
 edges=set()
 def edge(i,j):
  if i!=j and i and j:edges.add((min(int(i),int(j)),max(int(i),int(j))))
 for dy,dx in product((-1,0,1),repeat=2):
  if not dx and not dy:continue
  w=np.pad(V,1)[Y+dy+1,X+dx+1]
  for h,v in zip(w[w>0],V[Y,X][w>0]):edge(h,v)
 neg=d['anchors'][:,2]>0
 pos=np.where(~neg&((d['a']>0)|(d['m']>0)))[0]
 negative=np.where(neg&(d['a']==0)&(d['m']==1))[0]
 compulsory=set()
 for j in pos:
  a,b=map(int,d['anchors'][j,:2]);compulsory.update((a,b))
  edge(aidx[a],aidx[b])
 for p,u in aidx.items():
  i,j=divmod(p,W);candidates=[]
  for y in range(max(0,i-4),min(i+5,H)):
   for x in range(max(0,j-4),min(j+5,W)):
    if (M[y,x] or A[y,x]) and (y-i)**2+(x-j)**2<=16:
     candidates.append(((y-i)**2+(x-j)**2,y,x))
  cans=[];ordered=sorted(candidates)
  for _,y,x in ordered:
   cans.append((y,x))
   if M[y,x] and A[y,x]:compulsory.add(p);break
  if not cans:continue
  # Each remaining q in M must touch the anchor if every possible earlier site
  # or q itself touches q. Here touch includes membership in one fixed component.
  sets=[]
  for y,x in cans:
   near=set(map(int,V[max(0,y-1):y+2,max(0,x-1):x+2].ravel()))-{0}
   sets.append(near)
   if M[y,x] and all(V[y,x] in z for z in sets):edge(u,V[y,x])
  if p in compulsory:
   for vertex in set.intersection(*sets):edge(u,vertex)
 # Edge paths are preserved whenever every variable site they use remains ON.
 # For a fixed compulsory anchor, all options include its nearest site.
 pairs={int(j):(aidx[int(d['anchors'][j,0])],aidx[int(d['anchors'][j,1])]) for j in negative}
 return cap,n,size,edges,pairs
def lower(d,M=None):
 cap,n,size,edges,pairs=build(d,M)
 if not pairs:return dict(bound=0,unsat=0,route=-1,demands=0)
 infinity=size+1
 # Every vertex is split into in and out, both directed arcs retained per edge.
 start=[];end=[];weight=[]
 for i in range(1,cap):
  start.append(2*i);end.append(2*i+1);weight.append(1 if n<i<=n+size else infinity)
 for a,b in edges:
  start.extend((2*a+1,2*b+1));end.extend((2*b,2*a));weight.extend((infinity,infinity))
 network=csr_matrix((np.array(weight,dtype='int64'),(start,end)),shape=(2*cap,2*cap))
 cut={}
 for j,(src,dst) in pairs.items():
  cut[j]=int(maximum_flow(network,2*src,2*dst+1,method='dinic').flow_value)
 j=max(cut,key=cut.get)
 return dict(bound=-1 if cut[j]>=infinity else cut[j],unsat=int(cut[j]>=infinity),route=j,demands=len(pairs))
def main():
 rows=[]
 for name,ext in [('six',''),('Pave','Pave')]:
  root=ROOT/ext
  df=pd.read_csv(root/'separation.csv')
  for row in df[df.free_n==0].itertuples(index=False):
   f=root/'data'/(row.sample+'.npz');assert hashlib.sha256(f.read_bytes()).hexdigest()==row.sha256
   with np.load(f,allow_pickle=False) as info:d=dict(info)
   result=lower(d)
   rows.append(dict(cohort=name,sample=row.sample,**result))
 f=pd.DataFrame(rows);f.to_csv(ROOT/'cut_bound.csv',index=False)
 print(f.groupby(['cohort','unsat']).size())
if __name__=='__main__':main()
