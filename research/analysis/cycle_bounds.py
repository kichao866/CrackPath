"""Four-neighbour separation bound for the remaining large contact instance.

Use full-resolution padded masks. The two parity bits of a closed walk
record separation from a fixed reference pixel of (i) a required nearest
match and (ii) a possible initial contact. See Contact_certificate.md.
"""
from collections import deque
from check_pixels import *
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from contact_cost import verify
FOUR=nd.generate_binary_structure(2,1)
ID='s42_023'
def crossings(d,t,w):
 # Start at d+(.25,.25), first move horizontally,
 # then move vertically to t+(.25,.25).
 y,x=d;b,c=t
 for j in range(min(x,c)+1,max(x,c)+1):yield y*w+j,(y+1)*w+j
 for i in range(min(y,b)+1,max(y,b)+1):yield i*w+c,i*w+c+1

class Cycles:
 def __init__(self,a,m):
  assert not (a&~m).any()
  self.a=np.pad(a,1);self.m=np.pad(m,1)
  h,w=self.a.shape;self.w=w
  Q,n=nd.label(~self.m,structure=FOUR)
  self.out=int(Q[0,0]);self.zeros=n
  Q[self.m&~self.a]=np.arange(n+1,n+1+np.count_nonzero(self.m&~self.a))
  self.Q=Q.ravel();self.n=int(Q.max())+1
  ids=np.arange(Q.size).reshape(h,w)
  i=np.r_[ids[:,:-1].ravel(),ids[:-1,:].ravel()]
  j=np.r_[ids[:,1:].ravel(),ids[1:,:].ravel()]
  ok=(self.Q[i]!=self.Q[j])&(self.Q[i]>0)&(self.Q[j]>0)
  self.i=i[ok];self.j=j[ok]
  self.x,self.y=self.Q[self.i],self.Q[self.j]
 def bound(self,d,t,r,early,limit=44,engine='scipy'):
  shift=lambda p:(int(p[0])+1,int(p[1])+1)
  d,t,r=map(shift,(d,t,r))
  assert self.a[d] and self.a[r] and self.m[t] and not self.a[t]
  n=self.n;k=len(early);cut=int(self.Q.reshape(self.a.shape)[t])
  bits=np.zeros(2*self.Q.size,np.uint8)
  for bit,other in [(1,t),(2,r)]:
   for i,j in crossings(d,other,self.w):
    # Paths between test points never cut a free background edge.
    assert self.m.flat[i] and self.m.flat[j],(d,t,r,i,j)
    bits[2*i+int(j==i+1)]^=bit
  z=bits[2*self.i+(self.j==self.i+1)]
  starts=np.unique(self.x[(z&1)>0])
  phase=np.arange(4).reshape(4,1)
  x=(self.x[None,:]+phase*n).ravel();y=(self.y[None,:]+(phase^z[None,:])*n).ravel()
  s,dst=np.r_[x,y],np.r_[y,x]
  cost=np.arange(n)>self.zeros
  for p in early:cost[self.Q.reshape(self.a.shape)[shift(p)]]=0
  # Retain parallel arcs once, irrespective of shared side length.
  pairs=np.unique(s.astype('int64')*(4*n)+dst)
  s,dst=np.divmod(pairs,4*n)
  base=(np.arange(4*n)%n)!=cut
  def shortest(allowed,src):
   src=src[allowed[src]]
   if not len(src):return limit-k
   ok=allowed[s]&allowed[dst]
   a,b=s[ok],dst[ok]
   target=src+3*n
   maximum=limit-k
   if engine=='scipy':
    mat=csr_matrix((cost[b%n].astype(int),(a,b)),shape=(4*n,4*n))
    D=dijkstra(mat,directed=True,indices=src,limit=maximum)
    return int(np.min(D[np.arange(len(src)),target],initial=maximum))
   else:
    # Zero-one BFS using simple adjacency lists, with no sparse library.
    assert engine=='bfs'
    adj=[[] for _ in range(4*n)]
    for i,j in zip(a.tolist(),b.tolist()):adj[i].append(j)
    weights=cost.tolist()*4
    for start,end in zip(src.tolist(),target.tolist()):
     q=deque([start]);v=[maximum]*(4*n);v[start]=0
     while q:
      i=q.popleft()
      if i==end:maximum=min(maximum,v[i]);break
      for j in adj[i]:
       alt=v[i]+weights[j]
       if alt<v[j]:
        v[j]=alt
        if weights[j]:q.append(j)
        else:q.appendleft(j)
    return maximum
  om=self.out
  i1=base.copy();i1[om+n]=i1[om+2*n]=False
  i2=base.copy();i2[om::n]=False
  around=shortest(i1,np.array([om]))
  inside=shortest(i2,starts)
  return k+min(around,inside)

def instance():
 p=ROOT/'data'/(ID+'.npz')
 tab=pd.read_csv(ROOT/'separation.csv')
 e=tab.loc[tab['sample']==ID].iloc[0]
 assert e.sha256==hashlib.sha256(p.read_bytes()).hexdigest()
 with np.load(p,allow_pickle=False) as z:d=dict(z)
 a,m=reference(d)
 aa=components(a);mm=components(m)
 v=30*512+341;w=35*512+340;u=37*512+338;j=186*512+186
 req=set((min(p,q),max(p,q),n) for (p,q,n),b,c in zip(d['anchors'],d['a'],d['m']) if b!=n or c!=n)
 for l,h,g in [(u,v,1),(v,w,0),(u,j,0)]:
  assert (min(l,h),max(l,h),g) in req
 assert a.flat[j] and not (a&~m).any()
 opts=[divmod(x,512) for x in ray(w,a.shape) if m.flat[x]]
 assert len(opts)==49 and all(not a[t] for t in opts)
 rr=[(0,341),(25,340)]
 assert all(mm[t]==mm.flat[j] and aa[t[0],323]==aa.flat[j] for t in opts)
 assert all(a[r] for r in rr)
 assert set(aa[(mm==mm.flat[j])&a])=={aa.flat[j]}|{aa[r] for r in rr}
 return d,a,m,opts,rr
def witness(d,a,m):
 # The stored horizontal and vertical runs form a checked 44-site witness.
 mask=m.copy()
 mask[21,334:343]=0
 mask[22:36,334]=0;mask[22:36,342]=0
 mask[35,335:342]=0
 ids=np.flatnonzero(m!=mask).tolist()
 assert len(ids)==44
 verify(d,ids)
 return ids
def main():
 ap=argparse.ArgumentParser()
 ap.add_argument('--engine',choices=['scipy','bfs'],default='scipy');ap.add_argument('--record',action='store_true')
 args=ap.parse_args()
 d,a,m,opts,rr=instance()
 ids=witness(d,a,m);print('upper',len(ids),flush=True)
 g=Cycles(a,m);print('vertices',g.n,flush=True)
 results=[]
 for r in rr:
  for k,t in enumerate(opts[:len(ids)]):
   b=g.bound((t[0],323),t,r,opts[:k],len(ids),args.engine)
   assert b>=len(ids),(r,t,k,b)
   results.append(dict(contact_y=r[0],contact_x=r[1],order=k,match_y=t[0],match_x=t[1],capped_bound=b))
  print('verified',r,'lower bound',len(ids),'through',len(results),'branches',flush=True)
 csvfile=ROOT/'cycle_bounds.csv'
 if args.record:
  pd.DataFrame(results).to_csv(csvfile,index=False)
  tab=pd.read_csv(ROOT/'contact_cost.csv')
  ii=tab[(tab.cohort=='six')&(tab['sample']==ID)].index
  assert len(ii)==1
  row=tab.loc[ii[0]]
  assert int(row.low)<=len(ids)<=int(row.high)
  tab.loc[ii[0],['low','high','indices','status']]=[len(ids),len(ids),json.dumps(ids,separators=(',',':')),'pass']
  tmp=ROOT/'contact_cost.part';tab.to_csv(tmp,index=False);tmp.replace(ROOT/'contact_cost.csv')
 else:assert pd.DataFrame(results).equals(pd.read_csv(csvfile))
if __name__=='__main__':main()
