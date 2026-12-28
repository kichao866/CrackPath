"""Independent search for a short enough boundary in the planar certificate.

This implements the bound on the original (unpadded) nonfixed foreground
graph. There is no background vertex, sparse matrix or four-sheet graph.
A cost-zero boundary may run outside the possible foreground. Every excursion
between exterior visits can then be tested separately.
"""
from collections import deque
from pixels import *
def main():
 f=pd.read_csv(ROOT/'contact_cost.csv')
 row=f[(f.cohort=='six')&(f['sample']=='s42_023')].iloc[0]
 with np.load(ROOT/'data/s42_023.npz',allow_pickle=False) as z:d=dict(z)
 q=Rollback(d)
 a=q.A!=0;m=q.M!=0
 assert (m|a==m).all()
 idx=json.loads(row.indices)
 b=q.M.copy();b.flat[idx]=q.A.flat[idx]
 upper=int(np.count_nonzero(q.M!=b))
 assert upper==row.high==row.low==44
 assert not rootless(b,q.A)
 answers=dense_check(d,b)
 assert np.all(answers[q.req]!=d['anchors'][q.req,2])
 def xy(y,x):return 512*y+x
 s=xy(35,340);v=xy(30,341);u=xy(37,338);d0=xy(186,186)
 assert (s,v) in q.positive or (v,s) in q.positive
 assert (u,d0) in q.positive or (d0,u) in q.positive
 assert (u,v) in q.negative or (v,u) in q.negative
 cc=connected(m);roots=connected(a)
 origin=xy(32,323)
 targets=[xy(1,341),xy(26,340)]
 assert roots.flat[origin]==roots.flat[d0]>0
 assert len(set(roots.flat[targets]))==2
 assert set(roots[(cc==cc.flat[d0])&a])==set(roots.flat[targets+[origin]])
 assert cv2.connectedComponents(1-np.pad(q.M,1),connectivity=4)[0]==2
 coords=np.flatnonzero((m&~a).ravel()).tolist()
 table={p:i for i,p in enumerate(coords)}
 layer=[[] for p in coords];front=set()
 for p,i in table.items():
  y,x=divmod(p,512)
  if 0 in (x,y) or 511 in (x,y):front.add(i)
  for z in neighbours(p,[(0,1),(0,-1),(1,0),(-1,0)],512,512):
   if z in table:layer[i].append(table[z])
   elif not m.flat[z]:front.add(i)
 times=0
 for count,z in enumerate(list(q.rays[s])[:upper]):
  assert z in table and cc.flat[z]==cc.flat[d0]
  # The two reference curves start at (32+.25,323-.25).
  # Cross the lattice edges going east, then north or south.
  early={table[x] for x in list(q.rays[s])[:count]}
  ban=table[z]
  for dst in targets:
   cuts=defaultdict(int)
   seeds=set()
   for bit,p in [(1,z),(2,dst)]:
    y,x=divmod(p,512);assert x>323
    lines=[(xy(32,c),xy(33,c)) for c in range(323,x)]
    lines.extend((xy(h,x-1),xy(h,x)) for h in range(min(32,y)+1,max(32,y)+1))
    for r,k in lines:
     assert m.flat[r] and m.flat[k]
     if r not in table or k not in table:continue
     i,j=table[r],table[k]
     if i==ban or j==ban:continue
     cuts[i,j]^=bit;cuts[j,i]^=bit
     if bit==1:seeds.add(i)
   links=[[(j,cuts.get((i,j),0)) for j in adj if j!=ban] for i,adj in enumerate(layer)]
   left=upper-count
   def possible(start,end,is_loop):
    dist={};todo=deque()
    for i in start:
     if i==ban:continue
     w=int((not is_loop) and i not in early)
     dist[i,0]=w
     if w:todo.append((i,0))
     else:todo.appendleft((i,0))
    while todo:
     i,code=todo.popleft()
     v0=dist[i,code]
     if v0>=left:continue
     if code==3 and i in end:return True
     for j,bit in links[i]:
      key=(j,code^bit)
      pay=j not in early
      w=v0+int(pay)
      if w<dist.get(key,left):
       dist[key]=w
       if pay:todo.append(key)
       else:todo.appendleft(key)
    return False
   assert not possible(front,front,False),(count,dst,'open')
   for i in seeds:assert not possible({i},{i},True),(count,dst,i)
   times+=1
  if count%10==0:print('checked',times,flush=True)
 print('Boundary exclusions',times,'minimum',upper)
if __name__=='__main__':main()
