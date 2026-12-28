"""Find minimum contradictory sets of anchor requirements in the archived candidate library."""
from separate import *
from itertools import combinations
def bits(x):
 return int.from_bytes(np.packbits(x.astype(np.uint8),bitorder='little').tobytes(),'little')
def minimum(req,ok,neg,plan):
 # A contradiction must include both a decision unique to A and one unique to M.
 old=[r for r in req if not ok[plan,r]]
 new=[r for r in req if not ok[0,r]]
 shared=[r for r in req if ok[0,r] and ok[plan,r] and not ok[:,r].all()]
 L=old+new+shared
 B={k:bits(ok[:,k]) for k in L}
 witnesses=[(i,j) for i in old for j in new if not B[i]&B[j]]
 direct=[(i,j) for i,j in witnesses if neg[i] and not neg[j]]
 if witnesses:return list((direct or witnesses)[0]),len(witnesses),len(direct)
 # Increase cardinality. Prune any requirement whose removal cannot add a plan.
 def recurse(chosen,valid,others,k):
  if not valid:return chosen
  if k==0 or len(others)<k:return None
  if k==1:
   return next((chosen+[u] for u in others if not valid&B[u]),None)
  for w,u in enumerate(others):
   v=valid&B[u]
   if v==valid:continue
   result=recurse(chosen+[u],v,others[w+1:],k-1)
   if result:return result
 for k in range(3,len(L)+1):
  for i in old:
   for j in new:
    result=recurse([i,j],B[i]&B[j],[u for u in L if u not in [i,j]],k-2)
    if result:
     assert len(result)==k
     return result,0,0
 raise RuntimeError('no contradictory subset')
def main():
 records=[];examples=[]
 for row in pd.read_csv(ROOT/'separation.csv').itertuples(index=False):
  if row.free_n:continue
  d=data_case(row)
  _,_,st,_,_=solve(d)
  assert hashlib.sha256(st.tobytes()).hexdigest()==row.state_sha256
  neg=d['anchors'][:,2].astype(bool)
  ok=st!=neg
  req=np.flatnonzero(ok[0]|ok[row.chosen])
  assert not ok[:,req].all(axis=1).any()
  core,count,imp=minimum(req,ok,neg,row.chosen)
  assert not ok[:,core].all(axis=1).any()
  rows=[];q=[]
  for i in core:
   keep=[j for j in core if j!=i]
   choice=int(np.flatnonzero(ok[:,keep].all(axis=1))[0])
   test,_=dense(d,choice)
   assert (test[keep]!=neg[keep]).all() and test[i]==neg[i]
   rec=dict(sample=row.sample,ds=row.ds,seed=row.seed,route=int(i),negative=int(neg[i]),ref_a=int(d['a'][i]),ref_m=int(d['m'][i]),desired=int(not neg[i]),start=int(d['anchors'][i,0]),end=int(d['anchors'][i,1]),witness_omitting_this_route=choice,plans_meeting_this_requirement=int(ok[:,i].sum()))
   rows.append(rec);q.append(rec['route'])
  examples.extend(rows)
  # A single bit mediates the incompatibility if no feasible setting of the other bits changes the conflicting decisions.
  certain=[];dependent=[]
  if len(core)==2:
   for j in range(row.n):
    switch=(np.arange(len(st))>>j)&1
    forced=[]
    for k in core:
     vals=switch[ok[:,k]]
     forced.append(int(vals[0]) if np.all(vals==vals[0]) else None)
    if None not in forced and forced[0]!=forced[1]:certain.append(j+1)
    if all(np.any(st[:,k]!=st[np.arange(len(st))^(1<<j),k]) for k in core):dependent.append(j+1)
  records.append(dict(sample=row.sample,ds=row.ds,id=row.id,seed=row.seed,group=row.group,chosen=row.chosen,n=row.n,plans=row.plans,minimum=len(core),two_conflicts=count,repair_implies_new_link=imp,core=','.join(map(str,q)),opposite_required_bits=','.join(map(str,certain)),sensitive_to_common_bits=','.join(map(str,dependent))))
 pd.DataFrame(records).to_csv(ROOT/'conflicts.csv',index=False)
 pd.DataFrame(examples).to_csv(ROOT/'cores.csv',index=False)
 print('sizes',Counter(r['minimum'] for r in records),'direct',sum(r['repair_implies_new_link']>0 for r in records),'opposite bits in chosen proof',sum(bool(r['opposite_required_bits']) for r in records),'cases',len(records),flush=True)
if __name__=='__main__':main()
