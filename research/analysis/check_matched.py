"""A path-to-contact check independent of the SAT solver."""
from check_pixels import *
from pixels import chosen_mask,dense_check,rootless
def blocked_by(d,a,m,extra):
 # For any unavoidable contact with F, having an active path from each
 # terminal to A forces both through the closed neighbourhood of F.
 U=m|a;F=components(m&a)
 H,W=F.shape
 def options(u):
  for z in ray(u,F.shape):
   if U.flat[z]:yield z
   if F.flat[z]:break
 taps={u:list(options(u)) for u in extra.ravel()}
 G=components(U)
 included=set(G.ravel()[sum(taps.values(),[])])-{0}
 labels=sorted(set(F[np.isin(G,list(included))])-{0})
 for j in labels:
  possible=U&~nd.binary_dilation(F==j,structure=NBR)
  L=components(possible)
  reached=np.isin(L,np.unique(L[a&possible]))&possible
  impossible={u for u,ids in taps.items() if not np.any(reached.ravel()[ids])}
  for p,r in extra:
   if p in impossible and r in impossible:return int(p),int(r),int(j)
 return None
def main():
 f=pd.read_csv(ROOT/'matched.csv')
 verify=[]
 for r in f.itertuples(index=False):
  p=ROOT/('Pave' if r.cohort=='Pave' else '')/'data'/(r.sample+'.npz')
  assert hashlib.sha256(p.read_bytes()).hexdigest()==r.source_sha256
  with np.load(p,allow_pickle=False) as z:d=dict(z)
  a,m=reference(d)
  assert np.array_equal(chosen_mask(d),m)
  y=d['anchors'][:,2]
  extra=d['anchors'][(y==1)&(d['a']==0)&(d['m']==1),:2]
  assert len(extra)==r.pairs
  u=v=j=-1
  if int(r.feasible):
   ids=json.loads(r.indices)
   b=m.copy();b.flat[ids]=a.flat[ids]
   assert np.count_nonzero(b!=m)==len(ids) and not rootless(b,a)
   out,site,L=evaluate(d,b)
   use=(y!=d['m'])|(y!=d['a'])
   assert np.all(out[use]!=y[use])
   c=dense_check(d,b.astype('uint8'))
   assert np.array_equal(c,out)
   for i,k in extra:
    assert site[i] is not None and site[k] is not None and L[site[i]]!=L[site[k]]
   method='two raster evaluations'
  else:
   ans=blocked_by(d,a,m,extra);print(r.sample,ans,flush=True)
   if ans is None:continue
   u,v,j=ans
   method='shared compulsory contact'
  verify.append(dict(cohort=r.cohort,sample=r.sample,pairs=r.pairs,feasible=r.feasible,method=method,first=u,second=v,fixed_component=j,status='pass'))
 g=pd.DataFrame(verify);g.to_csv(ROOT/'matched_checks.csv',index=False)
 print(g.groupby(['cohort','feasible']).size(),flush=True)
 assert len(g)==len(f)==49
if __name__=='__main__':main()
