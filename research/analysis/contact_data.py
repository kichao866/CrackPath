"""Audit the contact and retained-match results, then prepare Fig. S19."""
from check_pixels import *
from contact_cost import verify
from contact_sets import mandatory
from pixels import dense_check,rootless
def main():
 def get(file):
  tab=pd.read_csv(ROOT/(file+'.csv'))
  if 'status' in tab:assert (tab.status=='pass').all()
  result=tab.set_index(['cohort','sample'])
  assert result.index.is_unique
  return result
 tab=get('contact_cost');other=get('contact_maxsat');k=get('exact')
 pm=get('pixel_checks')
 keep=get('matched');verified=get('matched_checks')
 assert set(tab.index)==set(k[k.rooted==1].index)==set(keep.index)==set(verified.index)
 difficult=('six','s42_023')
 assert set(tab.index)==set(other.index)|{difficult}
 data=[];path=ROOT.parent/'Figures'/'FigS19'/'data';path.mkdir(exist_ok=True,parents=True)
 for key,r in tab.iterrows():
  cohort,sample=key
  src=ROOT/('Pave' if cohort=='Pave' else '')/'data'/(sample+'.npz')
  assert pm.loc[key].source_sha256==keep.loc[key].source_sha256==hashlib.sha256(src.read_bytes()).hexdigest()
  with np.load(src,allow_pickle=False) as z:d=dict(z)
  a,m=reference(d)
  assert r.low==r.high and r.unconstrained==k.loc[key].pixel_changes==pm.loc[key].minimum
  base=json.loads(k.loc[key].pixel_indices);idx=json.loads(r.indices)
  assert len(idx)==r.low and len(base)==r.unconstrained
  verify(d,idx)
  c=m.copy();c.flat[idx]=a.flat[idx]
  n=d['anchors'][:,2];req=(d['a']!=n)|(d['m']!=n)
  assert not rootless(c,a)
  assert (dense_check(d,c.astype('uint8'))[req]!=n[req]).all()
  z=mandatory(a,m)
  # The pieces forced off merely by the contact condition never contribute
  # to matching or coverage on required routes. On this data the corresponding
  # cost is exactly separable.
  assert not (z&c).any()
  for t in np.unique(d['anchors'][req,:2]):assert not z.ravel()[ray(t,a.shape)].any()
  dil=nd.binary_dilation(z,structure=COVER)
  for j in np.flatnonzero(req&(n==0)):
   assert not dil.ravel()[d['pix'][d['ptr'][j]:d['ptr'][j+1]]].any()
  assert not z.flat[base].any()
  num=int(z.sum())
  if key!=difficult:
   o=other.loc[key]
   assert o.contact==r.high and o.minimum==r.unconstrained and o.forced==num
   assert o.detached_in_selected==num
   dupe=json.loads(o.indices);assert len(dupe)==r.high;verify(d,dupe)
   test='intervals and weighted clauses' if r.high>r.unconstrained else 'witness at verified lower bound'
  else:
   assert num==0 and r.high==44
   assert len(pd.read_csv(ROOT/'cycle_bounds.csv'))==88
   test='four-neighbour boundary'
  extra=int(r.high-r.unconstrained)
  assert extra>=num
  yes=keep.loc[key]
  assert verified.loc[key].feasible==yes.feasible and verified.loc[key].pairs==yes.pairs
  data.append(dict(cohort=cohort,sample=sample,id=k.loc[key].id,seed=k.loc[key].seed,group=k.loc[key].group,
    minimum=r.unconstrained,contact=r.high,extra=extra,forced=num,residual=extra-num,new_links=yes.pairs,
    retain_matches=int(yes.feasible) if yes.pairs else -1,optimality_check=test,check=verified.loc[key].method))
  if sample=='s3407_039' and cohort=='six':
   b=m.copy();b.flat[base]=a.flat[base]
   L=components(b)
   alone=(L>0)&~np.isin(L,np.unique(L[a]))
   assert alone.sum()==9 and int(yes.feasible)==0
   j,=np.flatnonzero((n==1)&(d['a']==0)&(d['m']==1))
   P,Q=d['anchors'][j,:2]
   assert P==441*512+204 and Q==440*512+212
   assert evaluate(d,c)[1][P] is None and evaluate(d,c)[1][Q] is not None
   assert evaluate(d,b)[1][P] is not None and evaluate(d,b)[1][Q] is not None
   y,x=433,192;roi=np.s_[y:y+16,x:x+36]
   assert np.sum(b[roi]!=m[roi])==2 and np.sum(c[roi]!=m[roi])==18
   np.savez_compressed(path/'detail.npz',initial=a[roi],selected=m[roi],free=b[roi],contact=c[roi],island=alone[roi],
    anchors=np.array([[i//512-y,i%512-x] for i in [P,Q]]))
 g=pd.DataFrame(data)
 assert len(g)==49
 h=g[g.cohort=='six']
 assert len(h)==46 and (h.extra>0).sum()==16 and (h.forced>0).sum()==5
 assert (h.minimum.sum(),h.contact.sum(),h.forced.sum(),h.residual.sum())==(233,766,305,228)
 assert h.retain_matches.value_counts().to_dict()=={-1:1,0:8,1:37}
 g.to_csv(path/'contact.csv',index=False);g.to_csv(ROOT/'contact_summary.csv',index=False)
 print('verified',len(g),'costs and endpoint tests')
 print('six sets',h.id.nunique(),h.group.nunique(),'median',h[h.extra>0].extra.median())
 print('all samples',h[['minimum','contact','extra','forced','residual']].sum().to_dict())
 print(g[g.cohort=='Pave'][['id','seed','minimum','contact','retain_matches']])
if __name__=='__main__':main()
