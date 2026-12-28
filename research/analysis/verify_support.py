"""Independently check the grounded exclusions by removing whole closed neighbourhoods.
A terminal that has no optimistic path to the original foreground outside a
closed neighbourhood must touch that fixed component in every grounded mask.
"""
from check_pixels import *
def optimistic(mask,A):
 L=nd.label(mask,structure=NBR)[0]
 return (L>0)&np.isin(L,np.unique(L[A&mask]))
def valid(d,record):
 A,M=reference(d)
 U=A|M;F=A&M
 forced={int(p) for j in range(len(d['a'])) if d['anchors'][j,2]==0 and (d['a'][j] or d['m'][j]) for p in d['anchors'][j,:2]}
 def candidates(p):
  # Coordinates outside the compulsory radius are unreachable. Testing
  # every potential site, including a tied later site, only relaxes the test.
  z=ray(p,A.shape)
  f=next((i for i,t in enumerate(z) if F.flat[t]),len(z)-1)
  return [x for x in z[:f+1] if U.flat[x]]
 def mandatory(p):
  if p in forced or F.flat[ray(p,A.shape)].any():return True
  reduced=U.copy();reduced.ravel()[ray(p,A.shape)]=False
  reachable=optimistic(reduced,A)
  return any(not reachable.flat[candidates(q)].any() for q in forced)
 if record['kind']=='no witness':
  p=record['p']
  assert mandatory(p)
  assert not optimistic(U,A).flat[candidates(p)].any()
  return 'missing contact'
 j=record['route']
 p,q,n=map(int,d['anchors'][j])
 assert record['p']==p and record['q']==q and n and not (d['a'][j] and d['m'][j])
 assert mandatory(p) and mandatory(q)
 target=candidates(p)+candidates(q)
 if record['kind']=='compulsory 2x2 crossing':
  pix=record['clique'];y,x=np.divmod(pix,A.shape[1])
  assert np.ptp(y)<=1 and np.ptp(x)<=1 and U.flat[pix].all()
  loose=U.copy();loose.flat[pix]=False
  assert not optimistic(loose,A).flat[target].any()
  return 'common clique'
 assert record['kind']=='one compulsory contact'
 G=components(F)
 for component in record['components']:
  assert np.any(G==component)
  exclusive=nd.binary_dilation(G==component,structure=NBR)
  outside=optimistic(U&~exclusive,A)
  assert not outside.flat[target].any()
 return 'common component'
def main():
 df=pd.read_csv(ROOT/'exact.csv');out=[]
 for row in df[(df.pixel==1)&(df.rooted==0)].itertuples(index=False):
  base=ROOT/('Pave' if row.cohort=='Pave' else '')
  with np.load(base/'data'/(row.sample+'.npz'),allow_pickle=False) as z:d=dict(z)
  desc=valid(d,json.loads(row.root_certificate))
  out.append(dict(cohort=row.cohort,sample=row.sample,reason=desc,status='pass'))
 f=pd.DataFrame(out)
 f.to_csv(ROOT/'grounding_checks.csv',index=False)
 assert len(f)==len(df[df.pixel!=df.rooted])
 print(f.groupby(['cohort','reason']).size())
if __name__=='__main__':main()
