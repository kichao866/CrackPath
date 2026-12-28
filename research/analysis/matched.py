"""Existence of a contact solution retaining matches at both ends of every new false link."""
from contact_layers import Layered
from contact_cost import *
from check_pixels import components,ray
def added(d):
 n=d['anchors'][:,2]
 return [tuple(map(int,d['anchors'][i,:2])) for i in np.flatnonzero((n==1)&(d['a']==0)&(d['m']==1))]
def test(d,b):
 pairs=added(d)
 a,m=reference(d)
 out,site,L=evaluate(d,b)
 n=d['anchors'][:,2]
 req=(d['a']!=n)|(d['m']!=n)
 assert np.all(out[req]!=n[req])
 assert not set(np.unique(L))-set(np.unique(L[a.ravel()]))-{0}
 return all(site[p] is not None and site[q] is not None and L[site[p]]!=L[site[q]] for p,q in pairs)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--fresh',action='store_true');ap.add_argument('--limits',type=int,default=350);args=ap.parse_args()
 dest=ROOT/'matched.csv';f=pd.read_csv(ROOT/'contact_cost.csv')
 existed={} if args.fresh or not dest.exists() else {(r['cohort'],r['sample']):r for r in pd.read_csv(dest,keep_default_na=False).to_dict('records')}
 for row in f.itertuples(index=False):
  key=(row.cohort,row.sample)
  if key in existed and existed[key]['status']=='pass' or row.status!='pass':continue
  print('testing',key,flush=True)
  path=ROOT/('Pave' if key[0]=='Pave' else '')/'data'/(key[1]+'.npz')
  with np.load(path,allow_pickle=False) as z:d=dict(z)
  idx=json.loads(row.indices);verify(d,idx)
  a,m=reference(d);b=m.copy();b.flat[idx]=a.flat[idx]
  pairs=added(d)
  q0=test(d,b)
  if q0:ans=1
  else:
   q=Layered(d);q.Lm=connected(q.M);q.start()
   for u,v in pairs:
    for x in (u,v):q.add(*q.rays[x].values())
   q.limit=args.limits
   try:y=q.search(None,True,'cadical195')
   except RuntimeError as e:
    if str(e)!='iteration limit':raise
    print('pending',key,flush=True);continue
   if y is None:ans=0;idx=[]
   else:
    ans=1;idx=np.flatnonzero(y!=q.M).tolist()
    verify(d,idx);assert test(d,y>0)
  existed[key]=dict(cohort=key[0],sample=key[1],pairs=len(pairs),recorded_witness=int(q0),feasible=int(ans),indices=json.dumps(idx,separators=(',',':')),source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),status='pass')
  tmp=dest.with_suffix('.part');pd.DataFrame(existed.values()).to_csv(tmp,index=False);tmp.replace(dest)
  print('result',len(existed),len(pairs),q0,ans,len(idx),flush=True)
 print(pd.DataFrame(existed.values()).groupby(['cohort','pairs','feasible']).size())
if __name__=='__main__':main()
