"""Minimise changed-pixel reversions under the extra contact condition."""
from pixels import *
from check_pixels import evaluate,reference
from scipy.ndimage import label
from time import monotonic

class Limited(Rollback):
 def start(self):
  self.grounding=True
  L=connected(self.A|self.M)
  detached=~np.isin(L.ravel()[self.idx],np.unique(L[self.A>0]))
  for t in self.direct[detached]:self.add(-t)
  for u,v in self.negative:
   a=[int(x) for x in self.rays[u] if self.M.flat[x]]
   b=[int(x) for x in self.rays[v] if self.M.flat[x]]
   if a and b and self.Lm.flat[a[0]]==self.Lm.flat[b[0]]:self.colour(u,v)
  # Neighbour contact is necessary even without an obligation to separate a pair.
  G=connected((self.M>0)&(self.A==0))
  for j in range(1,int(G.max())+1):
   C=G==j;touch=(cv2.dilate(C.astype('uint8'),np.ones((3,3),'uint8'))>0)&(self.A>0)
   if not np.any(self.fixed[touch]):
    contacts=[int(x) for x in self.fg[touch.ravel()]]
    for x in self.fg[C.ravel()]:self.add(-x,*contacts)
  for i in range(2,self.n+2):
   self.add(i,-i)
 def test(self,k,seconds,algorithm):
  extra=[]
  if k<self.n:
   enc=CardEnc.atmost(self.flip,bound=k,top_id=self.top,encoding=EncType.seqcounter if k<=7 else EncType.cardnetwrk)
   self.top=max(self.top,enc.nv);extra=enc.clauses
  self.calls+=1
  t=monotonic()
  with Solver(name=algorithm,bootstrap_with=self.clauses) as solver:
   if extra:solver.append_formula(extra)
   while self.rounds<2000 and monotonic()-t<seconds:
    self.rounds+=1
    solver.set_phases(self.preference)
    solver.conf_budget(20000)
    res=solver.solve_limited()
    if res is False:return 'no',None
    if res is None:continue
    mask=self.fixed.copy()
    mask.flat[self.idx]=np.asarray(solver.get_model()[1:1+self.n])>0
    assert np.count_nonzero(mask!=self.M)<=k
    start=len(self.clauses)
    self.refine(mask,True)
    if len(self.clauses)==start:return 'yes',mask
    solver.append_formula(self.clauses[start:])
  return 'unknown',None
def verify(d,idx):
 a,m=reference(d)
 b=m.copy();b.ravel()[idx]=a.ravel()[idx]
 s,_,c=evaluate(d,b)
 r=d['anchors'][:,2]
 must=(r!=d['m'])|(r!=d['a'])
 assert np.all(s[must]!=r[must])
 assert not set(c)-set(c[a.ravel()])-{0}
 assert int(np.count_nonzero(b!=m))==len(idx)
def cost(q,d,init,lower,limit,algorithm):
 q.Lm=connected(q.M);q.start()
 hi=init;lo=lower
 first=True
 while hi>lo+1:
  k=lo+1 if first or hi>lo+18 else (lo+hi)//2
  if not first and hi>lo+18:k=min(hi-1,lo+6)
  first=False
  print('try',lo,k,hi,flush=True)
  state,mask=q.test(k,limit,algorithm)
  print('  ',state,q.rounds,q.cuts,flush=True)
  if state=='no':lo=k
  elif state=='yes':
   idx=np.flatnonzero((mask!=q.M).ravel()).tolist()
   hi=len(idx);verify(d,idx);q.solution=idx
  else:break
 return lo+1,hi
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--fresh',action='store_true');ap.add_argument('--solver',default='g42');ap.add_argument('--seconds',type=float,default=12);ap.add_argument('--only',nargs='*')
 opt=ap.parse_args()
 dest=ROOT/'contact_cost.csv'
 existed={} if opt.fresh or not dest.exists() else {(r['cohort'],r['sample']):r for r in pd.read_csv(dest,keep_default_na=False).to_dict('records')}
 f=pd.read_csv(ROOT/'exact.csv')
 g=f[f.rooted==1]
 for row in g.itertuples(index=False):
  key=(row.cohort,row.sample)
  if opt.only and row.sample not in opt.only:continue
  old=existed.get(key,{})
  if old.get('status')=='pass':continue
  a=old.get('low',row.pixel_changes);b=old.get('high',row.rooted_changes)
  idx=json.loads(old.get('indices',row.rooted_indices))
  print(key,'start',a,b,flush=True)
  with np.load(ROOT/('Pave' if key[0]=='Pave' else '')/'data'/(row.sample+'.npz'),allow_pickle=False) as z:d=dict(z)
  verify(d,idx)
  # These three jobs have dedicated stronger solvers. Save the initial
  # validated witness so the next stage can resume without a time limit here.
  defer=key[0]=='six' and key[1] in ('s42_023','s42_025','s2026_022')
  if a<b and not defer:
   q=Limited(d);q.solution=idx
   a,b=cost(q,d,b,a-1,opt.seconds,opt.solver)
   idx=q.solution
  assert a<=b==len(idx) and a>=row.pixel_changes
  existed[key]=dict(cohort=key[0],sample=row.sample,unconstrained=row.pixel_changes,low=a,high=b,indices=json.dumps(idx,separators=(',',':')),status='pass' if a==b else 'pending')
  tmp=dest.with_suffix('.part');pd.DataFrame(existed.values()).to_csv(tmp,index=False);tmp.replace(dest)
  print(' bounds',a,b,'complete',len(existed),flush=True)
 print(pd.DataFrame(existed.values()).groupby(['cohort','status']).size())
if __name__=='__main__':main()
