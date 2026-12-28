"""Recompute every partial plan independently, using SciPy labels and explicit support indices."""
from pathlib import Path
import hashlib,numpy as np,pandas as pd
from scipy import ndimage
from fractions import Fraction
ROOT=Path(__file__).resolve().parent

def window(p,dx,dy):
 r,c=np.divmod(p,512)
 rr=r[:,None]+dy;cc=c[:,None]+dx
 return np.where((rr>=0)&(rr<512)&(cc>=0)&(cc<512),rr*512+cc,-1)

def evaluate(d,cuts,sel,y):
 a=d['base'].astype(bool)
 proposals=d['regions']
 clicked=np.array([False]+[bool(sel.chosen & (1<<i)) for i in range(sel.n)])
 post=np.logical_xor(a,clicked[proposals])
 present=proposals>0
 raw=np.unpackbits(y,bitorder='little')[:present.sum()].astype(bool)
 actual=np.zeros(a.shape,dtype=bool)
 actual[present]=raw
 # Restrict the pixel checks to the union of proposed edits, and keep the rest constant.
 tp0=int(d['tp'])-np.sum(a&actual)
 fp0=int(d['fp'])-np.sum(a&present&~actual)
 goal=Fraction(int(sel.post_tp),int(d['area'])+int(sel.post_fp))
 dtype=np.int32
 neg=d['anchors'][:,2].astype(bool)
 pos=np.flatnonzero(~neg)
 must=np.where(neg,np.minimum(d['a'],d['m']),np.maximum(d['a'],d['m'])).astype(bool)
 valid=must!=neg
 support=np.arange(-4,5)
 xx,yy=np.meshgrid(support,support)
 rr=(xx*xx+yy*yy).ravel()
 order=np.argsort(rr,kind='stable')
 keep=order[rr[order]<=16]
 anchor=window(d['anchors'][:,:2].astype(int).ravel(),xx.ravel()[keep],yy.ravel()[keep])
 check=((np.abs(xx)<=2)&(np.abs(yy)<=1))|((xx==0)&(np.abs(yy)==2))
 samples=window(d['pix'].astype(int),xx[check],yy[check])
 lengths=np.diff(d['ptr'])
 def okay(b):
  labels,n=ndimage.label(b,structure=np.ones((3,3),np.uint8))
  idx=np.append(labels,0)
  rows=idx[anchor]
  a1,a2=rows[np.arange(len(rows)),np.argmax(rows!=0,axis=1)].reshape(-1,2).T
  ok=(a1!=0)&(a1==a2)
  if len(pos):
   covered=np.any(idx[samples]>0,axis=1)
   cum=np.r_[0,covered.cumsum()]
   ok[pos]&=np.diff(cum[d['ptr']])[pos]*10>=7*lengths[pos]
  return (ok[valid]==must[valid]).all()
 assert not okay(a) and not okay(post)
 tries=feasible=noloss=0
 optimal=None;witness=None
 for j in np.flatnonzero(clicked):
  coords=np.flatnonzero(proposals==j)
  ds=set()
  for axis in [0,1]:
   ranks=np.unravel_index(coords,post.shape)[axis]
   for threshold in np.unique(ranks)[1:]:
    for k in (True,False):
     revert=coords[(ranks>=threshold)==k]
     tok=revert.tobytes()
     if tok in ds:continue
     ds.add(tok)
     tries+=1
     temp=post.copy()
     temp.flat[revert]=~temp.flat[revert]
     if not okay(temp):continue
     feasible+=1
     allbits=temp[present]
     tp=tp0+np.sum(allbits&raw)
     fp=fp0+np.sum(allbits&~raw)
     score=Fraction(int(tp),int(fp+d['area']))
     noloss+=int(score>=goal)
     cand=(score,-len(revert))
     if optimal is None or cand>optimal:
      optimal=cand
      witness=(hashlib.sha256(temp.astype(np.uint8).tobytes()).hexdigest(),int(tp),int(fp))
 assert (tries,feasible,noloss)==(cuts.cuts,cuts.feasible,cuts.no_iou_loss)
 if witness:assert witness==(cuts.mask_sha256,cuts.cut_tp,cuts.cut_fp),witness
 return dict(sample=sel['sample'],plans=tries,feasible=feasible,nondecreasing=noloss,status='pass')

def main():
 rows=[]
 for cohort in ('','Pave'):
  directory=ROOT/cohort
  sel=pd.read_csv(directory/'separation.csv').set_index('sample',drop=False)
  with np.load(directory/'data'/'membership.npz') as data:
   for q in pd.read_csv(directory/'cuts.csv').itertuples(index=False):
    with np.load(directory/'data'/(q.sample+'.npz')) as d:
     rows.append(dict(cohort=cohort or 'six',**evaluate(dict(d),q,sel.loc[q.sample],data[q.sample])))
    if len(rows)%10==0:print(len(rows),'of 87',flush=True)
 f=pd.DataFrame(rows);assert len(f)==87 and f.plans.sum()==30812
 print(f.groupby('cohort').plans.sum())
 f.to_csv(ROOT/'cut_checks.csv',index=False)
if __name__=='__main__':main()
