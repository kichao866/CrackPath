"""Test partial application of one selected operation on the failed original libraries."""
from separate import *
def expanded(d,region,axis,threshold,side):
 y,x=np.where(d['regions']==region)
 val=(y,x)[axis];keep=(val<=threshold) if side==0 else (val>threshold)
 mask=d['base']^(((int(d['chosen'])>>np.arange(len(d['delta_tp'])))&1)[np.maximum(d['regions'].astype(int)-1,0)].astype('uint8')*(d['regions']>0))
 mask[y[~keep],x[~keep]]=d['base'][y[~keep],x[~keep]]
 return mask
def variants(y,x):
 seen=set()
 for axis,v in enumerate([y,x]):
  for t in np.unique(v)[:-1]:
   left=v<=t
   for side,include in enumerate((left,~left)):
    packed=np.packbits(include,bitorder='little').tobytes()
    if packed in seen:continue
    seen.add(packed)
    yield axis,int(t),side,include
def partial(row,d,truth):
 n=len(d['delta_tp']);chosen=int(d['chosen']);take=(chosen>>np.arange(n))&1
 mask=d['base']^np.r_[np.uint8(0),np.uint8(take)][d['regions']]
 present=np.zeros_like(mask)
 present[d['regions']>0]=truth
 neg=d['anchors'][:,2]
 required=(d['a']!=neg)|(d['m']!=neg)
 base=dict(d)
 base['regions']=np.zeros_like(mask);base['delta_tp']=np.empty(0)
 best=None;tries=ok=better=0
 assert int(d['tp'])+take@d['delta_tp']==row.post_tp
 goal=row.post_tp/(int(d['area'])+row.post_fp)
 for k in np.flatnonzero(take):
  region=k+1
  y,x=np.where(d['regions']==region)
  assert np.ptp(d['base'][y,x])==0
  sign=1-2*int(d['base'][y[0],x[0]])
  assert sign*int(present[y,x].sum())==d['delta_tp'][k]
  for axis,t,side,keep in variants(y,x):
   tries+=1
   a=mask.copy();yr,xr=y[~keep],x[~keep]
   a[yr,xr]=d['base'][yr,xr]
   base['base']=a
   states,_=dense(base,0)
   if np.any(states[required]==neg[required]):continue
   ok+=1
   tp=row.post_tp-sign*int(present[yr,xr].sum())
   fp=row.post_fp-sign*(len(yr)-int(present[yr,xr].sum()))
   den=int(d['area'])+fp
   better+=int(tp*(int(d['area'])+row.post_fp)>=row.post_tp*den)
   score=tp/den
   if best is None or (score,-len(yr))>(best['cut_iou'],-best['reverted']):
    best=dict(region=region,axis=axis,threshold=t,side=side,region_size=len(y),reverted=len(yr),cut_iou=score,cut_tp=tp,cut_fp=fp,mask_sha256=hashlib.sha256(a.tobytes()).hexdigest())
 if best is not None:
  a=expanded(d,best['region'],best['axis'],best['threshold'],best['side'])
  assert hashlib.sha256(a.tobytes()).hexdigest()==best['mask_sha256']
  z=mask!=a;assert int(z.sum())==best['reverted']
  diff=a[z].astype(int)-mask[z].astype(int)
  assert row.post_tp+int(diff@present[z])==best['cut_tp']
  assert row.post_fp+int(diff@(1-present[z]))==best['cut_fp']
  base['base']=a;states,_=dense(base,0)
  assert np.all(states[required]!=neg[required])
 return dict(sample=row.sample,ds=row.ds,id=row.id,seed=row.seed,group=row.group,cuts=tries,feasible=ok,no_iou_loss=better,post_j=goal,**(best or {}))
def main():
 m=pd.read_csv(ROOT/'separation.csv');m=m[m.free_n==0];assert (len(m)>0 if EXT else len(m)==78)
 with np.load(DATA/'membership.npz',allow_pickle=False) as support:
  results=[]
  for row in m.itertuples(index=False):
   d=data_case(row)
   y=np.unpackbits(support[row.sample],count=int((d['regions']>0).sum()),bitorder='little')
   results.append(partial(row,d,y))
   if len(results)%10==0:print('tested',len(results),flush=True)
 df=pd.DataFrame(results)
 df.to_csv(ROOT/'cuts.csv',index=False,float_format='%.12g')
 print('partial plans',df.cuts.sum(),'feasible runs',sum(df.feasible>0),'without overlap loss',sum(df.no_iou_loss>0),'out of',len(df))
if __name__=='__main__':main()
