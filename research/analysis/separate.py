"""Exact post-hoc separation of beneficial and harmful changes.
Run python separate.py in this folder. Inputs include no photographs. See Question.md.
Compressed solver plus independent dense replay. Python 3.12, OpenCV, pandas, NumPy.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import cv2,hashlib,sys,json
from collections import Counter
ROOT=Path(__file__).resolve().parent
EXT='--pave' in sys.argv
if EXT:ROOT=ROOT/'Pave'
DATA=ROOT/'data'
cv2.setNumThreads(1)
N=512
EL=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5))
OFF=np.argwhere(EL)-2
CIRCLE=sorted([(int(dy*dy+dx*dx),int(dy),int(dx)) for dy in range(-4,5) for dx in range(-4,5) if dx*dx+dy*dy<=16])
def convert(obj):return obj.item() if isinstance(obj,np.generic) else obj
def data_case(row):
 f=DATA/(row.sample+'.npz')
 assert hashlib.sha256(f.read_bytes()).hexdigest()==row.sha256
 with np.load(f,allow_pickle=False) as z:return dict(z)
def dense(d,code):
 # Independent dense reconstruction and OpenCV connected components.
 take=(int(code)>>np.arange(len(d['delta_tp'])))&1
 mask=(d['base'] ^ np.r_[0,take][d['regions']]).astype(np.uint8)
 _,lab=cv2.connectedComponents(mask,connectivity=8)
 widened=cv2.dilate(mask,EL).ravel()
 def snap(p):
  y,x=divmod(int(p),N)
  r0=max(0,y-4);c0=max(0,x-4)
  i,j=np.where(mask[r0:y+5,c0:x+5]>0)
  if not len(i):return 0
  i=i+r0;j=j+c0
  dist=(i-y)**2+(j-x)**2
  k=dist.argmin()
  return int(lab[i[k],j[k]]) if dist[k]<=16 else 0
 truth=[];cov=[]
 for (u,v,neg),i,j in zip(d['anchors'],d['ptr'][:-1],d['ptr'][1:]):
  z,w=snap(u),snap(v)
  cover=(int(widened[d['pix'][i:j]].sum())/(j-i)) if not neg else 0.
  cov.append(cover)
  truth.append(bool(z and z==w and (neg or cover>=.70)))
 return np.uint8(truth),np.array(cov)
def compress(d):
 # Every component is either always present or lives exactly when one operation's bit is on/off.
 mask,regions=d['base'],d['regions']
 number,lab=cv2.connectedComponents((mask&(regions==0)).astype(np.uint8),connectivity=8)
 switch=[None]+[0]*(number-1)
 for r in range(1,len(d['delta_tp'])+1):
  y,x=np.where(regions==r)
  block=np.s_[y.min():y.max()+1,x.min():x.max()+1]
  present=(regions[block]==r).astype(np.uint8)
  k,c=cv2.connectedComponents(present,connectivity=8)
  assert np.ptp(mask[y,x])==0
  on=(1-2*int(mask[y[0],x[0]]))*r
  lab[block][present>0]=c[present>0]+len(switch)-1
  switch.extend([on]*(k-1))
 # Only changing components can touch different components.
 adj=set()
 padded=np.pad(lab,1)
 sy,sx=np.where(regions>0)
 for dy in range(3):
  for dx in range(3):
   if dy==1 and dx==1:continue
   for i,j in zip(lab[sy,sx],padded[sy+dy,sx+dx]):
    if i!=j and j>0:adj.add((int(min(i,j)),int(max(i,j))))
 return lab,switch,sorted(adj)
def solve(d):
 n=len(d['delta_tp']);K=1<<n
 codes=np.arange(K,dtype=np.int64)
 active=((codes[:,None]>>np.arange(n))&1).astype(np.uint8)
 tp,fp=[int(d[key])+active@d['delta_'+key] for key in ('tp','fp')]
 denominator=int(d['area'])+fp
 chosen=int(d['chosen'])
 assert np.min(denominator)>0 and np.min(tp)>=0
 lab,sw,edges=compress(d)
 # Compress only vertices ever touched by a variable edge or anchor.
 def choice(p):
  y,x=divmod(int(p),N);ordered=[]
  for _,dy,dx in CIRCLE:
   if 0<=y+dy<N and 0<=x+dx<N:
    v=int(lab[y+dy,x+dx])
    if v and v not in ordered:
     ordered.append(v)
     if sw[v]==0:break
  return ordered
 choices={int(p):choice(p) for p in np.unique(d['anchors'][:,:2])}
 relevant=sorted(set([0]+[k for e in edges for k in e]+[v for vs in choices.values() for v in vs]))
 ren={a:k for k,a in enumerate(relevant)}
 alive={0:np.ones(K,dtype=bool)}
 for k in range(n):
  alive[k+1]=active[:,k].astype(bool)
  alive[-(k+1)]=~active[:,k].astype(bool)
 # The background vertex is never inspected as a component.
 parent=np.broadcast_to(np.arange(len(relevant),dtype=np.int32),(K,len(relevant))).copy()
 def root(rows,col):
  q=parent[rows,col]
  while True:
   r=parent[rows,q]
   if np.array_equal(q,r):return q
   q=r
 for u,v in edges:
  rows=np.flatnonzero(alive[sw[u]]&alive[sw[v]])
  p=root(rows,ren[u]);q=root(rows,ren[v])
  parent[rows,np.maximum(p,q)]=np.minimum(p,q)
 def snap(vs):
  idx=np.zeros(K,dtype=np.int32)
  for v in reversed(vs):idx[alive[sw[v]]]=ren[v]
  return root(codes,idx)
 anchored={p:snap(vs) for p,vs in choices.items()}
 # Coverage at a skeleton site is an OR over the active components in its exact ellipse.
 pattern={}
 for p in np.unique(d['pix']):
  y,x=divmod(int(p),N)
  pattern[p]=tuple(sorted(set(sw[lab[y+dy,x+dx]] for dy,dx in OFF if 0<=y+dy<N and 0<=x+dx<N and lab[y+dy,x+dx])))
 counts={};links=[]
 for (s,e,neg),i,j in zip(d['anchors'],d['ptr'][:-1],d['ptr'][1:]):
  a,b=anchored[s],anchored[e]
  ok=(a>0)&(a==b)
  if not neg:
   bins=Counter(pattern[p] for p in d['pix'][i:j])
   hits=np.zeros(K,dtype=np.int32)
   for pat,m in bins.items():
    if 0 in pat:hits+=m
    elif pat:
     if pat not in counts:counts[pat]=np.logical_or.reduce([alive[k] for k in pat])
     hits+=counts[pat].astype(np.int32)*m
   ok&=(10*hits>=7*(j-i))
  links.append(ok)
 state=np.stack(links,axis=1).astype(np.uint8)
 np.testing.assert_array_equal(state[0],d['a'])
 np.testing.assert_array_equal(state[chosen],d['m'])
 correct=state!=d['anchors'][None,:,2]
 required=correct[0]|correct[chosen]
 feasible=correct[:,required].all(axis=1)
 assert not feasible[0] and not feasible[chosen]
 overlap_ok=tp*denominator[chosen]>=tp[chosen]*denominator
 count=np.array([int(x).bit_count() for x in codes],dtype=np.uint8)
 changed=count[codes^chosen]
 rec=dict(plans=K,selected=int(count[chosen]),correct_required=int(required.sum()),n_routes=len(required),base_j=tp[0]/denominator[0],post_j=tp[chosen]/denominator[chosen])
 witnesses={0,chosen}
 for key,allowed in [('undo',(codes&chosen)==codes),('extend',(codes&chosen)==chosen),('free',np.ones(K,dtype=bool))]:
  win=np.flatnonzero(feasible&allowed)
  rec[key+'_n']=len(win);rec[key+'_all']=int(allowed.sum())
  rec[key+'_same_iou']=int(overlap_ok[win].sum())
  rec[key+'_min_changes']=int(changed[win].min()) if len(win) else -1
  if len(win):
   # Distinct fractions with denominators at most 512^2 are separated by >1e-11.
   best=win[np.lexsort((win,changed[win],-tp[win]/denominator[win]))[0]]
   assert np.all(tp[best]*denominator[win]>=tp[win]*denominator[best])
   witnesses.add(int(best))
   score=tp[best]/denominator[best]
  else:best=-1;score=np.nan
  rec[key+'_bits']=int(best);rec[key+'_iou']=score
 return rec,witnesses,state,tp,fp
def process(row):
 d=data_case(row)
 r,plans,states,tp,fp=solve(d)
 assert int(d['chosen'])==row.chosen
 assert (tp[0],fp[0],tp[row.chosen],fp[row.chosen])==(row.base_tp,row.base_fp,row.post_tp,row.post_fp)
 rng=np.random.default_rng(row.seed+int(row.sample[-3:])*173)
 plans.update(rng.choice(r['plans'],size=min(12,r['plans']),replace=False).tolist())
 for code in sorted(plans):
  link,cov=dense(d,code)
  np.testing.assert_array_equal(link,states[code],err_msg=row.sample+' / '+str(code))
  if code==0 or code==row.chosen:
   np.testing.assert_allclose(cov,d['ca' if code==0 else 'cm'],atol=1.e-6)
 r['dense_tests']=len(plans)
 r['state_sha256']=hashlib.sha256(states.tobytes()).hexdigest()
 return {k:convert(v) for k,v in r.items()}
def report(df):
 results={}
 for key,dat in [('mixed',df),('repair_and_link',df[(df.p01>0)&(df.n01>0)])]:
  print(key,len(dat),dat.id.nunique(),dat.group.nunique(),'plans',dat.plans.sum(),'checks',dat.dense_tests.sum(),flush=True)
  r=dict(runs=len(dat),images=dat.id.nunique(),groups=dat.group.nunique(),plans=int(dat.plans.sum()),dense=int(dat.dense_tests.sum()))
  rng=np.random.default_rng(24122026)
  groups,ids=np.unique(dat.group,return_inverse=True)
  idx=rng.integers(0,len(groups),size=(10000,len(groups)))
  total=np.bincount(ids)[idx].sum(axis=1)
  for k in ['undo','extend','free']:
   for name in (k+'_n',k+'_same_iou'):
    good=(dat[name]>0)
    counts=good.groupby(dat.id).agg(['sum','size'])
    lo,hi=np.quantile(np.bincount(ids,weights=good)[idx].sum(axis=1)/total,[.025,.975])
    r[name]=dict(ok=int(good.sum()),fraction=good.mean(),ci_low=lo,ci_high=hi,all_observed=int((counts['sum']==counts['size']).sum()),any_observed=int((counts['sum']>0).sum()),repeated=int((counts['size']>1).sum()),repeated_all=int(((counts['size']>1)&(counts['sum']==counts['size'])).sum()),repeated_any=int(((counts['size']>1)&(counts['sum']>0)).sum()))
    print(name,r[name]['ok'],round(100*good.mean(),2),np.round([lo,hi],4),flush=True)
  results[key]=r
 return results
def main():
 index=pd.read_csv(DATA/'index.csv')
 assert (len(index),index.id.nunique(),index.group.nunique())==((11,8,6) if EXT else (161,127,108))
 rows=[]
 for i,row in enumerate(index.itertuples(index=False)):
  rows.append(process(row))
  if (i+1)%20==0:print('checked',i+1,flush=True)
 df=pd.concat([index,pd.DataFrame(rows)],axis=1)
 df.to_csv(ROOT/'separation.csv',index=False,float_format='%.12g')
 r=report(df)
 (ROOT/'summary.json').write_text(json.dumps(r,indent=2)+'\n',encoding='utf8')
if __name__=='__main__':main()
