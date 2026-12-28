"""Independent exhaustive dense verification of every state in both cohorts.
The compressed solver is not imported. Reads no model, photo or full annotation.
Usage: python verify_all.py --workers 2. Resumes after complete records.
"""
from pathlib import Path
import numpy as np,pandas as pd
import cv2,os,hashlib,json,argparse,concurrent.futures,time
ROOT=Path(__file__).resolve().parent
os.environ['OMP_NUM_THREADS']='1'
cv2.setNumThreads(1)
def audit(job):
 folder,r=job;directory=ROOT/folder
 source=directory/'data'/(r['sample']+'.npz')
 assert hashlib.sha256(source.read_bytes()).hexdigest()==r['sha256']
 with np.load(source) as z:d=dict(z)
 start=time.perf_counter()
 base=d['base'];regions=d['regions']
 n=r['n'];parts=[np.flatnonzero(regions==k+1) for k in range(n)]
 anchors=d['anchors'][:,:2]
 points,index=np.unique(anchors.flatten(),return_inverse=True)
 neg=d['anchors'][:,2].astype(bool)
 aa=index.reshape(-1,2).T
 # Get every pixel in the inclusive Euclidean distance-4 disc in distance/row-major order.
 ys,xs=np.divmod(points,512)
 off=np.array(sorted([(i,j) for i in range(-4,5) for j in range(-4,5) if i*i+j*j<=16],key=lambda v:(v[0]**2+v[1]**2,v)))
 yy=ys[:,None]+off[None,:,0];xx=xs[:,None]+off[None,:,1]
 valid=(yy>=0)&(yy<512)&(xx>=0)&(xx<512)
 offsets=np.where(valid,yy*512+xx,0)
 lengths=np.diff(d['ptr'])
 positive=(~neg)
 assert np.array_equal(lengths>0,positive)
 sep=d['ptr'][:-1][positive]
 # The digital ellipse has complete middle three rows and one pixel in each end row.
 kernel=np.uint8([[0,0,1,0,0],[1]*5,[1]*5,[1]*5,[0,0,1,0,0]])
 assert np.array_equal(kernel,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5)))
 marks=np.arange(len(points))
 states=np.empty((1<<n,len(neg)),np.uint8)
 obj=np.empty((1<<n,2),np.int64)
 pixels=base.copy();old=0
 tp,fp=int(d['tp']),int(d['fp'])
 flat=pixels.ravel()
 rows=np.arange(len(points))
 # Gray code changes one entire region. The whole component map is recomputed for every state.
 for k in range(1<<n):
  code=k^(k>>1)
  if k:
   j=(code^old).bit_length()-1
   delta=1 if (code>>j)&1 else -1
   flat[parts[j]]^=1
   tp+=delta*int(d['delta_tp'][j]);fp+=delta*int(d['delta_fp'][j])
  old=code
  obj[code]=tp,fp
  _,cc=cv2.connectedComponents(pixels,connectivity=8,ltype=cv2.CV_32S)
  hit=cc.ravel()[offsets]*valid
  first=hit[marks,(hit>0).argmax(axis=1)]
  left,right=first[aa]
  v=(left==right)&(left>0)
  if len(sep):
   wide=cv2.dilate(pixels,kernel)
   got=np.add.reduceat(wide.ravel()[d['pix']],sep)
   v[positive]&=(got/lengths[positive]>=.70)
  states[code]=v
 assert np.array_equal(states[0],d['a']) and np.array_equal(states[r['chosen']],d['m'])
 digest=hashlib.sha256(states.tobytes()).hexdigest()
 assert digest==r['state_sha256'],(r['sample'],digest,r['state_sha256'])
 # Independent target construction with OR / AND, and verification of all feasible counts.
 a=d['a'];m=d['m']
 wins=((np.where(neg,states<=np.minimum(a,m),states>=np.maximum(a,m))).all(1))
 ratio=obj[:,0]/(int(d['area'])+obj[:,1])
 plans=np.arange(1<<n)
 for key,mask in [('undo',(plans&~r['chosen'])==0),('extend',(plans&r['chosen'])==r['chosen']),('free',np.ones_like(wins))]:
  relevant=wins&mask
  assert int(relevant.sum())==r[key+'_n']
  assert int((relevant&(ratio>=ratio[r['chosen']])).sum())==r[key+'_same_iou']
  if relevant.any():
   assert abs(float(r[key+'_iou'])-ratio[relevant].max())<1e-10
   assert relevant[r[key+'_bits']] and ratio[r[key+'_bits']]==ratio[relevant].max()
 return dict(cohort=folder or 'six',sample=r['sample'],plans=len(plans),status='pass',sha256=digest)
def main():
 p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=2);p.add_argument('--fresh',action='store_true');args=p.parse_args()
 target=ROOT/'dense_checks.csv'
 done={} if args.fresh or not target.exists() else {(r['cohort'],r['sample']):r for r in pd.read_csv(target).to_dict('records')}
 jobs=[]
 for path in ('','Pave'):
  for r in pd.read_csv(ROOT/path/'separation.csv').to_dict('records'):
   if done.get((path or 'six',r['sample']),{}).get('sha256')!=r['state_sha256']:jobs.append((path,r))
 with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
  for result in pool.map(audit,jobs):
   done[(result['cohort'],result['sample'])]=result
   temp=target.with_suffix('.part')
   pd.DataFrame(done.values()).to_csv(temp,index=False)
   temp.replace(target);print(len(done),'of 172',result['sample'],flush=True)
 print('verified',len(done),sum(int(r['plans']) for r in done.values()),flush=True)
if __name__=='__main__':main()
