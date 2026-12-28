"""Independent SIFT screen for zoom, translation and partial overlap between fitting/development and evaluation sets.
No predictions, annotations or target labels are loaded. Candidate generation is approximate.
"""
from common import *
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import cv2
cv2.setNumThreads(1)
def gray(r,limit=None):
    im=cv2.imread(r['img'],cv2.IMREAD_GRAYSCALE|cv2.IMREAD_IGNORE_ORIENTATION)
    limit=limit or (1600 if r['split']=='whole' else 512)
    fac=limit/max(im.shape)
    return cv2.resize(im,None,fx=fac,fy=fac,interpolation=cv2.INTER_AREA if fac<=1 else cv2.INTER_LINEAR)
def local_features(x,n):
    k,v=cv2.SIFT_create(nfeatures=n,contrastThreshold=.025).detectAndCompute(x,None)
    if v is None:return np.empty((0,2),np.float32),np.empty((0,128),np.float32)
    return np.asarray([p.pt for p in k],np.float32),np.sqrt(v/(v.sum(1,keepdims=True)+1.e-5))
def descriptor(r):
    n=560 if r['split']=='whole' else 120
    return local_features(gray(r),n)[1]
def fit(args):
    a,b,votes=args
    cv2.setRNGSeed(42)
    im=gray(a,640)
    ob=gray(b,2048 if b['split']=='whole' else 640)
    x,dx=local_features(im,1400);y,dy=local_features(ob,5000 if b['split']=='whole' else 1400)
    if min(len(x),len(y))<5:return None
    bf=cv2.BFMatcher(cv2.NORM_L2)
    good=[m for m,n in bf.knnMatch(dx,dy,k=2) if m.distance<.73*n.distance]
    good=sorted(good,key=lambda m:m.distance,reverse=True)
    good=list({m.trainIdx:m for m in good}.values())
    if len(good)<6:return None
    p=x[[m.queryIdx for m in good]]
    q=y[[m.trainIdx for m in good]]
    warp,active=cv2.estimateAffinePartial2D(p,q,method=cv2.RANSAC,ransacReprojThreshold=3,maxIters=2000,confidence=.995)
    if warp is None or int(active.sum())<6:return None
    inlier=p[active[:,0]>0]
    area=cv2.contourArea(cv2.convexHull(inlier))/im.size
    warped=cv2.warpAffine(im,warp,ob.shape[::-1],borderValue=0)
    valid=cv2.warpAffine(np.ones_like(im),warp,ob.shape[::-1],flags=cv2.INTER_NEAREST)>0
    scale=np.hypot(warp[0,0],warp[1,0])
    overlap=min(1.,valid.sum()/min(ob.size,im.size*scale**2))
    if not np.any(valid):return None
    l,r=warped[valid],ob[valid]
    corr=float(np.corrcoef(l,r)[0,1]) if min(l.std(),r.std())>0 else 0.
    err=float(np.mean(np.abs(l.astype('float32')-r)))
    return dict(a=a['id'],b=b['id'],split_a=a['split'],split_b=b['split'],group_a=a['group'],group_b=b['group'],
             retrieval=votes,matches=len(good),inliers=len(inlier),support=float(area),aligned_corr=corr,aligned_mae=err,overlap=float(overlap),
             scale=float(scale),transform=warp.tolist(),strong=bool(len(inlier)>=15 and area>.015 and corr>.70 and overlap>.12))
def screen():
    cv2.setRNGSeed(42)
    source=Path('data/index/before_registration.json')
    rows=read_json(source) if source.is_file() else select()
    fitrows=[r for r in rows if r['split'] in ('train','val','dev')]
    rest=[r for r in rows if r['split'] in ('test','external')]+[dict(r,split='whole') for r in read_json('data/index/whole.json')]
    candidates=[]
    start=time.time()
    with ThreadPoolExecutor(7) as pool:
        feat=list(pool.map(descriptor,fitrows+rest))
    print('features',sum(map(len,feat)),'time',round(time.time()-start,2),flush=True)
    for i,split in enumerate(['train','val','dev']):
        idx=[j for j,r in enumerate(fitrows) if r['split']==split]
        gallery=np.vstack([feat[j] for j in idx])
        labels=np.repeat(idx,[len(feat[j]) for j in idx])
        kd=cv2.FlannBasedMatcher(dict(algorithm=1,trees=4),dict(checks=64))
        kd.add([gallery]);kd.train()
        rows=fitrows+rest
        tests=[j for j,r in enumerate(rows) if r['split'] not in ['train','val','dev'][:i+1]]
        for j in tests:
            if len(feat[j])<4:continue
            good=[m.trainIdx for m,n in kd.knnMatch(feat[j],k=2) if m.distance<.75*n.distance]
            c=Counter(labels[list(set(good))].tolist())
            for u,n in c.items():
                if n>=4:candidates.append((fitrows[u],rows[j],n))
        print('queried',split,len(tests),len(candidates),'s',round(time.time()-start,2),flush=True)
    with ThreadPoolExecutor(6) as pool:
        results=[r for r in pool.map(fit,candidates) if r is not None]
    results.sort(key=lambda r:-r['inliers'])
    matches=[r for r in results if r['strong']]
    out=dict(method='RootSIFT and affine similarity, grayscale image only',queries=len(fitrows)+len(rest),separate_whole=200,
          retrieval_threshold=4,min_inliers=15,min_relative_support=.015,min_overlap=.12,min_correlation=.70,
          candidates=len(candidates),reviewed=results,flagged=matches)
    write_json('results/audit/registration.json',out)
    print('results',len(results),'strong',len(matches),'elapsed',round(time.time()-start,2),flush=True)
    for r in results[:20]:print(r['a'],r['b'],r['inliers'],round(r['overlap'],3),round(r['aligned_corr'],3),flush=True)
if __name__=='__main__':screen()
