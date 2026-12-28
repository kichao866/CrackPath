"""Independent masked-image-free evidence for grouping related photographs.
The rule identifies a visual overlap even when the camera or the object has moved.
A connected component can span multiple non-duplicate views. Only nearly identical
registered views are discarded within a split. Inference always treats a component as one group.
"""
from common import *
from group_screen import source_rows,gray,local_features
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
import cv2,sys
cv2.setNumThreads(1)
DATA={r['id']:r for r in source_rows()}
@lru_cache(maxsize=380)
def view(name,flip=False):
    r=DATA[name];full=r['split']=='whole'
    x=gray(r,1760 if full else 560)
    if flip:x=x[:,::-1].copy()
    p,d=local_features(x,4300 if full else 990)
    return x,p,d
def align(a,b,normal,mirrored,flip):
    x,p,dx=view(a,flip);y,q,dy=view(b)
    if min(len(p),len(q))<7:return None
    cv2.setRNGSeed(42)
    hits=cv2.BFMatcher(cv2.NORM_L2).knnMatch(dx,dy,k=2)
    matches=[m for m,n in hits if m.distance<.75*n.distance]
    matched=list({m.trainIdx:m for m in sorted(matches,key=lambda m:-m.distance)}.values())
    if len(matched)<6:return None
    src=p[[m.queryIdx for m in matched]]
    dest=q[[m.trainIdx for m in matched]]
    sim,isgood=cv2.estimateAffinePartial2D(src,dest,method=cv2.RANSAC,ransacReprojThreshold=3.,maxIters=1500,confidence=.995)
    if sim is None or int(isgood.sum())<6:return None
    use=isgood[:,0].astype(bool)
    area=cv2.contourArea(cv2.convexHull(src[use]))/x.size
    scale=np.hypot(sim[0,0],sim[1,0])
    if scale<.12 or scale>8:return None
    x1=cv2.warpAffine(x,sim,y.shape[::-1],borderValue=0)
    mask=cv2.warpAffine(np.ones_like(x),sim,y.shape[::-1],flags=cv2.INTER_NEAREST)>0
    if mask.sum()<100:return None
    overlap=min(1.,mask.sum()/min(y.size,x.size*scale**2))
    union=mask.sum()/(y.size+x.size*scale**2-mask.sum())
    t=x1[mask];u=y[mask]
    corr=float(np.corrcoef(t,u)[0,1]) if min(t.std(),u.std())>0 else 0.
    err=float(np.abs(t.astype('float32')-u).mean())
    n=int(use.sum())
    spatial=area>=.002 and overlap>=.05
    agree=bool(spatial and ((n>=9 and corr>.70) or (n>=16 and corr>.28) or n>=30))
    duplicate=bool(agree and union>.90 and corr>.986 and err<6)
    return dict(a=a,b=b,normal=normal,mirror=mirrored,flip=int(flip),n=n,n_match=len(matched),support=area,overlap=float(overlap),
        iou_field=float(union),corr=corr,mae=err,scale=float(scale),matrix=sim.tolist(),related=agree,duplicate=duplicate)
def pair(tup):
    a,b,(raw,flip)=tup
    first=align(a,b,raw,flip,False)
    if flip>=4 and (first is None or not first['related']):
        mirror=align(a,b,raw,flip,True)
        if mirror is not None and (first is None or mirror['n']>first['n']):return mirror
    return first
def run(ds):
    base=Path('tmp/votes')
    gate=base/(ds+'_retrieval.json')
    while not gate.exists():time.sleep(3)
    data=read_json(gate)
    items={(a,b):(raw,mir) for a,b,raw,mir in data}
    old=read_json('results/audit/registration.json')
    for r in old['reviewed']:
        a,b=r['a'],r['b']
        if DATA[a]['ds']==ds and (b,a) not in items:items.setdefault((a,b),(0,0))
    entries=[(a,b,v) for (a,b),v in sorted(items.items())]
    t=time.time()
    print(ds,'candidates',len(entries),flush=True)
    with ThreadPoolExecutor(6) as pool:
        aligned=[r for r in pool.map(pair,entries) if r]
    related=[r for r in aligned if r['related']]
    repeated=[r for r in related if r['duplicate']]
    splits=Counter((DATA[r['a']]['split'],DATA[r['b']]['split']) for r in related)
    print(ds,len(aligned),len(related),len(repeated),dict(splits),round(time.time()-t,2),flush=True)
    write_json('results/audit/aligned_'+ds+'.json',dict(dataset=ds,n_candidates=len(entries),retrieval=data,verified=aligned))
    view.cache_clear()
if __name__=='__main__':
    for ds in sys.argv[1:]:run(ds)
