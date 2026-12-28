"""Exploratory support expansion. Ranking uses p0, the observation and F0 only.
The post-SR mask is only available inside masks(), after allocating restoration.
"""
from common import *
from operations import budget_inputs,apply
from metrics import skeleton
import cv2
cv2.setNumThreads(0)
DIR=Path('runs/support')
DEV=Path('results/support_dev')
TEST=Path('results/support')
VERIFY=Path('results/confirmatory')
FRACTIONS=(0.,.0625,.125,.25,.5,.75)
WIDTHS=(2.,4.,6.,8.,12.,1024.)
MIN_AREA=(0,32)
CANDIDATES=[dict(width=w,area=k,alpha=v) for w in WIDTHS for k in MIN_AREA for v in FRACTIONS]
OFF=dict(width=-1.,area=0,alpha=1.)
MODES=['bicubic','real','union','only_listed','only_unlisted','crackpath','add_unlisted','expanded','expanded_no_graph','geometry']
RANKERS=['random','direct_gain','budget','regressed','adjusted']
SEQUENCE=[3407,42,2026]
def pre_only(p,f,lr,thr):
    # No post-restoration quantity. In particular no node geometry or pair disagreement.
    m=(p>=thr).astype(np.uint8)
    area=int(m.sum())
    sk=skeleton(m);length=int(sk.sum())
    width=area/max(1,length)
    h=cv2.filter2D(sk,cv2.CV_16S,np.ones((3,3),np.uint8),borderType=cv2.BORDER_CONSTANT)-sk
    tips=np.count_nonzero((sk>0)&(h==1))
    branches=np.count_nonzero((sk>0)&(h>=3))
    pre,raw=budget_inputs(lr,p,f,thr)
    features=[np.log1p(v) for v in (area,length,width,tips,branches)]
    h=np.bincount(p.ravel(),minlength=256).reshape(16,16).sum(1)
    features.extend(np.log1p(h).tolist())
    features.extend(raw.tolist())
    for op in (np.mean,np.std,np.min,np.max):features.extend(op(pre,axis=(1,2)).tolist())
    assert len(features)==81 and np.isfinite(features).all()
    return np.array(features,np.float32),width,area
def eligible(width,area,cfg):
    return width<=cfg['width'] and area>=cfg['area']
def extension(p,q,thr,alpha):
    return ((q>=thr)&(p<thr)&(p>=math.ceil(alpha*thr))).astype('uint8')
def masks(p,q,thr,ops,pre,edited,geom,width,area,cfg):
    added=extension(p,q,thr,0.)
    outside=added&(ops==0)
    include=extension(p,q,thr,cfg['alpha']) if eligible(width,area,cfg) else np.zeros_like(pre)
    listed=added&(ops>0)
    out=dict(bicubic=pre,real=(q>=thr).astype(np.uint8),union=pre|added,only_listed=pre|listed,only_unlisted=pre|outside,
             crackpath=edited,add_unlisted=edited|outside,expanded=edited|include,expanded_no_graph=pre|include,geometry=geom)
    assert list(out)==MODES
    assert np.array_equal(out['union'],out['only_listed']|out['only_unlisted'])
    return out,dict(width=width,area=area,active=int(eligible(width,area,cfg)),new_pixels=int(added.sum()),
                    listed=int(listed.sum()),unlisted=int(outside.sum()),extra=int((include&(1-edited)).sum()))
def rate_score(pred,cost):
    # Returns and transition probabilities learned from the final mask, not the raw SR image.
    u,j,recovered,broken,wrong,fixed=pred.T
    scaled=u+.1*j+.025*(recovered-broken)-.03*(wrong-fixed)
    return scaled/np.maximum(cost,.01)
def infer_ranks(model,x,cost):
    from gap_filter import estimate
    z=estimate(model,x)
    assert z.shape==(len(x),12)
    return {name:dict(regressed=v[:,0],adjusted=rate_score(v,cost),values=v)
                   for name,v in [('crackpath',z[:,:6]),('expanded',z[:,6:])]}
