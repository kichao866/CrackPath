"""High-recall photometric and orientation screen independent of foreground presence."""
from common import *
from collections import defaultdict,Counter
from skimage.metrics import structural_similarity
import cv2
cv2.setNumThreads(0)
def standardized(x):
    x=x.reshape(len(x),-1).astype('float32')
    x-=x.mean(1,keepdims=True)
    x/=np.maximum(1e-5,np.linalg.norm(x,axis=1,keepdims=True))
    return x
def matches(rows):
    ids={};small={}
    for ds in DOMAINS+('CFD',)+EXTERNAL:
        for r,z in zip(read_json(f'data/index/{ds}.json'),np.load(f'data/index/{ds}_small.npy')):
            small[r['id']]=z
    p=np.stack([small[r['id']] for r in rows]);ref=standardized(p)
    @lru_cache(maxsize=512)
    def thumb(i):
        im=cv2.imread(rows[i]['img'],129)
        return cv2.cvtColor(cv2.resize(im,(256,256),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2GRAY)
    out=[]
    for rotation in range(4):
        for flip in (0,1):
            q=np.rot90(p,rotation,axes=(1,2))
            if flip:q=q[:,:,::-1]
            q=standardized(q)
            found=0
            for first in range(0,len(rows),512):
                sim=q[first:first+512]@ref.T
                a,b=np.where(sim>=.935)
                for i,j in zip((first+a).tolist(),b.tolist()):
                    if i>=j:continue
                    r=rows[i];s=rows[j]
                    x=np.rot90(thumb(i),rotation)
                    if flip:x=x[:,::-1]
                    y=thumb(j)
                    corr=float(np.corrcoef(x.ravel(),y.ravel())[0,1])
                    ssim=float(structural_similarity(x,y,data_range=255))
                    mae=float(np.mean(np.abs(x.astype('float32')-y)))
                    out.append(dict(a=r['id'],b=s['id'],left_split=r['split'],right_split=s['split'],rotation=rotation,flip=flip,
                                    same_label=r['binary_sha256']==s['binary_sha256'],correlation32=float(sim[i-first,j]),correlation256=corr,
                                    ssim256=ssim,mae256=mae,flag=bool((corr>.992 and ssim>.97) or (ssim>.995 and corr>.98))))
                    found+=1
            print('evaluated',rotation,flip,found,flush=True)
    return out
def check(rows):
    near=matches(rows)
    bylabel=defaultdict(list)
    for r in rows:
        if r['crack_pixels']>0:bylabel[r['binary_sha256']].append(r['id'])
    same=[g for g in bylabel.values() if len(g)>1]
    flag=[r for r in near if r['flag']]
    res=dict(n_images=len(rows),same_nonempty_masks=same,flagged=flag,candidates=near)
    write_json('results/audit/photometric.json',res)
    print('same labels',same,'flagged',len(flag))
    print('matches',Counter((r['left_split'],r['right_split']) for r in flag))
    for r in sorted(near,key=lambda v:-v['ssim256'])[:20]:print(r['a'],r['b'],round(r['ssim256'],4),round(r['correlation256'],4))
if __name__=='__main__':check(select())
