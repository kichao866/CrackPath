"""Shared resource limits, deterministic dataset views and file primitives. Run from project root."""
from pathlib import Path
import random, os, math, json, hashlib, time, shutil, subprocess
import numpy as np
from functools import lru_cache
ROOT=Path(__file__).resolve().parents[1]
assert ROOT.name=='CrackPath' or (ROOT/'code').is_dir()
os.chdir(ROOT)
SEEDS=(42,3407,2026)
DOMAINS=('DeepCrack','CRACK500','S2DS')
PRIMARY_EXTERNAL=('SZCrack','SegCODEBRIM','UAV-CrackX')
SUPPLEMENTAL=('PaveCrack1300',)
EXTERNAL=PRIMARY_EXTERNAL+SUPPLEMENTAL
MODES=('plain','blur','noise','jpeg','dark','motion','compound')
def space(minimum=9):
    avail=shutil.disk_usage(ROOT).free/(2**30)
    if avail<minimum:raise OSError(f'Reserved space, free {avail:.2f} GiB < {minimum} GiB')
    return avail
def write_json(path,x):
    path=Path(path); path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_suffix('.part'+str(os.getpid()))
    tmp.write_text(json.dumps(x,ensure_ascii=False,indent=2,default=str,allow_nan=False))
    tmp.replace(path)
def read_json(path):
    return json.loads(Path(path).read_text())
def digest(s):
    return int.from_bytes(hashlib.blake2s(s.encode(),digest_size=4).digest(),'little')
def record(path,**kwargs):
    line=json.dumps(dict(time=time.strftime('%F %T'),**kwargs),ensure_ascii=False,default=str,allow_nan=False)
    with open(path,'a') as f:f.write(line+'\n')
    print(line,flush=True)
def select(split=None,ds=None):
    if type(split) is str:split=[split]
    if type(ds) is str:ds=[ds]
    return [r for r in read_json('data/index/manifest.json') if (not split or r['split'] in split) and (not ds or r['ds'] in ds)]
def torch_setup(seed,limit=0.38):
    import torch,cv2
    cv2.setNumThreads(0)
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(float(os.environ.get('CP_LIMIT',limit)),0)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    torch.backends.cudnn.benchmark=False
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
def save_weights(path,model,**meta):
    import torch
    path=Path(path); path.parent.mkdir(exist_ok=True,parents=True)
    state=model.state_dict() if hasattr(model,'state_dict') else model
    w={k:t.detach().cpu().contiguous() for k,t in state.items()}
    tmp=path.with_suffix('.tmp');torch.save(dict(model=w,**meta),tmp);tmp.replace(path)
def read_pair(r,native=False):
    import cv2
    cv2.setNumThreads(0)
    rgb=cv2.imread(r['img'],cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
    lbl=cv2.imread(r['mask'],cv2.IMREAD_GRAYSCALE|cv2.IMREAD_IGNORE_ORIENTATION)
    assert rgb is not None and lbl is not None and rgb.shape[:2]==lbl.shape,r['id']
    if not native and lbl.shape!=(512,512):
        rgb=cv2.resize(rgb,(512,512),interpolation=cv2.INTER_AREA if min(lbl.shape)>=512 else cv2.INTER_CUBIC)
        # Preserve one-pixel labels downsampled from 1024+, use occupancy rather than centre selection.
        if min(lbl.shape)>512:
            minarea=min(0.25,0.95*512**2/lbl.size)
            lbl=(cv2.resize(lbl,(512,512),interpolation=cv2.INTER_AREA)>255*minarea).astype('uint8')*255
        else:lbl=cv2.resize(lbl,(512,512),interpolation=cv2.INTER_NEAREST)
    return cv2.cvtColor(rgb,cv2.COLOR_BGR2RGB), (lbl>127).astype('uint8')
def degrade(rgb,ident,factor=4,mode='plain'):
    """Deterministic unsharpened observation. RGB uint8 arrays; no GT used."""
    import cv2
    assert factor in [1,2,4,8] and mode in MODES
    seed=digest(f'CrackPath-v1|{ident}|{factor}|{mode}')
    rnd=np.random.default_rng(seed)
    x=rgb.copy()
    if mode in ('blur','compound'):x=cv2.GaussianBlur(x,(11,11),sigmaX=2.)
    if mode in ('motion','compound'):
        kernel=np.zeros((11,11),np.float32);theta=rnd.uniform(0,np.pi)
        p=(np.rint(5*np.array([np.cos(theta),np.sin(theta)]))).astype(int)
        cv2.line(kernel,tuple(5-p),tuple(5+p),1,1)
        x=cv2.filter2D(x,-1,kernel/kernel.sum())
    if mode in ('dark','compound'):x=np.uint8(np.rint((x/255.)**1.65*155))
    if factor!=1:
        x=cv2.resize(x,(math.ceil(rgb.shape[1]/factor),math.ceil(rgb.shape[0]/factor)),interpolation=cv2.INTER_AREA)
    if mode in ('noise','compound'):
        x=np.clip(np.rint(x+rnd.normal(0,10 if mode=='noise' else 6,size=x.shape)),0,255).astype('uint8')
    if mode in ('jpeg','compound'):
        x=cv2.cvtColor(x,cv2.COLOR_RGB2BGR)
        ok,buf=cv2.imencode('.jpg',x,[cv2.IMWRITE_JPEG_QUALITY,35]);assert ok
        x=cv2.cvtColor(cv2.imdecode(buf,1),cv2.COLOR_BGR2RGB)
    return x
def up(x,size=(512,512)):
    import cv2
    return cv2.resize(x,size,interpolation=cv2.INTER_CUBIC)
def input_tensor(x):
    import torch
    x=x.permute(0,3,1,2).float().mul_(1/255)
    return (x-x.new_tensor([.485,.456,.406])[None,:,None,None])/x.new_tensor([.229,.224,.225])[None,:,None,None]
def train_views(rows,kind='bicubic'):
    """Compact in-RAM dataset. Materialise only the selected LR and label."""
    from concurrent.futures import ThreadPoolExecutor
    def one(r):
        rgb,mask=read_pair(r)
        if kind=='real':
            import cv2
            x=cv2.cvtColor(cv2.imread(f"cache/sr/real/{r['id']}.png"),cv2.COLOR_BGR2RGB)
        elif kind=='hr':x=rgb
        else:x=degrade(rgb,r['id'])
        return x,mask
    with ThreadPoolExecutor(5) as pool:return list(pool.map(one,rows))
class Data:
    def __init__(self,views,training=False):
        self.views=views;self.training=training
    def __getitem__(self,i):
        import cv2
        cv2.setNumThreads(0)
        x,y=self.views[i]
        if x.shape[:2]!=y.shape:x=up(x)
        if self.training:
            k=random.randint(0,3)
            x=np.rot90(x,k);y=np.rot90(y,k)
            if random.random()<.5:x=x[:,::-1];y=y[:,::-1]
            if random.random()<.35:
                alpha=random.uniform(.85,1.16)
                beta=random.uniform(-10,10)
                x=cv2.convertScaleAbs(x,alpha=alpha,beta=beta)
        return np.ascontiguousarray(x),np.ascontiguousarray(y[None])
    def __len__(self):return len(self.views)
