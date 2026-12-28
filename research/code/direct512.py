"""Run the direct, unscaled 512-pixel SegFormer reference on a new photograph.
Optional --compare accepts an existing native-grid or simulated CrackPath prediction.
No original training inputs, labels, image index or restoration models are required.
Example: python code/direct512.py view.jpg out_direct --compare out_native --seed 42
"""
from pathlib import Path
CALLER=Path.cwd()
from common import SEEDS,torch_setup,read_json,write_json,input_tensor
from networks import checkpoint
from paired import encode
import argparse,csv,hashlib,json,shutil,tempfile,time
import cv2,numpy as np,torch
if not __debug__:raise RuntimeError('Run without -O')

def digest(file):
    with Path(file).open('rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()
def load_image(src):
    raw=np.fromfile(src,np.uint8)
    x=cv2.imdecode(raw,cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
    if x is None:raise ValueError(f'Cannot decode image {src.name}')
    return cv2.cvtColor(x,cv2.COLOR_BGR2RGB),hashlib.sha256(raw).hexdigest()
def starts(n):
    out=list(range(0,max(1,n-511),448))
    if out[-1]+512<n:out.append(n-512)
    return out

class Direct:
    def __init__(self,seed=42,device='cuda',batch=8):
        if seed not in SEEDS or device not in ['cuda','cpu'] or batch not in (1,2,4,8):raise ValueError('Check seed, device and batch')
        if device=='cuda':torch_setup(seed,.13)
        else:
            torch.set_num_threads(4);cv2.setNumThreads(0)
        self.seed,self.device,self.batch=seed,device,batch
        self.net,blob=checkpoint('segformer',seed,device=device)
        self.thr=int(blob['thr']);self.epoch=blob['epoch']
        assert blob['seed']==seed and 13<=self.thr<=243
        self.weights=f'runs/segformer/{seed}/best.pt'
        self.sha256=digest(self.weights)
        z=np.linspace(-1,1,512,dtype=np.float32)
        edge=np.clip((1-np.abs(z))*8,.05,1.)
        self.win=np.outer(edge,edge)
    @torch.inference_mode()
    def score(self,img):
        assert img.ndim==3 and img.shape[2]==3 and img.dtype==np.uint8
        h,w=img.shape[:2]
        if min(h,w)<1:raise ValueError('Empty input')
        # Keep at most a microbatch of input windows and output maps in memory.
        padded=img
        if min(h,w)<512:
            padded=cv2.copyMakeBorder(img,0,max(0,512-h),0,max(0,512-w),cv2.BORDER_REFLECT_101)
        xy=[(y,x) for y in starts(h) for x in starts(w)]
        mass=np.zeros(padded.shape[:2],np.float32)
        votes=np.zeros_like(mass)
        rec=[]
        for start in range(0,len(xy),self.batch):
            now=xy[start:start+self.batch]
            batch=np.stack([padded[y:y+512,x:x+512] for y,x in now])
            t=torch.as_tensor(batch,device=self.device)
            if self.device=='cuda':p,_=encode(self.net,t)
            else:
                logits,_=self.net(input_tensor(t),features=True)
                p=(255*logits[:,0].sigmoid()).round().byte()
            for (y,x),v in zip(now,p.cpu().numpy(),strict=True):
                crop=np.s_[y:y+512,x:x+512]
                mass[crop]+=self.win*v;votes[crop]+=self.win
                dy,dx=min(h-y,512),min(w-x,512)
                rec.append((len(rec),y,x,dy,dx,int((v[:dy,:dx]>=self.thr).sum())))
        assert len(rec)==len(xy) and votes[:h,:w].min()>0
        np.divide(mass,votes,out=mass)
        return np.rint(mass[:h,:w]).clip(0,255).astype(np.uint8),rec

def reference(folder,src_hash,seed,shape):
    meta=read_json(folder/'summary.json')
    if meta['input_hash']!=src_hash or meta['seed']!=seed:raise ValueError('The reference must use the same source bytes and seed.')
    if meta['grid'] not in ('native','simulate') or tuple(meta['shape'])!=tuple(shape):raise ValueError('Need a prediction on the original image grid.')
    file=folder/'mask.png'
    data=np.fromfile(file,np.uint8)
    if meta['output_hashes']['mask.png']!=hashlib.sha256(data).hexdigest():raise ValueError('Reference mask digest mismatch')
    mask=cv2.imdecode(data,cv2.IMREAD_UNCHANGED)
    if mask is None or mask.shape!=tuple(shape) or mask.dtype!=np.uint8 or not np.isin(mask,[0,255]).all():
        raise ValueError('Expected a binary mask on the input grid')
    return mask>0,{k:meta[k] for k in ['variant','grid','selector','budget_pct','seed','restored_tiles','threshold']}|dict(mask_sha256=meta['output_hashes']['mask.png'])
def difference(a,b):
    # a = this script, b = the specified earlier prediction. No labels are involved.
    levels=a.astype('uint8')+2*b.astype('uint8')
    n0,n1,n2,n3=map(int,np.bincount(levels.ravel(),minlength=4))
    den=n1+n2+n3
    return levels*85,dict(both_background=n0,direct_only=n1,comparison_only=n2,both_foreground=n3,
                          disagreement_fraction=(n1+n2)/levels.size,foreground_agreement=n3/den if den else None,
                          values={'0':'both background','85':'direct only','170':'comparison only','255':'both foreground'},
                          interpretation='Prediction agreement only. No truth labels or accuracy estimates.')
def png(file,v):
    ok,b=cv2.imencode('.png',v,[cv2.IMWRITE_PNG_COMPRESSION,4]);assert ok
    b.tofile(file)
def output(engine,src,dest,other=None):
    if dest.exists():raise FileExistsError('Select a new output directory')
    img,key=load_image(src);h,w=img.shape[:2]
    dest.parent.mkdir(parents=True,exist_ok=True)
    if shutil.disk_usage(dest.parent).free<(1<<20)+4*h*w:raise OSError('Insufficient space for this prediction')
    if other is not None:mask_b,ref=reference(other,key,engine.seed,(h,w))
    if engine.device=='cuda':
        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
    start=time.perf_counter()
    score,tiles=engine.score(img);binary=score>=engine.thr
    if engine.device=='cuda':torch.cuda.synchronize()
    info=dict(method='direct512',input_hash=key,shape=[h,w],seed=engine.seed,epoch=engine.epoch,
              threshold=engine.thr,batch_size=engine.batch,device=engine.device,tiles=len(tiles),
              foreground=int(binary.sum()),restored_tiles=0,observed_sr_calls=0,stride=448,window=512,
              models={engine.weights:engine.sha256},seconds_without_io=time.perf_counter()-start,
              peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20 if engine.device=='cuda' else None)
    with tempfile.TemporaryDirectory(dir=dest.parent,prefix='direct_tmp_') as tmp:
        path=Path(tmp)/'outputs';path.mkdir()
        png(path/'score.png',score);png(path/'mask.png',binary.astype('uint8')*255)
        with (path/'tiles.csv').open('w',newline='') as f:
            writer=csv.writer(f)
            writer.writerow('tile y x valid_height valid_width foreground_before_stitch'.split());writer.writerows(tiles)
        if other is not None:
            levels,comparison=difference(binary,mask_b)
            png(path/'difference.png',levels)
            info.update(reference=ref,comparison=comparison)
        info['output_hashes']={f.name:digest(f) for f in sorted(path.iterdir())}
        write_json(path/'summary.json',info)
        if dest.exists():raise FileExistsError(dest)
        path.rename(dest)
    return info
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('input',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--seed',type=int,choices=SEEDS,default=42)
    p.add_argument('--device',choices=['auto','cuda','cpu'],default='auto')
    p.add_argument('--batch',type=int,default=8,choices=[1,2,4,8])
    p.add_argument('--compare',type=Path,help='Result directory from infer.py on the same input and seed')
    a=p.parse_args()
    src,dest=(CALLER/a.input).resolve(),(CALLER/a.output).resolve()
    if not src.is_file():raise FileNotFoundError(src)
    if dest.exists():raise FileExistsError(dest)
    other=(CALLER/a.compare).resolve() if a.compare else None
    device=('cuda' if torch.cuda.is_available() else 'cpu') if a.device=='auto' else a.device
    print(json.dumps(output(Direct(a.seed,device,a.batch),src,dest,other),ensure_ascii=False,indent=2))
if __name__=='__main__':main()
