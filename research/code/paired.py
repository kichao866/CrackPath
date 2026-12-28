"""Paired features at fixed weights. Compressed caches are disposable after evaluation."""
from common import *
import cv2, torch,zstandard,sys,argparse,io
from concurrent.futures import ThreadPoolExecutor
from networks import checkpoint
from restore import restore_model,restore_rgb
cv2.setNumThreads(0)
def directory(kind,seed,scale=4,mode='plain',sr='real'):
    return Path('cache/pairs')/f'{kind}_{seed}_x{scale}_{mode}_{sr}'
def cachekey(r):return r['id']+'.zst'
def pack(path,p0,p1,f0,f1):
    # 5 byte header version + two 8-bit maps and half-precision latent statistics.
    assert p0.shape==p1.shape==(512,512) and f0.shape==f1.shape==(4,16,16)
    raw=b'CPv01'+p0.tobytes()+p1.tobytes()+f0.astype('<f2').tobytes()+f1.astype('<f2').tobytes()
    tmp=path.with_suffix('.tmp')
    tmp.write_bytes(zstandard.ZstdCompressor(level=3).compress(raw))
    tmp.replace(path)
def unpack(path):
    b=zstandard.ZstdDecompressor().decompress(path.read_bytes())
    assert b[:5]==b'CPv01'
    q=np.frombuffer(b,dtype=np.uint8,count=2*512*512,offset=5).reshape(2,512,512)
    f=np.frombuffer(b,dtype='<f2',offset=5+2*512*512).reshape(2,4,16,16).astype('float32')
    return q[0],q[1],f[0],f[1]
def prepare(row,scale,mode,sr):
    rgb,_=read_pair(row);x=degrade(rgb,row['id'],scale,mode)
    if scale==4 and mode=='plain':
        p=Path('cache/sr')/sr/(row['id']+'.png')
        if p.exists():
            obs=cv2.imread(str(p))
            assert obs is not None,p
            return up(x),x,cv2.cvtColor(obs,cv2.COLOR_BGR2RGB)
    return up(x),x,None
@torch.inference_mode()
def encode(net,x):
    with torch.autocast('cuda',dtype=torch.bfloat16):
        p,f=net(input_tensor(x),features=True)
    probs=(p[:,0].sigmoid()*255).round().byte()
    return probs,f
def batch_restore(model,sr,observed):
    y=restore_rgb(model,sr,observed)
    if y.shape[1:3]!=(512,512):
        y=torch.nn.functional.interpolate(y.permute(0,3,1,2).float(),size=(512,512),mode='bicubic',align_corners=False,antialias=True).round().clamp_(0,255).byte().permute(0,2,3,1)
    return y
def model_hash(kind,seed):
    with open(Path('runs')/kind/str(seed)/'best.pt','rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def build(kind,seed,rows,scale=4,mode='plain',sr='real',bs=8,net=None,blob=None):
    if net is None:net,blob=checkpoint(kind,seed)
    folder=directory(kind,seed,scale,mode,sr);folder.mkdir(parents=True,exist_ok=True)
    meta=dict(seed=seed,kind=kind,thr=blob['thr'],epoch=blob['epoch'],scale=scale,mode=mode,restore=sr,checkpoint=model_hash(kind,seed))
    if (folder/'meta.json').exists():assert read_json(folder/'meta.json')==meta
    write_json(folder/'meta.json',meta)
    rows=[r for r in rows if not (folder/cachekey(r)).exists()]
    if not rows:return folder
    if scale==2:bs=min(bs,4)
    if scale==1:bs=min(bs,1)
    start=time.perf_counter();model=None
    with ThreadPoolExecutor(5) as pool, ThreadPoolExecutor(3) as writer:
        pending=[]
        for i in range(0,len(rows),128):
            block=rows[i:i+128];space(11)
            it=pool.map(lambda r:prepare(r,scale,mode,sr),block)
            for starti in range(0,len(block),bs):
                sub=block[starti:starti+bs]
                x,lr,y=zip(*(next(it) for _ in sub))
                x=torch.as_tensor(np.stack(x),device='cuda')
                if any(a is None for a in y):
                    if model is None:model=restore_model(sr)
                    y=batch_restore(model,sr,torch.as_tensor(np.stack(lr),device='cuda'))
                else:y=torch.as_tensor(np.stack(y),device='cuda')
                a,f=encode(net,x);b,g=encode(net,y)
                a,b,f,g=[w.cpu().numpy() for w in (a,b,f,g)]
                for k,row in enumerate(sub):
                    pending.append(writer.submit(pack,folder/cachekey(row),a[k],b[k],f[k],g[k]))
                    if len(pending)>24:pending.pop(0).result()
            print(folder,i+len(block),len(rows),round(time.perf_counter()-start,2),round(space(),2),flush=True)
        for task in pending:task.result()
    record('logs/paired.jsonl',**meta,n=len(rows),seconds=time.perf_counter()-start,peakMB=int(torch.cuda.max_memory_allocated()/1e6))
    return folder
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('kind')
    p.add_argument('seed',type=int)
    p.add_argument('--scale',type=int,default=4)
    p.add_argument('--mode',default='plain')
    p.add_argument('--sr',default='real')
    p.add_argument('--splits',nargs='+')
    p.add_argument('--ds',nargs='+')
    p.add_argument('--bs',type=int,default=8)
    a=p.parse_args();torch_setup(a.seed,.25)
    assert (Path('runs')/a.kind/str(a.seed)/'done.json').is_file()
    build(a.kind,a.seed,select(a.splits,a.ds),a.scale,a.mode,a.sr,a.bs)
