"""Unmodified graph and control policies on a new frozen segmenter. Use prepared SR views, one pair at a time."""
from common import *
from specialist_lock import BASE,DEST,AUD,NAMES,MODELS,lock
from paired import prepare,checkpoint,encode
from exchange import head,constraints,best
from exchange_test import preservation,components
from operations import apply,geometric
from learn import load_heads
from policy import choose
from protocol import PROTOCOL
from predictions import Writer,Reader
from raw import Output,evaluate_rows
from concurrent.futures import ThreadPoolExecutor,ProcessPoolExecutor
import torch,cv2,sys,argparse
cv2.setNumThreads(0)
class Frozen:
    def __init__(self,kind,seed,device):
        self.kind=kind;self.device=device
        self.model,meta=checkpoint(kind,seed,device=device)
        self.thr=meta['thr'];self.epoch=meta['epoch']
        if kind!='geo':self.model.to(memory_format=torch.channels_last)
        self.module=self.model.net.CBAM4 if kind=='facs' else self.model.net.backbone if kind=='geo' else None
        self.shape=None
        self.buf=[]
        self.hook=self.module.register_forward_hook(self.tap) if self.module is not None else None
    def tap(self,module,inputs,output):
        t=output if self.kind=='facs' else output[-1]
        assert t.ndim==4 and t.shape[1]>1
        if self.shape is None:self.shape=tuple(t.shape[1:])
        assert tuple(t.shape[1:])==self.shape
        self.buf.append(t.detach())
    def close(self):
        if self.hook is not None:self.hook.remove()
    @torch.inference_mode()
    def predict(self,batch):
        x=torch.as_tensor(np.stack(batch),device=self.device)
        if self.module is None:
            q,features=encode(self.model,x);self.shape=(256,16,16)
        else:
            assert not self.buf
            with torch.autocast('cuda',dtype=torch.bfloat16):
                z=self.model(input_tensor(x))
            q=(z[:,0].sigmoid()*255).round().byte()
            assert len(self.buf)==1
            a=self.buf.pop().float()
            features=torch.nn.functional.adaptive_avg_pool2d(torch.stack(
              (a.mean(1),a.std(1),a.abs().amax(1),a.relu().mean(1)),1),(16,16))
        q=q.cpu().numpy();f=features.half().cpu().float().numpy()
        assert np.isfinite(f).all() and q.shape==(len(batch),512,512) and f.shape==(len(batch),4,16,16)
        return q,f
def init_cpu(kind,seed):
    global NET,OPTIONS,REF,THR,KIND
    torch.set_num_threads(1);cv2.setNumThreads(0)
    KIND=kind
    NET=load_heads(seed,replay=False)[0]
    OPTIONS=read_json('runs/crackpath2/release.json')['search']
    folder=BASE/kind/str(seed)
    REF=Reader(folder)
    THR=read_json(folder/'complete.json')['threshold']
@torch.inference_mode()
def infer(net,settings,p,q,f,h,x,threshold):
    d,z,a,r,regions,u=head(net,p,q,f,h,x,threshold)
    signed,amount,degree,keep=constraints(a,regions,u)
    action=best(amount,signed,keep,degree)
    v=dict(bicubic=a,real=r,union=a|r,geometry=geometric(a,r))
    meta=dict(n_nodes=int(d['n'].item()),n_edges=int(d['e'].item()),differing_pixels=int((a!=r).sum()),
         represented_pixels=int((regions>0).sum()),preserved_subsets=int(keep.sum()))
    for method,rule in [('independent','independent'),('pair','pair'),('crackpath','multi'),('exchange',None)]:
        bits=action if rule is None else int(choose(net,d,settings,z,rule)[0].item())
        v[method]=apply(a,regions,bits)
        assert np.array_equal(v[method],np.where(v[method]!=a,r,a))
        meta['bits_'+method]=int(bits)
        meta['preserve_'+method]=int(keep[bits])
    assert list(v)==NAMES and preservation(components(a),components(v['exchange']))
    return v,meta
def assess(sample):
    row,p,q,f,h,lr=sample
    masks,meta=infer(NET,OPTIONS,p,q,f,h,lr,THR)
    uid=row['id'];prior=REF.read(uid,KIND)
    rec=dict(id=uid,group=row['group'],ds=row['ds'],split=row['split'],kind=KIND,
        initial_differences=int(np.count_nonzero(masks['bicubic']!=prior)),**meta)
    rgb,y=read_pair(row)
    return evaluate_rows(row,rgb,y,masks,'bicubic',meta=rec)
def views(r):
    a,x,b=prepare(r,4,'plain','real')
    if b is None:raise FileNotFoundError('Prepare the expected Real-ESRGAN paired views first')
    return a,x,b
def run(kind,seed,trial=False,workers=4):
    assert PROTOCOL==2 and kind in MODELS and seed in SEEDS and 1<=workers<=8
    folder=(Path('tmp/specialist') if trial else DEST)/kind/str(seed)
    seal='trial' if trial else lock(kind,seed)
    if not trial and (folder/'complete.json').exists():
        assert read_json(folder/'complete.json')['seal']==seal
        return
    space(11)
    start=time.perf_counter()
    torch_setup(seed,.16)
    net=Frozen(kind,seed,'cuda')
    ref=read_json(BASE/kind/str(seed)/'complete.json')
    assert net.thr==ref['threshold'] and net.epoch==ref['epoch']
    bs=ref['batch']
    rows=select(['val','dev','test','external'])
    if trial:
        rows=select('val',DOMAINS)[:16]
    ndiff=0;pixels=0
    with Output(folder) as out, ProcessPoolExecutor(workers,initializer=init_cpu,initargs=(kind,seed)) as cpu, ThreadPoolExecutor(4) as io:
        if out.masks is None:out.masks=Writer(folder,out.stack)
        pending=[]
        def take():
            nonlocal ndiff,pixels
            result=pending.pop(0).result()
            n=result[2]['initial_differences'];ndiff+=int(n>0);pixels+=n
            out.write(result)
        for first in range(0,len(rows),128):
            part=rows[first:first+128];it=io.map(views,part)
            for j in range(0,len(part),bs):
                sub=part[j:j+bs];aa,xx,bb=zip(*(next(it) for _ in sub))
                p,f=net.predict(aa);q,h=net.predict(bb)
                for sample in zip(sub,p,q,f,h,xx,strict=True):
                    pending.append(cpu.submit(assess,sample))
                    if len(pending)>48:take()
            print(kind,seed,first+len(part),len(rows),'diff',ndiff,pixels,'s',round(time.perf_counter()-start,2),
                  'MB',round(torch.cuda.max_memory_allocated()/1e6,1),'free',round(space(10.6),2),flush=True)
        while pending:take()
        net.close()
        assert out.count==len(rows) and out.nrows==len(rows)*len(NAMES)
        meta=dict(seed=seed,model=kind,threshold=int(net.thr),epoch=net.epoch,seal=seal,trial=trial,batch=bs,
            feature_shape=list(net.shape),methods=NAMES,initial_images_changed=ndiff,initial_pixels_changed=pixels,
            seconds=time.perf_counter()-start,peak_mib=torch.cuda.max_memory_allocated()/2**20)
        out.finish(meta)
    print('specialist',meta,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('kind',choices=MODELS);p.add_argument('seed',type=int,choices=SEEDS)
    p.add_argument('--trial',action='store_true');p.add_argument('--workers',type=int,default=4)
    a=p.parse_args()
    run(a.kind,a.seed,a.trial,a.workers)
