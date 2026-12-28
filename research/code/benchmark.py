"""End-to-end latency of complete algorithms on already decoded observations.
Each algorithm sees the same source-validation images, in the same 16-image cohorts.
"""
from common import *
import torch,cv2,sys,csv,gc
from concurrent.futures import ThreadPoolExecutor
from paired import checkpoint,encode
from restore import restore_model,restore_rgb
from deployment import Pipeline
from operations import geometric
import fusion
from protocol import RUN_ROOT,PROTOCOL
from networks import MODELS
import pandas as pd
METHODS=['bicubic','direct_lr','real','swinir','learned_fusion','closing','geometry','union','crackpath50','crackpath100',
         'unet','unetpp','fpn','deeplab','cldice','scnp','facs','geo','finetune','upper_hr']
TWO=['union','learned_fusion']
class Inference:
    def __init__(self,method,seed):
        self.method=method
        if method.startswith('crackpath'):
            self.pipe=Pipeline(seed,4);return
        self.pool=ThreadPoolExecutor(4)
        model=method if method in MODELS else 'segformer'
        path=method if method in ['upper_hr','finetune'] else model
        self.net,meta=checkpoint(model,seed,run=Path('runs')/path/str(seed))
        if model!='geo':self.net.to(memory_format=torch.channels_last)
        self.cut=meta['thr']
        if method=='direct_lr':self.cut=read_json(f'runs/direct_lr/{seed}/calibration.json')['thr']
        if method in TWO+['real','finetune','swinir']:
            self.name='swin' if method=='swinir' else 'real'
            self.sr=restore_model(self.name)
        if method=='learned_fusion':self.gate,self.cut=fusion.load(seed,'cuda')
    def close(self):
        if hasattr(self,'pipe'):self.pipe.close()
        else:self.pool.shutdown()
    @torch.inference_mode()
    def run(self,images,bs):
        kind=self.method
        if kind.startswith('crackpath'):
            self.pipe.bs=bs
            p,*_=self.pipe.infer(images,.5 if kind=='crackpath50' else 1.)
            return p>=self.pipe.thr
        def tensor(a):return torch.as_tensor(a,device='cuda')
        def logit(x):
            with torch.autocast('cuda',dtype=torch.bfloat16):
                logits=self.net(input_tensor(x))
                if kind=='direct_lr':
                    logits=torch.nn.functional.interpolate(logits,size=(512,512),mode='bilinear',align_corners=False)
            return (logits.sigmoid()*255).round().byte()
        if kind in TWO or kind not in ['real','swinir','finetune','direct_lr','upper_hr']:
            resized=np.stack(list(self.pool.map(up,images)))
        outputs=[]
        for i in range(0,len(images),bs):
            sl=slice(i,i+bs)
            if kind in ['direct_lr','upper_hr']:p=logit(tensor(images[sl]))
            elif kind in ('real','swinir','finetune'):p=logit(restore_rgb(self.sr,self.name,tensor(images[sl])))
            else:
                p=logit(tensor(resized[sl]))
                if kind in TWO:
                    q=logit(restore_rgb(self.sr,self.name,tensor(images[sl])))
                    if kind=='union':p=torch.maximum(p,q)
                    else:
                        with torch.autocast('cuda',dtype=torch.bfloat16):
                            logits=self.gate(torch.cat([p,q],dim=1))
                        p=(logits.sigmoid()*255).round().byte()
            outputs.append(p[:,0].cpu().numpy())
        m=np.concatenate(outputs)>=self.cut
        if kind=='closing':
            k=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(7,7))
            m=np.stack(list(self.pool.map(lambda v:cv2.morphologyEx(v.astype('uint8'),cv2.MORPH_CLOSE,k)>0,m)))
        elif kind=='geometry':m=np.stack(list(self.pool.map(lambda v:geometric(v.astype('uint8'),None)>0,m)))
        return m
def one(method,seed,values,groups,root,smoke=False):
    dest=root/('e2e_'+method+'.csv')
    if dest.exists() and not smoke:return
    net=Inference(method,seed)
    items=[]
    for bs in (1,4):
        net.run(values[:8],bs)
        for k,batch in enumerate(groups):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t=time.perf_counter()
            masks=net.run(batch,bs)
            torch.cuda.synchronize()
            duration=(time.perf_counter()-t)*1000
            assert masks.shape==(len(batch),512,512)
            items.append(dict(method=method,seed=seed,bs=bs,cohort=k,n=len(batch),wall_ms=duration,
                   peak_mib=torch.cuda.max_memory_allocated()/2**20,foreground=int(masks.sum())))
    net.close()
    df=pd.DataFrame(items)
    df.to_csv(dest.with_suffix('.part'),index=False)
    dest.with_suffix('.part').replace(dest)
    print(seed,method,round(df.wall_ms.sum()/df.n.sum(),2),'ms per image combined',round(df.peak_mib.max()),'MiB',flush=True)
def run(seed,methods=None,smoke=False):
    assert PROTOCOL==2
    torch_setup(seed,.47)
    root=Path('tmp/e2e_try' if smoke else 'results/efficiency')/str(seed)
    root.mkdir(exist_ok=True,parents=True)
    rng=random.Random(seed);samples=select('val')
    rng.shuffle(samples);samples=samples[:16 if smoke else 128]
    write_json(root/'e2e_ids.json',[s['id'] for s in samples])
    hr=[read_pair(r)[0] for r in samples]
    lr=[degrade(x,r['id']) for x,r in zip(hr,samples)]
    methods=list(methods or METHODS)
    rng.shuffle(methods)
    for method in methods:
        assert method in METHODS
        views=hr if method=='upper_hr' else lr
        groups=[np.stack(views[k:k+16]) for k in range(0,len(views),16)]
        one(method,seed,groups[0],groups,root,smoke)
        gc.collect();torch.cuda.empty_cache()
    if set(methods)==set(METHODS):
        pd.concat([pd.read_csv(root/('e2e_'+m+'.csv')) for m in METHODS],ignore_index=True).to_csv(root/'e2e.csv',index=False)
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('seed',type=int);p.add_argument('--methods',nargs='+',choices=METHODS)
    p.add_argument('--smoke',action='store_true')
    a=p.parse_args();run(a.seed,a.methods,a.smoke)
