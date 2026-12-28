"""Online tiled inference. No labels are accepted. Only the selected LR observations pass through SR."""
from common import *
from protocol import search_file
from networks import checkpoint
from paired import encode,restore_model,restore_rgb
from operations import budget_inputs,make_graph,apply,MAX_N
from learn import load_heads,load_direct
from policy import to_inputs,choose,deployed_rank
import torch,cv2
from concurrent.futures import ThreadPoolExecutor
cv2.setNumThreads(0)
def offsets(length,size,stride):
    a=list(range(0,max(1,length-size+1),stride))
    if a[-1]+size<length:a.append(length-size)
    return a
def tiles(lr,stride=112):
    h,w=lr.shape[:2]
    lr=cv2.copyMakeBorder(lr,0,max(0,128-h),0,max(0,128-w),cv2.BORDER_REFLECT_101)
    locations=[(y,x) for y in offsets(lr.shape[0],128,stride) for x in offsets(lr.shape[1],128,stride)]
    return np.stack([lr[y:y+128,x:x+128] for y,x in locations]),locations
def stitch(maps,locations,target_shape):
    h,w=target_shape;ph,pw=max(h,512,4*max(y for y,x in locations)+512),max(w,512,4*max(x for y,x in locations)+512)
    y=np.linspace(-1,1,512,dtype=np.float32)
    weight=np.minimum(1.,(1-np.abs(y))*8.).clip(.05,1.)
    win=np.outer(weight,weight)
    weighted=np.zeros((ph,pw),np.float32);votes=np.zeros_like(weighted)
    for a,(y,x) in zip(maps,locations):
        y*=4;x*=4;weighted[y:y+512,x:x+512]+=a*win;votes[y:y+512,x:x+512]+=win
    assert np.all(votes[:h,:w]>0)
    return np.rint(weighted[:h,:w]/votes[:h,:w]).clip(0,255).astype('uint8')
def mb(t):return (time.perf_counter()-t)*1000.
class Pipeline:
    def __init__(self,seed,bs=4,threads=4):
        torch.set_num_threads(1);cv2.setNumThreads(0)
        self.seed=seed;self.bs=bs
        self.net,blob=checkpoint('segformer',seed)
        self.model=restore_model('real')
        self.graph,self.budget=load_heads(seed,device='cpu')
        self.direct=load_direct(seed,device='cpu')
        self.thr=blob['thr'];self.params=read_json(search_file())
        self.pool=ThreadPoolExecutor(threads)
    @torch.inference_mode()
    def segment(self,x,sr=False):
        probs=[];feat=[]
        for i in range(0,len(x),self.bs):
            t=torch.as_tensor(x[i:i+self.bs],device='cuda')
            if sr:t=restore_rgb(self.model,'real',t)
            p,f=encode(self.net,t)
            probs.append(p.cpu().numpy());feat.append(f.half().cpu().float().numpy())
        return np.concatenate(probs),np.concatenate(feat)
    def preprocess(self,x):
        return np.stack(list(self.pool.map(up,x)))
    @torch.inference_mode()
    def select(self,lr,p0,f0,n,selector='budget'):
        if selector=='random':return np.random.default_rng(self.seed).permutation(len(lr))[:n],None
        if selector in ('global_entropy','local_entropy','low_confidence'):
            from operations import entropy
            def score(p):
                p=p.astype(np.float32)/255.
                if selector=='low_confidence':return (1-np.maximum(p,1-p)).mean()
                h=entropy(p)
                if selector=='global_entropy':return h.mean()
                return np.sort(h.reshape(8,64,8,64).mean((1,3)).ravel())[-4:].mean()
            priority=np.array(list(self.pool.map(score,p0)))
            return np.argsort(-priority,kind='stable')[:n],priority
        args=list(self.pool.map(lambda i:budget_inputs(lr[i],p0[i],f0[i],self.thr),range(len(lr))))
        pre,raw=[torch.from_numpy(np.stack(t)) for t in zip(*args)]
        if selector=='budget':
            decision=self.budget(pre,raw);priority=deployed_rank(decision).numpy()
        elif selector=='direct_gain':priority=(.03*self.direct(pre,raw)[:,0]).numpy()
        else:raise ValueError(selector)
        return np.argsort(-priority,kind='stable')[:n],priority
    @torch.inference_mode()
    def edit(self,lr,p0,f0,p1,f1,idx):
        def region(k):
            i=idx[k]
            g,ops,a,b=make_graph(p0[i],p1[k],f0[i],f1[k],lr[i],self.thr)
            g.update(pre=np.zeros((10,32,32),np.float32),global_x=np.zeros(20,np.float32))
            return g,ops,a,b
        bundle=list(self.pool.map(region,range(len(idx))))
        gs,ops,a,b=zip(*bundle)
        d=to_inputs(gs);bits,score=choose(self.graph,d,self.params)
        merged=p0.copy()
        for k,i in enumerate(idx):
            y=apply(a[k],ops[k],bits[k].item())
            merged[i]=np.where(y!=a[k],p1[k],p0[i])
        return merged,bits.numpy()
    @torch.inference_mode()
    def infer(self,lr,quota=1.,selector='budget',return_base=False):
        """L x 128 x 128 x 3 LR. Budget is rounded to nearest whole tile, half-up."""
        assert 0<=quota<=1. and len(lr)
        total=time.perf_counter()
        n=int(math.floor(quota*len(lr)+.5))
        t=time.perf_counter();full=self.preprocess(lr);preprocess=mb(t)
        t=time.perf_counter();p0,f0=self.segment(full);base=mb(t)
        idx=np.zeros(0,np.int64);bits=np.zeros(0,np.int64);decision=restored=interaction=0.
        merged=p0
        if n:
            t=time.perf_counter()
            if n==len(lr):idx=np.arange(n)
            else:idx,_=self.select(lr,p0,f0,n,selector)
            decision=mb(t)
            t=time.perf_counter();p1,f1=self.segment(lr[idx],True);restored=mb(t)
            t=time.perf_counter();merged,bits=self.edit(lr,p0,f0,p1,f1,idx);interaction=mb(t)
        elapsed=mb(total)
        stats=dict(tiles=len(lr),restored_tiles=len(idx),quota=quota,selector=selector,restored_pixels=int(len(idx)*512**2),
                   preprocess_ms=preprocess,base_ms=base,decision_ms=decision,sr_and_segment_ms=restored,
                   graph_ms=interaction,total_ms=elapsed,fps=1000*len(lr)/elapsed,selected_ops=sum(int(v).bit_count() for v in bits))
        assert len(idx)==n
        return merged,stats,(p0 if return_base else None),idx,bits
    def whole(self,lr,shape,quota):
        t=time.perf_counter()
        parts,locations=tiles(lr)
        values,stats,p0,idx,bits=self.infer(parts,quota,return_base=True)
        out=stitch(values,locations,shape)
        before_threshold=mb(t)
        mask=out>=self.thr
        elapsed=mb(t)
        stats.update(whole_ms=elapsed,whole_fps=1000/elapsed,stitch_and_tile_ms=before_threshold-stats['total_ms'],
                     threshold_ms=elapsed-before_threshold,foreground=int(mask.sum()))
        return out,stats,stitch(p0,locations,shape),locations,idx,bits
    def close(self):
        self.pool.shutdown()
def demo():
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('input',help='Native low-resolution RGB photograph')
    p.add_argument('output',help='4x-resolution binary PNG')
    p.add_argument('--quota',type=float,default=.5);p.add_argument('--seed',type=int,default=42)
    a=p.parse_args();torch_setup(a.seed,.33)
    x=cv2.cvtColor(cv2.imread(a.input),cv2.COLOR_BGR2RGB)
    model=Pipeline(a.seed)
    prob,stats,*_=model.whole(x,(x.shape[0]*4,x.shape[1]*4),a.quota)
    assert cv2.imwrite(a.output,255*(prob>=model.thr).astype('uint8'))
    print(json.dumps(stats));model.close()
if __name__=='__main__':demo()
