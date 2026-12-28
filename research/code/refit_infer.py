"""Exploratory refit for an arbitrary RGB frame. Uses no ground truth, cache or dataset index.
Examples from the unpacked root (each destination must be new):
  python code/refit_infer.py LR.png selected --grid x4 --arm joint --variant endpoint_gate --budget 50
  python code/refit_infer.py photo.jpg out --grid native --arm fixed --variant isolated --device cpu
The three half-quota offline controls used dataset-wide ordering. This CLI ranks windows within
one frame and cohort. It never runs the restorer on a skipped tile.
"""
from pathlib import Path
CALLER=Path.cwd()
from common import *
from infer import Engine,process,digest_file,checkpoint,ThreadPoolExecutor
from journal_fit import model,forward
from refit_lock import ready,net
from branch_data import transfer_lut
from refit_fit import restore
from refit_actions import decision,rank,choose,apply,forest,forest_read,commit,inputs_from_arrays,ACTIONS,OUTPUTS
from policy import to_inputs
from protocol import PROTOCOL
from learn import load_heads
import torch,cv2,csv,tempfile,argparse
REFITTED=['isolated','transfer',*ACTIONS[0:4],*ACTIONS[5:],*OUTPUTS]
class Refitted(Engine):
    def __init__(self,seed,arm,variant,device='cuda',bs=8,workers=3):
        assert seed in SEEDS and arm in ('joint','fixed') and variant in REFITTED and PROTOCOL==2
        assert bs in (1,2,4,8) and workers>0
        self.seed=seed;self.bs=bs;self.device=device;self.variant=variant;self.arm=arm
        self.mode='isolated' if variant=='isolated' else 'context'
        self.actions=[]
        torch.set_num_threads(1 if device=='cuda' else min(4,workers));cv2.setNumThreads(0)
        self.net,cfg=checkpoint('segformer',seed,device=device)
        self.post,self.model,meta=model(arm,seed,device=device,trained=True)
        self.post.eval();self.model.eval()
        self.thr=int(cfg['thr'])
        self.lut=transfer_lut(self.thr,meta['thr'])
        self.params=read_json('runs/crackpath2/release.json')['search']
        self.graph,self.budget=restore(seed,arm,self.mode)
        self.sources=[f'runs/segformer/{seed}/best.pt',f'runs/journal/{arm}/{seed}/best.pt','weights/realesr-general-x4v3.pth',
                      'runs/crackpath2/release.json',str(net(seed,arm,self.mode)/'joint.pt')]
        if variant=='transfer':
            self.graph=load_heads(seed,replay=False)[0]
            self.sources.append(f'runs/crackpath2/{seed}/full/joint.pt')
        if variant in OUTPUTS:
            path=ready(seed,arm)/'forest.npz'
            self.sources.append(str(path))
            self.trees=forest_read(path)
        self.pool=ThreadPoolExecutor(workers)
        self.events=[]
        self.hook=self.model.register_forward_hook(lambda _m,x,y:self.events.append(len(x[0])))
    @torch.inference_mode()
    def segment(self,x,sr=False):
        if not sr:return super().segment(x,False)
        q=[];f=[];limit=min(4,self.bs)
        for i in range(0,len(x),limit):
            a=torch.as_tensor(x[i:i+limit],device=self.device)
            (z,h),_,_=forward(self.post,self.model,a,features=True)
            prob=(z[:,0].sigmoid()*255).round().byte().cpu().numpy()
            q.append(self.lut[prob]);f.append(h.half().cpu().float().numpy())
        return np.concatenate(q),np.concatenate(f)
    def select(self,lr,p0,f0,n,selector='budget'):
        if selector!='budget':return super().select(lr,p0,f0,n,selector)
        priority=np.array(list(self.pool.map(lambda j:rank(self.budget,p0[j],f0[j],lr[j],self.thr),range(len(lr)))))
        return np.argsort(-priority,kind='stable')[:n],priority
    def edit(self,lr,p0,f0,p1,f1,idx):
        @torch.inference_mode()
        def predict(k):
            i=idx[k]
            a=(p0[i]>=self.thr).astype(np.uint8)
            b=(p1[k]>=self.thr).astype(np.uint8)
            name=self.variant;pick=name;flag=0
            if name in ('union','intersection','post'):
                mask={'union':a|b,'intersection':a&b,'post':b}[name]
            else:
                g,ops,u,v=inputs_from_arrays(p0[i],p1[k],f0[i],f1[k],lr[i],self.thr)
                assert np.array_equal(u,a) and np.array_equal(v,b)
                if name in ('isolated','transfer'):
                    flag=int(choose(self.graph,to_inputs([g]),self.params)[0].item())
                    mask=apply(a,ops,flag)
                else:
                    masks,x,r,_=decision(g,ops,a,b,p0[i],p1[k],self.graph,self.params)
                    if name in OUTPUTS:
                        commit(masks,r,forest(self.trees,x))
                        pick=ACTIONS[r['decision_'+name]]
                    mask=masks[name];flag=r['bits_context']
            out=np.where(mask!=a,p1[k],p0[i])
            assert np.array_equal(out>=self.thr,mask)
            record=dict(cohort=self.sequence,tile_in_cohort=int(i),method=name,choice=pick,local_bits=int(flag),
                        added=int((mask>a).sum()),removed=int((mask<a).sum()))
            return out,int(flag),record
        result=p0.copy();flags=[]
        for i,(v,bit,row) in zip(idx,self.pool.map(predict,range(len(idx))),strict=True):
            result[i]=v;flags.append(bit);self.actions.append(row)
        return result,np.asarray(flags,dtype='int64')
    def export(self,dest):
        with (dest/'actions.csv').open('w',newline='',encoding='utf8') as stream:
            w=csv.DictWriter(stream,fieldnames='cohort tile_in_cohort method choice local_bits added removed'.split())
            w.writeheader();w.writerows(self.actions)
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('input',type=Path);p.add_argument('output',type=Path,help='New directory for scores, masks, and decisions')
    p.add_argument('--budget',type=int,default=50,choices=range(0,101),metavar='0..100')
    p.add_argument('--grid',choices=['native','x4','simulate'],default='native')
    p.add_argument('--seed',type=int,default=42,choices=SEEDS)
    p.add_argument('--selector',default='budget',choices=['budget','random','local_entropy','global_entropy','low_confidence'])
    p.add_argument('--arm',default='joint',choices=['fixed','joint'])
    p.add_argument('--variant',choices=REFITTED,default='context')
    p.add_argument('--device',choices=['cpu','cuda','auto'],default='auto')
    p.add_argument('--batch',type=int,default=8,choices=[1,2,4,8])
    p.add_argument('--cohort',type=int,default=32,help='windows per decision group, 0 ranks the full image')
    p.add_argument('--workers',type=int,default=4)
    a=p.parse_args()
    if a.cohort<0 or a.workers<1:p.error('cohort must be nonnegative and workers positive')
    src=(CALLER/a.input).resolve();target=(CALLER/a.output).resolve()
    if target.exists():raise FileExistsError('Use a new output directory')
    if not src.is_file():raise FileNotFoundError(src)
    device='cuda' if a.device=='auto' and torch.cuda.is_available() else 'cpu' if a.device=='auto' else a.device
    if device=='cuda':torch_setup(a.seed,.24)
    img=cv2.imdecode(np.fromfile(src,np.uint8),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
    if img is None:raise ValueError('Invalid image')
    img=cv2.cvtColor(img,cv2.COLOR_BGR2RGB)
    target.parent.mkdir(exist_ok=True,parents=True)
    required=img.shape[0]*img.shape[1]*(16 if a.grid=='x4' else 1)*6+2**20
    if shutil.disk_usage(target.parent).free<required:raise OSError('Insufficient space for all outputs')
    engine=Refitted(a.seed,a.arm,a.variant,device,a.batch,a.workers)
    try:
        with tempfile.TemporaryDirectory(dir=target.parent,prefix='crackpath_tmp_') as t:
            tmp=Path(t)/'outputs'
            info=process(engine,img,a.grid,a.budget,a.selector,a.cohort,tmp)
            engine.export(tmp)
            info.update(arm=a.arm,ranker=engine.mode,precision='BF16 segmentation' if device=='cuda' else 'FP32',
                        experiment='exploratory',tile_bits='Local graph before any fallback. actions.csv shows the actual selection.',
                        input_hash=digest_file(src),models={f:digest_file(f) for f in engine.sources},
                        output_hashes={f.name:digest_file(f) for f in sorted(tmp.iterdir())})
            write_json(tmp/'summary.json',info)
            if target.exists():raise FileExistsError(target)
            tmp.rename(target)
            print(json.dumps(info,ensure_ascii=False))
    finally:engine.close()
if __name__=='__main__':main()
