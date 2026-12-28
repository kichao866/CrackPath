"""Apply a paired restoration model trained with a fixed objective on an arbitrary unlabelled photograph.
    python code/integral_infer.py frame.jpg trial --arm transition --grid native --variant transfer --budget 50
    python code/integral_infer.py small.png trial2 --arm centre --variant fp --grid x4
Uses the primary budget model only for partial quotas, which are extrapolations for this study.
The stored sr and fp operating scores use a two-part monotone alignment for stitching to the
unrestored branch. At tile level the original sr or source-FP threshold is preserved exactly.
"""
from pathlib import Path
CALLER=Path.cwd()
from common import *
from refit_infer import Refitted,Engine,process,digest_file,checkpoint,ThreadPoolExecutor
from journal_fit import model
from integral_lock import trained,ARMS,PLAN
from branch_data import transfer_lut
from policy import choose,to_inputs
from operations import apply
from examples import inputs_from_arrays
from learn import load_heads,replay_enabled
from protocol import PROTOCOL
import cv2,torch,tempfile,argparse
METHODS=PLAN['methods']
class Integrated(Refitted):
    def __init__(self,seed,arm,variant,device='cuda',bs=8,workers=3):
        assert seed in SEEDS and arm in ARMS and variant in METHODS and PROTOCOL==2
        assert bs in (1,2,4,8) and workers>0
        self.seed=seed;self.bs=bs;self.device=device;self.variant=variant;self.arm=arm
        self.actions=[];self.sequence=0
        torch.set_num_threads(1 if device=='cuda' else min(4,workers));cv2.setNumThreads(0)
        self.net,cfg=checkpoint('segformer',seed,device=device)
        self.post,self.model,_=model('joint',seed,device=device,trained=False)
        weights=trained(seed,arm)/'best.pt'
        data=torch.load(weights,map_location='cpu',weights_only=True)
        assert data['arm']==('joint' if arm=='pixel' else arm) and data['seed']==seed
        for key,net in [('seg.',self.post),('sr.',self.model)]:
            net.load_state_dict({k[len(key):]:v for k,v in data['model'].items() if k.startswith(key)},strict=True)
            net.requires_grad_(False).eval()
        self.thr=int(cfg['thr'])
        self.cut=int(data['fp_cut' if variant=='fp' else 'thr'])
        if self.cut in (1,255):
            self.lut=np.where(np.arange(256)<self.cut,0,255).astype('uint8')
        else:self.lut=transfer_lut(self.thr,self.cut)
        self.params=read_json('runs/crackpath2/release.json')['search']
        self.graph,self.budget=load_heads(seed)
        self.sources=[f'runs/segformer/{seed}/best.pt',str(weights),'weights/realesr-general-x4v3.pth',
                 'runs/crackpath2/release.json',f'runs/crackpath2/{seed}/full/joint.pt']
        if replay_enabled():self.sources.extend(['runs/crackpath2/replay_choice.json',f'runs/crackpath2/{seed}/full/replay/budget.pt'])
        self.pool=ThreadPoolExecutor(workers)
        self.events=[]
        self.hook=self.model.register_forward_hook(lambda _m,x,y:self.events.append(len(x[0])))
    def select(self,*args,**kwargs):
        return Engine.select(self,*args,**kwargs)
    def edit(self,lr,p0,f0,p1,f1,idx):
        @torch.inference_mode()
        def predict(k):
            i=idx[k]
            a=np.uint8(p0[i]>=self.thr);b=np.uint8(p1[k]>=self.thr)
            name=self.variant;flag=0
            if name in ('sr','fp'):
                mask=b;out=p1[k]
            elif name=='union':
                mask=a|b;out=np.maximum(p0[i],p1[k])
            else:
                assert name=='transfer'
                g,ops,u,v=inputs_from_arrays(p0[i],p1[k],f0[i],f1[k],lr[i],self.thr)
                assert np.array_equal(u,a) and np.array_equal(v,b)
                flag=int(choose(self.graph,to_inputs([g]),self.params)[0].item())
                mask=apply(a,ops,flag)
                out=np.where(mask!=a,p1[k],p0[i])
            assert np.array_equal(out>=self.thr,mask)
            row=dict(cohort=self.sequence,tile_in_cohort=int(i),method=name,choice=name,local_bits=flag,
                     added=int((mask>a).sum()),removed=int((mask<a).sum()))
            return out,flag,row
        result=p0.copy();flags=[]
        for i,(v,bit,row) in zip(idx,self.pool.map(predict,range(len(idx))),strict=True):
            result[i]=v;flags.append(bit);self.actions.append(row)
        return result,np.asarray(flags,dtype='int64')
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('input',type=Path);p.add_argument('output',type=Path,help='New directory for scores, masks, and decisions')
    p.add_argument('--budget',type=int,default=100,choices=range(0,101),metavar='0..100')
    p.add_argument('--grid',choices=['native','x4','simulate'],default='native')
    p.add_argument('--seed',type=int,default=42,choices=SEEDS)
    p.add_argument('--selector',default='budget',choices=['budget','random','local_entropy','global_entropy','low_confidence'])
    p.add_argument('--arm',default='nearest',choices=ARMS)
    p.add_argument('--variant',choices=METHODS,default='sr')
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
    engine=Integrated(a.seed,a.arm,a.variant,device,a.batch,a.workers)
    try:
        with tempfile.TemporaryDirectory(dir=target.parent,prefix='crackpath_tmp_') as t:
            tmp=Path(t)/'outputs'
            info=process(engine,img,a.grid,a.budget,a.selector,a.cohort,tmp)
            engine.export(tmp)
            info.update(arm=a.arm,ranker='frozen primary',post_threshold=engine.cut,precision='BF16 segmentation' if device=='cuda' else 'FP32',
                        experiment='exploratory',tile_bits='Local graph for transfer only, zero for fixed rules. Scores aligned to the original branch split.',
                        input_hash=digest_file(src),models={f:digest_file(f) for f in engine.sources},
                        output_hashes={f.name:digest_file(f) for f in sorted(tmp.iterdir())})
            write_json(tmp/'summary.json',info)
            if target.exists():raise FileExistsError(target)
            tmp.rename(target)
            print(json.dumps(info,ensure_ascii=False))
    finally:engine.close()
if __name__=='__main__':main()
