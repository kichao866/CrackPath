"""Unlabelled-image inference with one of the six downstream model designs.
python code/cross_infer.py photo.jpg result --arm held --variant isolated_graph --budget 50
The image segmenter is fixed across designs. No training-fold network is used at deployment.
Ranking uses tiles in the current cohort. A 50 percent per-image quota need not reproduce
a dataset-wide 50 percent quota.
"""
from pathlib import Path
CALLER=Path.cwd()
from common import *
from cross_lock import ARMS,MODES_X,head
from cross_eval import rank_heads
from refit_infer import Refitted,Engine,process,digest_file,checkpoint,ThreadPoolExecutor,restore,PROTOCOL
from restore import restore_model
from policy import choose,to_inputs
from examples import inputs_from_arrays
from operations import apply
import argparse,tempfile,torch,cv2
VARIANTS=[m+'_'+kind for m in MODES_X for kind in ('graph','independent')]
class Cross(Engine):
    def __init__(self,seed,arm,variant,device='cuda',bs=8,workers=3,*,trial=False):
        assert seed in SEEDS and arm in ARMS and variant in VARIANTS and PROTOCOL==2
        assert bs in (1,2,4,8) and workers>0
        self.seed=seed;self.bs=bs;self.device=device;self.variant=variant;self.arm=arm
        self.mode,self.style=variant.split('_')
        self.actions=[];self.sequence=0;self.lut=None;self.post=None
        torch.set_num_threads(1 if device=='cuda' else min(4,workers));cv2.setNumThreads(0)
        self.net,blob=checkpoint('segformer',seed,device=device)
        self.thr=int(blob['thr'])
        self.model=restore_model('real',device)
        release=read_json('runs/crackpath2/release.json')
        self.params=release['search'];self.weights=release['gate']['weights']
        path=Path('tmp/cross_fit')/str(seed)/arm/self.mode if trial else head(seed,arm,self.mode)
        self.graph,self.budget=restore(seed,arm,self.mode,path)
        self.sources=[f'runs/segformer/{seed}/best.pt','weights/realesr-general-x4v3.pth',
                      'runs/crackpath2/release.json',str(path/'joint.pt')]
        self.pool=ThreadPoolExecutor(workers)
        self.events=[]
        self.hook=self.model.register_forward_hook(lambda _m,x,y:self.events.append(len(x[0])))
    def select(self,lr,p0,f0,n,selector='budget'):
        if selector!='budget':return super().select(lr,p0,f0,n,selector)
        def value(i):
            return rank_heads(p0[i],f0[i],lr[i],self.thr,{'head':self.budget},self.weights)['head']
        priority=np.array(list(self.pool.map(value,range(len(lr)))))
        return np.argsort(-priority,kind='stable')[:n],priority
    def edit(self,lr,p0,f0,p1,f1,idx):
        @torch.inference_mode()
        def predict(k):
            i=idx[k]
            g,ops,a,b=inputs_from_arrays(p0[i],p1[k],f0[i],f1[k],lr[i],self.thr)
            style='multi' if self.style=='graph' else self.style
            flag=int(choose(self.graph,to_inputs([g]),self.params,style=style)[0].item())
            mask=apply(a,ops,flag)
            out=np.where(mask!=a,p1[k],p0[i])
            assert np.array_equal(out>=self.thr,mask)
            record=dict(cohort=self.sequence,tile_in_cohort=int(i),method=self.variant,choice=self.style,local_bits=flag,
                        added=int((mask>a).sum()),removed=int((mask<a).sum()))
            return out,flag,record
        result=p0.copy();flags=[]
        for i,(v,bit,row) in zip(idx,self.pool.map(predict,range(len(idx))),strict=True):
            result[i]=v;flags.append(bit);self.actions.append(row)
        return result,np.asarray(flags,dtype='int64')
    export=Refitted.export
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('input',type=Path);p.add_argument('output',type=Path,help='New directory for scores, masks, and decisions')
    p.add_argument('--budget',type=int,default=50,choices=range(0,101),metavar='0..100')
    p.add_argument('--grid',choices=['native','x4','simulate'],default='native')
    p.add_argument('--seed',type=int,default=42,choices=SEEDS)
    p.add_argument('--selector',default='budget',choices=['budget','random','local_entropy','global_entropy','low_confidence'])
    p.add_argument('--arm',default='held',choices=ARMS)
    p.add_argument('--variant',choices=VARIANTS,default='isolated_graph')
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
    engine=Cross(a.seed,a.arm,a.variant,device,a.batch,a.workers)
    try:
        with tempfile.TemporaryDirectory(dir=target.parent,prefix='crackpath_tmp_') as t:
            tmp=Path(t)/'outputs'
            info=process(engine,img,a.grid,a.budget,a.selector,a.cohort,tmp)
            engine.export(tmp)
            info.update(arm=a.arm,ranker=engine.mode,precision='BF16 segmentation' if device=='cuda' else 'FP32',
                        experiment='exploratory',tile_bits='Bit positions identify signed region edits within a tile.',
                        input_hash=digest_file(src),models={f:digest_file(f) for f in engine.sources},
                        output_hashes={f.name:digest_file(f) for f in sorted(tmp.iterdir())})
            write_json(tmp/'summary.json',info)
            if target.exists():raise FileExistsError(target)
            tmp.rename(target)
            print(json.dumps(info,ensure_ascii=False))
    finally:engine.close()
if __name__=='__main__':main()
