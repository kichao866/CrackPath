"""Full-resolution inference for new photos, with exact restoration accounting.
Paths are interpreted relative to the shell's original directory. No test labels or data index are loaded.
Examples:
    python code/infer.py photo.jpg prediction --budget 50 --grid native
    python code/infer.py lr.png result_x4 --budget 100 --grid x4 --batch 8
"""
from pathlib import Path
CALLER=Path.cwd()
from common import *
from deployment import Pipeline,offsets
from operations import budget_inputs,make_graph,apply
from networks import checkpoint
from paired import encode,restore_model,restore_rgb
from learn import load_heads,load_direct
from policy import deployed_rank,choose,to_inputs
from protocol import search_file
from support_rules import pre_only,eligible,extension,infer_ranks
from concurrent.futures import ThreadPoolExecutor
import torch,cv2,sys,argparse,csv,tempfile
BRANCHES=['shared_standard','shared_guard','specialized_standard','specialized_guard','transfer_only']
GUARDS={'guard_expand':'guard','fixed_expand':'fixed','guard_forest':'forest','guard_drop':'drop','guard_base':'guard','fixed_base':'fixed'}
REGIONAL=['independent','pair','separate','no_I','no_state','no_graph','matched','plain']
VARIANTS=['primary','expanded','native_pair','native_expanded','multi_pair','multi_expanded',*BRANCHES,*GUARDS,'primary_union','native_union','multi_union','multi_rule','complement','complement_union',*REGIONAL]
RANKS=['budget','direct_gain','random','local_entropy','global_entropy','low_confidence','regressed','adjusted']
def digest_file(path):
    with open(path,'rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()
def ticks(n,percent):return (n*percent+50)//100
def blocked(y,x):
    return [(r,c) for r in offsets(max(128,y),128,112) for c in offsets(max(128,x),128,112)]
class Engine(Pipeline):
    def __init__(self,seed=42,bs=8,variant='primary',device='cuda',workers=4):
        assert variant in VARIANTS and seed in SEEDS and bs>=1
        torch.set_num_threads(1 if device=='cuda' else min(4,workers));cv2.setNumThreads(0)
        self.seed=seed;self.bs=bs;self.variant=variant;self.device=device
        self.params=read_json(search_file())
        self.rule=read_json('runs/support/selected.json')['selected'] if 'expanded' in variant or variant in GUARDS or variant=='multi_rule' else None
        self.trees=None;self.lut=None;self.post=None
        self.model=restore_model('real',device)
        if variant in ('primary','expanded','primary_union','complement','complement_union') or variant in BRANCHES or variant in GUARDS or variant in REGIONAL:
            self.net,blob=checkpoint('segformer',seed,device=device)
            self.graph,self.budget=load_heads(seed)
            self.direct=load_direct(seed)
            self.sources=[f'runs/segformer/{seed}/best.pt',f'runs/crackpath2/{seed}/full/joint.pt',
                          f'runs/crackpath2/{seed}/full/direct.pt']
            if variant in ('complement','complement_union'):
                from complement_pairs import load,selected,folder,dest
                from branch_data import transfer_lut
                arm=selected()
                root=folder(arm,seed)
                self.post,b=checkpoint('segformer',seed,run=root,device=device)
                self.post.to(memory_format=torch.channels_last)
                self.lut=transfer_lut(blob['thr'],b['thr'])
                self.graph,self.budget,self.direct=load(seed)
                self.sources=[self.sources[0],str(root/'best.pt'),'runs/complement/choice.json','runs/complement/seal.json']
                self.sources.extend(str(dest(arm,seed)/k) for k in ['joint.pt','direct.pt'])
            if variant in REGIONAL[2:]:
                key,phase=('full','graph') if variant=='separate' else (variant,'joint')
                self.graph,self.budget=load_heads(seed,key,phase,replay=False)
                self.sources[1]=f'runs/crackpath2/{seed}/{key}/{phase}.pt'
                if variant=='separate':self.sources.append(f'runs/crackpath2/{seed}/full/budget.pt')
            if variant in BRANCHES:
                from branch_fit import load_final
                from branch_data import transfer_lut
                if variant!='transfer_only':
                    self.graph,self.budget=load_final(seed,variant)
                    self.sources[1]=f'runs/branchstudy/{seed}/{variant}/joint.pt'
                if variant.startswith('specialized') or variant=='transfer_only':
                    root=Path('runs/finetune')/str(seed)
                    self.post,b=checkpoint('segformer',seed,run=root,device=device)
                    self.post.to(memory_format=torch.channels_last)
                    self.lut=transfer_lut(blob['thr'],b['thr'])
                    self.sources.append(str(root/'best.pt'))
        else:
            from multi_graph import data_folder,load,folder,transfer_lut
            ex=variant.split('_')[0]
            if not (data_folder(ex,seed)/'done.json').exists():raise FileNotFoundError('Paired specialists are unavailable')
            self.net,blob=checkpoint('segformer',seed,run=folder(ex+'_bi',seed),device=device)
            self.post,b=checkpoint('segformer',seed,run=folder(ex+'_sr',seed),device=device)
            self.net.to(memory_format=torch.channels_last);self.post.to(memory_format=torch.channels_last)
            self.lut=transfer_lut(blob['thr'],b['thr'])
            self.graph,self.budget,self.direct=load(ex,seed)
            self.sources=[str(folder(ex+'_'+mode,seed)/'best.pt') for mode in ['bi','sr']]
            self.sources+=[str(data_folder(ex,seed)/name) for name in ['joint.pt','direct.pt']]
        self.sources+=['weights/realesr-general-x4v3.pth',str(search_file()),'runs/crackpath2/gate.json']
        if self.rule:self.sources.append('runs/support/selected.json')
        if variant in GUARDS:
            from _guard import apply as apply_guard
            self.protect=apply_guard
            self.sources+=['runs/guard/seal.json','code/guard.cpp']
        self.thr=int(blob['thr'])
        self.pool=ThreadPoolExecutor(workers)
        self.events=[]
        self.hook=self.model.register_forward_hook(lambda _m,x,y:self.events.append(len(x[0])))
        self.sequence=0
    def close(self):
        self.hook.remove()
        self.pool.shutdown(wait=True)
    @torch.inference_mode()
    def segment(self,x,sr=False):
        probs=[];features=[]
        net=self.post if self.post is not None and sr else self.net
        for i in range(0,len(x),self.bs):
            t=torch.as_tensor(np.ascontiguousarray(x[i:i+self.bs]),device=self.device)
            if sr:t=restore_rgb(self.model,'real',t)
            if self.device=='cuda':p,f=encode(net,t)
            else:
                z,f=net(input_tensor(t),features=True)
                p=(z[:,0].sigmoid()*255).round().byte()
            p=p.cpu().numpy()
            if sr and self.lut is not None:p=self.lut[p]
            probs.append(p)
            features.append(f.half().cpu().float().numpy())
        return np.concatenate(probs),np.concatenate(features)
    @torch.inference_mode()
    def select(self,lr,p0,f0,n,selector='budget'):
        if selector=='random':
            gen=np.random.default_rng(self.seed+self.sequence)
            return gen.permutation(len(lr))[:n],None
        if selector not in ('regressed','adjusted'):return super().select(lr,p0,f0,n,selector)
        if self.variant not in ['primary','expanded']:raise ValueError('The auxiliary trees were fit only on primary pairs.')
        if self.trees is None:
            tree=f'runs/support/{self.seed}/trees.npz'
            with np.load(tree) as m:self.trees=dict(m)
            self.sources.append(tree)
        z=np.stack(list(self.pool.map(lambda i:pre_only(p0[i],f0[i],lr[i],self.thr)[0],range(len(lr)))))
        inp=list(self.pool.map(lambda i:budget_inputs(lr[i],p0[i],f0[i],self.thr),range(len(lr))))
        ranks=self.budget(*(torch.from_numpy(np.stack(v)) for v in zip(*inp)))
        estimate=infer_ranks(self.trees,z,ranks[:,5].numpy())
        score=estimate['expanded' if self.rule else 'crackpath'][selector]
        return np.argsort(-score,kind='stable')[:n],score
    @torch.inference_mode()
    def edit(self,lr,p0,f0,p1,f1,idx):
        if self.variant in ['independent','pair']:
            # Identical proposals and weights. Only the additive vs pairwise score changes.
            def region(j):
                i=idx[j]
                g,ops,a,_=make_graph(p0[i],p1[j],f0[i],f1[j],lr[i],self.thr)
                g.update(pre=np.zeros((10,32,32),np.float32),global_x=np.zeros(20,np.float32))
                return g,ops,a
            graphs,ops,a=zip(*self.pool.map(region,range(len(idx))))
            flags,_=choose(self.graph,to_inputs(graphs),self.params,style=self.variant)
            result=p0.copy()
            for j,i in enumerate(idx):
                selected=apply(a[j],ops[j],int(flags[j]))
                result[i]=np.where(selected!=a[j],p1[j],p0[i])
            return result,flags.numpy()
        if self.variant.endswith('_union'):
            result=p0.copy()
            result[idx]=np.maximum(p0[idx],p1)
            for j,i in enumerate(idx):
                self.extra[int(i)]=int(((p0[i]<self.thr)&(p1[j]>=self.thr)).sum())
            return result,np.zeros(len(idx),dtype=np.int64)
        if self.variant in ('guard_base','fixed_base','multi_rule'):
            result=p0.copy()
            bits=np.zeros(len(idx),dtype=np.int64)
        else:
            result,bits=super().edit(lr,p0,f0,p1,f1,idx)
        if self.rule:
            for j,i in enumerate(idx):
                _,width,area=pre_only(p0[i],f0[i],lr[i],self.thr)
                if eligible(width,area,self.rule):
                    extend=extension(p0[i],p1[j],self.thr,self.rule['alpha']).astype(bool)
                    if self.variant in GUARDS:
                        src=(result[i]>=self.thr).astype('uint8')
                        target=self.protect(src,src|extend,p0[i],p1[j],GUARDS[self.variant])
                        extend&=target>0
                    self.extra[int(i)]=int((extend&(result[i]<self.thr)).sum())
                    result[i,extend]=p1[j,extend]
        return result,bits
    def cohort(self,lr,count,selector,sequence):
        self.sequence=sequence
        self.events.clear();self.extra={}
        post,t,base,idx,bits=self.infer(lr,count/len(lr),selector=selector,return_base=True)
        assert sum(self.events)==len(idx)==count==t['restored_tiles']
        chosen=dict(zip(map(int,idx),map(int,bits)))
        assert len(chosen)==len(idx)
        off=np.ones(len(lr),bool);off[idx]=False
        assert np.array_equal(base[off],post[off])
        t.update(observed_sr_calls=len(self.events),observed_sr_images=sum(self.events))
        return base,post,chosen,t
def save_png(p,v):
    assert v.dtype==np.uint8
    ok,buf=cv2.imencode('.png',v,[cv2.IMWRITE_PNG_COMPRESSION,4]);assert ok
    p.write_bytes(buf.tobytes())
def process(engine,img,grid,budget,selector,group,dest):
    """Tile LR inputs by bounded cohorts. The last cohort gets the exact remaining quota."""
    assert img.ndim==3 and img.shape[2]==3 and img.dtype==np.uint8 and 0<=budget<=100
    if engine.device=='cuda':
        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
    start=time.perf_counter()
    h,w=img.shape[:2]
    assert grid in ['native','simulate','x4']
    a=degrade(img,'new_photo') if grid=='simulate' else img
    scale=1 if grid=='native' else 4
    shape=(h,w) if grid in ['native','simulate'] else (4*h,4*w)
    a=cv2.copyMakeBorder(a,0,max(0,128-len(a)),0,max(0,128-a.shape[1]),cv2.BORDER_REFLECT_101)
    coords=blocked(*a.shape[:2]);count=len(coords)
    group=group or count
    shape_pad=(a.shape[0]*scale,a.shape[1]*scale)
    base=np.zeros(shape_pad,np.float32);post=np.zeros_like(base);votes=np.zeros_like(base)
    size=128*scale
    tri=np.clip((1-np.abs(np.linspace(-1,1,size,dtype=np.float32)))*8.,.05,1.)
    weight=np.outer(tri,tri)
    records=[];batches=[];total=0
    for start_i in range(0,count,group):
        block=coords[start_i:start_i+group]
        q=ticks(start_i+len(block),budget)-ticks(start_i,budget)
        arr=np.stack([a[y:y+128,x:x+128] for y,x in block])
        pre,res,flags,stats=engine.cohort(arr,q,selector,start_i//group)
        batches.append(dict(cohort=start_i//group,**stats));total+=len(flags)
        for j,(y,x) in enumerate(block):
            at=np.s_[scale*y:scale*y+size,scale*x:scale*x+size]
            u,v=pre[j],res[j]
            area=int((u>=engine.thr).sum());after=int((v>=engine.thr).sum())
            records.append((start_i+j,start_i//group,y,x,int(j in flags),flags.get(j,0),area,after,engine.extra.get(j,0)))
            if scale==1:
                u,v=(cv2.resize(z,(128,128),interpolation=cv2.INTER_AREA) for z in (u,v))
            base[at]+=weight*u;post[at]+=weight*v;votes[at]+=weight
    assert total==ticks(count,budget) and total==sum(v['observed_sr_images'] for v in batches)
    assert votes.min()>0
    def finish(a):
        np.divide(a,votes,out=a)
        h,w=shape
        return np.rint(a[:h,:w]).clip(0,255).astype('uint8')
    b=finish(base);p=finish(post)
    del base,post,votes
    bm=b>=engine.thr;pm=p>=engine.thr
    elapsed=time.perf_counter()-start
    if budget==0:assert np.array_equal(b,p)
    dest=Path(dest);dest.mkdir(parents=True,exist_ok=True)
    for name,v in [('base_score',b),('score',p),('base_mask',bm.astype('uint8')*255),('mask',pm.astype('uint8')*255),
                   ('edits',(pm&~bm).astype('uint8')*255+(bm&~pm).astype('uint8')*127)]:
        save_png(dest/(name+'.png'),v)
    with (dest/'tiles.csv').open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow('tile cohort y_lr x_lr selected bits predicted_before predicted_after added_support'.split());writer.writerows(records)
    with (dest/'cohorts.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(batches[0]));writer.writeheader();writer.writerows(batches)
    info=dict(variant=engine.variant,seed=engine.seed,selector=selector,budget_pct=budget,grid=grid,shape=list(shape),
            input_shape=[h,w],observed_shape=[math.ceil(h/4),math.ceil(w/4)] if grid=='simulate' else [h,w],
            threshold=engine.thr,batch_size=engine.bs,cohort_size=group,tiles=count,restored_tiles=total,
            observed_sr_images=sum(r['observed_sr_images'] for r in batches),observed_sr_calls=sum(r['observed_sr_calls'] for r in batches),
            foreground=int(pm.sum()),baseline=int(bm.sum()),added=int((pm&~bm).sum()),removed=int((bm&~pm).sum()),
            device=engine.device,peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20 if engine.device=='cuda' else None,
            seconds_without_io=elapsed,edits='255 addition, 127 removal, 0 unchanged',score='uint8 operating score, 0..255')
    return info
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('input',type=Path);p.add_argument('output',type=Path,help='New directory for scores, masks, and decisions')
    p.add_argument('--budget',type=int,default=50,choices=range(0,101),metavar='0..100')
    p.add_argument('--grid',choices=['native','x4','simulate'],default='native')
    p.add_argument('--seed',type=int,default=42,choices=SEEDS)
    p.add_argument('--selector',default='budget',choices=RANKS)
    p.add_argument('--variant',choices=VARIANTS,default='primary')
    p.add_argument('--device',choices=['cpu','cuda','auto'],default='auto')
    p.add_argument('--batch',type=int,default=8,choices=[1,2,4,8])
    p.add_argument('--cohort',type=int,default=32,help='windows per decision group, 0 ranks the full image')
    p.add_argument('--workers',type=int,default=4)
    a=p.parse_args()
    if a.cohort<0 or a.workers<1:p.error('cohort must be nonnegative and workers positive')
    if a.selector in ('regressed','adjusted') and a.variant not in ('primary','expanded'):
        p.error('The tree rankers are exclusive to primary and expanded.')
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
    engine=Engine(a.seed,a.batch,a.variant,device,a.workers)
    try:
        with tempfile.TemporaryDirectory(dir=target.parent,prefix='crackpath_tmp_') as t:
            tmp=Path(t)/'outputs'
            info=process(engine,img,a.grid,a.budget,a.selector,a.cohort,tmp)
            info.update(input_hash=digest_file(src),models={f:digest_file(f) for f in engine.sources},
                        output_hashes={f.name:digest_file(f) for f in sorted(tmp.iterdir())})
            write_json(tmp/'summary.json',info)
            if target.exists():raise FileExistsError(target)
            tmp.rename(target)
            print(json.dumps(info,ensure_ascii=False))
    finally:engine.close()
if __name__=='__main__':main()
