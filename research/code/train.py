"""Joint supervised segmentation with leakage-controlled validation. Stages are resumable per epoch."""
from common import *
import torch,cv2,sys,argparse,hashlib
from torch.utils.data import DataLoader
from networks import Segment,Objective,MODELS
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext

class WithSkeleton(Data):
    def __init__(self,views):
        from skimage.morphology import skeletonize
        def transform(p):
            x,y=p
            return x,np.stack((y,skeletonize(y)),axis=-1).astype('uint8')
        with ThreadPoolExecutor(4) as pool:super().__init__(list(pool.map(transform,views)),True)
    def __getitem__(self,i):
        x,y=super().__getitem__(i)
        return x,y[0].transpose(2,0,1).copy()
def loader(ds,aug=False,bs=4,workers=3):
    return DataLoader(ds,batch_size=bs,shuffle=aug,num_workers=workers,persistent_workers=workers>0,pin_memory=True,drop_last=False)
def edge_pretrain(path,train):
    from facs.losses import EdgeNetwork,edge_cross_entropy,semantic_edges,binary_distribution
    edge=EdgeNetwork().cuda();dest=path/'edge.pt'
    if dest.exists():edge.load_state_dict(torch.load(dest,weights_only=True,map_location='cpu')['model'])
    else:
        opt=torch.optim.AdamW(edge.parameters(),lr=6e-4,fused=True)
        for e in range(5):
            tot=0
            for i,(_,y) in enumerate(train):
                y=y.cuda(non_blocking=True).float()
                z=edge(binary_distribution(y))
                loss=edge_cross_entropy(z,semantic_edges(y))
                size=min(4,len(train)-4*(i//4))
                (loss/size).backward()
                if i%4==3 or i==len(train)-1:opt.step();opt.zero_grad(set_to_none=True)
                tot+=loss.detach()
            record(path/'edge.jsonl',epoch=e+1,loss=tot.item()/len(train))
        save_weights(dest,edge)
    return edge.eval().requires_grad_(False)
@torch.inference_mode()
def validate(net,valid):
    net.eval()
    hist=torch.zeros(512,device='cuda',dtype=torch.float64)
    for x,y in valid:
        x=input_tensor(x.cuda(non_blocking=True));y=y.cuda(non_blocking=True)[:,0].long()
        with torch.autocast('cuda',dtype=torch.bfloat16):z=net(x)[:,0]
        idx=(z.sigmoid()*255).round().long()+y*256
        hist+=torch.bincount(idx.flatten(),minlength=512)
    neg,pos=hist.cpu().numpy().reshape(2,256)
    tp=pos[::-1].cumsum()[::-1];fp=neg[::-1].cumsum()[::-1]
    iou=tp/np.maximum(1,pos.sum()+fp)
    cut=int(np.argmax(iou[13:244]))+13
    return dict(val_iou=float(iou[cut]),val_iou50=float(iou[128]),thr=cut,val_tp=int(tp[cut]),val_fp=int(fp[cut]),val_fn=int(pos.sum()-tp[cut]))
def data_id(rows):
    return hashlib.sha256(json.dumps([(r['id'],r['rgb_sha256'],r['binary_sha256']) for r in rows]).encode()).hexdigest()
def run(a):
    torch_setup(a.seed,.48)
    space(10)
    trainrows=select('train',DOMAINS);valrows=select('val',DOMAINS)
    if a.smoke:trainrows=trainrows[:24];valrows=valrows[:8]
    else:
        assert all(any(r['ds']==ds for r in trainrows) for ds in DOMAINS)
        assert not {r['group'] for r in trainrows}&{r['group'] for r in valrows}
    path=Path('runs' if not a.smoke else 'tmp/smoke')/(a.tag or a.model)/str(a.seed)
    path.mkdir(parents=True,exist_ok=True)
    cfg=dict(**vars(a),input=512,batch_size=4,accumulation=4,optimizer='AdamW',encoder_lr=6e-5,decoder_lr=6e-4,weight_decay=.01,precision='AMP-bfloat16',gradient_clip=1.,schedule='linear warm-up 5%, cosine to 10%',ntrain=len(trainrows),nval=len(valrows),data_id=data_id(trainrows+valrows),base='imagenet',device=torch.cuda.get_device_name(0),torch_version=str(torch.__version__))
    if not a.smoke and (path/'done.json').exists():
        if read_json(path/'config.json')!=cfg:raise ValueError('configuration differs')
        return
    if (path/'config.json').exists() and not a.smoke:assert read_json(path/'config.json')==cfg
    write_json(path/'config.json',cfg)
    print(cfg,flush=True)
    kind=a.model
    net=Segment(kind).cuda()
    if kind in ('unet','unetpp','fpn','deeplab','segformer','cldice','scnp','facs'):net.to(memory_format=torch.channels_last)
    if a.init:
        net.load_exported(torch.load(Path(a.init)/str(a.seed)/'best.pt',map_location='cpu',weights_only=True)['model'])
    opt=torch.optim.AdamW(net.groups(a.scale),weight_decay=.01,fused=True)
    trainv=train_views(trainrows,a.view);validv=train_views(valrows,a.view)
    train=loader(WithSkeleton(trainv) if kind=='geo' else Data(trainv,True),True)
    valid=loader(Data(validv),False,4,2)
    edge=edge_pretrain(path,train) if kind=='facs' else None
    objective=Objective(kind,edge).cuda()
    epoch_steps=math.ceil(len(train)/4)
    steps=epoch_steps*a.epochs
    def rate(i):
        warm=max(1,round(.05*steps))
        if i<warm:return .1+.9*i/warm
        return .1+.45*(1+math.cos(math.pi*(i-warm)/max(1,steps-warm)))
    sch=torch.optim.lr_scheduler.LambdaLR(opt,lr_lambda=rate)
    last=path/'resume.pt'
    best=-1.;start=0;best_epoch=0
    if last.exists() and not a.smoke:
        state=torch.load(last,weights_only=True,map_location='cpu')
        net.load_exported(state['model']);opt.load_state_dict(state['opt']);sch.load_state_dict(state['sch'])
        start=state['epoch'];best=state['best'];best_epoch=state['best_epoch']
        torch.set_rng_state(state['rng']);torch.cuda.set_rng_state(state['cuda_rng']);del state
    for e in range(start,a.epochs):
        space(9.5);t0=time.perf_counter()
        net.train();opt.zero_grad(set_to_none=True)
        if kind=='geo':
            net.net.backbone.backbone.eval()
        loss_sum=0;seen=0
        for i,(x,y) in enumerate(train):
            x=input_tensor(x.cuda(non_blocking=True))
            y=y.cuda(non_blocking=True).float()
            with torch.autocast('cuda',dtype=torch.bfloat16):
                out=net(x,aux=True)
            loss=objective(out,y)
            size=min(4,len(train)-4*(i//4))
            (loss/size).backward();seen+=len(x);loss_sum+=loss.detach()*len(x)
            if (i%4==3) or (i==len(train)-1):
                grad=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                opt.step();opt.zero_grad(set_to_none=True);sch.step()
            if (e==start and i in [3,31]) or i%200==199:
                print(time.strftime('%T'),e+1,i+1,len(train),round(loss.item(),5),'avg batch s',round((time.perf_counter()-t0)/(i+1),4),'peak MB',round(torch.cuda.max_memory_allocated()/1e6),flush=True)
        train_s=time.perf_counter()-t0
        val=validate(net,valid)
        stats=dict(epoch=e+1,train_loss=float(loss_sum.item()/seen),**val,lr=sch.get_last_lr(),seconds=time.perf_counter()-t0,train_seconds=train_s,peakMB=int(torch.cuda.max_memory_allocated()/1e6),freeGiB=space())
        record(path/'epochs.jsonl',**stats)
        if val['val_iou']>best:
            best=val['val_iou'];best_epoch=e+1
            save_weights(path/'best.pt',net.exported(),kind=kind,seed=a.seed,epoch=e+1,**val)
        if a.smoke:break
        if e+1<a.epochs:
            torch.save(dict(model=net.exported(),opt=opt.state_dict(),sch=sch.state_dict(),epoch=e+1,best=best,best_epoch=best_epoch,rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state()),path/'resume.part')
            (path/'resume.part').replace(last)
        if (path/'pause').exists():return
    write_json(path/'done.json',dict(best=best,best_epoch=best_epoch,epochs=a.epochs,n_train=len(trainrows),n_val=len(valrows)))
    last.unlink(missing_ok=True)
def parse():
    p=argparse.ArgumentParser()
    p.add_argument('model',choices=MODELS);p.add_argument('seed',type=int,choices=SEEDS)
    p.add_argument('--epochs',type=int,default=16)
    p.add_argument('--view',choices=['bicubic','hr','real'],default='bicubic')
    p.add_argument('--init');p.add_argument('--scale',type=float,default=1.);p.add_argument('--tag')
    p.add_argument('--smoke',action='store_true')
    return p.parse_args()
if __name__=='__main__':run(parse())
