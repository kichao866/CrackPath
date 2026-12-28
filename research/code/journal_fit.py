"""Paired training experiment with and without gradients through x4 restoration.
Training data, geometry, 8-bit interface, intensity transforms, microbatches,
dropout streams, segmentation schedules and selection logic are paired.
"""
from common import *
from journal_lock import PLAN,ARMS,BASE,folder,sha,lock_program
from networks import checkpoint,bcedice
from restore import restore_model
from train import data_id
from torch.utils.data import DataLoader
from concurrent.futures import ThreadPoolExecutor
import torch,cv2,sys,argparse
cv2.setNumThreads(0)
CFG=PLAN['design']
class Pairs:
    def __init__(self,rows,seed):
        self.seed=seed
        self.keys=[r['id'] for r in rows]
        with ThreadPoolExecutor(4) as pool:self.dataset=list(pool.map(read_pair,rows))
    def __getitem__(self,key):
        epoch,i=key;x,y=self.dataset[i]
        if epoch>0:
            rng=random.Random(digest('journal|%s|%s|%s'%(self.seed,epoch,self.keys[i])))
            r=rng.randrange(4)
            x=np.rot90(x,r);y=np.rot90(y,r)
            if rng.random()<.5:x=x[:,::-1];y=y[:,::-1]
            if rng.random()<.35:x=cv2.convertScaleAbs(x,alpha=rng.uniform(.85,1.16),beta=rng.uniform(-10,10))
        lr=degrade(x,self.keys[i])
        return lr,np.ascontiguousarray(x),np.ascontiguousarray(y[None]),i
    def __len__(self):return len(self.keys)
class EpochSampler:
    def __init__(self,ds):self.seed=ds.seed;self.n=len(ds);self.epoch=0
    def __iter__(self):
        order=list(range(self.n))
        if self.epoch>0:random.Random(self.seed+94213*self.epoch).shuffle(order)
        yield from ((self.epoch,i) for i in order)
    def __len__(self):return self.n
def loader(ds,workers=3,bs=4):
    return DataLoader(ds,batch_size=bs,sampler=EpochSampler(ds),num_workers=workers,pin_memory=True,
        persistent_workers=workers>0,generator=torch.Generator().manual_seed(ds.seed))
def model(arm,s,device='cuda',trained=False):
    assert arm in ARMS and s in SEEDS
    seg,b=checkpoint('segformer',s,device=device)
    seg=seg.to(memory_format=torch.channels_last)
    sr=restore_model('real',device)
    if trained:
        b=torch.load(folder(arm,s)/'best.pt',map_location='cpu',weights_only=True)
        w=b['model']
        seg.load_state_dict({k[4:]:v for k,v in w.items() if k.startswith('seg.')},strict=True)
        sr.load_state_dict({k[3:]:v for k,v in w.items() if k.startswith('sr.')},strict=True)
        assert b['seed']==s and b['arm']==arm
    sr.requires_grad_(arm=='joint' and not trained)
    return seg,sr,{k:v for k,v in b.items() if k!='model'}
def together(seg,sr):
    return {label+'.'+k:v for label,net in [('seg',seg),('sr',sr)] for k,v in net.state_dict().items()}
def forward(seg,sr,lr,features=False):
    raw=sr(lr.permute(0,3,1,2).float()/255.)
    f=raw.clamp(0.,1.)*255.
    quant=f+(f.round()-f).detach()
    # input_tensor may use in-place ops on float tensors. Keep RGB metrics unaliased.
    x=input_tensor(quant.permute(0,2,3,1).clone())
    with torch.autocast('cuda',dtype=torch.bfloat16,enabled=x.is_cuda):
        z=seg(x,features=features)
    return z,raw,quant.detach()
def calibration(hist,goal):
    neg,pos=hist
    tp=pos[::-1].cumsum()[::-1];fp=neg[::-1].cumsum()[::-1]
    iou=tp/np.maximum(1,pos.sum()+fp)
    cut=int(np.argmax(iou[13:244]))+13
    fixed=min(range(1,256),key=lambda i:(abs(int(fp[i])-int(goal)),-i))
    return dict(thr=cut,fp_cut=fixed,val_iou=float(iou[cut]),val_iou50=float(iou[128]),val_tp=int(tp[cut]),
        val_fp=int(fp[cut]),val_fn=int(pos.sum()-tp[cut]),fp_goal=int(goal),fp_matched=int(fp[fixed]),fp_iou=float(iou[fixed]))
@torch.inference_mode()
def validation(seg,sr,data,goal):
    seg.eval();sr.eval()
    hist=torch.zeros(512,device='cuda',dtype=torch.long)
    error=torch.zeros(2,device='cuda',dtype=torch.float64)
    for x,hr,y,_ in data:
        z,_,rgb=forward(seg,sr,x.cuda(non_blocking=True))
        y=y.cuda(non_blocking=True).long()
        idx=(z.sigmoid()*255).round().long()+y*256
        hist+=torch.bincount(idx.flatten(),minlength=512)
        diff=rgb-hr.cuda(non_blocking=True).permute(0,3,1,2)
        error[0]+=diff.square().sum(dtype=torch.float64)
        error[1]+=diff.abs().sum(dtype=torch.float64)
    hist=hist.cpu().numpy().reshape(2,256)
    mse,mae=error.cpu().numpy()/(3*hist.sum())
    val=calibration(hist,goal)
    val['val_rgb_psnr']=float(10*np.log10(255**2/max(mse,1.e-12)))
    val['val_rgb_mae']=float(mae)
    return val,hist
def rate(i,n):
    warm=max(1,round(.05*n))
    if i<warm:return .1+.9*i/warm
    return .1+.45*(1+math.cos(math.pi*(i-warm)/max(1,n-warm)))
def run(arm,s,trial=False):
    sig='trial' if trial else lock_program('joint')
    torch_setup(s,.24);space(11)
    trainrows=select('train',DOMAINS);valrows=select('val',DOMAINS)
    assert (len(trainrows),len(valrows))==(2431,408)
    assert not {r['group'] for r in trainrows}&{r['group'] for r in valrows}
    if trial:trainrows=trainrows[:48];valrows=valrows[:16]
    dest=Path('tmp/journal_trial')/arm/str(s) if trial else folder(arm,s)
    dest.mkdir(exist_ok=True,parents=True)
    emax=1 if trial else CFG['epochs']
    cfg=dict(lock=sig,seed=s,arm=arm,epochs=emax,ntrain=len(trainrows),nval=len(valrows),data_id=data_id(trainrows+valrows),
        gpu=torch.cuda.get_device_name(0),pytorch=str(torch.__version__),optimizer='AdamW',training=CFG)
    if not trial:
        assert read_json('runs/segformer/'+str(s)+'/config.json')['data_id']==cfg['data_id']
        if (dest/'config.json').is_file():assert read_json(dest/'config.json')==cfg
        if (dest/'done.json').is_file():
            assert sha(dest/'best.pt')==read_json(dest/'done.json')['sha256'];return
    write_json(dest/'config.json',cfg)
    print('matched',arm,s,'start',time.strftime('%T'),flush=True)
    seg,sr,b=model(arm,s)
    train=loader(Pairs(trainrows,s),workers=3)
    valid=loader(Pairs(valrows,s),workers=2)
    groups=seg.groups(1/3)
    if arm=='joint':groups.append(dict(params=list(sr.parameters()),lr=CFG['restore_lr']))
    assert all(math.isclose(item['lr'],CFG[k]) for item,k in zip(groups,['encoder_lr','decoder_lr','restore_lr']))
    opt=torch.optim.AdamW(groups,weight_decay=CFG['weight_decay'],fused=True)
    sch=torch.optim.lr_scheduler.LambdaLR(opt,lr_lambda=lambda j:rate(j,emax*math.ceil(len(train)/4)))
    resume=dest/'progress.tmp'
    start=0;best=-1.;selected=0
    if resume.exists() and not trial:
        z=torch.load(resume,map_location='cpu',weights_only=True)
        seg.load_state_dict(z['seg']);sr.load_state_dict(z['sr'])
        opt.load_state_dict(z['opt']);sch.load_state_dict(z['schedule'])
        best=z['best'];selected=z['selected'];start=z['epoch']
        del z
        assert len((dest/'epochs.jsonl').read_text().splitlines())==start
    for epoch in range(start+1,emax+1):
        space(10.5)
        seg.train();sr.train(arm=='joint')
        opt.zero_grad(set_to_none=True)
        t=time.monotonic();train.sampler.epoch=epoch
        torch.manual_seed(s+191*epoch);torch.cuda.manual_seed_all(s+191*epoch)
        loss_sum=torch.zeros(3,device='cuda')
        seen=0;order=[];aug_hash=hashlib.sha256()
        for i,(x,hr,y,ids) in enumerate(train):
            order+=ids.tolist()
            aug_hash.update(x.numpy().tobytes())
            z,r,_=forward(seg,sr,x.cuda(non_blocking=True))
            hr=hr.cuda(non_blocking=True).permute(0,3,1,2).float()/255.
            y=y.cuda(non_blocking=True).float()
            l1=bcedice(z,y)
            l2=torch.sqrt((r-hr).square()+1.e-6).mean()
            loss=l1+.5*l2
            (loss/min(4,len(train)-4*(i//4))).backward()
            loss_sum+=torch.stack([loss,l1,l2]).detach()*len(x)
            seen+=len(x)
            if i%4==3 or i==len(train)-1:
                torch.nn.utils.clip_grad_norm_(seg.parameters(),1.,error_if_nonfinite=True)
                if arm=='joint':torch.nn.utils.clip_grad_norm_(sr.parameters(),1.,error_if_nonfinite=True)
                opt.step();opt.zero_grad(set_to_none=True);sch.step()
            if i in [3,31] or i%200==199:
                print(time.strftime('%T'),arm,s,epoch,i+1,len(train),round(loss.item(),4),
                    'batch_s',round((time.monotonic()-t)/(i+1),4),'MiB',round(torch.cuda.max_memory_allocated()/2**20),flush=True)
        assert seen==len(trainrows) and sorted(order)==list(range(seen))
        train_s=time.monotonic()-t
        val,hist=validation(seg,sr,valid,b['val_fp'])
        combined,seg_loss,recon=(loss_sum/seen).tolist()
        record(dest/'epochs.jsonl',epoch=epoch,train_loss=combined,seg_loss=seg_loss,restoration_loss=recon,**val,lr=sch.get_last_lr(),
            seconds=time.monotonic()-t,train_seconds=train_s,peakMB=int(torch.cuda.max_memory_allocated()/1.e6),
            order=hashlib.sha256(np.array(order,dtype='<i4').tobytes()).hexdigest(),augmented_lr=aug_hash.hexdigest(),freeGiB=space(10.5))
        if val['val_iou']>best:
            best=val['val_iou'];selected=epoch
            save_weights(dest/'best.pt',together(seg,sr),kind='joint_sr',arm=arm,seed=s,epoch=epoch,**val)
            np.savez_compressed(dest/'hist.npz',hist=hist)
        if not trial and epoch<emax:
            tmp=dest/'building.tmp'
            torch.save(dict(seg=seg.state_dict(),sr=sr.state_dict(),epoch=epoch,opt=opt.state_dict(),schedule=sch.state_dict(),best=best,selected=selected),tmp)
            tmp.replace(resume)
    if not trial:
        write_json(dest/'done.json',dict(best=best,best_epoch=selected,epochs=emax,n_train=len(trainrows),n_val=len(valrows),
            sha256=sha(dest/'best.pt'),histogram=sha(dest/'hist.npz')))
        resume.unlink(missing_ok=True)
    print('completed',arm,s,selected,best,flush=True)
def test():
    torch.set_num_threads(2)
    rows=select('train',DOMAINS)[:2]
    pairs=Pairs(rows,42)
    a,b=pairs[1,1],pairs[1,1]
    for u,v in zip(a,b):np.testing.assert_array_equal(u,v)
    x=torch.tensor(np.stack([a[0]]))
    target=torch.tensor(a[2][None]).float()
    for arm in ARMS:
        seg,sr,_=model(arm,42,device='cpu')
        seg.eval();sr.eval()
        z,raw,f=forward(seg,sr,x)
        assert torch.equal(f,raw.detach().clamp(0.,1.).mul(255.).round())
        loss=bcedice(z,target)
        loss.backward()
        assert any(p.grad is not None for p in seg.parameters())
        g=sum(float(p.grad.abs().sum()) for p in sr.parameters() if p.grad is not None)
        assert (g>0)==(arm=='joint')
        if arm=='fixed':saved=z.detach().clone()
        else:torch.testing.assert_close(z,saved,rtol=0.,atol=0.)
        print(arm,'seg loss',loss.item(),'abs restoration gradient',g)
    v=calibration(np.ones((2,256),dtype=int),10)
    assert v['fp_cut']==246 and v['thr']==13
if __name__=='__main__':
    if sys.argv[1]=='check':test()
    else:run(sys.argv[1],int(sys.argv[2]),'--trial' in sys.argv)
