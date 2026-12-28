"""Matched six-epoch joint training with an additional structure term.
The initial weights, sampler, validation code and schedule are shared with journal_fit.
"""
from common import *
from integral_lock import fit,trained,TUNE,PLAN,sha
from journal_fit import Pairs,loader,model,forward,together,rate,validation,bcedice,CFG
from networks import checkpoint,Objective
from paired import encode
from train import data_id
from integral_loss import term
from concurrent.futures import ThreadPoolExecutor
import torch,cv2,sys
cv2.setNumThreads(0)
SET=PLAN['schedule']
def run(arm,s,trial=False):
    sig='trial' if trial else fit()
    torch_setup(s,.24);space(11.5)
    assert arm in TUNE and s in SEEDS
    assert [CFG[k] for k in ['encoder_lr','decoder_lr','restore_lr']]==SET['lr'] and SET['epochs']==CFG['epochs']
    trainrows=select('train',DOMAINS);valrows=select('val',DOMAINS)
    assert (len(trainrows),len(valrows))==(2431,408)
    assert not {r['group'] for r in trainrows}&{r['group'] for r in valrows}
    if trial:trainrows=trainrows[:48];valrows=valrows[:16]
    dest=Path('tmp/integral_trial')/arm/str(s) if trial else trained(s,arm)
    dest.mkdir(exist_ok=True,parents=True)
    emax=1 if trial else CFG['epochs']
    cfg=dict(lock=sig,seed=s,arm=arm,epochs=emax,ntrain=len(trainrows),nval=len(valrows),data_id=data_id(trainrows+valrows),
        gpu=torch.cuda.get_device_name(0),pytorch=str(torch.__version__),optimizer='AdamW',training=SET)
    if not trial:
        assert read_json('runs/segformer/'+str(s)+'/config.json')['data_id']==cfg['data_id']
        if (dest/'config.json').is_file():assert read_json(dest/'config.json')==cfg
        if (dest/'done.json').is_file():
            assert sha(dest/'best.pt')==read_json(dest/'done.json')['sha256'];return
    write_json(dest/'config.json',cfg)
    print('matched',arm,s,'start',time.strftime('%T'),flush=True)
    seg,sr,b=model('joint',s)
    if arm=='transition':
        original,pre_cfg=checkpoint('segformer',s)
        original.eval().requires_grad_(False)
    if arm=='skeleton':middle=Objective('cldice').special.cuda()
    old=[json.loads(z) for z in (trained(s,'pixel')/'epochs.jsonl').read_text().splitlines()]
    assert len(old)==6
    pool=ThreadPoolExecutor(4)
    train=loader(Pairs(trainrows,s),workers=3)
    valid=loader(Pairs(valrows,s),workers=2)
    groups=seg.groups(1/3)
    groups.append(dict(params=list(sr.parameters()),lr=CFG['restore_lr']))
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
        seg.train();sr.train()
        opt.zero_grad(set_to_none=True)
        t=time.monotonic();train.sampler.epoch=epoch
        torch.manual_seed(s+191*epoch);torch.cuda.manual_seed_all(s+191*epoch)
        history=[];loss_sum=torch.zeros(4,device='cuda')
        seen=0;order=[];aug_hash=hashlib.sha256()
        for i,(x,hr,y,ids) in enumerate(train):
            order+=ids.tolist()
            aug_hash.update(x.numpy().tobytes())
            z,r,_=forward(seg,sr,x.cuda(non_blocking=True))
            hr=hr.cuda(non_blocking=True).permute(0,3,1,2).float()/255.
            y=y.cuda(non_blocking=True).float()
            l1=bcedice(z,y)
            if arm=='skeleton':
                structure=middle(y,z.sigmoid())
            else:
                prior=None
                if arm=='transition':
                    with torch.no_grad():
                        inputs=np.stack([up(row) for row in x.numpy()])
                        pre,_=encode(original,torch.as_tensor(inputs,device='cuda'))
                        prior=np.uint8(pre.cpu().numpy()>=pre_cfg['thr'])
                structure,stats=term(z,y,prior,arm,pool,SET['temperature'])
                history.extend(stats)
            l2=torch.sqrt((r-hr).square()+1.e-6).mean()
            loss=l1+.5*l2+SET['lambda']*structure
            (loss/min(4,len(train)-4*(i//4))).backward()
            loss_sum+=torch.stack([loss,l1,l2,structure]).detach()*len(x)
            seen+=len(x)
            if i%4==3 or i==len(train)-1:
                torch.nn.utils.clip_grad_norm_(seg.parameters(),1.,error_if_nonfinite=True)
                torch.nn.utils.clip_grad_norm_(sr.parameters(),1.,error_if_nonfinite=True)
                opt.step();opt.zero_grad(set_to_none=True);sch.step()
            if i in [3,31] or i%200==199:
                print(time.strftime('%T'),arm,s,epoch,i+1,len(train),round(loss.item(),4),
                    'batch_s',round((time.monotonic()-t)/(i+1),4),'MiB',round(torch.cuda.max_memory_allocated()/2**20),flush=True)
        assert seen==len(trainrows) and sorted(order)==list(range(seen))
        train_s=time.monotonic()-t
        val,hist=validation(seg,sr,valid,b['val_fp'])
        combined,seg_loss,recon,route_loss=(loss_sum/seen).tolist()
        if arm!='skeleton':
            assert len(history)==seen and abs(route_loss-np.mean([v['loss'] for v in history]))<2.e-5
        assert abs(combined-(seg_loss+.5*recon+SET['lambda']*route_loss))<2.e-5
        order_hash=hashlib.sha256(np.array(order,dtype='<i4').tobytes()).hexdigest()
        if not trial:
            assert order_hash==old[epoch-1]['order'] and aug_hash.hexdigest()==old[epoch-1]['augmented_lr']
            assert sch.get_last_lr()==old[epoch-1]['lr']
        data=dict(order=np.array(order,dtype='<i4'),auxiliary=np.float64(route_loss))
        if history:data.update({k:np.stack([v[k] for v in history]) for k in history[0]})
        with (dest/('batch_%d.tmp'%epoch)).open('wb') as stream:np.savez_compressed(stream,**data)
        record(dest/'epochs.jsonl',epoch=epoch,train_loss=combined,structure_loss=route_loss,seg_loss=seg_loss,restoration_loss=recon,**val,lr=sch.get_last_lr(),
            seconds=time.monotonic()-t,train_seconds=train_s,peakMB=int(torch.cuda.max_memory_allocated()/1.e6),
            order=order_hash,augmented_lr=aug_hash.hexdigest(),freeGiB=space(10.5))
        if val['val_iou']>best:
            best=val['val_iou'];selected=epoch
            save_weights(dest/'best.pt',together(seg,sr),kind='integral',arm=arm,seed=s,epoch=epoch,**val)
            np.savez_compressed(dest/'hist.npz',hist=hist)
        if not trial and epoch<emax:
            tmp=dest/'building.tmp'
            torch.save(dict(seg=seg.state_dict(),sr=sr.state_dict(),epoch=epoch,opt=opt.state_dict(),schedule=sch.state_dict(),best=best,selected=selected),tmp)
            tmp.replace(resume)
    pool.shutdown()
    summary=[]
    parts=[dest/('batch_%d.tmp'%j) for j in range(1,emax+1)]
    for file in parts:
        with np.load(file) as d:summary.append(dict(d))
    np.savez_compressed(dest/'training.npz',**{k:np.stack([v[k] for v in summary]) for k in summary[0]})
    if not trial:
        write_json(dest/'done.json',dict(best=best,best_epoch=selected,epochs=emax,n_train=len(trainrows),n_val=len(valrows),
            sha256=sha(dest/'best.pt'),histogram=sha(dest/'hist.npz'),training=sha(dest/'training.npz')))
        resume.unlink(missing_ok=True)
    for file in parts:file.unlink()
    print('completed',arm,s,selected,best,flush=True)
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]),'--trial' in sys.argv)
