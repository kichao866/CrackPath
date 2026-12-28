"""Four matched 18-epoch fits per seed, with no choice based on external outcomes."""
from anchor_model import *
from anchor_data import ORDER
import datetime,sys,gc
def sha(f):
    with open(f,'rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()
def utc():
    return datetime.datetime.now(datetime.UTC).isoformat(timespec='seconds')
def verify_plan():
    plan=read_json('code/anchor_plan.json')
    assert plan['fits']==ORDER and plan['arms']==ARMS
    assert read_json('runs/crackpath2/search.json')==dict(mix=.3,l2=0.,sign=0.,edge_scale=1.,safety=0.)
    items=['anchor_plan.json','anchor_links.cpp','anchor_check.py','anchor_data.py','anchor_model.py','anchor_train.py',
           'operations.py','crackpath.py','policy.py','examples.py']
    cfg=dict(plan=plan,code={k:sha('code/'+k) for k in items},index=sha('data/index/manifest.json'),
             base=sha('runs/crackpath2/release.json'))
    f=ROOT_A/'plan.json'
    if f.exists():
        stored=read_json(f)
        stored.pop('time_utc')
        assert stored==cfg,'study design or inputs changed'
    else:
        assert not list(ROOT_A.glob('*/*/final.pt'))
        assert not list(Path('results/observed').glob('*/complete.json'))
        write_json(f,dict(**cfg,time_utc=utc()))
    return sha(f)
def seal():
    expected=verify_plan()
    digests={}
    for s in ORDER:
        for a in ARMS:
            base=ROOT_A/str(s)/a
            ck=base/'final.pt'
            st=read_json(base/'completed.json')
            assert st['plan']==expected and st['sha']==sha(ck)
            assert st['epoch']==18 and st['parameters']==300527
            digests[str(ck)]=st['sha']
    assert len(digests)==12
    target=ROOT_A/'seal.json'
    res=dict(plan=expected,weights=digests,evaluation=sha('code/anchor_eval.py'),stats=sha('code/anchor_stats.py'))
    if target.exists():
        stored=read_json(target);stored.pop('time_utc');assert stored==res
    else:
        assert not list(Path('results/observed').glob('*/complete.json'))
        write_json(target,dict(time_utc=utc(),**res))
    return sha(target)
@torch.inference_mode()
def validation(net,d,limit):
    net.eval();parts=[];values=[];mistakes=[]
    for i in range(0,limit,32):
        b=minibatch(d,slice(i,min(i+32,limit)))
        z=net(**graph_args(b));loss=objective(net,z,b)
        parts.append(loss.repeat(len(b['n'])))
        candidate=utility_estimate(net,z,mix=.3).masked_fill(~mask_counts(b['s'],MAX_SETS),-1.e4)
        selected=candidate.argmax(-1)
        vals=b['rewards'][...,0].gather(1,selected[:,None])[:,0]-b['base'][:,0]
        values.append(vals)
        abs_err=(torch.sigmoid(z['owner'])*z['a']-b['truth'][:,2:]).abs()
        mistakes.append(abs_err.sum(1)/z['a'].sum(1).clamp_min(1))
    return dict(val_loss=torch.cat(parts).mean().item(),candidate_gain=torch.cat(values).mean().item(),
                region_weighted_mae=torch.cat(mistakes).mean().item())
def fit(s,arm,train,val,trial=False):
    dest=Path('tmp/anchor_train')/str(s)/arm if trial else ROOT_A/str(s)/arm
    dest.mkdir(parents=True,exist_ok=True)
    cfg='trial' if trial else verify_plan()
    final=dest/'final.pt';meta=dest/'completed.json'
    if not trial and meta.exists():
        done=read_json(meta)
        assert done['plan']==cfg and done['sha']==sha(final)
        return
    torch_setup(s,.16)
    net=AnchorGraph(arm).cuda()
    net.fit_norm(train)
    epochs=18;size=96 if trial else len(train['n'])
    opt=torch.optim.AdamW(net.parameters(),lr=6.e-4,weight_decay=.01,fused=True)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=epochs,eta_min=7.2e-5)
    params=sum(v.numel() for v in net.parameters())
    assert params==300527
    resume=dest/'resume.pt'
    start=0;rows=[]
    if resume.exists() and not trial:
        prev=torch.load(resume,weights_only=True,map_location='cpu')
        assert prev['plan']==cfg
        opt.load_state_dict(prev['opt']);net.load_state_dict(prev['model']);sched.load_state_dict(prev['sched'])
        torch.cuda.set_rng_state(prev['cuda']);torch.set_rng_state(prev['cpu'])
        rows=prev['rows'];start=len(rows);del prev
    for ep in range(start,1 if trial else epochs):
        space(10.5)
        t=time.perf_counter()
        net.train();opt.zero_grad(set_to_none=True)
        order=torch.randperm(size,device='cuda')
        total=0.
        for j in range(0,size,4):
            b=minibatch(train,order[j:j+4])
            with torch.autocast('cuda',dtype=torch.bfloat16):
                z=net(**graph_args(b))
                loss=objective(net,z,b)
            scale=len(b['n'])/min(16,size-(j//16)*16)
            (loss*scale).backward()
            total+=loss.detach()*len(b['n'])
            if j%16==12 or j+4>=size:
                torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                opt.step();opt.zero_grad(set_to_none=True)
        lr=opt.param_groups[0]['lr']
        sched.step()
        summary=validation(net,val,48 if trial else len(val['n']))
        item=dict(epoch=ep+1,seed=s,arm=arm,lr=float(lr),train_loss=total.item()/size,
                  ordering=hashlib.sha256(order.cpu().numpy().tobytes()).hexdigest(),
                  seconds=time.perf_counter()-t,peak_mib=torch.cuda.max_memory_allocated()/2**20,**summary)
        assert np.isfinite(item['train_loss']) and np.isfinite(item['val_loss'])
        print(utc(),s,arm,ep+1,*[round(item[k],5) for k in ['train_loss','val_loss','candidate_gain','region_weighted_mae','seconds']],flush=True)
        rows.append(item)
        write_json(dest/'epochs.json',rows)
        if not trial:
            part=dest/'partial.pt'
            torch.save(dict(plan=cfg,rows=rows,model=net.state_dict(),opt=opt.state_dict(),sched=sched.state_dict(),
                            cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state()),part)
            part.replace(resume)
    save_weights(final,net,seed=s,arm=arm,epoch=len(rows))
    if not trial:
        assert len(rows)==18
        write_json(meta,dict(seed=s,arm=arm,epoch=len(rows),plan=cfg,parameters=params,sha=sha(final)))
        resume.unlink(missing_ok=True)
def seed(s,trial=False):
    torch_setup(s,.16)
    train=load(s,'train');val=load(s,'val')
    if not trial:
        verify_plan()
        checks={name:count_check(load(s,name,'cpu')) for name in ['train','val','dev']}
        write_json(ROOT_A/str(s)/'check.json',checks)
    for arm in ARMS:
        fit(s,arm,train,val,trial)
        gc.collect();torch.cuda.empty_cache()
    if not trial:
        epochs=[read_json(ROOT_A/str(s)/arm/'epochs.json') for arm in ARMS]
        assert all(len(set(row['ordering'] for row in step))==1 for step in zip(*epochs))
        print('verified order',s,flush=True)
if __name__=='__main__':
    for arg in sys.argv[1:]:
        if arg=='trial':seed(3407,True)
        elif arg=='freeze':print('frozen',verify_plan())
        elif arg=='seal':print('sealed',seal())
        else:seed(int(arg))
