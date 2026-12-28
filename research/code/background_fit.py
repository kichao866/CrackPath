"""Matched three-by-three fit. The only within-seed change is the node/edge target."""
from common import *
from background_lock import PLAN,AUD,model,fit_lock,ARMS,sha
from learn import load_data,minibatch
from crackpath import PathGraph,robust_regress,masked_mean,impact_loss,N_GAIN,E_GAIN
from protocol import PROTOCOL
import sys,torch
def create():
    assert int(PROTOCOL)==2
    net=PathGraph()
    del net.group_gain
    return net
def encoded(net,b):
    return net.encode(**{k:b[k] for k in ('x','edge','pair','n','e')})
def objective(net,z,b):
    node=robust_regress(z['node'],b['linear_truth'],N_GAIN,z['valid'])
    edge=robust_regress(z['inter'],b['pair_truth'],E_GAIN,z['edge_valid'])
    votes=b['votes'].float()
    weights=votes.new_tensor([[.8,2.,2.,.5],[.3,2.,2.,1.]])
    dist=votes/votes.sum(-1,keepdim=True).clamp_min(1)
    state=masked_mean(-(dist*weights*z['state'].float().log_softmax(-1)).sum(-1),votes.sum(-1)>0)
    impact=impact_loss(net,z,b)
    return torch.stack([node,edge,state,impact])
def init_state(net):
    digest=hashlib.sha256()
    for k,v in net.state_dict().items():
        digest.update(k.encode('ascii')+b'\0'+v.detach().cpu().numpy().tobytes())
    return digest.hexdigest()
def restore(seed,key):
    net=create()
    d=torch.load(model(seed,key)/'final.pt',map_location='cpu',weights_only=True)
    net.load_state_dict(d['model'],strict=True)
    return net.eval().requires_grad_(False)
def fit(seed,key,data,stamp,trial):
    root=model(seed,key)
    if not trial and (root/'done.json').exists():
        assert read_json(root/'done.json')['weights']==sha(root/'final.pt')
        assert read_json(root/'config.json')['lock']==stamp
        return
    space(11.5)
    torch_setup(seed,.13)
    torch.cuda.reset_peak_memory_stats()
    net=create().cuda();net.fit_norm(data);net.train()
    initial=init_state(net)
    cfg=PLAN['training'];params=sum(v.numel() for v in net.parameters())
    opt=torch.optim.AdamW(net.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'],fused=True)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=cfg['epochs'],eta_min=cfg['cosine_floor'])
    with np.load(AUD/f'{seed}.npz') as f:
        for k in ['n','e']:np.testing.assert_array_equal(f[k],data[k].cpu().numpy())
        j=ARMS.index(key)
        data['linear_truth']=torch.as_tensor(f['node'][:,j],device='cuda',dtype=torch.float32)
        data['pair_truth']=torch.as_tensor(f['edge'][:,j],device='cuda',dtype=torch.float32)
    coefs=torch.tensor([1.,.65,.27,1.],device='cuda')
    N=len(data['n']);B=cfg['batch'];A=B*cfg['accumulation']
    assert N==2431 and B==4 and A==16
    rng=np.random.default_rng(seed)
    order_hash=hashlib.sha256()
    curve=[]
    if not trial:
        root.mkdir(exist_ok=True,parents=True)
        write_json(root/'config.json',dict(seed=seed,arm=key,p=PLAN['arms'][key],parameters=params,
            lock=stamp,initial=initial,training=cfg,images=N))
    for epoch in range(1,(2 if trial else cfg['epochs']+1)):
        clock=time.perf_counter()
        schedule_ids=rng.permutation(N)
        if trial:schedule_ids=schedule_ids[:35]
        order_hash.update(schedule_ids.astype('<i4').tobytes())
        index=torch.as_tensor(schedule_ids,device='cuda')
        m=len(index)
        opt.zero_grad(set_to_none=True)
        tracked=torch.zeros(4,device='cuda')
        updates=0
        for i in range(0,m,B):
            b=minibatch(data,index[i:i+B])
            with torch.autocast(device_type='cuda',dtype=torch.bfloat16):
                z=encoded(net,b)
                parts=objective(net,z,b)
                loss=(coefs*parts).sum()
            count=len(b['n']);group=min(A,m-i//A*A)
            (loss*(count/group)).backward()
            tracked+=parts.detach()*count
            if i%A==A-B or i+B>=m:
                if trial:assert all(v.grad is not None for v in net.parameters())
                torch.nn.utils.clip_grad_norm_(net.parameters(),cfg['max_norm'],error_if_nonfinite=True)
                opt.step();opt.zero_grad(set_to_none=True);updates+=1
        assert updates==math.ceil(m/A)
        rec=dict(epoch=epoch,lr=opt.param_groups[0]['lr'],steps=updates,train_loss=float((tracked*coefs).sum()/m),
                  **dict(zip(['node','edge','state','impact'],(tracked/m).tolist(),strict=True)),
                  seconds=time.perf_counter()-clock,peak_mib=torch.cuda.max_memory_allocated()/2**20)
        print(time.strftime('%T'),seed,key,epoch,round(rec['train_loss'],6),round(rec['seconds'],2),round(rec['peak_mib'],1),flush=True)
        curve.append(rec)
        schedule.step()
    if trial:return initial,order_hash.hexdigest()
    save_weights(root/'final.pt',net,epoch=epoch,seed=seed,key=key)
    (root/'epochs.jsonl').write_text(''.join(json.dumps(rec,allow_nan=False)+'\n' for rec in curve))
    fingerprint=init_state(net)
    assert fingerprint==init_state(restore(seed,key))
    write_json(root/'done.json',dict(epoch=epoch,sample_order=order_hash.hexdigest(),initial=initial,
        parameters=params,weights=sha(root/'final.pt'),state=fingerprint,curve=sha(root/'epochs.jsonl')))
def main(trial):
    stamp='trial' if trial else fit_lock()
    torch_setup(42,.13)
    for k,seed in enumerate(SEEDS):
        data=load_data(seed,'train')
        legs=ARMS[k:]+ARMS[:k]
        outcomes=[fit(seed,name,data,stamp,trial) for name in legs]
        if trial:
            assert len(set(outcomes))==1
            print('same init and order',outcomes[0]);break
        results=[read_json(model(seed,key)/'done.json') for key in ARMS]
        for metric in ['sample_order','initial','parameters']:assert len({z[metric] for z in results})==1
        assert len({z['state'] for z in results})==3
        del data
        torch.cuda.empty_cache()
    print('TRIAL_OK' if trial else 'FIT_OK',flush=True)
if __name__=='__main__':main('--trial' in sys.argv)
