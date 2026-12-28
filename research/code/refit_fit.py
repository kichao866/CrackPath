"""Matched image branch x graph supervision study. Only source train and validation enter."""
from common import *
from refit_lock import data,net,fit,labels,sha,STEPS,MODES_REF,ARMS,PLAN
from learn import create,minibatch,gain_labels
from crackpath import BudgetNet,ranking
from background_fit import init_state
from refit_loss import action_target,loss
from protocol import PROTOCOL
import torch,sys
CFG=PLAN['fit']
def load(split,root,trial):
    assert split in ['train','val']
    with np.load(root/(split+'.npz'),allow_pickle=False) as t:
        assert trial or list(t['id'])==[r['id'] for r in select(split)]
        assert t['path_table'].shape==(int(t['state_counts'].sum()),9)
        return {k:torch.as_tensor(t[k],device='cuda') for k in t.files if k not in ['id','path_table']}
def restore(s,arm,mode,root=None):
    if root is None:root=net(s,arm,mode)
    blob=torch.load(root/'joint.pt',weights_only=True,map_location='cpu')
    assert blob['seed']==s and blob['arm']==arm and blob['supervision']==mode
    g=create('full');p=BudgetNet()
    g.load_state_dict(blob['graph'],strict=True)
    p.load_state_dict(blob['policy'],strict=True)
    return g.eval().requires_grad_(False),p.eval().requires_grad_(False)
@torch.inference_mode()
def validation(which,g,p,t,mode):
    g.eval();p.eval()
    losses=[];gains=[];scores=[]
    for i in range(0,len(t['n']),64):
        b=minibatch(t,slice(i,i+64))
        v,z,r=loss(which,g,p,b,mode)
        losses.append(v.repeat(len(b['n'])))
        gains.append(action_target(g,z,b) if z is not None else b['gain'])
        if r is not None:scores.append(ranking(r))
    a=torch.cat(gains)
    values=dict(val_loss=torch.cat(losses).mean().item(),mean_actual=a.mean().item(),positive_fraction=(a>0).float().mean().item())
    if scores:
        order=torch.cat(scores).argsort(descending=True,stable=True)
        values['half_actual']=(a[order[:len(a)//2]].sum()/len(a)).item()
    score=values['val_loss']-(3.5*values['mean_actual'] if which!='budget' else 0)-2.*values.get('half_actual',0.)
    assert math.isfinite(score)
    return values,score
def snapshot(q):
    return {k:v.detach().cpu().clone() for k,v in q.state_dict().items()}
def stage(root,s,arm,mode,g,p,train,val,j,trial):
    which=STEPS[j];use_graph=which!='budget';use_rank=which!='graph'
    params=(list(g.parameters()) if use_graph else [])+(list(p.parameters()) if use_rank else [])
    n=len(train['n']);lr=CFG['rates'][j]
    epochs=1 if trial else CFG['epochs'][j]
    opt=torch.optim.AdamW(params,lr=lr,weight_decay=CFG['weight_decay'],fused=True)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=max(2,epochs),eta_min=lr*.12)
    bs=CFG['batch'];size=bs*CFG['accumulation'];assert bs==4 and size==16
    # Each stage starts with the same dropout and shuffle streams across all four cells.
    torch.manual_seed(s+j*12347)
    rng=np.random.default_rng(s+j*12347);order_hash=hashlib.sha256()
    best=float('inf');records=[]
    for ep in range(1,epochs+1):
        t0=time.monotonic()
        g.train(use_graph);p.train(use_rank)
        perm=rng.permutation(n);order_hash.update(perm.astype('<i4').tobytes())
        order=torch.as_tensor(perm,device='cuda');running=torch.zeros((),device='cuda')
        opt.zero_grad(set_to_none=True);steps=0
        for i in range(0,n,bs):
            b=minibatch(train,order[i:i+bs])
            with torch.autocast('cuda',dtype=torch.bfloat16):
                cost,_,_=loss(which,g,p,b,mode,verify=trial)
            count=len(b['n']);group=min(size,n-i//size*size)
            (cost*(count/group)).backward()
            running+=cost.detach()*count
            if i%size==size-bs or i+bs>=n:
                if trial:assert all(param.grad is not None for param in params)
                torch.nn.utils.clip_grad_norm_(params,CFG['clip'],error_if_nonfinite=True)
                opt.step();opt.zero_grad(set_to_none=True);steps+=1
        assert steps==math.ceil(n/size)
        used=opt.param_groups[0]['lr'];sched.step()
        stats,metric=validation(which,g,p,val,mode)
        if metric<best:
            best=metric;winner=ep
            state=dict(epoch=ep,seed=s,arm=arm,supervision=mode,stats=stats,key=best,stage=which)
            if use_graph:state['graph']=snapshot(g)
            if use_rank:state['policy']=snapshot(p)
        item=dict(stage=which,epoch=ep,train_loss=float(running/n),lr=used,steps=steps,key=metric,best_epoch=winner,
                  seconds=time.monotonic()-t0,order=order_hash.hexdigest(),peak_mib=torch.cuda.max_memory_allocated()/2**20,**stats)
        records.append(item)
        print(time.strftime('%T'),s,arm,mode,which,ep,'loss',round(item['train_loss'],5),'gain',round(stats['mean_actual'],7),
            'best',winner,'s',round(item['seconds'],1),'MB',round(item['peak_mib'],1),flush=True)
        with (root/'records.jsonl').open('a') as fd:fd.write(json.dumps(item,allow_nan=False)+'\n')
    if use_graph:g.load_state_dict(state['graph'])
    if use_rank:p.load_state_dict(state['policy'])
    torch.save(state,root/(which+'.part'))
    (root/(which+'.part')).replace(root/(which+'.pt'))
    return dict(stage=which,epochs=epochs,selected=winner,key=best,order=order_hash.hexdigest())
def run(s,arm,mode,trial):
    assert PROTOCOL==2 and s in SEEDS and arm in ARMS and mode in MODES_REF
    mark='trial' if trial else fit()
    src=Path('tmp/refit_try') if trial else data(s,arm)
    dest=Path('tmp/refit_fit')/mode if trial else net(s,arm,mode)
    if not trial and (dest/'done.json').exists():
        rec=read_json(dest/'done.json');assert rec['lock']==mark
        assert all(sha(dest/k)==v for k,v in rec['files'].items())
        return
    space(11.5)
    inputs=read_json(src/'done.json')
    assert (inputs['seed'],inputs['arm'],inputs['trial'])==(s,arm,trial)
    assert inputs['lock']==('trial' if trial else labels())
    assert all(sha(src/k)==v for k,v in inputs['files'].items())
    dest.mkdir(parents=True,exist_ok=True)
    torch_setup(s,.16)
    torch.cuda.reset_peak_memory_stats()
    train,val=[load(k,src,trial) for k in ('train','val')]
    g=create('full').cuda();p=BudgetNet().cuda()
    before=[init_state(v) for v in [g,p]]
    g.fit_norm(train);p.fit_norm(train)
    setup=dict(seed=s,arm=arm,mode=mode,lock=mark,trial=trial,starts=before,source=sha(src/'done.json'),
        fit=CFG,graph_parameters=sum(a.numel() for a in g.parameters()),budget_parameters=sum(a.numel() for a in p.parameters()))
    write_json(dest/'config.json',setup)
    (dest/'records.jsonl').write_text('')
    seq=[]
    for j in range(3):
        if j==1:
            for d in (train,val):d['gain']=gain_labels(g,d)
        seq.append(stage(dest,s,arm,mode,g,p,train,val,j,trial))
    end=[init_state(a) for a in (g,p)]
    assert end==[init_state(v) for v in restore(s,arm,mode,dest)]
    files={k:sha(dest/k) for k in ('config.json','graph.pt','budget.pt','joint.pt','records.jsonl')}
    write_json(dest/'done.json',dict(lock=mark,stages=seq,files=files,states=end))
    print('complete',s,arm,mode,trial,flush=True)
if __name__=='__main__':run(int(sys.argv[1]),sys.argv[2],sys.argv[3],'--trial' in sys.argv)
