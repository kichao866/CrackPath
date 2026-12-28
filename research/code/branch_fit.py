"""Paired exploratory training. Standard and guarded losses start from identical pre-joint models."""
from common import *
from branch_data import STUDY,CONFIG,target,fix,sha,stamp
from learn import create,minibatch,gain_labels,stage,load_data
from crackpath import BudgetNet,graph_args,joint_loss,utility_estimate,mask_counts,masked_mean,MAX_SETS
from torch.nn import functional as F
import torch,sys
POSTS=('shared','specialized')
OBJECTIVES=('standard','guard')
CELLS=[p+'_'+k for p in POSTS for k in OBJECTIVES]
PARAMS=read_json(CONFIG)
def specialized(seed,split,trial=False):
    file=target(seed)/(split+'.npz') if not trial else Path('tmp/branch_try')/str(seed)/'training/trial.npz'
    with np.load(file) as q:
        if not trial:assert q['id'].tolist()==[r['id'] for r in select(split)]
        elif split=='train':
            # Trial runs are code-path checks only. Always draw the fit rows from the real training set.
            d=load_data(seed,'train')
            return minibatch(d,slice(0,64))
        return {k:torch.from_numpy(q[k]).to('cuda') for k in q if k!='id'}
def paths(seed,trial=False):
    root=(Path('tmp/branch_fit') if trial else STUDY)/str(seed)
    return root
def prepath(seed,post,trial=False):
    if post=='shared':return Path('runs/crackpath2')/str(seed)/'full'
    return paths(seed,trial)/'prejoint'
def initialise(seed,train,val,trial):
    folder=prepath(seed,'specialized',trial)
    if (folder/'done.json').exists():return
    folder.mkdir(parents=True,exist_ok=True)
    torch_setup(seed,.12)
    graph=create('full').cuda();graph.fit_norm(train)
    gate=BudgetNet().cuda();gate.fit_norm(train)
    schedule=[1,1] if trial else [18,12]
    write_json(folder/'config.json',dict(seed=seed,trial=trial,epochs=schedule,batch_size=4,accumulation=4,
                  graph='PathGraph',gate='BudgetNet',train=len(train['n']),val=len(val['n']),source='learn.stage'))
    stage('graph',graph,None,train,val,folder,schedule[0])
    for d in (train,val):d['gain']=gain_labels(graph,d)
    stage('budget',graph,gate,train,val,folder,schedule[1])
    write_json(folder/'done.json',dict(ok=True,finished=stamp()))
def load_checkpoint(file,key):
    return torch.load(file,map_location='cpu',weights_only=True)[key]
def initialise_joint(folder):
    net=create('full');gate=BudgetNet()
    net.load_state_dict(load_checkpoint(folder/'graph.pt','graph'))
    gate.load_state_dict(load_checkpoint(folder/'budget.pt','policy'))
    return net.cuda(),gate.cuda()
def load_final(seed,cell,trial=False,device='cpu'):
    root=paths(seed,trial)/cell
    assert (root/'done.json').is_file() and cell in CELLS
    ck=torch.load(root/'joint.pt',map_location='cpu',weights_only=True)
    net=create('full');gate=BudgetNet()
    net.load_state_dict(ck['graph']);gate.load_state_dict(ck['policy'])
    return net.to(device).eval(),gate.to(device).eval()
def returns(batch):
    cfg=PARAMS['guard']
    d=batch['rewards'].float()-batch['base'][:,None,:].float()
    return d[...,0]-cfg['extra_false']*F.relu(d[...,4])-cfg['extra_break']*F.relu(-d[...,3])-cfg['extra_overlap']*F.relu(-d[...,1])
def guard_terms(net,z,b,pre):
    cfg=PARAMS['guard']
    valid=mask_counts(b['s'],MAX_SETS)
    measured=returns(b)
    pred=utility_estimate(net,z,mix=.3).float()
    tr=lambda t:torch.asinh(t/cfg['scale']).clamp(-6,6)
    actual,forecast=tr(measured),tr(pred)
    def logdist(t):
        return F.log_softmax((cfg['softness']*t).masked_fill(~valid,-1.e5),dim=1)
    gold=logdist(actual);model=logdist(forecast)
    kl=(gold.exp()*(gold-model)).sum(1).mean()
    robust=masked_mean(F.smooth_l1_loss(forecast,actual,beta=.6,reduction='none'),valid)
    # Policy sees only pre-restoration inputs, not the measured scores or the post branch.
    safe=(model.detach().exp()*measured).sum(1)
    gate=F.smooth_l1_loss(pre[:,8].float(),safe,beta=.01)*22
    return cfg['kl']*kl+cfg['huber']*robust+cfg['budget']*gate
def four_metrics(net,gate,b):
    z=net(**graph_args(b))
    out=gate(b['pre'],b['raw'])
    primary=joint_loss(net,gate,z,out,b)
    guard=guard_terms(net,z,b,out)
    score=utility_estimate(net,z,mix=.3).float().masked_fill(~mask_counts(b['s'],MAX_SETS),-1.e5)
    idx=score.detach().argmax(1)
    sel=b['rewards'][torch.arange(len(idx),device=idx.device),idx,0]-b['base'][:,0]
    risk=returns(b).gather(1,idx[:,None]).squeeze(1)
    return torch.stack([primary,guard,sel.mean().detach(),risk.mean().detach()])
@torch.no_grad()
def validate(net,gate,d):
    net.eval();gate.eval()
    total=0.
    for i in range(0,len(d['n']),64):
        b=minibatch(d,slice(i,i+64))
        total=total+four_metrics(net,gate,b)*len(b['n'])
    return (total/len(d['n'])).cpu().numpy()
def paired(seed,post,objective,train,val,trial):
    root=paths(seed,trial)/(post+'_'+objective)
    if (root/'done.json').exists():return
    root.mkdir(parents=True,exist_ok=True)
    folder=prepath(seed,post,trial)
    torch_setup(seed,.12)
    net,gate=initialise_joint(folder)
    args=PARAMS['joint'];epochs=1 if trial else args['epochs']
    params=list(net.parameters())+list(gate.parameters())
    opt=torch.optim.AdamW(params,lr=args['lr'],weight_decay=.01,fused=True)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=max(2,epochs),eta_min=args['lr']*.12)
    cfg=dict(seed=seed,post=post,loss=objective,epochs=epochs,trial=trial,settings=PARAMS['joint'],n=len(train['n']),val=len(val['n']),
             source_graph=sha(folder/'graph.pt'),source_budget=sha(folder/'budget.pt'),initial_validation=validate(net,gate,val).tolist(),
             parameters=sum(p.numel() for p in params))
    write_json(root/'config.json',cfg)
    assert args['batch']==args['accumulation']==4
    n=len(train['n'])
    # Match initial RNG state including the dropout stream between conditions.
    torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    rows=[]
    for epoch in range(epochs):
        start=time.monotonic();net.train();gate.train()
        ix=torch.randperm(n,device='cuda')
        order=hashlib.sha256(ix.cpu().numpy().tobytes()).hexdigest()
        rng=hashlib.sha256(torch.cuda.get_rng_state().cpu().numpy().tobytes()).hexdigest()
        opt.zero_grad(set_to_none=True);running=0
        for j in range(0,n,4):
            b=minibatch(train,ix[j:j+4])
            with torch.autocast('cuda',dtype=torch.bfloat16):
                terms=four_metrics(net,gate,b)
                loss=terms[0]+float(objective=='guard')*terms[1]
            (loss*(len(b['n'])/min(16,n-(j//16)*16))).backward()
            running=running+terms.detach()*len(b['n'])
            if j%16==12 or j+4>=n:
                torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
                opt.step();opt.zero_grad(set_to_none=True)
        lr=opt.param_groups[0]['lr'];sched.step()
        stats=validate(net,gate,val);obs=(running/n).cpu().numpy()
        assert np.isfinite(stats).all() and np.isfinite(obs).all()
        rec=dict(epoch=epoch+1,seed=seed,post=post,loss=objective,lr=lr,train=obs.tolist(),val=stats.tolist(),
                order=order,rng=rng,seconds=time.monotonic()-start)
        rows.append(rec)
        record(root/'epochs.jsonl',**rec)
    state=dict(graph=net.state_dict(),policy=gate.state_dict(),epoch=epochs)
    torch.save(state,root/'joint.part');(root/'joint.part').replace(root/'joint.pt')
    write_json(root/'done.json',dict(ok=True,finished=stamp(),schedule=[[r['order'],r['rng']] for r in rows],joint=sha(root/'joint.pt')))
def train_all(seed,trial=False):
    if not trial:fix()
    torch_setup(seed,.12);space(11.)
    for post in POSTS:
        if post=='specialized':
            train,val=(specialized(seed,k,trial) for k in ['train','val'])
            initialise(seed,train,val,trial)
        else:
            train,val=(load_data(seed,k) for k in ['train','val'])
            if trial:train= minibatch(train,slice(0,64));val=minibatch(val,slice(0,64))
        for key in OBJECTIVES:paired(seed,post,key,train,val,trial)
        a,b=[paths(seed,trial)/(post+'_'+k) for k in OBJECTIVES]
        for k in ['source_graph','source_budget','initial_validation','n','val']:
            x,y=[read_json(v/'config.json')[k] for v in [a,b]]
            if k=='initial_validation':np.testing.assert_allclose(x,y,atol=2.e-6)
            else:assert x==y
        assert read_json(a/'done.json')['schedule']==read_json(b/'done.json')['schedule']
    print('paired fit complete',seed,trial,flush=True)
if __name__=='__main__':
    key=sys.argv[1]
    if key=='trial':train_all(3407,True)
    else:train_all(int(key))
