"""Graph → policy → joint optimisation. Train/validation only. Domain development evaluated separately."""
from common import *
from protocol import RUN_ROOT,PROTOCOL,REVISION
import argparse,sys,torch
from crackpath import *
from examples import example_path
VARIANTS={'full':{},'no_state':{'state':False},'no_I':{},'matched':{'matched':True},'no_graph':{'independent':True},
          'plain':{'independent':True,'state':False}}
def create(name):
    net=PathGraph(**VARIANTS[name])
    net.remove_I=name=='no_I'
    return net
def modeldir(seed):return RUN_ROOT/str(seed)
def load_data(seed,split,device='cuda',tiny=False):
    if tiny:q=Path('tmp/graphs.npz')
    else:q=example_path(seed)/(split+'.npz')
    with np.load(q) as a:
        if not tiny:assert a['id'].tolist()==[r['id'] for r in select(split)]
        return {k:torch.from_numpy(a[k]).to(device) for k in a if k not in ('id',)}
def minibatch(data,idx):return {k:v[idx] for k,v in data.items()}
def action_target(model,z,b):
    scores=utility_estimate(model,z)
    ok=mask_counts(b['s'],MAX_SETS)
    score=scores.masked_fill(~ok,-1e6)
    choice=score.argmax(1)
    true=(b['rewards'][:,:,0]-b['base'][:,:1])
    return true.gather(1,choice[:,None]).squeeze(1)
@torch.inference_mode()
def gain_labels(net,d):
    net.eval();results=[]
    for i in range(0,len(d['n']),100):
        b=minibatch(d,slice(i,i+100))
        z=net(**graph_args(b));results.append(action_target(net,z,b))
    return torch.cat(results)
def forward_step(which,net,policy,b):
    if which=='graph':
        z=net(**graph_args(b))
        return graph_loss(net,z,b),z,None
    if which in ('budget','direct'):
        out=policy(b['pre'],b['raw'])
        return budget_loss(policy,out,b,b['gain']),None,out
    if which=='joint':
        z=net(**graph_args(b));out=policy(b['pre'],b['raw'])
        return joint_loss(net,policy,z,out,b),z,out
    raise KeyError(which)
@torch.inference_mode()
def valid(which,net,policy,d):
    net.eval()
    if policy is not None:policy.eval()
    losses=[];utility=[];ranks=[]
    for start in range(0,len(d['n']),64):
        b=minibatch(d,slice(start,start+64))
        loss,z,out=forward_step(which,net,policy,b)
        losses.append(loss.repeat(len(b['n'])))
        utility.append(action_target(net,z,b) if z is not None else b['gain'])
        if out is not None:ranks.append(out[:,0] if policy.direct else ranking(out))
    loss=torch.cat(losses).mean().item();gain=torch.cat(utility)
    ret=dict(val_loss=loss,mean_actual=gain.mean().item(),positive_fraction=(gain>0).float().mean().item())
    if ranks:
        indices=torch.cat(ranks).argsort(descending=True,stable=True)
        ret['half_actual']=(gain[indices[:len(gain)//2]].sum()/len(gain)).item()
    return ret
def stage(which,net,policy,train,val,path,epochs,lr=6.e-4):
    if (path/(which+'.pt')).is_file():
        saved=torch.load(path/(which+'.pt'),weights_only=True,map_location='cpu')
        if 'graph' in saved:net.load_state_dict(saved['graph'])
        if 'policy' in saved:policy.load_state_dict(saved['policy'])
        return
    graph=which in ('graph','joint')
    pred=which!='graph'
    params=(list(net.parameters()) if graph else [])+(list(policy.parameters()) if pred else [])
    optimizer=torch.optim.AdamW(params,lr=lr,weight_decay=.01,fused=True)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=max(epochs,2),eta_min=lr*.12)
    n=len(train['n']);idx=torch.arange(n,device='cuda')
    best=1e6;best_epoch=0
    for epoch in range(epochs):
        t=time.perf_counter()
        if graph:net.train()
        if pred:policy.train()
        shuffle=idx[torch.randperm(n,device='cuda')]
        optimizer.zero_grad(set_to_none=True)
        running=0
        for i in range(0,n,4):
            b=minibatch(train,shuffle[i:i+4])
            with torch.autocast('cuda',dtype=torch.bfloat16):
                loss,_,_=forward_step(which,net,policy,b)
            group=min(16,n-(i//16)*16)
            (loss*(len(b['n'])/group)).backward()
            running+=loss.detach()*len(b['n'])
            if i%16==12 or i+4>=n:
                torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
                optimizer.step();optimizer.zero_grad(set_to_none=True)
        sch.step()
        stats=valid(which,net,policy,val)
        key=stats['val_loss']-(3.5*stats['mean_actual'] if graph else 0)-2.*stats.get('half_actual',0.)
        if key<best:
            best=key;best_epoch=epoch+1
            state=dict(epoch=best_epoch,stats=stats)
            if graph:state['graph']={k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
            if pred:state['policy']={k:v.detach().cpu().clone() for k,v in policy.state_dict().items()}
        record(path/'epochs.jsonl',stage=which,epoch=epoch+1,train_loss=running.item()/n,best_epoch=best_epoch,seconds=time.perf_counter()-t,**stats)
    if graph:net.load_state_dict(state['graph'])
    if pred:policy.load_state_dict(state['policy'])
    torch.save(state,path/(which+'.part'));(path/(which+'.part')).replace(path/(which+'.pt'))
def fit(seed,variant,train,val,smoke=False):
    torch_setup(seed,.17);space(9.)
    path=(modeldir(seed) if not smoke else Path('tmp/graph_try'+str(PROTOCOL)))/variant
    path.mkdir(exist_ok=True,parents=True)
    if (path/'done.json').exists():return
    net=create(variant).cuda();net.fit_norm(train)
    policy=BudgetNet().cuda();policy.fit_norm(train)
    epochs=([18,12,6] if REVISION else [14,10,5]) if not smoke else [1,1,1]
    config=dict(protocol=PROTOCOL,variant=variant,seed=seed,stages=['graph','budget','joint'],epochs=epochs,batch_size=4,accumulation=4,
                optimizer='AdamW',lr=[6e-4,6e-4,1.5e-4],precision='AMP-bfloat16',n=len(train['n']),val=len(val['n']),
                parameters=sum(x.numel() for x in net.parameters()),policy_parameters=sum(x.numel() for x in policy.parameters()))
    write_json(path/'config.json',config)
    print(config,flush=True)
    stage('graph',net,None,train,val,path,epochs[0])
    for d in (train,val):d['gain']=gain_labels(net,d)
    stage('budget',net,policy,train,val,path,epochs[1])
    stage('joint',net,policy,train,val,path,epochs[2],lr=1.5e-4)
    if variant=='full':
        direct=BudgetNet(direct=True).cuda();direct.fit_norm(train)
        for d in (train,val):d['gain']=gain_labels(net,d)
        stage('direct',net,direct,train,val,path,epochs[1])
    write_json(path/'done.json',{'ok':True})
def replay_enabled():
    f=RUN_ROOT/'replay_choice.json'
    return bool(REVISION and f.exists() and read_json(f)['adopt'])
def load_heads(seed,variant='full',stage_name='joint',device='cpu',replay=None):
    path=modeldir(seed)/variant
    net=create(variant);budget=BudgetNet()
    blob=torch.load(path/(stage_name+'.pt'),map_location='cpu',weights_only=True)
    net.load_state_dict(blob['graph'])
    if 'policy' not in blob:blob=torch.load(path/'budget.pt',map_location='cpu',weights_only=True)
    use=replay_enabled() if replay is None else replay
    if use and stage_name=='joint' and variant in ('full','plain','no_graph','no_state'):
        blob=torch.load(path/'replay/budget.pt',map_location='cpu',weights_only=True)
    budget.load_state_dict(blob['policy'])
    return net.eval().to(device),budget.eval().to(device)
def load_direct(seed,device='cpu',replay=None):
    use=replay_enabled() if replay is None else replay
    d=BudgetNet(True)
    file='full/replay/direct.pt' if use else 'full/direct.pt'
    d.load_state_dict(torch.load(modeldir(seed)/file,map_location='cpu',weights_only=True)['policy'])
    return d.eval().to(device)
def main():
    p=argparse.ArgumentParser()
    p.add_argument('seed',type=int);p.add_argument('--variants',nargs='+',choices=VARIANTS,default=['full'])
    p.add_argument('--smoke',action='store_true')
    a=p.parse_args()
    torch_setup(a.seed,.17)
    train=load_data(a.seed,'train',tiny=a.smoke);val=load_data(a.seed,'val',tiny=a.smoke)
    for v in a.variants:fit(a.seed,v,train,val,a.smoke)
if __name__=='__main__':main()
