"""Keep CP2 losses except the two low-order targets. Group rewards and risks always use executed masks."""
from crackpath import *
from learn import action_target
def supervised(z,b,net,mode):
    if mode=='isolated':return graph_loss(net,z,b)
    assert mode=='context'
    # b['alpha'] is the uncentred linear coefficient. Actual singleton rewards remain in b['rewards'].
    l_node=robust_regress(z['node'],b['alpha'],N_GAIN,z['valid'])
    l_edge=robust_regress(z['inter'],b['beta'],E_GAIN,z['edge_valid'])
    rewards=b['rewards'][:,:,0].float()
    choices=mask_counts(b['s'],MAX_SETS)&(z['count']>=3)
    joint=robust_regress(z['joint'],rewards-rewards[:,:1],M_GAIN,choices)
    v=b['votes'].float()
    dist=v/v.sum(-1,keepdim=True).clamp_min(1)
    w=v.new_tensor([[.8,2.,2.,.5],[.3,2.,2.,1.]])
    state=masked_mean(-(dist*w*z['state'].float().log_softmax(-1)).sum(-1),v.sum(-1)>0)
    core=l_node+(.65*l_edge+.7*joint)+.27*state
    return core+impact_loss(net,z,b)
def loss(which,net,policy,b,mode,verify=False):
    if which=='budget':
        output=policy(b['pre'],b['raw'])
        return budget_loss(policy,output,b,b['gain']),None,output
    z=net(**graph_args(b))
    main=supervised(z,b,net,mode)
    if verify:
        # Setting both projected targets to their original values recovers graph_loss bit for bit.
        y=b['rewards'][:,:,0].float()
        clone=dict(b,alpha=(y-y[:,:1])[:,1:1+MAX_N],beta=b['inter'])
        alt=supervised(z,clone,net,'context')
        torch.testing.assert_close(graph_loss(net,z,b),alt,rtol=0,atol=0)
    if which=='graph':return main,z,None
    assert which=='joint'
    out=policy(b['pre'],b['raw'])
    expected=expected_gain(net,z,b)
    val=ranking(out)*policy.cost
    pi=torch.sigmoid((val-val.detach().median())/.008)
    score=(pi*expected).mean()
    total=main+.6*budget_loss(policy,out,b,expected.detach())-6.*score+.2*(pi.mean()-.5)**2
    if verify and mode=='isolated':torch.testing.assert_close(total,joint_loss(net,policy,z,out,b),rtol=0,atol=0)
    return total,z,out
