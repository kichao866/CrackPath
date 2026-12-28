"""Check counterfactual labels, pixel conservation, route states and representability."""
from common import *
from metrics import reference
from operations import MAX_N,MAX_E,MAX_SETS,make_graph,apply
from paired import directory,unpack,cachekey
from learn import create,load_data,graph_args,minibatch,load_heads
from policy import choose,ranked_value
from protocol import PROTOCOL,RUN_ROOT
from torch_geometric.nn import GINEConv
import torch
import pandas as pd
import argparse
@torch.inference_mode()
def verify_model(seed):
    assert PROTOCOL==2
    h,b=load_heads(seed)
    data=load_data(seed,'val','cpu')
    d=minibatch(data,slice(0,32))
    args=graph_args(d)
    assert len([m for m in h.modules() if isinstance(m,GINEConv)])==2
    other=create('matched')
    hcount=sum(p.numel() for p in h.parameters())
    assert hcount==sum(p.numel() for p in other.parameters())
    z=h(**args)
    # Replacing invalid edges with arbitrary feature values and valid node indices
    # cannot modify action scores, including when the first node is active.
    test={k:v.clone() for k,v in args.items()}
    pad=~z['edge_valid']
    test['pair'][pad]=torch.randint(0,MAX_N,test['pair'][pad].shape)
    test['edge'][pad]=torch.randn_like(test['edge'][pad])*10
    alt=h(**test)
    for k in ('node','inter','node_sum','pair_sum','group'):
        torch.testing.assert_close(z[k],alt[k],rtol=2e-5,atol=2e-6)
    for m in ['independent','pair','multi']:
        action,score=choose(h,d,dict(mix=.60,safety=.25),style=m)
        assert torch.isfinite(score).all()
        assert (action < (1<<d['n'])).all()
    y=b(d['pre'],d['raw']);assert torch.isfinite(y).all() and (y[:,5]>0).all()
    assert (y[:,1:5]>=0).all() and (y[:,1:5]<=1).all()
    return dict(seed=seed,graph=hcount,matched=hcount,policy=sum(p.numel() for p in b.parameters()),GINEConv=2,
                changed_padding='equivalent',finite=True,quota_only_inputs=['pre','raw'])
def check(seed,split):
    rows=select(split);base=Path('runs/graph_data')/str(seed)
    q=np.load(base/(split+'.npz'))
    uid=q['id'].tolist();assert [r['id'] for r in rows]==uid
    n=q['n'];e=q['e'];s=q['s'];sub=q['sub'];pair=q['pair'];rewards=q['rewards'];state=q['state_counts']
    assert np.all((n<=MAX_N)&(e<=MAX_E)&(s<=MAX_SETS)&(s>=1+n+e))
    assert np.all(sub[:,0]==0)
    assert (np.all((sub>=0)&(sub<(1<<n[:,None]))))
    assert np.allclose(rewards[:,0],q['base'])
    single=rewards[:,1:MAX_N+1]-rewards[:,0:1]
    r,c=np.nonzero(np.arange(MAX_N)<n[:,None])
    assert np.all(sub[r,1+c]==(1<<c))
    delta=single[r,c]
    area=np.expm1(q['x'][r,c,1])
    error=np.max(np.abs(np.abs(delta[:,7])+np.abs(delta[:,8])-area),initial=0)
    assert error<.5
    r,c=np.nonzero(np.arange(MAX_E)<e[:,None])
    i,j=pair[r,c].T
    assert np.all((i>=0)&(i<j)&(j<n[r]))
    idx=n[r]+1+c
    assert np.all(sub[r,idx]==((1<<i)|(1<<j)))
    utility=rewards[:,:,0].astype(float)
    I=utility[r,idx]-utility[r,1+i]-utility[r,1+j]+utility[r,0]
    residual=np.max(np.abs(I-q['inter'][r,c]),initial=0)
    assert residual<2e-6
    route=pd.read_csv(base/(split+'_paths.csv.gz'))
    vec=pd.crosstab(route.image,[route.negative,route.state]).reindex(index=uid,columns=pd.MultiIndex.from_product([[0,1],range(4)]),fill_value=0)
    assert np.array_equal(vec.to_numpy().reshape(-1,2,4),state)
    # Rebuild actual masks outside the native batched evaluator and compare every score.
    folder=directory('segformer',seed);threshold=read_json(folder/'meta.json')['thr']
    candidates=0
    for k in np.linspace(0,len(rows)-1,6,dtype=int):
        item=rows[k];rgb,y=read_pair(item)
        p,post,f,g=unpack(folder/cachekey(item))
        graph,op,m0,m1=make_graph(p,post,f,g,degrade(rgb,item['id']),threshold)
        assert np.array_equal(graph['sets'],sub[k,:s[k]])
        ref=reference(y)
        for t,w in enumerate(graph['sets']):
            mask=apply(m0,op,int(w))
            values=np.array(ref.quick(mask)[0])
            np.testing.assert_allclose(values,rewards[k,t],rtol=1.e-6,atol=1.e-5)
            candidates+=1
    counts=np.bincount([int(w).bit_count() for v,j in zip(sub,s) for w in v[:j]],minlength=MAX_N+1)
    assert np.all(counts[:3]==[len(n),n.sum(),e.sum()])
    best=np.where(np.arange(MAX_SETS)<s[:,None],utility,-np.inf).max(1)
    return dict(seed=seed,split=split,images=len(rows),paths=len(route),states=state.sum(0).tolist(),nodes=int(n.sum()),edges=int(e.sum()),
        evaluated_masks=int(s.sum()),nonempty=int(s.sum()-len(rows)),multis=int(counts[3:].sum()),cardinalities=counts.tolist(),replayed_masks=candidates,
        max_area_roundtrip_error=float(error),max_interaction_residual=float(residual),
        within_candidates_oracle_gain=float(np.mean(best-utility[:,0])),positive_I=int((I>1.e-5).sum()),negative_I=int((I< -1.e-5).sum()),
        near_zero_I=int((np.abs(I)<=1.e-5).sum()))
if __name__=='__main__':
    torch.set_num_threads(1)
    p=argparse.ArgumentParser();p.add_argument('--heads',action='store_true');a=p.parse_args()
    output=Path('results/audit')
    if a.heads:
        stats=[verify_model(s) for s in SEEDS]
        write_json(output/'networks.json',stats);print(stats)
    else:
        stats=[]
        for s in SEEDS:
            for split in ('train','val','dev'):
                v=check(s,split);stats.append(v)
                print(s,split,v['replayed_masks'],v['max_interaction_residual'],flush=True)
        write_json(output/'supervision.json',stats)
