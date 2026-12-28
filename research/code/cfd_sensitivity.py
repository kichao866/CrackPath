"""Evaluate robustness of the locked choices to the two different CFD images sharing one annotation.
Read-only with respect to model parameters, policy choices and release hashes.
"""
from common import *
from protocol import RUN_ROOT,PROTOCOL
from learn import load_data,load_heads,modeldir
from policy import ranked_value
from gate_selection import CONFIGS,score_splits
import torch
import pandas as pd
DUP={'CFD_dev_042','CFD_dev_065'}
@torch.inference_mode()
def evaluate():
    assert PROTOCOL==2
    torch.set_num_threads(1)
    release=read_json(RUN_ROOT/'release.json')
    base_grid=read_json(RUN_ROOT/'grid.json')
    base_key=base_grid[0]['key']
    base_gate=release['gate']['key']
    assert set(read_json('results/audit/photometric.json')['same_nonempty_masks'][0])==DUP
    metrics=[]; gates=[]; cache={}
    for seed in SEEDS:
        _,policy=load_heads(seed)
        for split in ['val','dev']:
            data=load_data(seed,split,'cpu')
            pred=policy(data['pre'],data['raw'])
            rows=select(split)
            with np.load(modeldir(seed)/('cal_'+split+'.npz')) as cal:
                assert cal['ids'].tolist()==[r['id'] for r in rows]
                a=cal['actions']
            y=a[:,1:,:3]-a[:,0:1,:3]
            value=np.einsum('ijk,k->ij',y,np.array([.65,.25,.10]))
            scores=np.stack([ranked_value(pred,w).numpy() for w in CONFIGS],1)
            cache[seed,split]=pd.DataFrame(rows)[['id','ds']],value,scores
    for remove in [False,True]:
        chosen={}
        for key in range(len(base_grid)):
            vals=np.zeros((3,2))
            for i,s in enumerate(SEEDS):
                for j,split in enumerate(['val','dev']):
                    meta,value,_=cache[s,split]
                    keep=~meta.id.isin(DUP if remove else set())
                    vals[i,j]=value[keep,key].mean()
            rep=vals@np.array([.7,.3])
            chosen[key]=float(rep.mean()-.2*rep.std(ddof=1))
            metrics.append(dict(exclude_shared_masks=int(remove),key=key,score=chosen[key],source_val=vals[:,0].mean(),cfd=vals[:,1].mean()))
        best=max(chosen,key=chosen.get)
        if not remove:
            assert best==base_key
            assert abs(chosen[best]-base_grid[0]['selection'])<1e-7
        for setting,pick in [('fixed',base_key),('reselected',best)]:
            observations=[]
            for (s,split),(meta,value,scores) in cache.items():
                keep=~meta.id.isin(DUP if remove else set())
                m=meta.loc[keep].reset_index(drop=True)
                val=value[keep,pick]
                for j in range(scores.shape[1]):
                    q=m.assign(priority=scores[keep,j])
                    order=q.sort_values(['priority','id'],ascending=[False,True])
                    rank=order.groupby('ds').cumcount().sort_index()+1
                    for b in (25,50,75):
                        cap=(m.groupby('ds').id.transform('count')*b+50)//100
                        mask=(rank<=cap).to_numpy()
                        observations.append(dict(seed=s,split=split,key=j,quota=b,value=float((val*mask).mean())))
            ranked=score_splits(pd.DataFrame(observations))
            if not remove:
                assert ranked[0]['key']==base_gate
                assert abs(ranked[0]['score']-release['gate']['score'])<1e-7
            for rank,r in enumerate(ranked,1):
                gates.append(dict(exclude_shared_masks=int(remove),graph_mode=setting,graph_key=pick,graph_score=chosen[pick],gate_rank=rank,
                                  gate_key=r['key'],gate_score=r['score'],gate_val=r['source_val'],gate_cfd=r['cfd_dev']))
    out=Path('results/development_report')
    pd.DataFrame(metrics).to_csv(out/'cfd_graph_sensitivity.csv',index=False)
    gr=pd.DataFrame(gates)
    gr.to_csv(out/'cfd_gate_sensitivity.csv',index=False)
    summary=gr[gr.gate_rank==1].to_dict('records')
    write_json(out/'cfd_sensitivity.json',dict(original_n=118,sensitivity_n=116,omitted=sorted(DUP),locked=[base_key,base_gate],best=summary))
    print(gr[gr.gate_rank==1].to_string(index=False))
if __name__=='__main__':evaluate()
