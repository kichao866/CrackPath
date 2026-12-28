"""Pre-restoration priority. Fit one fixed set of coefficients on source validation and CFD development.
The regression weights are shared by all three initialisations. No held-out IDs are read.
"""
from common import *
from protocol import RUN_ROOT,PROTOCOL
from learn import load_data,load_heads,modeldir
from policy import ranked_value
import torch
import pandas as pd
# Coefficients of raw change, positive minus break, removed minus false, and Dice change.
# The predicted return from the local policy always has coefficient one.
CONFIGS=[[0.,.010,.006,.015],[0.,.040,.030,.060],[0.,0.,0.,0.],[0.,.005,.002,0.],
         [.01,.015,.007,.005],[.03,.015,.025,.020],[.08,.020,.025,.030],[0.,.010,.025,.020]]
def score_splits(df):
    def blend(g):
        source=g[g.split=='val'].value.mean()
        cfd=g[g.split=='dev'].value.mean()
        return .7*source+.3*cfd
    values=[]
    for i,group in df.groupby('key'):
        by_seed=[blend(g) for _,g in group.groupby('seed')]
        values.append(dict(key=int(i),weights=CONFIGS[int(i)],mean=float(np.mean(by_seed)),score=float(np.mean(by_seed)-.2*np.std(by_seed,ddof=1)),
            source_val=float(group[group.split=='val'].value.mean()),cfd_dev=float(group[group.split=='dev'].value.mean())))
    return sorted(values,key=lambda g:-g['score'])
@torch.inference_mode()
def calibrate(replay=None,persist=True):
    out=Path('results/development_report');out.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1)
    key=read_json(RUN_ROOT/'grid.json')[0]['key']
    records=[]
    for seed in SEEDS:
        graph,policy=load_heads(seed,replay=replay)
        for split in ['val','dev']:
            data=load_data(seed,split,'cpu');q=np.load(modeldir(seed)/('cal_'+split+'.npz'))
            rows=select(split)
            assert q['ids'].tolist()==[r['id'] for r in rows]
            meta=pd.DataFrame(rows)[['id','ds']].copy()
            base=q['actions'][:,0]
            delta=q['actions'][:,key+1]-base
            value=.65*delta[:,0]+.25*delta[:,1]+.10*delta[:,2]
            outputs=policy(data['pre'],data['raw'])
            for j,w in enumerate(CONFIGS):
                priority=ranked_value(outputs,w).numpy()
                meta['priority']=priority
                assert np.isfinite(priority).all()
                ordered=meta.sort_values(['priority','id'],ascending=[False,True])
                rank=ordered.groupby('ds').cumcount().sort_index()+1
                for b in (25,50,75):
                    k=(meta.groupby('ds').id.transform('count')*b+50)//100
                    mask=(rank<=k).to_numpy()
                    assert mask.any()
                    records.append(dict(seed=seed,split=split,key=j,quota=b,value=float(np.mean(value*mask)),
                                        gain=float(np.mean(delta[:,0]*mask)),iou=float(np.mean(delta[:,1]*mask)),
                                        random_expectation=float((value*k.to_numpy()/meta.groupby('ds').id.transform('count').to_numpy()).mean()),
                                        images=len(mask),selected=int(mask.sum())))
    df=pd.DataFrame(records);v=score_splits(df)
    if not persist:return df,v
    df.to_csv(out/f'gate_p{PROTOCOL}.csv',index=False)
    write_json(RUN_ROOT/'policy_grid.json',v)
    f=RUN_ROOT/'gate.json'
    if f.exists():assert read_json(f)==v[0],'priority was already frozen'
    write_json(f,v[0])
    print('priority',v[:2])
    return df,v
if __name__=='__main__':calibrate()
