"""Full factorial accounting for the exploratory post-branch study."""
from common import *
from analysis_tables import KEYS,reduce_frame,formal_pvalues,write,intervals,pair_frame,aggregate
from budgets import selected_ranks,QUOTAS
import numpy as np,pandas as pd
from branch_score import TEST,DEV,METHODS,CELLS
from branch_fit import POSTS,OBJECTIVES
GATED=['crackpath','transfer_only',*CELLS]
def allocate(root):
    x=pd.read_csv(root/'images.csv.gz')
    d=pd.read_csv(root/'decisions.csv.gz').sort_values('id',kind='stable').reset_index(drop=True)
    data={m:v.set_index('id').loc[d.id].reset_index() for m,v in x.groupby('method',sort=False)}
    assert set(data)==set(METHODS)
    main=data['bicubic']
    rank=selected_ranks(d,['policy_'+k for k in GATED])
    for q in QUOTAS:
        frames=[]
        for m in METHODS:
            if m not in GATED and q!=100:continue
            if m in GATED:
                used=(rank['policy_'+m]<=(rank.domain_n*q+50)//100)
            else:used=pd.Series(m!='bicubic',index=d.index)
            g=data[m].copy()
            g.loc[~used]=main.loc[~used]
            g['actual']=g.method
            g['method']=m;g['budget']=q;g['restored']=used.astype(int)
            assert g.id.equals(d.id)
            if m in GATED:assert (g.groupby('ds').restored.sum()==(g.groupby('ds').size()*q+50)//100).all()
            frames.append(g)
        yield q,pd.concat(frames,ignore_index=True)
def interaction(g):
    cols=['id','group','seed','ds','split']
    d={k:t.set_index(cols)[KEYS] for k,t in g[g.method.isin(CELLS)].groupby('method')}
    x=d['specialized_guard']-d['specialized_standard']
    y=d['shared_guard']-d['shared_standard']
    assert x.index.is_unique and x.index.equals(y.index)
    return pd.concat([x.reset_index().assign(method='guard_effect_specialized'),y.reset_index().assign(method='guard_effect_shared')],ignore_index=True)
def stats():
    rows=[];pair=[];dev=[];pooled={};cols=['id','group','seed','ds','split','method']+KEYS
    for seed in SEEDS:
        for folder in (DEV,TEST):
            root=folder/str(seed);index=[]
            for q,g in allocate(root):
                g['seed']=seed
                if folder==DEV:
                    for (part,m),v in g.groupby(['split','method']):
                        dev.append(dict(seed=seed,split=part,method=m,budget=q,**aggregate(v)))
                else:
                    rows.extend(reduce_frame(g,seed,'post_branch',q))
                    if q in [50,100]:pooled.setdefault(q,[]).append(g[cols])
                index.append(g[['id','budget','method','actual','restored','path_key']])
            pd.concat(index,ignore_index=True).to_csv(root/'allocation.csv.gz',index=False)
    for q,values in pooled.items():
        x=pd.concat(values,ignore_index=True)
        name='post_branch_'+str(q)
        for method,vs in [('shared_guard',['shared_standard','crackpath']),
                          ('specialized_standard',['shared_standard','crackpath','transfer_only']),
                          ('specialized_guard',['specialized_standard','shared_guard','crackpath','transfer_only']+(['finetune','bicubic'] if q==100 else [])),
                          ('transfer_only',['crackpath'])]:
            pair.extend(pair_frame(x,method,vs,name))
        pair.extend(pair_frame(interaction(x),'guard_effect_specialized',['guard_effect_shared'],name))
    write(formal_pvalues(pair),'paired_branch')
    d=pd.DataFrame(dev);write(d,'branch_development_seeds')
    write(intervals(d,['split','method','budget']),'branch_development_summary')
    table=pd.DataFrame(rows)
    write(table,'branch_seeds');agg=intervals(table);write(agg,'branch_summary')
    print(agg[(agg.scope=='ALL')&(agg.budget==100)][['method','iou_mean','connected_mean','false_link_mean','utility_mean']].round(5).to_string(index=False))
if __name__=='__main__':stats()
