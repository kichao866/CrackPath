"""Equal supported neural arithmetic and measured end-to-end time controls.
Mixing probabilities use measured costs alone. Do not sort by accuracy or
extrapolate. This models choosing between two complete quota policies.
"""
from common import *
from analysis_tables import write,scopes,pair_frame,formal_pvalues,intervals,aggregate,NAMES
from budgets import POLICIES,QUOTAS,assemble,measure
import sys,pandas as pd
def bracket(costs,target,reference=False):
    # Keep the reference as its real 50% run even with noisy, nearly tied timings.
    if reference:
        assert np.isclose(costs[50],target)
        return 50,50,0.
    lower=[q for q in QUOTAS if costs[q]<=target]
    higher=[q for q in QUOTAS if costs[q]>=target]
    if not lower or not higher:return None
    lo=max(lower,key=lambda q:(costs[q],-abs(q-50)))
    hi=min(higher,key=lambda q:(costs[q],abs(q-50)))
    if lo==hi:return lo,hi,0.
    assert costs[lo]<costs[hi]
    w=(target-costs[lo])/(costs[hi]-costs[lo])
    assert 0.<=w<=1. and np.isclose(target,(1.-w)*costs[lo]+w*costs[hi])
    return lo,hi,float(w)
def mixture(a,b,w):
    assert a.id.equals(b.id)
    if w==0:return a.copy()
    if w==1:return b.copy()
    cols=NAMES+['restored']+[p+f'{i:02b}' for p in ['p','n'] for i in range(4)]
    result=a.drop(columns=cols).copy()
    return result.join(a[cols]*(1.-w)+b[cols]*w)
def profile(seed):
    folder=Path('results/efficiency')/str(seed)
    return {k:read_json(folder/(k+'.json'))['flops']/1.e9 for k in ('policy','direct_gain','segformer','real','graph')}
def GF(profile,policy,g,q):
    rank=(profile['policy'] if policy=='budget' else profile['direct_gain'] if policy=='direct_gain' else 0.) if q in [25,50,75] else 0.
    return profile['segformer']+rank+g.restored.mean()*sum(profile[k] for k in ('real','segformer','graph'))
def controls(seed,hardware):
    model=profile(seed)
    data={(v.method.iloc[0],int(v.budget.iloc[0])):v for v in assemble(seed) if v.experiment.iloc[0]=='policies'}
    assert len(data)==30
    ix={name:g.index for name,g in scopes(data['budget',50])}
    for scope,subset in ix.items():
        group={k:v.loc[subset] for k,v in data.items()}
        for metric in ['estimated_gflop','observed_ms']:
            exp='matched_'+metric
            costs={}
            for method in POLICIES:
                c={}
                for q in QUOTAS:
                    if metric=='estimated_gflop':c[q]=GF(model,method,group[method,q],q)
                    else:c[q]=hardware[seed,('budget' if q in (0,100) else method),q]
                costs[method]=c
            target=costs['budget'][50]
            for method,c in costs.items():
                match=bracket(c,target,method=='budget')
                if match is None:
                    yield None,dict(experiment=exp,scope=scope,method=method,seed=seed,target=target,matched=False)
                    continue
                lo,hi,w=match
                output=mixture(group[method,lo],group[method,hi],w)
                meta=dict(experiment=exp,scope=scope,method=method,seed=seed,target=target,matched=True,
                    quota_low_cost=lo,quota_high_cost=hi,low_cost=c[lo],high_cost=c[hi],fraction_high=w,
                    matched_percent=(1.-w)*lo+w*hi,**aggregate(output))
                yield output,meta
def run():
    from analysis_tables import compare,KEYS
    t=measure();cols=t[t.bs==4]
    hardware={(r.seed,r.selector,r.budget):r.mean_ms for r in cols.itertuples()}
    vals=[];out={};tests=[]
    for seed in SEEDS:
        for mixed,meta in controls(seed,hardware):
            vals.append(meta)
            if mixed is None:continue
            out.setdefault((meta['experiment'],meta['scope']),[]).append(mixed[['id','group','method','seed']+KEYS])
    df=pd.DataFrame(vals)
    assert len(df)==len(SEEDS)*10*6*2
    write(df,'equal_cost_seeds')
    summ=intervals(df[df.matched].drop(columns='matched'),['experiment','scope','method'])
    write(summ,'equal_cost_summary')
    for (exp,scope),parts in out.items():
        frame=pd.concat(parts,ignore_index=True)
        for method in POLICIES[:-1]:
            if frame[frame.method==method].seed.nunique()<3:continue
            tests.extend(compare(frame,'budget',method,exp,scope))
    write(formal_pvalues(tests),'paired_equal_cost')
    print('cost checks',len(df),'out of range',int((~df.matched).sum()),flush=True)
def unit():
    v={0:4,25:8,50:11,75:10,100:16}
    assert bracket(v,3) is None and bracket(v,17) is None
    assert bracket(v,11,True)==(50,50,0.) and bracket(v,10.5)==(75,50,.5)
    assert bracket(dict.fromkeys(QUOTAS,7),7)==(50,50,0.)
    print('cost brackets OK')
if __name__=='__main__':
    unit()
    if '--unit' not in sys.argv:run()
