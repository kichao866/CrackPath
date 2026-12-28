"""Study sensitivity to scene sampling, conditional on the three fitted seeds.
Use the same stratified bootstrap resamples for all methods and metrics.
"""
from common import *
from analysis_tables import load,write
from budgets import MAIN
import pandas as pd,sys
PLAN=read_json('code/analysis_plan.json')
CFG=PLAN['cluster_sensitivity']
def contrasts(data,a,others,metrics):
    # Pair within the exact same tile and start. Only complete three-seed rows are retained.
    keys=['ds','group','id','seed']
    values=data.set_index(['method']+keys)[metrics]
    assert values.index.is_unique
    d=values.loc[a].copy().sort_index()
    assert (d.groupby(level=keys[:-1]).size()==3).all()
    tables={}
    for b in others:
        y=values.loc[b].sort_index()
        assert y.index.equals(d.index)
        delta=d-y
        group=delta.groupby(level=keys[:-1])
        tables[b]=group.mean().where(group.count()==3)
    return pd.concat(tables,axis=1)
def ratio(num,den):
    return np.divide(num,den,out=np.full_like(num,np.nan,dtype='float64'),where=den>0)
def scene_draws(x,rng,n):
    group=x.groupby(level='group')
    sums=group.sum().to_numpy(float)
    counts=group.count().to_numpy(float)
    totals=counts.sum(0)
    mean=ratio(sums.sum(0),totals)
    k=len(sums)
    assert k>0
    draw=[]
    for j in range(0,n,250):
        weight=rng.multinomial(k,np.full(k,1./k),size=min(250,n-j)).astype(float)
        draw.append(ratio(weight@sums,weight@counts))
    return mean,np.concatenate(draw),totals,(counts>0).sum(0),k
def summarise(data,a,others,metrics,experiment,n):
    all_deltas=contrasts(data,a,others,metrics)
    groups=sorted(set(all_deltas.index.get_level_values('ds')))
    stats={}
    for d in groups:
        # Re-initialisation by dataset gives identical group draws across experiments.
        sub=all_deltas.xs(d,level='ds',drop_level=False)
        stats[d]=scene_draws(sub,np.random.default_rng(CFG['random_seed']+digest(d)),n)
    views={d:[d] for d in groups}
    if set(groups)==set(DOMAINS+EXTERNAL):
        views.update(ID=list(DOMAINS),OOD=list(PRIMARY_EXTERNAL),ALL=list(DOMAINS+PRIMARY_EXTERNAL))
    for scope,domains in views.items():
        six=[stats[d] for d in domains]
        raw,boot,complete,valid,total=map(np.stack,zip(*six))
        for weighting in (['images','datasets'] if len(domains)>1 else ['images']):
            factors=complete if weighting=='images' else (complete>0).astype(float)
            w=ratio(factors,factors.sum(0))
            est=(w*np.where(factors>0,raw,0.)).sum(0)
            simulated=(w[:,None,:]*np.where(factors[:,None,:]>0,boot,0.)).sum(0)
            for i,(b,m) in enumerate(all_deltas.columns):
                mask=np.isfinite(simulated[:,i])
                v=simulated[mask,i]
                if not len(v):continue
                lo,hi=np.quantile(v,[.025,.975])
                yield dict(experiment=experiment,scope=scope,weight=weighting,A=a,B=b,metric=m,
                    domains=int((complete[:,i]>0).sum()),groups_total=int(total.sum()),groups_eligible=int(valid[:,i].sum()),
                    images_eligible=int(complete[:,i].sum()),delta=est[i],lo95_group=lo,hi95_group=hi,
                    bootstrap_sd=np.std(v,ddof=1),draws_valid=len(v),draws_total=n)
def sensitivity(x,method,controls,scope_name,n):
    return list(summarise(x,method,controls,CFG['metrics'],scope_name,n))
def run():
    assert (Path('runs/crackpath2/release.json')).is_file()
    out=[]
    data=load(Path('results/main')/MAIN)
    out+=sensitivity(data,PLAN['primary']['method'],CFG['comparators'],'repair',CFG['bootstrap_draws'])
    from budgets import assemble
    parts=[]
    for seed in SEEDS:
        parts.extend(v for v in assemble(seed) if v.experiment.iloc[0]=='policies' and v.budget.iloc[0]==50)
    out+=sensitivity(pd.concat(parts,ignore_index=True),'budget',['random','direct_gain','global_entropy','local_entropy','low_confidence'],'policies50',CFG['bootstrap_draws'])
    df=pd.DataFrame(out)
    main=df[(df.weight=='images')&(df.scope=='ALL')&(df.B=='bicubic')]
    assert len(main)==len(CFG['metrics'])
    src=pd.read_csv('results/stats/paired_graph.csv')
    for y in main.itertuples():
        r=src[(src.experiment=='repair')&(src.scope=='ALL')&(src.A=='crackpath')&(src.B=='bicubic')&(src.metric==y.metric)].iloc[0]
        assert r.n_complete_images==y.images_eligible
        if y.metric in ['iou','dice','cldice','utility','connected','false_link']:
            np.testing.assert_allclose(y.delta,r.delta_A_minus_B,atol=2.e-9)
    write(df,'cluster_bootstrap')
    print(main[['A','B','metric','delta','lo95_group','hi95_group']].round(6).to_string(index=False))
def unit():
    rows=[]
    for s in SEEDS:
        for i,v in enumerate([1.,1.,3.,5.]):
            for m in ['a','b']:
                rows.append(dict(ds='demo',group=str(max(i,1)),id=i,seed=s,method=m,
                     score=5.+(v if m=='a' else 0.),x=np.nan if i==3 and s==42 else (1. if m=='a' else 0.)))
    x=pd.DataFrame(rows)
    a,b=list(summarise(x,'a',['b'],['score','x'],'demo',500))
    assert a['delta']==2.5 and a['groups_eligible']==3 and a['lo95_group']<2.5<a['hi95_group']
    assert b['images_eligible']==3 and b['lo95_group']==b['hi95_group']==1. and b['draws_valid']<500
    print('cluster resampling passed')
if __name__=='__main__':
    unit()
    if '--unit' not in sys.argv:run()
