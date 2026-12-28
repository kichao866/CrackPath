"""Cost-matched comparison of complete inference pipelines, supplementary to the fixed budget analysis.
Choose an attainable envelope per competitor and seed, never extrapolate.
"""
from common import *
from analysis_tables import write,intervals,formal_pvalues,scopes,load,TABLE,KEYS
from paired_endpoints import IDX,STATIC,pack
from budgets import MAIN,assemble
from scipy.stats import t
from statsmodels.stats.multitest import multipletests
import pandas as pd,sys
BASE='bicubic'
CP=[BASE,'crackpath50','crackpath100']
DEVICE=['ms_image','neural_gflop']
OTHER=['direct_lr','real','swinir','learned_fusion','closing','geometry','union','unet','unetpp','fpn','deeplab','cldice','scnp','facs','geo','finetune','upper_hr']
def cost_weights(costs,name):
    """Try to compare a standalone method at its actual cost, up to the cost of full CrackPath.
    Above that ceiling evaluate a random mixture with bicubic, not a truncated run.
    """
    c0,half,c1=(float(costs[k]) for k in CP);alt=float(costs[name])
    out=dict(bicubic_cost=c0,half_cost=half,full_cost=c1,competitor_cost=alt,matched=False)
    if not c0<half<c1:return dict(out,reason='reference_order')
    if alt<c0-1.e-10:return dict(out,reason='below_reference_range')
    target=min(c1,max(alt,c0))
    if target<=half:lo,hi=0,1
    else:lo,hi=1,2
    weight=(target-costs[CP[lo]])/(costs[CP[hi]]-costs[CP[lo]])
    p=(target-c0)/(alt-c0) if alt>c1 else 1.
    assert 0.<=p<=1. and 0.<=weight<=1.
    assert np.isclose(target,(1-p)*c0+p*alt,rtol=1e-11,atol=1e-10)
    assert np.isclose(target,(1.-weight)*costs[CP[lo]]+weight*costs[CP[hi]],rtol=1e-11)
    return dict(out,matched=True,reason='above_ceiling_mix' if p<1 else 'attainable',target=target,
                lower=CP[lo],higher=CP[hi],fraction_high=weight,fraction_competitor=p,reference_budget_pct=(lo+weight)*50)
def outcomes(seed):
    def read(root):
        return pd.read_csv(Path(root)/str(seed)/'images.csv.gz',usecols=lambda k:k in IDX+STATIC)
    r=read(Path('results/main')/MAIN)
    r=r[r.split.isin(['test','external'])]
    result={}
    for name,g in r.groupby('method'):
        if name in OTHER+['bicubic','crackpath']:result[name]=g
    result['crackpath100']=result.pop('crackpath')
    result['crackpath50']=next(z for z in assemble(seed) if z.experiment.iloc[0]=='policies' and z.method.iloc[0]=='budget' and z.budget.iloc[0]==50)
    w=read('results/transfer/segformer_x4_plain_swin')
    result['swinir']=w[w.split.isin(['test','external'])&(w.method=='swinir')]
    for name in OTHER:
        if name in result:continue
        df=read(Path('results/segmentation')/name)
        result[name]=df[df.split.isin(['test','external'])&(df.method==name)]
    assert set(result)==set(CP+OTHER)
    info=result['bicubic'].set_index('id').sort_index()[['ds','group','split']]
    assert len(info)==5801 and info.index.is_unique
    scores={}
    for m,g in result.items():
        q=g.set_index('id').sort_index()
        pd.testing.assert_frame_equal(info,q[info.columns])
        scores[m]=q[STATIC].astype(float)
    return info,scores
def mixture(a,b,w):
    if w==1:return b
    if w==0:return a
    return (1.-w)*a+w*b
def compare_costs(speeds):
    direct=[];results=[];pairs=[]
    for seed in SEEDS:
        info,d=outcomes(seed)
        meta=info.reset_index().assign(seed=seed)
        scopes0={s:g.id for s,g in scopes(meta)}
        cost=speeds[(speeds.seed==seed)&(speeds.bs==4)].set_index('method')
        for unit in DEVICE:
            for alt in OTHER:
                params=cost_weights(cost[unit],alt)
                direct.append(dict(seed=seed,metric=unit,method=alt,**params))
                if not params['matched']:continue
                a=mixture(d[params['lower']],d[params['higher']],params['fraction_high'])
                b=mixture(d[BASE],d[alt],params['fraction_competitor'])
                for scope,ix in scopes0.items():
                    aa=a.loc[ix];bb=b.loc[ix]
                    v=aa-bb
                    for key in STATIC:
                        use=v[key].notna()
                        if not use.any():continue
                        results.append(dict(seed=seed,cost=unit,method=alt,scope=scope,metric=key,images=int(use.sum()),
                             target=params['target'],reference=aa.loc[use,key].mean(),comparator=bb.loc[use,key].mean(),delta=v.loc[use,key].mean()))
                for label,frame in [('crackpath',a),('competitor',b)]:
                    pairs.append(info.join(frame).reset_index().assign(method=label,seed=seed,metric=unit,system=alt))
    z=pd.DataFrame(results)
    write(pd.DataFrame(direct),'system_cost_settings')
    write(z,'system_cost_seeds')
    ag=intervals(z,['cost','method','scope','metric'])
    ag['complete_triplet']=ag.seed_count.eq(3)
    write(ag,'system_cost_summary')
    frame=pd.concat(pairs,ignore_index=True)
    stats=[]
    for (unit,alt),g in frame.groupby(['metric','system']):
        if g.seed.nunique()!=3:continue
        for r in pack(g,'system_'+unit,'crackpath',['competitor'],STATIC):
            r.update(B=alt)
            stats.append(r)
    final=formal_pvalues(stats)
    ok=ag[ag.complete_triplet].copy()
    ok['experiment']='system_'+ok.cost
    valid=final.merge(ok.rename(columns={'method':'B'}),on=['scope','B','metric','experiment'],validate='one_to_one')
    assert len(final)==len(valid)>0
    np.testing.assert_allclose(valid.delta_A_minus_B,valid.delta_mean,rtol=1.e-9,atol=1.e-8)
    write(final,'paired_system_cost')
    print('matched pipelines',len(direct),'settings',len(stats),'comparisons',flush=True)
def system_differences():
    tab=pd.read_csv(TABLE/'inference_seeds.csv')
    assert len(tab)==len(CP+OTHER)*2*3
    assert set(tab.method)==set(CP+OTHER)
    full=[]
    for (bs,seed),g in tab.groupby(['bs','seed']):
        left=g.set_index('method')
        assert left.index.is_unique
        for ref in CP[1:]:
            for tag in [*OTHER,*CP]:
                if tag==ref or (ref==CP[1] and tag==CP[2]):continue
                for k in ['ms_image','fps','peak_mib','neural_gflop','weights_M']:
                    a,b=left.loc[ref,k],left.loc[tag,k]
                    full.append(dict(bs=bs,seed=seed,A=ref,B=tag,metric=k,reference=a,comparator=b,delta=a-b,ratio=a/b if b>0 else np.nan))
    df=pd.DataFrame(full)
    write(df,'runtime_contrasts_seeds')
    names=['bs','A','B','metric']
    ag=intervals(df,names)
    assert ag.seed_count.eq(3).all()
    ag['p_paired_seed_t']=np.nan
    # Parameters and supported operations are deterministic counts. Zero-variance hardware values have no valid seed t test either.
    nonzero=(ag.delta_sd>1.e-10)&ag.metric.isin(['ms_image','fps','peak_mib'])
    q=ag[nonzero]
    ag.loc[nonzero,'p_paired_seed_t']=2*t.sf(np.sqrt(3)*q.delta_mean.abs()/q.delta_sd,2)
    ag['p_holm']=np.nan
    for bs,g in ag[nonzero].groupby('bs'):
        ag.loc[g.index,'p_holm']=multipletests(g.p_paired_seed_t.to_numpy(),method='holm')[1]
    write(ag,'runtime_contrasts_summary')
    return tab
def unit():
    for c in [0.,1.,1.5,2.,2.25,3.,6.]:
        d=cost_weights({**dict(zip(CP,[1.,2.,3.])),'other':c},'other')
        assert d['matched']==(c>=1.)
        if d['matched']:
            assert d['target']==min(c,3.) and d['reference_budget_pct']==(min(c,3.)-1)*50
    print('cost and range checks passed',flush=True)
if __name__=='__main__':
    unit()
    if '--unit' not in sys.argv:compare_costs(system_differences())
