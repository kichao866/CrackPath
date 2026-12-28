"""Descriptive two-way bootstrap of matched route events at fixed masks.
All positive and negative counts refer to paths sampled on the same annotation.
One relative unit is an additional repair, not a unit of money or safety.
"""
from common import *
from journal_lock import PLAN,MAIN,sha,lock_program
from analysis_tables import load,write,intervals
import pandas as pd,sys
CFG=PLAN['decision']
A='crackpath'
BS=CFG['comparators']
DOM=DOMAINS+PRIMARY_EXTERNAL
RATES=['iou','connected','false_link']
NAMES=RATES+['recoveries','breaks','new_links','removals','net_links','net_connected','fp']
def inspect(x):
    assert not x.duplicated(['id','method','seed']).any()
    assert len(x)==4502*(1+len(BS))*3
    n=x.groupby(['id','seed'],sort=False)
    assert (n.size()==1+len(BS)).all()
    for k in ['positive_paths','negative_paths','group','ds']:assert x.groupby('id')[k].nunique().eq(1).all()
    for k in ['p','n']:
        vals=x[[k+t for t in ['00','01','10','11']]].to_numpy()
        num=x['positive_paths' if k=='p' else 'negative_paths'].to_numpy()
        rat=x['connected' if k=='p' else 'false_link'].to_numpy()
        assert (num==vals.sum(1)).all()
        active=num>0
        assert np.array_equal(np.isfinite(rat),active)
        np.testing.assert_allclose(rat[active],(vals[:,1]+vals[:,3])[active]/num[active],atol=1.e-8)
        for i in [0,2]:
            v=pd.Series(vals[:,i]+vals[:,i+1],index=x.index)
            assert v.groupby([x.id,x.seed]).nunique().eq(1).all()
    assert (x.query("method=='bicubic'")[['p01','p10','n01','n10']]==0).all().all()
def arranged():
    x=load(MAIN)
    x=x.loc[x.ds.isin(DOM)&x.method.isin(BS+[A])].copy()
    inspect(x)
    x['recoveries']=x.p01
    x['breaks']=x.p10
    x['new_links']=x.n01
    x['removals']=x.n10
    x['net_links']=x.n01-x.n10
    x['net_connected']=x.p01-x.p10
    k=['ds','group','id','seed']
    y=x.set_index(['method']+k)[NAMES].sort_index()
    d=pd.concat({b:y.loc[A]-y.loc[b] for b in BS},axis=1)
    assert len(d)==4502*3 and d.columns.tolist()==[(b,t) for b in BS for t in NAMES]
    return x,d
def div(n,d):
    return np.divide(n,d,out=np.full(np.broadcast_shapes(n.shape,d.shape),np.nan),where=d!=0)
def one_domain(tab,domain,starts):
    # order seeds explicitly before reshaping the flat metric columns.
    x=tab.xs(domain,level='ds')
    z=x.groupby(level=['group','seed'])
    cols=pd.MultiIndex.from_product([sorted(set(x.index.get_level_values('group'))),SEEDS])
    num=z.sum().reindex(cols)
    den=z.count().reindex(cols)
    assert not num.isna().any(axis=None)
    k=len(cols)//3
    num=num.to_numpy().reshape(k,3,-1)
    den=den.to_numpy().reshape(k,3,-1)
    assert np.array_equal(den[:,0],den[:,1]) and np.array_equal(den[:,1],den[:,2])
    counts=den[:,0].sum(0)
    assert k>0 and counts[0]==len(x)//3
    value=div(num.mean(1).sum(0),counts)
    # Pair the seed multinomial across all groups, methods and datasets.
    rng=np.random.default_rng(digest(domain)+CFG['seed'])
    result=[]
    for i in range(0,len(starts),250):
        w=starts[i:i+250]
        g=rng.multinomial(k,np.ones(k)/k,len(w)).astype(float)
        agg=(g@num.reshape(k,-1)).reshape(len(g),3,-1)
        result.append(div((agg*w[:,:,None]).sum(1),g@den[:,0]))
    return value,np.concatenate(result),counts,k
def combine(info,ds,mode):
    point,draws,n,clusters=map(np.stack,zip(*(info[t] for t in ds)))
    w=n if mode=='image' else np.minimum(n,1)
    wt=div(w,w.sum(0))
    pooled=(np.where(w>0,point,0.)*wt).sum(0)
    res=(np.where(w[:,None,:]>0,draws,0.)*wt[:,None,:]).sum(0)
    return pooled.reshape(len(BS),-1),res.reshape(len(res),len(BS),-1),n.sum(0).reshape(len(BS),-1),int(sum(clusters))
def distribution(v):
    x=v[np.isfinite(v)]
    q=np.percentile(x,[2.5,97.5]) if len(x) else (np.nan,np.nan)
    return dict(lo95=q[0],hi95=q[1],positive_fraction=(x>0).mean() if len(x) else np.nan,zero_fraction=(x==0).mean() if len(x) else np.nan,valid_draws=len(x))
def summary(info):
    rows=[];prices=[];joint=[];drops=[]
    cases={'ALL':DOM,'ID':DOMAINS,'OOD':PRIMARY_EXTERNAL}
    cases.update({t:[t] for t in DOM})
    cases.update({'without_'+t:[d for d in DOM if d!=t] for t in DOM})
    for scope,domains in cases.items():
        for weight in ['image','dataset'] if len(domains)>1 else ['image']:
            pt,samples,n,k=combine(info,domains,weight)
            for j,b in enumerate(BS):
                label=dict(scope=scope,weight=weight,A=A,B=b,n_images=int(n[j,0]),n_groups=k)
                p=pt[j];d=samples[:,j]
                def score(z,lp,ln):
                    return (z[...,3]-lp*z[...,4]-ln*z[...,7])*100.
                if scope.startswith('without_'):
                    drops.append(dict(**label,**dict(zip(NAMES,p)),base_case=score(p,1.,1.)))
                    continue
                valid=np.isfinite(d[:,:3]).all(1)
                r=d[valid]
                hit=lambda t:(t[...,0]>0)&(t[...,1]>=0)&(t[...,2]<=0)
                joint.append(dict(**label,observed=int(hit(p)) if np.isfinite(p[:3]).all() else None,
                    equal_cost_per100=score(p,1.,1.),fraction=hit(r).mean() if len(r) else None,valid_draws=len(r)))
                for i,m in enumerate(NAMES):
                    rows.append(dict(**label,metric=m,eligible_images=int(n[j,i]),delta=p[i],**distribution(d[:,i])))
                for lp in CFG['break_costs']:
                    for ln in CFG['false_costs']:
                        z=score(d,lp,ln)
                        prices.append(dict(**label,break_cost=lp,false_cost=ln,net_per100=score(p,lp,ln),**distribution(z)))
    for target,name in [(rows,'event_bootstrap'),(prices,'event_cost'),(joint,'event_joint'),(drops,'event_influence')]:
        write(pd.DataFrame(target),name)
    print(pd.DataFrame(prices).query("scope=='ALL' and weight=='image' and break_cost==1 and false_cost==1")[['B','net_per100','lo95','hi95']].round(4).to_string(index=False))
def run():
    sig=lock_program('topology')
    x,v=arranged()
    z=x.groupby(['ds','group','seed','method'],as_index=False)[['p01','p10','n01','n10','positive_paths','negative_paths']].sum()
    dest=Path('results/audit/event_groups.csv.gz')
    z.to_csv(dest,index=False)
    subset=CFG['draws'];rng=np.random.default_rng(CFG['seed'])
    starts=rng.multinomial(3,np.full(3,1./3),subset).astype('float64')/3
    info={t:one_domain(v,t,starts) for t in DOM}
    check,_,n,g=combine(info,DOM,'image')
    assert n[0,0]==4502 and g==1536
    np.testing.assert_allclose(check,v.mean().to_numpy().reshape(len(BS),-1),rtol=1.e-8,atol=1.e-9)
    np.testing.assert_allclose(check[:,3]-check[:,4],check[:,8],atol=1.e-12)
    np.testing.assert_allclose(check[:,5]-check[:,6],check[:,7],atol=1.e-12)
    summary(info)
    write_json('results/audit/event_cost.json',dict(plan=sig,rows=len(x),groups=g,seed_resamples=subset,
        stratified_group_draws=subset,contrasts=len(BS),matched_primary=len(v),group_counts=str(dest),
        group_sha256=sha(dest),outputs={k:sha('results/stats/'+k+'.csv') for k in ['event_bootstrap','event_cost','event_joint','event_influence']}))
def check():
    idx=pd.MultiIndex.from_product([['demo'],['one','two'],[4],SEEDS],names=['ds','group','id','seed'])
    x=pd.DataFrame({'metric':[3.,0.,0.,3.,0.,0.],'none':[np.nan]*6},index=idx)
    draws=np.array([[1.,0,0],[0,0,1.],[1./3]*3])
    p,z,n,k=one_domain(x,'demo',draws)
    assert k==2 and n.tolist()==[2,0] and np.isnan(z[:,1]).all() and np.isnan(p[1])
    np.testing.assert_allclose(z[:,0],[3.,0.,1.]);assert p[0]==1.
    print('two-way test passed')
if __name__=='__main__':
    check()
    if '--test' not in sys.argv:run()
