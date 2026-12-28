"""Finite-population random-policy reference and paired 2^3 experimental contrasts.
All comparison budgets are fixed. Estimates condition on the trained weights.
"""
from common import *
from budgets import main_folder,selected_ranks,POLICIES,QUOTAS,choices
from analysis_tables import intervals,write,KEYS,scopes,formal_pvalues,compare
import pandas as pd
from scipy.stats import spearmanr
from itertools import combinations
ENDPOINTS=('iou','dice','cldice','connected','new_break','false_link','utility','apls')
FACTOR_NAMES=('S','G','D')
def expected(n,cap,sum_delta,sq):
    """Expected sum and variance under sampling without replacement."""
    q=cap/n
    if n<=1:return q*sum_delta,0.
    return q*sum_delta,q*(1-q)*n/(n-1)*max(0.,sq-sum_delta*sum_delta/n)
def reference(seed,base,full,dec):
    ranks=selected_ranks(dec,POLICIES)
    for scope,part in scopes(dec):
        ix=part.index
        for name in ENDPOINTS:
            a=base.loc[ix,name]
            b=full.loc[ix,name]
            both=a.notna()&b.notna()
            n=int(both.sum())
            if not n:continue
            delta=(b-a).fillna(0)
            pre=float(a[both].mean())
            for budget in QUOTAS:
                cap=(ranks.domain_n*budget+50)//100
                effect=var=0.
                for k,g in part.groupby('ds'):
                    z=delta.loc[g.index]
                    u,v=expected(len(g),int(cap.loc[g.index[0]]),z.sum(),np.square(z).sum())
                    effect+=u/n;var+=v/n**2
                for key in POLICIES:
                    mask=(ranks.loc[ix,key]<=cap.loc[ix])
                    change=delta[mask].sum()/n
                    if budget in (0,100):assert abs(change-effect)<1.e-11
                    yield dict(scope=scope,seed=seed,budget=budget,method=key,metric=name,n_images=len(ix),n_comparable=n,
                        selected=int(mask.sum()),bicubic=pre,observed=pre+change,random_expectation=pre+effect,
                        random_allocation_sd=math.sqrt(var),advantage=change-effect,conditional_z=(change-effect)/math.sqrt(var) if var>1.e-20 else np.nan)
def factor_contrasts(seed,base,methods,dec):
    """Each coefficient is a difference of marginal averages, not a treatment-coded regression coefficient."""
    groups={}
    metrics=list(ENDPOINTS)
    A=base[metrics].to_numpy(float)
    info=base[['id','group','ds','split']].copy()
    info['seed']=seed
    for exp,tag,budget,key,selection in choices(dec):
        if exp!='factors':continue
        B=methods[key][metrics].to_numpy(float)
        value=np.where(selection.to_numpy()[:,None],B,A)
        groups.setdefault(budget,{})[tag]=value
    for budget,table in groups.items():
        assert len(table)==8
        tags=list(table.keys())
        responses=np.stack([table[tag] for tag in tags])
        for d in range(1,4):
            for fac in combinations(FACTOR_NAMES,d):
                name=''.join(fac)
                signs=np.array([math.prod([2*int(t[t.index(p)+1])-1 for p in fac]) for t in tags])
                assert signs.sum()==0
                contrast=(responses*signs[:,None,None]).sum(0)/4.
                if budget==100 and 'D' in fac:assert np.nanmax(np.abs(contrast))<1.e-10
                z=info.copy();z[metrics]=contrast
                z['method']=name;z['quota']=budget
                yield z
def gate_diagnostics(seed,a,b,r,dec):
    from sklearn.metrics import roc_auc_score
    for scope,part in scopes(dec):
        ix=part.index
        for k,out in [('raw_restore_gain',r.utility-a.utility),('predicted_gain',b.utility-a.utility),
                      ('budget',b.utility-a.utility),('direct_gain',b.utility-a.utility),
                      ('reconnect',r.p01/(r.p00+r.p01+r.p10+r.p11)),
                      ('break_risk',r.p10/(r.p00+r.p01+r.p10+r.p11)),
                      ('false_risk',r.n01/(r.n00+r.n01+r.n10+r.n11)),
                      ('clear_false',r.n10/(r.n00+r.n01+r.n10+r.n11))]:
            x=part[k];y=out.loc[ix];keep=x.notna()&y.notna()
            x=x[keep].to_numpy();y=y[keep].to_numpy()
            if not len(y):continue
            positive=(y>1.e-5)
            yield dict(scope=scope,seed=seed,output=k,observed=float(y.mean()),predicted=float(x.mean()) if k!='budget' else np.nan,
                n=len(y),events=int(positive.sum()),auroc=roc_auc_score(positive,x) if positive.min()!=positive.max() else np.nan,
                spearman=spearmanr(x,y).statistic if x.std()>0 and y.std()>0 else np.nan,
                mae=float(np.mean(abs(x-y))) if k!='budget' else np.nan)
def run():
    frame=[];factors=[];gates=[]
    for seed in SEEDS:
        folder=main_folder(seed)
        dec=pd.read_csv(folder/'decisions.csv.gz')
        dec=dec[dec.split.isin(['test','external'])].sort_values('id',kind='stable').reset_index(drop=True)
        data=pd.read_csv(folder/'images.csv.gz')
        lookup={method:f.set_index('id').loc[dec.id].reset_index() for method,f in data.groupby('method')}
        assert all(v.id.equals(dec.id) for v in lookup.values())
        a,b=lookup['bicubic'],lookup['crackpath']
        frame.extend(reference(seed,a,b,dec))
        gates.extend(gate_diagnostics(seed,a,b,lookup['real'],dec))
        factors.extend(factor_contrasts(seed,a,lookup,dec))
    s=pd.DataFrame(frame)
    write(s,'random_expectation_seeds');write(intervals(s,['scope','budget','method','metric']),'random_expectation_summary')
    g=pd.DataFrame(gates)
    write(g,'gate_audit_seeds');write(intervals(g,['scope','output']),'gate_audit_summary')
    f=pd.concat(factors,ignore_index=True)
    trials=[];rep=[]
    for (quota,name),p in f.groupby(['quota','method']):
        for scope,t in scopes(p):
            groups=t.groupby('seed')[list(ENDPOINTS)].mean().reset_index()
            for values in groups.to_dict('records'):
                rep.append(dict(budget=quota,scope=scope,effect=name,**values))
            if quota==100 and 'D' in name:continue
            null=t.copy();null['method']='zero'
            for k in ENDPOINTS:null[k]=null[k]*0.
            trials.extend(compare(pd.concat([t,null],ignore_index=True),name,'zero','factorial'+str(quota),scope,list(ENDPOINTS)))
    z=pd.DataFrame(rep);write(z,'factorial_seeds');write(intervals(z,['scope','budget','effect']),'factorial_summary')
    write(formal_pvalues(trials),'paired_factorial')
    print('factorial',len(z),'rows. conditional quota references',len(frame),'rows. gate diagnostics',len(gates),flush=True)
def unit():
    # Exhaust enumeration at n<=9 to check the analytic finite-population variance.
    rng=np.random.default_rng(2026)
    for n in range(1,10):
        x=rng.normal(size=n)
        for k in range(n+1):
            p,v=expected(n,k,x.sum(),np.square(x).sum())
            all_values=[sum(a) for a in combinations(x,k)]
            np.testing.assert_allclose([p,v],[np.mean(all_values),np.var(all_values)],atol=1.e-10)
    print('finite population formula checked')
if __name__=='__main__':
    import sys
    unit()
    if '--unit' not in sys.argv:run()
