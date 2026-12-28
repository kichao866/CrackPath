"""Repeated opportunity bounds and fixed-policy count comparisons under monotone connectivity."""
from common import *
from coherent_lock import AUD,METHODS,seal,sha
from analysis_tables import intervals,compare,scopes,TABLE
from statsmodels.stats.multitest import multipletests
from frontier_stats import read_data,compute
import pandas as pd,sys
METRICS=['connected','false_link','far_link','repairs','broken','added','removed','balance']
DEFS=(('nearest','nearest_p','nearest_n'),('loose','loose_p','any_n'),('common','common_p','any_n'))
def bits(a):
    return a.astype('int64').map(int.bit_count)
def tabulate(folder):
    a=pd.concat([pd.read_csv(folder/f'{s}_fixed.csv.gz') for s in SEEDS],ignore_index=True)
    assert a.set_index(['id','seed','method']).index.is_unique and tuple(a.method.unique())==METHODS
    base=a[a.method=='bicubic'].set_index(['id','seed'])
    assert len(a)==len(base)*len(METHODS)
    root=base.reindex(pd.MultiIndex.from_frame(a[['id','seed']])).reset_index()
    assert (a.id==root.id).all() and (a.seed==root.seed).all()
    rec=[];contrasts=[]
    for name,p,q in DEFS:
        x=a[['id','group','seed','ds','split','method','P','N']].copy()
        x['pos']=bits(a[p]);x['neg']=bits(a[q]);x['F']=bits(a.far);x['remote']=bits(a.far&a[q])
        x['connected']=x.pos/x.P.replace(0,np.nan)
        x['false_link']=x.neg/x.N.replace(0,np.nan)
        x['far_link']=x.remote/x.F.replace(0,np.nan)
        x['repairs']=bits(a[p]&~root[p]);x['broken']=bits(root[p]&~a[p])
        x['added']=bits(a[q]&~root[q]);x['removed']=bits(root[q]&~a[q])
        x['balance']=100*(x.repairs-x.broken-x.added+x.removed)
        x['still_failed']=bits((root.nearest_p&~a.nearest_p)&~a[p])
        x['changed_assignment']=bits((root.nearest_p&~a.nearest_p)&a[p])
        x['lost_under_new']=bits((root.nearest_p&~a.nearest_p)&root[p]&~a[p])
        x['new_under_new']=bits((root[p]&~a[p])&~(root.nearest_p&~a.nearest_p))
        x['dropped_if_common']=bits(a.loose_p&~a.common_p)
        x['picked_up_if_any']=bits(a.loose_p&~a.nearest_p)
        assert (x.broken==(x.lost_under_new+x.new_under_new)).all()
        if name!='nearest':
            assert x[x.method=='union'][['broken','removed']].to_numpy().sum()==0
        for scope,sub in scopes(x):
            for (seed,method),part in sub.groupby(['seed','method'],sort=False):
                desc=dict(scope=scope,definition=name,seed=seed,method=method,images=len(part),groups=part.group.nunique(),
                          positive_images=int((part.P>0).sum()),negative_images=int((part.N>0).sum()),far_images=int((part.F>0).sum()))
                for k in ('connected','false_link','far_link','balance'):desc[k]=part[k].mean()
                for k in ('P','N','F','pos','neg','remote','repairs','broken','added','removed','changed_assignment',
                          'still_failed','lost_under_new','new_under_new','dropped_if_common','picked_up_if_any'):desc[k]=part[k].sum()
                rec.append(desc)
            for m in METHODS[:-1]:
                contrasts.extend(compare(sub,'crackpath',m,'coherent_'+name,scope,METRICS))
    r=pd.DataFrame(rec)
    pairs=pd.DataFrame(contrasts)
    pairs['p_holm']=np.nan
    for _,g in pairs.groupby('scope'):
        pairs.loc[g.index,'p_holm']=multipletests(g.p_paired_group_wilcoxon.to_numpy(),method='holm')[1]
    assert pairs.p_holm.notna().all()
    return dict(coherent_fixed_seeds=r,coherent_fixed_summary=intervals(r,['scope','definition','method']),paired_coherent_fixed=pairs)
def run():
    z=seal()
    files=[AUD/k for k in ['plan.json','seal.json','unit.json']]
    total={k:0 for k in ['subsets','covers','images','explicit','route_checks']}
    for s in SEEDS:
        path=AUD/f'{s}.json';d=read_json(path);files.append(path)
        assert d['seal']==z
        for k,v in d['files'].items():
            assert sha(k)==v
            files.append(Path(k))
        for k in total:total[k]+=d[k]
    assert total['images']==17403 and total['subsets']==232288281
    outputs=tabulate(AUD)
    outcomes=compute(read_data(AUD))
    for k,t in outcomes.items():
        if 'experiment' in t:t['experiment']=t.experiment.str.replace('frontier_','coherent_',regex=False)
        outputs[k.replace('frontier','coherent')]=t
    f=outputs['coherent_fixed_seeds']
    r=outputs['coherent_seeds']
    cols=['seed','method','scope']
    a=f[f.definition=='common'].set_index(cols)
    b=r[(r.population=='all')&(r.method.isin(METHODS))].set_index(cols)
    for k in ['connected','false_link','repairs','broken','added','removed']:
        np.testing.assert_allclose(a.loc[b.index,k],b[k],rtol=0,atol=1e-12,equal_nan=True)
    for k,data in outputs.items():
        path=TABLE/(k+'.csv')
        data.to_csv(path,index=False,float_format='%.15g')
        files.append(path)
    rec=dict(**total,files={str(k):sha(k) for k in files},tables={k:len(v) for k,v in outputs.items()})
    write_json(AUD/'checks.json',rec)
    print(total,rec['tables'],flush=True)
    print(f.query("scope=='ALL'").groupby(['definition','method'])[['repairs','broken','added','removed']].sum().to_string())
if __name__=='__main__':run()
