"""Single-site outcomes. Preserve paired-seed differences; no inference over tiles or inferred components."""
from dam_eval import DESIGN,FAMILY,ORDER,METHODS,lock_final,items,address
from common import *
from analysis_tables import aggregate,intervals,write,summarise
from budgets import selected_ranks
from scipy import stats
import pandas as pd
from itertools import product
import sys
ALLOC=['random','direct_gain','budget']
ENDPOINTS=['micro_iou','connected','false_link']
SECONDARY=['iou','dice','apls','cldice','boundary_f1','precision','recall','utility','positive_iou',
           'micro_connected','micro_false_link','longest_gap','length_error','fp_total','fn_total']
def comparison(x):
    x=np.array(x,dtype='float64')
    assert len(x)==3 and np.isfinite(x).all()
    delta=x.mean();sd=x.std(ddof=1)
    half=stats.t.ppf(.975,2)*sd/np.sqrt(3)
    t=2*stats.t.sf(abs(delta)*np.sqrt(3)/sd,2) if sd>1e-14 else (1. if abs(delta)<1.e-14 else np.nan)
    exact=(np.abs(np.asarray(list(product([-1.,1.],repeat=3)))@x)>=abs(x.sum())-1e-12).mean()
    return dict(delta_A_minus_B=delta,delta_sd=sd,delta_lo95=delta-half,delta_hi95=delta+half,
                seed_t_p=t,sign_flip_p=exact,**{f'delta_seed_{s}':v for s,v in zip(ORDER,x)})
def read(f,s,stamp,trial=False):
    d=address(f,s,trial)
    info=read_json(d/'complete.json')
    assert info['seal']==stamp and info['trial']==trial and info['methods']==METHODS
    x=pd.read_csv(d/'images.csv.gz')
    rec=pd.read_csv(d/'decisions.csv.gz').sort_values('id',kind='stable').reset_index(drop=True)
    assert set(rec.id)=={t['id'] for t in items(trial)} and len(x)==len(rec)*len(METHODS)
    assert not x.duplicated(['method','id']).any() and rec.id.is_unique
    assert ((rec.bits>=0)&(rec.bits<(1<<rec.n_nodes.to_numpy()))).all()
    y={k:m.set_index('id').loc[rec.id].reset_index() for k,m in x.groupby('method',sort=False)}
    for k in METHODS:
        assert (y[k].area==y['bicubic'].area).all()
        for c in ['tp','fp']:assert (y[k][c]<=y['union'][c]).all()
    for c in ['tp','fp']:
        assert (y['graph'][c]<=y['guarded'][c]).all() and (y['guarded'][c]<=y['expanded'][c]).all()
    return rec,y,info
def rank(d,by,f,s,trial):
    r=selected_ranks(d,ALLOC)
    rules=[];seen=[]
    for k in ALLOC:
        on=r[k]<=(50*r.domain_n+50)//100
        x=by['graph'].copy()
        x.loc[~on]=by['bicubic'].loc[~on]
        x['restored']=on.astype(int)
        assert x.restored.sum()==int(((d.groupby('ds').size()+1)//2).sum())
        rules.append(x[['id','method','path_key','restored']].assign(budget=50,selector=k))
        seen.append((k,x))
    file=address(f,s,trial)/'allocation.csv.gz'
    tmp=file.with_suffix('.gz.part')
    pd.concat(rules,ignore_index=True).to_csv(tmp,index=False,compression={'method':'gzip','compresslevel':3,'mtime':1})
    tmp.replace(file)
    return seen
def one(x,s,f,k,budget):
    v=aggregate(x)
    emp=x.area==0
    v.update(blank_gt=int(emp.sum()),blank_pred=int((x.fp+x.tp==0).sum()),correct_blank=int((emp&(x.fp==0)).sum()),
             blank_fp_pixels=x.fp[emp].sum(),blank_fp_image_rate=(x.fp[emp]>0).mean(),
             foreground_miss_rate=((x.tp[~emp]==0)).mean(),restored_fraction=x.restored.mean() if 'restored' in x else (0. if k=='bicubic' else 1.))
    return dict(seed=s,experiment=f,scope='DamCrack',method=k,budget=budget,stratum='all',level='all',**v)
def pairs(z):
    d={(f,k):g.set_index('seed').loc[ORDER] for (f,k),g in z.groupby(['experiment','method'],sort=False)}
    def compare(why,a,b):
        metrics=ENDPOINTS+SECONDARY+(['new_break','micro_new_break'] if a[0]==b[0] else [])
        for k in metrics:
            delta=(d[a][k]-d[b][k]).to_numpy()
            if np.isfinite(delta).all():
                yield dict(experiment=why,scope='DamCrack',A='/'.join(a),B='/'.join(b),metric=k,**comparison(delta))
    for f in FAMILY:
        for k in ['bicubic','union']:
            yield from compare('within',(f,'graph'),(f,k))
        for k in METHODS:
            if (f,k)!=('primary','bicubic'):yield from compare('relative_to_base',(f,k),('primary','bicubic'))
        for k in ['expanded','guarded']:
            yield from compare('support',(f,k),(f,'graph'))
        for k in ['random','direct_gain']:
            yield from compare('half_budget',(f,'budget'),(f,k))
def directions(p):
    for (a,b),v in p[p.experiment=='within'].groupby(['A','B'],sort=False):
        d=v.set_index('metric').delta_A_minus_B.reindex(ENDPOINTS)
        vals=d.to_dict()
        ok=bool(d.micro_iou>0 and d.connected>=0 and d.false_link<=0) if d.notna().all() else None
        yield dict(A=a,B=b,**vals,all_favourable=ok)
def collect(seeds,trial=False):
    tag='trial' if trial else lock_final()
    result=[];checks=set()
    for s in seeds:
        fixed=None
        for f in FAMILY:
            d,by,meta=read(f,s,tag,trial)
            checks.add(meta['lr_digest'])
            if f=='primary':fixed=by['bicubic']
            if f=='complement':pd.testing.assert_frame_equal(fixed,by['bicubic'],check_exact=True)
            for k,x in by.items():result.append(one(x,s,f,k,100 if k!='bicubic' else 0))
            for k,x in rank(d,by,f,s,trial):result.append(one(x,s,f,k,50))
    assert len(checks)==1 and len(result)==len(seeds)*len(FAMILY)*9
    return result
def main():
    records=collect(ORDER)
    z,summary=summarise(records,'dam')
    assert len(z)==81 and len(summary)==27
    p=pd.DataFrame(pairs(z))
    p['p_holm_seed']=np.nan
    from statsmodels.stats.multitest import multipletests
    for _,block in p.dropna(subset=['seed_t_p']).groupby('experiment'):
        p.loc[block.index,'p_holm_seed']=multipletests(block.seed_t_p.to_numpy(),method='holm')[1]
    v=pd.DataFrame(directions(p));assert len(v)==6
    write(p,'paired_dam');write(v,'dam_directions')
    print(v.to_string(index=False))
def trial():
    z=collect([3407],True)
    a=comparison([1.,1.,1.])
    assert a['sign_flip_p']==.25 and a['delta_A_minus_B']==1. and np.isnan(a['seed_t_p'])
    assert comparison([-.1,.0,.1])['sign_flip_p']==1.
    y=pd.concat([pd.DataFrame(z).assign(seed=s) for s in ORDER],ignore_index=True)
    assert len(list(directions(pd.DataFrame(pairs(y)))))==6
    print('trial ok; verified existing predictions and budget replays on 64 previous images')
if __name__=='__main__':trial() if '--trial' in sys.argv else main()
