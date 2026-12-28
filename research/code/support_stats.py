"""Public replications are separate scopes. No supplement is pooled with the registered test."""
from common import *
from support_apply import SPLITS,seal,SEQUENCE,MODES,RANKERS,REPEAT,MANIFEST,main_folder
from analysis_tables import aggregate,intervals,compare,formal_pvalues,write,summarise,KEYS,scopes
from budgets import selected_ranks,QUOTAS
from scipy.stats import spearmanr
import gzip,pandas as pd,sys
PAIR=['method','seed','id','group','ds','split',*KEYS]
PLANS=['crackpath','expanded']
def data(stage,s,stamp):
    root=SPLITS[stage]/str(s)
    meta=read_json(root/'complete.json')
    assert meta['stage']==stage and not meta['trial'] and meta['seal']==stamp and meta['seed']==s
    x=pd.read_csv(root/'images.csv.gz');d=pd.read_csv(root/'decisions.csv.gz').sort_values('id',kind='stable').reset_index(drop=True)
    assert not x.duplicated(['id','method']).any() and d.id.is_unique and len(d)==meta['images']
    candidates={m:v.set_index('id').loc[d.id].reset_index() for m,v in x.groupby('method',sort=False)}
    assert set(candidates)==set(MODES)
    assert len(x)==len(MODES)*len(d)
    if stage!='confirm':
        y=pd.read_csv(main_folder(s)/'images.csv.gz')
        cols=['id','ds','split','group',*KEYS,'tp','fp','fn','tn','boundary_f1','longest_gap','length_error']
        for m in REPEAT:
            a=y[y.method==m].set_index('id').loc[d.id].reset_index()
            pd.testing.assert_frame_equal(a[cols],candidates[m][cols],check_exact=True,check_dtype=False)
    else:assert set(d.id)=={r['id'] for r in read_json(MANIFEST)}
    u=candidates['union'];b=candidates['bicubic'];a=candidates['only_listed'];v=candidates['only_unlisted']
    assert ((u.tp-b.tp)==(a.tp+v.tp-2*b.tp)).all()
    assert ((u.fp-b.fp)==(a.fp+v.fp-2*b.fp)).all()
    assert (d.new_pixels==u.tp+u.fp-b.tp-b.fp).all()
    assert (d.unlisted==v.tp+v.fp-b.tp-b.fp).all()
    assert ((d.active==1)|(d.extra==0)).all()
    assert (d.area==b.tp+b.fp).all()
    return root,x,d,candidates
def scope(stage,data):
    if stage=='test':yield from scopes(data)
    elif stage=='dev':yield from data.groupby('split',sort=False)
    else:yield from data.groupby('ds',sort=False)
def extra(stage,s,d,c):
    for name,g in scope(stage,d):
        b,a,v,u,cp,ex=[c[m].loc[g.index] for m in ('bicubic','only_listed','only_unlisted','union','crackpath','expanded')]
        for key,r,base in [('listed',a,b),('unlisted',v,b),('all',u,b),('expanded_delta',ex,cp)]:
            pos=int((r.tp-base.tp).sum());neg=int((r.fp-base.fp).sum())
            assert min(pos,neg)>=0
            yield dict(seed=s,scope=name,subset=key,images=len(g),active=g.active.mean(),changed=(r.path_key!=base.path_key).mean(),
                   positive=pos,negative=neg,pixels=pos+neg,extra_precision=pos/(pos+neg) if pos+neg else np.nan,
                   delta_connected=(r.connected-base.connected).mean(),delta_false=(r.false_link-base.false_link).mean(),
                   delta_iou=(r.iou-base.iou).mean(),delta_utility=(r.utility-base.utility).mean())
def rank_quality(stage,s,d,c):
    for name,g in scope(stage,d):
        for plan in PLANS:
            y=(c[plan].utility-c['bicubic'].utility).loc[g.index]
            for tag in RANKERS:
                key=tag if tag in ('random','direct_gain','budget') else plan+'_'+tag
                yhat=g[key]
                yield dict(seed=s,scope=name,plan=plan,selector=tag,n=len(y),positive=(y>1.e-7).mean(),
                      rho=spearmanr(y,yhat).statistic if y.nunique()>1 and yhat.nunique()>1 else np.nan,
                      utility_mae=np.mean(abs(y-yhat)) if tag in ('direct_gain','regressed') else np.nan)
def allocate(root,d,c,s):
    tmp=root/'allocation.csv.gz.part'
    with gzip.open(tmp,'wt',compresslevel=4) as f:
        f.write('id,plan,selector,budget,restored,used_method,chosen_path_key\n')
        for plan in PLANS:
            z=d[['id','ds','direct_gain','budget','random']].copy()
            for k in ['regressed','adjusted']:z[k]=d[plan+'_'+k]
            rk=selected_ranks(z,RANKERS)
            for q in QUOTAS:
                seq=[]
                for key in RANKERS:
                    act=rk[key]<=(rk.domain_n*q+50)//100
                    v=c[plan].copy()
                    v.loc[~act]=c['bicubic'].loc[~act]
                    v['restored']=act.astype('int8');v['plan']=plan;v['selector']=key;v['budget']=q
                    assert (v.groupby('ds').restored.sum()==(v.groupby('ds').size()*q+50)//100).all()
                    v[['id','plan','selector','budget','restored','method','path_key']].to_csv(f,index=False,header=False)
                    v['method']=key;v['seed']=s;seq.append(v)
                yield plan,q,pd.concat(seq,ignore_index=True)
    tmp.replace(root/'allocation.csv.gz')
def summary(x,stage,seed,tag,budget=100):
    for scope_name,data in scope(stage,x):
        for method,g in data.groupby('method',sort=False):
            yield dict(seed=seed,scope=scope_name,experiment=tag,budget=budget,method=method,stratum='all',level='all',**aggregate(g))
def tests(x,stage,tag,a,bs):
    for scope_name,g in scope(stage,x):
        for b in bs:
            if a!=b:yield from compare(g,a,b,tag,scope_name)
def process(stage):
    stamp=seal()
    where='support' if stage=='test' else ('support_dev' if stage=='dev' else 'confirm')
    frames=[];extra_rows=[];rho=[];pairs=[];pool={};raw=[]
    for s in SEQUENCE:
        root,x,d,c=data(stage,s,stamp)
        x['seed']=s
        frames.extend(summary(x,stage,s,'outputs'))
        raw.append(x[PAIR])
        extra_rows.extend(extra(stage,s,d,c));rho.extend(rank_quality(stage,s,d,c))
        for plan,q,v in allocate(root,d,c,s):
            frames.extend(summary(v,stage,s,plan,q))
            if q not in (0,100):pool.setdefault((plan,q),[]).append(v[PAIR])
    allm=pd.concat(raw,ignore_index=True)
    pairs.extend(tests(allm,stage,'outputs','expanded',MODES))
    pairs.extend(tests(allm,stage,'outputs','union',['only_listed','only_unlisted','crackpath','bicubic']))
    pairs.extend(tests(allm,stage,'outputs','crackpath',['bicubic','only_listed','add_unlisted']))
    for q in (25,50,75):
        final=[]
        for plan in PLANS:
            x=pd.concat(pool[plan,q],ignore_index=True)
            pairs.extend(tests(x,stage,f'{plan}_{q}','adjusted',RANKERS))
            final.append(x.assign(method=plan+'_'+x.method))
        pairs.extend(tests(pd.concat(final,ignore_index=True),stage,f'joint_{q}','expanded_adjusted',
            ['crackpath_budget','crackpath_adjusted','expanded_budget','expanded_random','expanded_direct_gain']))
    assert len(frames)>0 and len(pairs)>0
    df,out=summarise(frames,where)
    for name,records,keys in [('pixels',extra_rows,['scope','subset']),('scores',rho,['scope','plan','selector'])]:
        tab=pd.DataFrame(records);write(tab,where+'_'+name+'_seeds')
        write(intervals(tab,keys),where+'_'+name+'_summary')
    write(formal_pvalues(pairs),'paired_'+where)
    print('support tables',stage,len(df),len(out),len(pairs),flush=True)
if __name__=='__main__':
    for k in sys.argv[1:]:
        assert k in SPLITS
        process(k)
