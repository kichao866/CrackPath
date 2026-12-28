"""Paired analysis across paired segmentation branches and second-stage policies."""
from common import *
from multi_graph import EXPOSURES,ORDER,ROOT_M
from multi_eval import OUT,METHODS,seal
from support_stats import summary,tests,PAIR,scope
from support_apply import SPLITS
from analysis_tables import write,formal_pvalues,intervals,summarise,KEYS,aggregate,compare
from budgets import QUOTAS,selected_ranks
import pandas as pd,gzip,sys
CROSS=[k for k in KEYS if k!='new_break']
INDEX=['id','ds','group','seed','split']
RANKS=['random','adapted_direct_gain','transferred_budget','adapted_budget']
def allocation(d,c,s,root):
    ranks=selected_ranks(d,RANKS)
    policies=['adapted','expanded']
    q=50
    begin=root/'allocation.csv.gz.part'
    with gzip.open(begin,'wt',compresslevel=4) as f:
        f.write('id,plan,selector,budget,restored,used_method,chosen_path_key\n')
        for method in policies:
            rows=[]
            for key in RANKS:
                selected=ranks[key]<=(ranks.domain_n*q+50)//100
                d=c[method].copy()
                d.loc[~selected]=c['bicubic'].loc[~selected]
                d['restored']=selected.astype(int);d['budget']=q;d['plan']=method;d['selector']=key
                assert (d.groupby('ds').restored.sum()==(d.groupby('ds').size()*q+50)//100).all()
                d[['id','plan','selector','budget','restored','method','path_key']].to_csv(f,index=False,header=False)
                d['seed']=s;d['method']=key;rows.append(d)
            yield method,pd.concat(rows,ignore_index=True)
    begin.replace(root/'allocation.csv.gz')
def read(ex,s,stage,stamp,trial=False):
    root=(Path('tmp/multi_eval') if trial else OUT[stage])/ex/str(s)
    m=read_json(root/'complete.json')
    assert m['seal']==stamp and m['seed']==s and m['trial']==trial and m['stage']==stage
    x=pd.read_csv(root/'images.csv.gz')
    d=pd.read_csv(root/'decisions.csv.gz').sort_values('id',kind='stable').reset_index(drop=True)
    c={k:v.set_index('id').loc[d.id].reset_index() for k,v in x.groupby('method',sort=False)}
    assert set(c)==set(METHODS) and d.id.is_unique and not x.duplicated(['id','method']).any()
    assert len(x)==len(METHODS)*len(d) and len(d)==m['images']
    assert (d.pre_area==c['bicubic'].tp+c['bicubic'].fp).all()
    if ex=='native' and stage!='confirm':
        old=pd.read_csv(Path('results/segmentation/finetune')/str(s)/'images.csv.gz').set_index('id').loc[d.id].reset_index()
        keys=['id','ds','group','tp','fp','fn','tn']+CROSS
        pd.testing.assert_frame_equal(old[keys],c['real'][keys],check_exact=True,check_dtype=False)
    x['seed']=s
    return x,d,c,root
def factorial(x):
    z=x.set_index(['method']+INDEX)[CROSS]
    assert z.index.is_unique
    a,b,c,d=[z.loc[name].sort_index() for name in ['native_bicubic','native_real','multi_bicubic','multi_real']]
    assert a.index.equals(b.index) and a.index.equals(c.index) and a.index.equals(d.index)
    for name,positive,negative in [('scale',.5*(c+d),.5*(a+b)),('sr',.5*(b+d),.5*(a+c)),('interaction',d-c,b-a)]:
        yield name,pd.concat([positive.reset_index().assign(method='A'),negative.reset_index().assign(method='B')],ignore_index=True)
def pair_cross(x,stage,a,others,name):
    for k,g in scope(stage,x):
        for b in others:
            if b!=a:yield from compare(g,a,b,name,k,CROSS)
def run(stage):
    key=seal()
    tag='multiscale_'+stage
    frames=[];paired=[];pool={};groups=[];effects=[]
    for s in ORDER:
        current=[]
        for ex in EXPOSURES:
            x,d,c,root=read(ex,s,stage,key)
            frames.extend(summary(x,stage,s,ex))
            current.append(x[PAIR].assign(method=ex+'_'+x.method))
            pool.setdefault(ex,[]).append(x[PAIR])
            for method,half in allocation(d,c,s,root):
                exp=ex+'_'+method
                frames.extend(summary(half,stage,s,exp,50))
                pool.setdefault(exp,[]).append(half[PAIR])
        y=pd.read_csv(SPLITS[stage]/str(s)/'images.csv.gz')
        y=y[y.method.isin(['bicubic','crackpath','expanded','union'])].copy()
        assert set(y.id)==set(current[0].id)==set(current[1].id)
        y['seed']=s
        current.append(y[PAIR].assign(method='main_'+y.method))
        groups.append(pd.concat(current,ignore_index=True))
    for exp,arr in pool.items():
        t=pd.concat(arr,ignore_index=True)
        if exp in EXPOSURES:
            paired.extend(tests(t,stage,exp,'adapted',['bicubic','real','union','geometry','transferred']))
            paired.extend(tests(t,stage,exp,'expanded',[k for k in METHODS if k!='expanded']))
        else:paired.extend(tests(t,stage,exp+'_50','adapted_budget',RANKS))
    z=pd.concat(groups,ignore_index=True)
    for m in METHODS:
        paired.extend(pair_cross(z,stage,'multi_'+m,['native_'+m],'scale_transfer'))
    for ex in EXPOSURES:
        for m in ['adapted','expanded','bicubic','real','union']:
            paired.extend(pair_cross(z,stage,ex+'_'+m,['main_bicubic','main_crackpath','main_expanded','main_union'],'released_reference'))
    for name,t in factorial(z):
        for lab,g in scope(stage,t):
            for s,d in g.groupby('seed'):
                pos=d[d.method=='A'].set_index('id')[CROSS];neg=d[d.method=='B'].set_index('id')[CROSS]
                assert pos.index.is_unique and neg.index.is_unique
                effects.append(dict(scope=lab,factor=name,seed=s,**(pos-neg).mean().to_dict()))
            for row in compare(g,'A','B','factorial',lab,CROSS):
                row.update(A=name+'_positive',B=name+'_negative');paired.append(row)
    p,q=summarise(frames,tag)
    write(pd.DataFrame(effects),tag+'_effects_seeds')
    write(intervals(pd.DataFrame(effects),['scope','factor']),tag+'_effects_summary')
    write(formal_pvalues(paired),'paired_'+tag)
    print(tag,'done',len(p),len(q),len(paired),flush=True)
def trial():
    x,d,c,root=read('native',3407,'dev','trial',True)
    assert len(list(allocation(d,c,3407,root)))==2
    assert len(list(summary(x,'dev',3407,'native')))>0
    print('trial',len(x),len(d),len(c))
if __name__=='__main__':
    for k in sys.argv[1:]:
        if k=='trial':trial()
        else:run(k)
