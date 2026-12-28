"""Post-model paired effects, candidate coverage and selection. No fitting or test-set calibration."""
from complement_eval import METHODS,STEPS
from complement_pairs import *
from analysis_tables import write,formal_pvalues,intervals,summarise,KEYS,aggregate,compare
from support_stats import scope,summary
from support_apply import SPLITS
from budgets import selected_ranks,QUOTAS
from support_limits import jaccard
import pandas as pd,gzip
IDS=['id','group','ds','split','seed']
STORE=['method',*IDS,*KEYS,'recall','precision','fp','fn']
TARGETS=STORE[len(IDS)+1:]
STRATEGIES=['random','adapted_direct_gain','transferred_budget','adapted_budget']
def read(stage,s,stamp):
    path=root(stage,s)
    meta=read_json(path/'complete.json')
    assert meta['seal']==stamp and meta['step']==stage and meta['seed']==s and not meta['trial']
    z=pd.read_csv(path/'images.csv.gz').assign(seed=s)
    d=pd.read_csv(path/'decisions.csv.gz').sort_values('id',kind='stable').reset_index(drop=True)
    assert not z.duplicated(['id','method']).any() and d.id.is_unique
    assert len(z)==len(d)*14 and set(z.id)==set(d.id)=={r['id'] for r in available(stage)}
    by={m:v.set_index('id').loc[d.id].reset_index() for m,v in z.groupby('method',sort=False)}
    assert set(by)==set(METHODS+['adapted'])
    if stage=='dev':
        # The dev comparison and the post-refit pass must agree exactly for all common masks.
        q=pd.read_csv(root('screen',s)/'images.csv.gz')
        m=z[z.method!='adapted'].drop(columns=['seed']).reset_index(drop=True)
        pd.testing.assert_frame_equal(m,q,check_exact=True)
    for a in ARMS:
        assert (d['bits_'+a+'_transferred']<(1<<d[a+'_nodes'].to_numpy())).all()
        assert (by[a+'_union'].tp>=np.maximum(by['bicubic'].tp,by[a+'_real'].tp)).all()
        assert (by[a+'_union'].fp>=np.maximum(by['bicubic'].fp,by[a+'_real'].fp)).all()
        assert (by[a+'_union'].tp>=by[a+'_transferred'].tp).all()
        assert (by[a+'_union'].fp>=by[a+'_transferred'].fp).all()
    assert (d.bits_adapted<(1<<d[selected()+'_nodes'].to_numpy())).all()
    reference=pd.read_csv(SPLITS[stage]/str(s)/'images.csv.gz')
    pre=reference[reference.method=='bicubic'].set_index('id').loc[d.id].reset_index()
    cols=IDS[:-1]+TARGETS+['tp','tn']
    pd.testing.assert_frame_equal(pre[cols],by['bicubic'][cols],check_exact=True,check_dtype=False)
    return z,d,by,reference
def boxes(s,stage,c):
    a=c['bicubic']
    for arm in ARMS:
        b=c[arm+'_real'];u=c[arm+'_union']
        immutable=a.fp+b.fp-u.fp
        assert (immutable>=0).all()
        box=jaccard(u.tp,immutable,a.area)
        assert np.all(box+1.e-8>=u.iou)
        for lab,data in scope(stage,a):
            idx=data.index
            keep=idx[data.area>0]
            yield dict(scope=lab,arm=arm,seed=s,images=len(idx),positive=len(keep),
                iou_bound=box[idx].mean(),positive_iou_bound=box[keep].mean(),
                unreachable_fn=u.fn.loc[idx].sum(),common_fp=immutable.loc[idx].sum(),
                added_true=(u.tp-a.tp).loc[idx].sum(),added_false=(u.fp-a.fp).loc[idx].sum(),
                no_true_response=(u.tp.loc[keep]==0).mean(),
                both_empty=(u.tp.loc[keep]+u.fp.loc[keep]==0).mean())
def allocate(stage,s,d,c):
    rank=selected_ranks(d,STRATEGIES)
    f=root(stage,s)/'allocation.csv.gz'
    tmp=f.with_suffix('.gz.part')
    with gzip.open(tmp,'wt',compresslevel=3) as stream:
        stream.write('id,plan,selector,budget,restored,used_method,chosen_path_key\n')
        for q in QUOTAS:
            blocks=[]
            for k in STRATEGIES:
                active=rank[k]<=(rank.domain_n*q+50)//100
                v=c['adapted'].copy();v.loc[~active]=c['bicubic'].loc[~active]
                v['restored']=active.astype(int);v['budget']=q;v['plan']='adapted';v['selector']=k
                assert (v.groupby('ds').restored.sum()==(v.groupby('ds').size()*q+50)//100).all()
                v[['id','plan','selector','budget','restored','method','path_key']].to_csv(stream,index=False,header=False)
                v['method']=k;blocks.append(v)
            yield q,pd.concat(blocks,ignore_index=True)
    tmp.replace(f)
def factors(data):
    raw=data.set_index(['method']+IDS)[TARGETS]
    assert raw.index.is_unique
    for op in STEPS:
        a,b,c,d=[raw.loc[k+'_'+op].sort_index() for k in ARMS]
        assert all(a.index.equals(k.index) for k in (b,c,d))
        for key,u,v in [('appearance',.5*(b+d),.5*(a+c)),('gaps',.5*(c+d),.5*(a+b)),('interaction',d-c,b-a)]:
            yield op,key,pd.concat([u.reset_index().assign(method='A'),v.reset_index().assign(method='B')],ignore_index=True)
def run(step):
    stamp=seal()
    rows=[];pairs=[];limits=[];full=[];effects=[];parts={};extra=[];name='complement_'+step
    for s in ORDER:
        z,d,c,ref=read(step,s,stamp)
        full.append(z[STORE])
        extra.append(ref[ref.method.isin(['crackpath','union'])].assign(seed=s)[STORE])
        limits.extend(boxes(s,step,c))
        rows.extend(summary(z,step,s,'specialists'))
        for q,v in allocate(step,s,d,c):
            parts.setdefault(q,[]).append(v[STORE])
            rows.extend(summary(v,step,s,'restoration',q))
    data=pd.concat(full,ignore_index=True)
    group=pd.concat([data,*extra],ignore_index=True)
    for lab,g in scope(step,group):
        for op in STEPS:
            for k in ARMS[1:]:pairs.extend(compare(g,k+'_'+op,'regular_'+op,'against_regular',lab,TARGETS))
        for key in ('bicubic','union','crackpath',*[k+'_'+op for k in ARMS for op in STEPS]):
            pairs.extend(compare(g,'adapted',key,'refit',lab,TARGETS))
    for op,key,y in factors(data):
        for lab,g in scope(step,y):
            for s,by in g.groupby('seed'):
                u=by[by.method=='A'].set_index('id')[TARGETS];v=by[by.method=='B'].set_index('id')[TARGETS]
                effects.append(dict(scope=lab,output=op,factor=key,seed=s,**(u-v).mean().to_dict()))
            for row in compare(g,'A','B','factorial_'+op,lab,TARGETS):
                row['A']=key+'_positive';row['B']=key+'_negative'
                pairs.append(row)
    for q in [25,50,75]:
        x=pd.concat(parts[q],ignore_index=True)
        for lab,g in scope(step,x):
            for b in STRATEGIES[:-1]:pairs.extend(compare(g,'adapted_budget',b,'budget_'+str(q),lab,TARGETS))
    a,t=summarise(rows,name)
    for tag,records,keys in [('effects',effects,['scope','output','factor']),('boxes',limits,['scope','arm'])]:
        k=pd.DataFrame(records);write(k,name+'_'+tag+'_seeds')
        write(intervals(k,keys),name+'_'+tag+'_summary')
    write(formal_pvalues(pairs),'paired_'+name)
    print('complement stats',name,len(a),len(t),len(pairs),flush=True)
if __name__=='__main__':
    for step in sys.argv[1:]:
        assert step in ['dev','test','confirm']
        run(step)
