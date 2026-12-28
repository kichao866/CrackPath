"""All new decision rules are supplementary. Scores are never used for fitting or changes."""
from common import *
from analysis_tables import aggregate,intervals,compare,scopes,formal_pvalues,ratio,TABLE
from exchange_lock import CFG,NAMES,ORIGINAL,EXTRA,AUD,seal,later,sha
from capture_lock import INDEX
import pandas as pd,sys
KEYS=['iou','utility','connected','false_link','fp','fn','improving']
def prepare(folder,seed,kind):
    p=folder/str(seed)
    d=pd.read_csv(p/'images.csv.gz')
    meta=pd.read_csv(p/'decisions.csv.gz')
    assert len(d)==len(meta)*len(NAMES) and set(d.method)==set(NAMES)
    assert meta.id.is_unique and d[d.method=='bicubic'].id.tolist()==meta.id.tolist()
    base=d[d.method=='bicubic'][['id','fp','fn','iou']].rename(columns=lambda k:'base_'+k if k!='id' else k)
    d=d.merge(base,how='left',on='id',validate='many_to_one')
    d['seed']=seed;d['source']=kind
    d['changed']=(d.path_key!='bicubic').astype(int)
    d['pixel_ok']=((d.fp<=d.base_fp)&(d.fn<=d.base_fn)).astype(int)
    d['route_ok']=((d.p10==0)&(d.n01==0)).astype(int)
    d['joint_ok']=d.pixel_ok*d.route_ok
    d['improving']=d.joint_ok*d.changed
    d['positive_step']=d.improving*(d.iou>d.base_iou)
    d['either_change']=((d.fp!=d.base_fp)|(d.fn!=d.base_fn)).astype(int)
    d['corrected_pixels']=d.base_fp-d.fp+d.base_fn-d.fn
    d['actual_margin']=2*np.minimum(d.base_fp-d.fp,d.base_fn-d.fn)
    md=meta.set_index('id')
    for method in NAMES[3:]:
        mask=d.method==method
        d.loc[mask,'partition_ok']=d.loc[mask,'id'].map(md[method+'_relation'])
        d.loc[mask,'estimated_margin']=d.loc[mask,'id'].map((md[method+'_B']-md[method+'_D'].abs())/1000.)
        d.loc[mask,'moves']=d.loc[mask,'id'].map(md['bits_'+method].map(lambda k:int(k).bit_count()))
        assert np.array_equal(d.loc[mask,'moves']>0,d.loc[mask,'changed']==1)
    for key in ['enumerated','partition_count','estimated_count','both_count','select_ms','graph_ms','relation_checks','replay']:
        d[key]=d.id.map(md[key])
    return d
def partitions(x):
    old=x[x.source=='main']
    if len(old):
        yield 'source_val',old[old.split=='val']
        yield 'CFD',old[old.split=='dev']
        yield from scopes(old[old.split.isin(['test','external'])])
    extra=x[x.source=='extra'].copy()
    if len(extra):
        index=read_json(INDEX)
        extra['domain']=extra.id.map({r['id']:r['ds']+'_'+r['original_split'] for r in index})
        assert not extra.domain.isna().any()
        yield from extra.groupby('domain',sort=False)
def summarize(d):
    out=aggregate(d)
    selected=d[d.changed>0]
    out.update(changed=int(d.changed.sum()),change_rate=d.changed.mean(),improving=d.improving.mean(),nontrivial=int(d.improving.sum()),
         positive_step=int(d.positive_step.sum()),joint_ok=d.joint_ok.mean(),pixel_ok=d.pixel_ok.mean(),route_ok=d.route_ok.mean(),
         improved_given_change=selected.improving.mean(),count_violations=int((1-d.pixel_ok).sum()),route_violations=int((1-d.route_ok).sum()),
         joint_violations=int((1-d.joint_ok).sum()),partition_violations=(int((1-d.partition_ok).sum()) if d.partition_ok.notna().all() else np.nan),
         corrected_pixels=d.corrected_pixels.mean(),estimated_margin=d.estimated_margin.mean(),actual_margin=d.actual_margin.mean(),moves=d.moves.mean(),
         active_both_intended=int(((d.estimated_margin>0)&(d.changed>0)).sum()) if d.estimated_margin.notna().all() else np.nan)
    return out
def compute(x,trial=False):
    values=[];tests=[];runs=[]
    for scope,t in partitions(x):
        if not len(t):continue
        for s,g in t.groupby('seed',sort=False):
            for m,q in g.groupby('method',sort=False):
                values.append(dict(seed=s,scope=scope,method=m,**summarize(q)))
            q=g[g.method=='exchange']
            runs.append(dict(seed=s,scope=scope,images=len(q),enumerated=q.enumerated.sum(),partition=q.partition_count.sum(),
                estimated=q.estimated_count.sum(),combined=q.both_count.sum(),select_ms=q.select_ms.mean(),median_select_ms=q.select_ms.median(),
                p95_select_ms=q.select_ms.quantile(.95),graph_ms=q.graph_ms.mean(),replay=q.replay.sum(),checks=q.relation_checks.sum()))
        for alt in NAMES:
            if alt!='exchange':tests.extend(compare(t,'exchange',alt,'exchange',scope,KEYS))
    scores=pd.DataFrame(values);execution=pd.DataFrame(runs)
    directions=[]
    for scope in CFG['cohorts']:
        part=scores[scores.scope==scope]
        if not len(part):continue
        for m in ['bicubic','crackpath']:
            a=part[part.method=='exchange'].set_index('seed')
            b=part[part.method==m].set_index('seed')
            assert len(a)==len(b)==3
            change={k:(a[k]-b[k]).mean(skipna=False) for k in ['micro_iou','connected','false_link','iou','fp','fn','improving']}
            if not all(math.isfinite(change[k]) for k in ['micro_iou','connected','false_link']):status='inconclusive'
            else:status='pass' if change['micro_iou']>0 and change['connected']>=0 and change['false_link']<=0 else 'fail'
            directions.append(dict(scope=scope,A='exchange',B=m,**change,status=status))
    return dict(exchange_seeds=scores,exchange_summary=intervals(scores,['scope','method']),
        exchange_execution_seeds=execution,exchange_execution_summary=intervals(execution,['scope']),
        paired_exchange=formal_pvalues(tests),exchange_directions=pd.DataFrame(directions))
def run(stage):
    if stage=='trial':
        folder=Path('tmp/exchange/0')
        t=prepare(folder,42,'main')
        t=pd.concat([t.assign(seed=s) for s in SEEDS],ignore_index=True)
        print('fixture only',{k:len(v) for k,v in compute(t,True).items()});return
    assert stage in ('main','all')
    tags=[('main',ORIGINAL,seal())]
    if stage=='all':tags.append(('extra',EXTRA,later()))
    data=[];files={};tally={}
    for kind,folder,h in tags:
        for s in SEEDS:
            path=folder/str(s)
            f=read_json(path/'complete.json')
            assert f['seed']==s and f['seal']==h and not f['trial'] and f['methods']==NAMES
            for name in ('complete.json','images.csv.gz','decisions.csv.gz'):
                obj=path/name;files[str(obj)]=sha(obj)
            d=prepare(folder,s,kind);data.append(d)
            tally[kind+'_'+str(s)]=len(d)
    products=compute(pd.concat(data,ignore_index=True))
    root=TABLE if stage=='all' else Path('tmp/exchange_summary')
    root.mkdir(exist_ok=True,parents=True)
    for key,q in products.items():
        dest=root/(key+'.csv')
        q.to_csv(dest,index=False,float_format='%.15g')
        files[str(dest)]=sha(dest)
    if stage=='all':
        assert len(products['exchange_seeds'])==15*10*3 and len(products['exchange_directions'])==14
        write_json(AUD/'proof.json',dict(files=files,rows=tally,outputs={k:len(v) for k,v in products.items()}))
    print(stage,{k:len(v) for k,v in products.items()},flush=True)
if __name__=='__main__':run(sys.argv[1])
