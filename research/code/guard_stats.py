"""Reconcile unchanged references and quota assignments before computing guard statistics."""
from guard_eval import *
from analysis_tables import intervals,compare,formal_pvalues,write,summarise
from support_stats import scope,summary
from budgets import selected_ranks
STATES='p00 p01 p10 p11 n00 n01 n10 n11'.split()
KEYS=['id','ds','split','group']
def load_run(stage,s,trial,stamp):
    root=(Path('tmp/guard_eval') if trial else OUT[stage])/str(s)
    parent=SPLITS[stage]/str(s)
    status=read_json(root/'complete.json')
    assert status['trial']==trial and status['seal']==stamp and status['source_sha']==sha(parent/'complete.json')
    x=pd.read_csv(root/'images.csv.gz')
    u=pd.read_csv(root/'relative.csv.gz')
    d=pd.read_csv(parent/'decisions.csv.gz').sort_values('id',kind='stable').reset_index(drop=True)
    rank=selected_ranks(d,['budget'])
    if trial:
        d=d[d.id.isin(x.id)].reset_index(drop=True)
        rank=selected_ranks(d,['budget'])
    assert len(x)==len(MODES)*len(d) and len(u)==len(REF)*len(d) and d.id.is_unique
    assert not u.duplicated(['id','method']).any() and not x.duplicated(['id','method']).any()
    tables={m:a.set_index('id').loc[d.id].reset_index() for m,a in x.groupby('method')}
    p=pd.read_csv(parent/'images.csv.gz')
    cols=[k for k in x.columns if k!='path_key']
    for tag in MODES[:4]:
        old=p[p.method==tag].set_index('id').loc[d.id].reset_index()
        pd.testing.assert_frame_equal(old[cols],tables[tag][cols],check_exact=True,check_dtype=False)
    if not trial:
        compare_alloc=pd.read_csv(parent/'allocation.csv.gz')
        compare_alloc=compare_alloc[(compare_alloc.plan=='expanded')&(compare_alloc.selector=='budget')]
        assert len(compare_alloc)==len(d)*len(PLAN['budgets'])
        for q in PLAN['budgets']:
            target=(rank.budget<=(rank.domain_n*q+50)//100).astype('uint8')
            stored=compare_alloc[compare_alloc.budget==q].set_index('id').loc[d.id].restored
            np.testing.assert_array_equal(target,stored)
    for m,base in REF.items():
        a=tables[base];b=tables[m]
        z=u[u.method==m].set_index('id').loc[d.id].reset_index()
        assert (z.reference==base).all()
        assert ((b.tp>=a.tp)&(b.fp>=a.fp)&(b.tp+b.fp-a.tp-a.fp==z.added)).all()
        for tag in ['p','n']:
            assert (a[tag+'01']+a[tag+'11']==z[tag+'10']+z[tag+'11']).all()
            assert (b[tag+'01']+b[tag+'11']==z[tag+'01']+z[tag+'11']).all()
            assert (z[[k for k in STATES if k.startswith(tag)]].sum(axis=1)==b['positive_paths' if tag=='p' else 'negative_paths']).all()
        if m in RULES:
            assert (z.new_components>=z.old_components).all()
            if RULES[m] in ('guard','fixed'):assert (z.p10+z.n10==0).all()
            if RULES[m]=='fixed':assert (z.n01+z.previously_unmatched_sites==0).all()
    return root,d,rank,tables,u
def describe(stage,s,x,tables,rel):
    for group,d in scope(stage,x):
        for m,source in REF.items():
            r=rel[rel.method==m].set_index('id').loc[d.id]
            a=tables[source].loc[d.index];b=tables[m].loc[d.index]
            n=int(r.added.sum());tp=int((b.tp-a.tp).sum());fp=int((b.fp-a.fp).sum())
            assert n==tp+fp
            origin='expanded' if source=='crackpath' else 'expanded_no_graph'
            potential=int(rel[(rel.method==origin)&rel.id.isin(d.id)].added.sum())
            assert potential>=n
            yield dict(seed=s,scope=group,method=m,reference=source,images=len(d),changed=int((r.added>0).sum()),
                accepted=n,planned=potential,acceptance=n/potential if potential else np.nan,tp_added=tp,fp_added=fp,
                added_precision=tp/n if n else np.nan,delta_connected=(b.connected-a.connected).mean(),
                delta_false_link=(b.false_link-a.false_link).mean(),delta_iou=(b.iou-a.iou).mean(),
                delta_utility=(b.utility-a.utility).mean(),**r[STATES].sum().to_dict(),
                ms=r.operator_ms.mean(),p95_ms=r.operator_ms.quantile(.95),
                checked_sites=r.checked_matched_sites.sum(min_count=1),
                new_sites=r.previously_unmatched_sites.sum(min_count=1))
def assign(root,d,rk,tables,s):
    tmp=root/'allocation.csv.gz.part'
    with gzip.open(tmp,'wt',compresslevel=3) as out:
        out.write('id,experiment,policy,budget,restored,used_method,chosen_path_key\n')
        for q in PLAN['budgets']:
            active=rk.budget<=(rk.domain_n*q+50)//100
            groups=[]
            for method in MODES:
                v=tables[method].copy()
                # bicubic is the non-restoring reference for all five quota panels.
                seen=active&(method!='bicubic')
                v.loc[~seen]=tables['bicubic'].loc[~seen]
                v['restored']=seen.astype('uint8')
                v['experiment']='guard';v['policy']=method;v['budget']=q
                if method!='bicubic':assert (v.groupby('ds').restored.sum()==(v.groupby('ds').size()*q+50)//100).all()
                v[['id','experiment','policy','budget','restored','method','path_key']].to_csv(out,index=False,header=False)
                v['method']=method;v['seed']=s;groups.append(v)
            yield q,pd.concat(groups,ignore_index=True)
    tmp.replace(root/'allocation.csv.gz')
def process(stage,trial=False):
    base='guard_'+stage
    stamp='trial' if trial else seal()
    details=[];summary_rows=[];groups=defaultdict(list);tests=[]
    for s in [3407] if trial else SEQUENCE:
        root,d,rk,tables,rel=load_run(stage,s,trial,stamp)
        details.extend(describe(stage,s,d,tables,rel))
        for q,z in assign(root,d,rk,tables,s):
            summary_rows.extend(summary(z,stage,s,'guard',q))
            if q in (50,100):groups[q].append(z[['seed','method',*KEYS,*PLAN['metrics']]])
    if trial:
        print('guard stats checked',len(details),len(summary_rows))
        return
    for q,samples in groups.items():
        x=pd.concat(samples,ignore_index=True)
        for label,t in scope(stage,x):
            for a,others in PLAN['contrasts'].items():
                for b in others:tests.extend(compare(t,a,b,f'guard_q{q}',label,PLAN['metrics']))
    dt=pd.DataFrame(details)
    write(dt,base+'_relative_seeds')
    write(intervals(dt,['scope','method','reference']),base+'_relative_summary')
    write(formal_pvalues(tests),'paired_'+base)
    _,h=summarise(summary_rows,base)
    print(stage,len(dt),len(tests),len(h))
    print(h[(h.scope.isin(['ALL','val','Masonry','YTU-CrackIS']))&(h.budget==100)][['scope','method','iou_mean','connected_mean','false_link_mean','utility_mean']].round(6).to_string(index=False))
if __name__=='__main__':
    for cmd in sys.argv[1:]:
        if cmd=='trial':process('dev',True)
        elif cmd in OUT:process(cmd)
        else:raise ValueError(cmd)
