"""Selection-conditional mask aliases. No synthetic labels are used by the decision."""
from noise_gate import *
from budgets import selected_ranks
from analysis_tables import TABLE,write,aggregate,compare,scopes,summarise
from grid_stats import adjust
import pandas as pd
KEYS=['iou','connected','false_link','utility']
BASE=['bicubic','real','crackpath']
def batches():
    yield 'bicubic',0,'off'
    for m in ['crackpath','real','route']:yield m,100,'all'
    for b in RULE['budgets'][1:-1]:
        for policy in RULE['rankings']:
            for m in ['crackpath','real','route']:yield m,b,policy
def method(m,policy):
    return m if policy in ['off','all'] else policy+'_'+m
def scope_slice(t,challenge):
    if challenge:
        assert set(t.split)=={'val','dev'}
        yield from t.groupby('split',sort=False)
    else:yield from scopes(t)
def read_one(s,name,folder,scores,threshold,challenge,trial):
    path=Path(folder)
    meta=read_json(path/'complete.json')
    assert meta['seed']==s and meta['protocol']==2
    use=['val','dev'] if challenge else ['test','external']
    decisions=pd.read_csv(path/'decisions.csv.gz')
    decisions=decisions[decisions.split.isin(use)].sort_values('id',kind='stable').reset_index(drop=True)
    n=526 if challenge else 5801
    assert len(decisions)==decisions.id.nunique()==n
    order=selected_ranks(decisions,RULE['rankings'])
    if trial:
        ticks=np.arange(n)%2
    elif challenge:
        assert meta['learned_gate']==sha(WEIGHT) and meta['noise_lock']==sha(SEAL)
        ticks=decisions.noise_ticks.to_numpy(dtype=np.int32)
    else:
        ticks=scores.loc[decisions.id,name].to_numpy(dtype=np.int32)
    switches=ticks>=threshold
    choices=pd.DataFrame(dict(id=decisions.id,noise_ticks=ticks,switch=switches.astype(int),
        domain_n=order.domain_n,rank_budget=order.budget,rank_direct_gain=order.direct_gain))
    # Only after fixing every decision, look up branch outputs.
    x=pd.read_csv(path/'images.csv.gz')
    x=x[x.split.isin(use)&x.method.isin(BASE)]
    assert not x.duplicated(['method','id']).any() and len(x)==3*n
    frames={m:z.set_index('id').loc[decisions.id].reset_index().assign(seed=s) for m,z in x.groupby('method',sort=False)}
    for m in BASE:
        a=frames[m]
        assert (a.id==decisions.id).all() and (a.group==decisions.group).all()
        choices[m+'_path']=a.path_key
    merged=frames['crackpath'].copy()
    merged.loc[switches]=frames['real'].loc[switches]
    frames['route']=merged
    choices['route_path']=merged.path_key
    assert (choices.route_path==np.where(switches,choices.real_path,choices.crackpath_path)).all()
    if not challenge:
        alloc=pd.read_csv(TABLE/'grid_allocation'/('segformer_'+name+'_real')/(str(s)+'.csv.gz'))
        for k in RULE['rankings']:
            saved=alloc[alloc.selector==k].set_index('id').loc[decisions.id]
            assert np.array_equal(saved.restored.to_numpy(),order[k]<=(order.domain_n+1)//2)
            assert np.array_equal(saved.path_key,np.where(saved.restored,choices.crackpath_path,choices.bicubic_path))
    result=dict(experiment=name,seed=s,folder=str(path),n_images=n,switched=int(switches.sum()),
           meta_sha256=sha(path/'complete.json'),images_sha256=sha(path/'images.csv.gz'),decisions_sha256=sha(path/'decisions.csv.gz'))
    if not trial:
        dest=TABLE/'noise_allocation'/name/(str(s)+'.csv.gz')
        dest.parent.mkdir(exist_ok=True,parents=True);temp=dest.with_suffix('.part')
        choices.to_csv(temp,index=False,compression={'method':'gzip','compresslevel':4,'mtime':1})
        temp.replace(dest);result.update(aliases=str(dest),sha256=sha(dest))
    values=[];paired=[];switch=[]
    for scope,g in scope_slice(decisions,challenge):
        switch.append(dict(experiment=name,seed=s,scope=scope,images=len(g),affected=int(switches[g.index].sum()),
            switch_rate=switches[g.index].mean(),mean_ticks=float(ticks[g.index].mean())))
    for m,b,rank in batches():
        final=frames[m].copy()
        if b==100:on=np.ones(n,dtype=bool)
        elif b==0:on=np.zeros(n,dtype=bool)
        else:on=(order[rank]<=(order.domain_n*b+50)//100).to_numpy()
        final.loc[~on]=frames['bicubic'].loc[~on]
        assert (final.path_key==np.where(on,choices[m+'_path'],choices.bicubic_path)).all()
        final['restored']=on.astype(int)
        assert (final.groupby('ds').restored.sum()==(final.groupby('ds').size()*b+50)//100).all()
        tag=method(m,rank)
        final['method']=tag;final['budget']=b
        for scope,g in scope_slice(final,challenge):
            values.append(dict(seed=s,experiment=name,scope=scope,method=tag,budget=b,stratum='all',level='all',**aggregate(g)))
        if b:paired.append(final[['id','ds','group','split','seed','method','budget']+KEYS])
    return values,pd.concat(paired,ignore_index=True),result,switch
def study(name,paths,scores,threshold,challenge=False,trial=False):
    raw=[];tests=[];rec=[];swt=[];q=[]
    for s in RULE['seeds']:
        a,b,c,d=read_one(s,name,paths[s],scores,threshold,challenge,trial)
        raw.extend(a);q.append(b);rec.append(c);swt.extend(d)
    t=pd.concat(q,ignore_index=True)
    for b,h in t.groupby('budget'):
        for scope,g in scope_slice(h,challenge):
            for rank in (['all'] if b==100 else RULE['rankings']):
                for ref in ['crackpath','real']:
                    a,z=method('route',rank),method(ref,rank)
                    for r in compare(g,a,z,name,scope,KEYS):
                        r.update(budget=int(b),ranking=rank)
                        tests.append(r)
    checks=pd.DataFrame(swt)
    for _,block in checks.groupby('scope'):
        assert len(block)==3 and block.affected.nunique()==block.images.nunique()==block.mean_ticks.nunique()==1
    print('Mask lookup verified',name,len(raw),len(tests),flush=True)
    return raw,tests,rec,swt
def run(trial):
    paths=pd.read_csv(TABLE/'factor_grid_sources.csv')
    scores=None if trial else pd.read_csv(SCORES,index_col='id')
    cut=1 if trial else load_gate()
    result=[];tests=[];rec=[];switches=[]
    for r,d in ([(4,'plain')] if trial else GRID_KEYS):
        match=paths[(paths.scale==r)&(paths['mode']==d)]
        p=dict(zip(match.seed,match.source));assert len(p)==3
        u,z,t,w=study(f'x{r}_{d}',p,scores,cut,trial=trial)
        result.extend(u);tests.extend(z);rec.extend(t);switches.extend(w)
    if trial:
        assert len(result)==3*10*22 and len(rec)==3
        assert len(adjust(tests))==len(tests)
        print('Dummy alternating decisions checked, no output saved.')
        return
    for k in MODES_EXTRA:
        p={s:ROOT_OUT/k/str(s) for s in RULE['seeds']}
        u,z,t,w=study('shift_'+k,p,None,cut,challenge=True)
        result.extend(u);tests.extend(z);rec.extend(t);switches.extend(w)
    name='noise_route'
    assert len(rec)==84 and len(result)==22*3*(21*10+7*2)
    frame=pd.DataFrame(result)
    prior=pd.read_csv(TABLE/'factor_grid_seeds.csv')
    for a,b,quota in [('bicubic','bicubic',0),('real','real',100),('crackpath','crackpath',100),('budget_crackpath','budget',50),('direct_gain_crackpath','direct_gain',50)]:
        idx=['seed','experiment','scope']
        ours=frame[(frame.method==a)&(frame.budget==quota)&frame.experiment.str.startswith('x')].set_index(idx).sort_index()
        other=prior[prior.method==b].copy();other['experiment']=other.experiment.str.slice(10,-5)
        other=other.set_index(idx).sort_index()
        assert ours.index.equals(other.index) and len(ours)==630
        np.testing.assert_allclose(ours[KEYS],other[KEYS],atol=1.e-9,rtol=1.e-9,equal_nan=True)
    a,b=summarise(result,name)
    write(adjust(tests),'paired_'+name)
    write(pd.DataFrame(rec),name+'_sources')
    write(pd.DataFrame(switches),name+'_switches')
    print('New condition and paired outcome counts',len(a),len(b),len(tests),flush=True)
if __name__=='__main__':run('--trial' in sys.argv)
