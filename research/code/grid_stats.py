"""Descriptive, image-paired grid of scale, corruption, and fixed policies. No training."""
from common import *
from grid_eval import location,primary,label,lock,METHODS,STRATEGIES,SCALES,ORDER
from budgets import selected_ranks
from analysis_tables import TABLE,KEYS,write,reduce_frame,scopes,compare,formal_pvalues,summarise,intervals
from statsmodels.stats.multitest import multipletests
from confirm_fetch import fingerprint
import pandas as pd,sys
IDENTITY=['id','group','ds','split','seed']
ENDPOINTS=KEYS+['boundary_f1','precision','recall','longest_gap','length_error','fp','fn']
FACTOR=['iou','connected','false_link','utility']
MODE='factor_grid'
def one(r,d,s,tag,trial):
    folder=location(r,d,s)
    meta=read_json(folder/'complete.json')
    assert meta['condition']==label(r,d) and meta['protocol']==2 and meta['seed']==s
    assert meta['params']==read_json('runs/crackpath2/search.json')
    if not primary(r,d):assert meta['grid_lock']==tag and not meta['trial']
    decisions=pd.read_csv(folder/'decisions.csv.gz')
    decisions=decisions[decisions.split.isin(['test','external'])].sort_values('id',kind='stable').reset_index(drop=True)
    assert decisions.id.is_unique and len(decisions)==5801
    x=pd.read_csv(folder/'images.csv.gz')
    x=x[x.split.isin(['test','external'])&x.method.isin(METHODS)]
    assert not x.duplicated(['method','id']).any() and len(x)==5801*3
    y={m:v.set_index('id').loc[decisions.id].reset_index().assign(seed=s) for m,v in x.groupby('method',sort=False)}
    assert set(y)==set(METHODS)
    for m in METHODS:y[m]['restored']=int(m!='bicubic')
    ranked=selected_ranks(decisions,STRATEGIES)
    blocks=[]
    for k in STRATEGIES:
        on=ranked[k]<=(ranked.domain_n*50+50)//100
        z=y['crackpath'].copy()
        z.loc[~on]=y['bicubic'].loc[~on]
        assert (z.restored>0).equals(on.rename('restored'))
        assert (z.groupby('ds').restored.sum()==(z.groupby('ds').size()+1)//2).all()
        blocks.append(z[['id','method','restored','path_key']].assign(budget=50,selector=k))
        z['method']=k;y[k]=z
    root=(Path('tmp/grid_summary') if trial else TABLE/'grid_allocation')/label(r,d)
    root.mkdir(exist_ok=True,parents=True)
    file=root/(str(s)+'.csv.gz')
    alloc=pd.concat(blocks,ignore_index=True)
    if r==4 and d=='plain' and (folder/'allocation.csv.gz').exists():
        base=pd.read_csv(folder/'allocation.csv.gz')
        q=base[(base.experiment=='policies')&(base.budget==50)&base.policy.isin(STRATEGIES)]
        q=q.rename(columns={'policy':'selector','chosen_path_key':'path_key','used_method':'method'})
        def order(a):return a[alloc.columns].sort_values(['selector','id']).reset_index(drop=True)
        pd.testing.assert_frame_equal(order(alloc),order(q),check_dtype=False,check_exact=True)
    tmp=file.with_suffix('.gz.part')
    alloc.to_csv(tmp,index=False,compression={'method':'gzip','compresslevel':3,'mtime':1})
    tmp.replace(file)
    proof=dict(scale=r,mode=d,seed=s,source=str(folder),input_meta=fingerprint(folder/'complete.json'),
        allocation=str(file),sha256=fingerprint(file),images=len(decisions),rows=len(alloc))
    return y,proof
def group(r,d,tag,trial):
    frames=[];summary=[];receipts=[]
    for s in ORDER:
        y,report=one(r,d,s,tag,trial)
        receipts.append(report)
        for m,x in y.items():
            q=50 if m in STRATEGIES else 100
            summary.extend(reduce_frame(x,s,label(r,d),q))
            frames.append(x[IDENTITY+['method',*ENDPOINTS]])
    z=pd.concat(frames,ignore_index=True)
    assert len(z)==3*5801*6
    pair=[]
    for scope,g in scopes(z):
        for a,b in [('crackpath','bicubic'),('crackpath','real'),('budget','random'),('budget','direct_gain')]:
            pair.extend(compare(g,a,b,label(r,d),scope,ENDPOINTS))
    u=z.set_index(['method',*IDENTITY])
    gains={a+'_minus_'+b:u.loc[a,FACTOR].sort_index()-u.loc[b,FACTOR].sort_index() for a,b in
           [('crackpath','bicubic'),('real','bicubic'),('budget','direct_gain')]}
    print('grid read',r,d,len(summary),len(pair),flush=True)
    return summary,pair,gains,receipts
def interaction(frames,n=3*5801):
    results=[];tests=[]
    for r in (2,8):
        for d in MODES[1:]:
            for k in frames[4,'plain']:
                v,w,y,z=(frames[a,b][k] for a,b in [(r,d),(r,'plain'),(4,d),(4,'plain')])
                assert v.index.equals(w.index) and v.index.equals(y.index) and v.index.equals(z.index)
                a=v-w;b=y-z
                delta=a-b
                assert len(delta)==n and delta[['iou','utility']].notna().all().all()
                for scope,g in scopes(delta.reset_index()):
                    for seed,t in g.groupby('seed'):
                        results.append(dict(scale=r,mode=d,contrast=k,scope=scope,seed=seed,**t[FACTOR].mean().to_dict()))
                both=pd.concat([a.reset_index().assign(method='changed'),b.reset_index().assign(method='reference')],ignore_index=True)
                for scope,t in scopes(both):
                    for row in compare(t,'changed','reference',f'x{r}_{d}',scope,FACTOR):
                        row.update(contrast=k,scale=r,mode=d)
                        tests.append(row)
    return pd.DataFrame(results),tests
def adjust(rows):
    v=formal_pvalues(rows)
    v['p_holm_over_conditions']=np.nan
    for k,b in v.dropna(subset=['p_paired_group_wilcoxon']).groupby('scope'):
        v.loc[b.index,'p_holm_over_conditions']=multipletests(b.p_paired_group_wilcoxon.to_numpy(),method='holm')[1]
    return v
def main(trial):
    tag='trial' if trial else lock()
    cells=[(4,'plain')] if trial else [(r,d) for r in SCALES for d in MODES]
    values=[];tables=[];proof=[];changed={}
    for r,d in cells:
        t,p,g,v=group(r,d,tag,trial)
        values.extend(t);tables.extend(p);proof.extend(v)
        changed[r,d]=g
    if trial:
        # Exercise the exact interaction function on identical, nonempty data; every contrast must vanish.
        for r in SCALES:
            for d in MODES:changed[r,d]=g
        v=g['crackpath_minus_bicubic']
        assert np.nanmax(np.abs(((v-v)-(v-v)).to_numpy()))==0
        ix=(v.index.get_level_values('ds')=='DeepCrack')&v.index.get_level_values('id').isin(
                 v[v.index.get_level_values('ds')=='DeepCrack'].index.get_level_values('id').unique()[:10])
        trial_data={k:{m:table.loc[ix] for m,table in g.items()} for k in changed}
        w,h=interaction(trial_data,30)
        assert len(w)==3*36 and np.nanmax(np.abs(w[FACTOR].to_numpy()))==0 and all(row['p_paired_group_wilcoxon']==1. for row in h)
        assert len(adjust(tables))==len(tables) and len(values)==180
        print('trial primary agreement ok');return
    s,z=summarise(values,MODE)
    assert len(s)==3780 and len(z)==1260
    write(adjust(tables),'paired_factor_grid')
    q,t=interaction(changed)
    assert len(q)==1080
    write(q,MODE+'_interactions_seeds')
    write(intervals(q,['scale','mode','contrast','scope']),MODE+'_interactions_summary')
    write(adjust(t),'paired_factor_grid_interactions')
    write(pd.DataFrame(proof),MODE+'_sources')
    print('grid summaries complete',len(tables),len(t),len(proof))
if __name__=='__main__':main('--trial' in sys.argv)
