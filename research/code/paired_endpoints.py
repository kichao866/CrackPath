"""Additional paired endpoints outside the primary hypothesis family.
Direct comparisons use the same source IDs. Do not recompute or replace the locked Holm families.
"""
from analysis_tables import compare,formal_pvalues,write,KEYS,TABLE,scopes
from common import *
from budgets import MAIN,assemble
import pandas as pd
import sys
IDX=['id','group','ds','split','seed','method']
STATIC=['iou','dice','precision','recall','cldice','boundary_f1','apls','connected','false_link','longest_gap','length_error','relative_length_error','fp','fn','covered','utility']
ENDPOINTS=STATIC+['new_break','recovered','new_false','false_removed']
def data(folder,methods=None,cohort=None):
    stack=[]
    for s in SEEDS:
        path=Path(folder)/str(s)
        meta=read_json(path/'complete.json')
        assert meta['seed']==s
        x=pd.read_csv(path/'images.csv.gz',usecols=lambda k:k in IDX+ENDPOINTS)
        if methods:x=x[x.method.isin(methods)].copy()
        if cohort is None:x=x[x.split.isin(['test','external'])].copy()
        assert not x.duplicated(['id','method']).any(),(folder,s)
        if cohort is None:assert set(x.groupby('method').size().values)=={5801},(folder,s)
        x['seed']=s
        stack.append(x)
    return pd.concat(stack,ignore_index=True)
def pack(table,exp,a,others,metrics,scope_only=None):
    frames=[(scope_only,table)] if scope_only else scopes(table)
    for scope,g in frames:
        index=['id','group','seed']
        p=g[g.method==a].set_index(index)
        assert len(p)>0 and p.index.is_unique
        assert set(p.index.get_level_values('seed'))==set(SEEDS)
        for other in others:
            if a==other:continue
            q=g[g.method==other].set_index(index)
            assert len(q)==len(p)==len(p.index.intersection(q.index)),(exp,a,other,scope)
            perseed=(p[metrics]-q[metrics]).groupby(level='seed').mean()
            for entry in compare(g,a,other,exp,scope,metrics):
                delta=perseed[entry['metric']]
                assert np.isclose(delta.mean(),entry['delta_A_minus_B'],atol=1e-10)
                entry.update(delta_sd=delta.std(ddof=1),**{'delta_'+str(s):delta.loc[s] for s in SEEDS})
                yield entry
def save(out,rows,references=()):
    z=formal_pvalues(rows)
    names=['experiment','scope','A','B','metric']
    assert not z.duplicated(names).any()
    for src in references:
        ref=pd.read_csv(TABLE/('paired_'+src+'.csv'))
        orig=ref.merge(z,on=names,validate='one_to_one')
        assert len(orig)==len(ref),(src,len(orig),len(ref))
        for k in ('delta_A_minus_B','delta_lo95','delta_hi95','p_paired_seed_t','p_paired_group_wilcoxon','n_original_groups'):
            np.testing.assert_allclose(orig[k+'_x'],orig[k+'_y'],equal_nan=True,atol=1e-8,rtol=1e-7,err_msg=src+' '+k)
    print(out,len(z),z.groupby('experiment').size().to_dict(),flush=True)
    write(z,'expanded_tests_'+out)
def primary():
    x=data(Path('results/main')/MAIN)
    swin=data('results/transfer/segformer_x4_plain_swin',['swinir'])
    x=pd.concat([x,swin],ignore_index=True)
    out=list(pack(x,'repair','crackpath',x.method.unique(),ENDPOINTS))
    w=data('results/whole',cohort='whole')
    out.extend(pack(w,'whole','crackpath100',['crackpath50','bicubic'],ENDPOINTS,'CRACK500_full'))
    save('primary',out,['whole'])
    parts={}
    for seed in SEEDS:
        for table in assemble(seed):
            q=int(table.budget.iloc[0]);exp=table.experiment.iloc[0]
            if q in (25,50,75):parts.setdefault(exp+str(q),[]).append(table[IDX+ENDPOINTS])
    rows=[]
    for name,g in parts.items():
        t=pd.concat(g,ignore_index=True)
        ref='S1G1D1' if name.startswith('factors') else 'budget'
        rows.extend(pack(t,name,ref,t.method.unique(),ENDPOINTS))
    save('budget',rows,['budget'])
def transfer():
    assert len(list(Path('results/transfer').glob('*/*/complete.json')))==42
    rows=[]
    for k in sorted(Path('results/transfer').glob('*')):
        if not k.is_dir():continue
        t=data(k)
        rows.extend(pack(t,'transfer_'+k.name,'crackpath',['bicubic'],ENDPOINTS))
    save('transfer',rows)
    a=pd.concat([pd.read_csv(TABLE/f'expanded_tests_{key}.csv') for key in ('primary','transfer')])
    ref=pd.read_csv(TABLE/'paired_graph.csv')
    test=ref.merge(a,on=['experiment','scope','metric','A','B'],validate='one_to_one')
    assert len(test)==len(ref)
    np.testing.assert_allclose(test.delta_A_minus_B_x,test.delta_A_minus_B_y,atol=1e-9)
def segmentation():
    cp=data(Path('results/main')/MAIN,['crackpath'])
    models=read_json('runs/crackpath2/release.json')['segmentation']
    assert len(set(models))==11
    table=pd.concat([cp]+[data(Path('results/segmentation')/k) for k in models],ignore_index=True)
    out=list(pack(table,'segmentation','crackpath',models,STATIC))
    save('segmentation',out,['segmentation'])
def controlled():
    from fp_stats import together,SCHEMES
    store={k:[] for k in SCHEMES}
    for seed in SEEDS:
        pieces,calib=together(seed)
        for name,z in zip(SCHEMES,pieces):store[name].append(z[IDX+ENDPOINTS])
    out=[]
    for k,g in store.items():
        x=pd.concat(g,ignore_index=True)
        out.extend(pack(x,k,'crackpath',x.method.unique(),ENDPOINTS))
        out.extend(pack(x,k,'expanded',['crackpath','bicubic','union','expanded_no_graph','add_unlisted'],ENDPOINTS))
    save('controlled',out,['controlled'])
if __name__=='__main__':
    for k in sys.argv[1:] or ['primary','transfer','segmentation','controlled']:
        assert k in ('primary','transfer','segmentation','controlled')
        globals()[k]()
