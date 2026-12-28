"""Recheck selection quotas and joins, including every component combination."""
from common import *
from budgets import *
import argparse
def audit(seed,trial):
    root=Path('tmp/graph_eval')/MAIN/str(seed) if trial else main_folder(seed)
    splits=['val','dev'] if trial else ['test','external']
    x=pd.read_csv(root/'images.csv.gz')
    x=x[x.split.isin(splits)]
    refs={name:subset.set_index('id') for name,subset in x.groupby('method')}
    assert len(refs)==16
    dec=pd.read_csv(root/'decisions.csv.gz')
    assert (dec.chosen_nodes==dec.bits_crackpath.map(lambda n:int(n).bit_count())).all()
    assert (dec.n_nodes<=14).all() and (dec.n_edges<=42).all()
    assert (dec.represented<=dec['diff']).all()
    allrows=[];prev={}
    for df in assemble(seed,False,root,splits):
        m=df.method.iloc[0];b=int(df.budget.iloc[0])
        mask=df.restored.to_numpy()>0
        assert len(df)==df.id.nunique()==len(refs['bicubic'])
        assert not prev.get(m,set())-set(df.id[mask])
        prev[m]=set(df.id[mask])
        for chosen,subset in df.groupby('used_method'):
            agree=refs[chosen].loc[subset.id]
            assert np.array_equal(agree.path_key.to_numpy(),subset.path_key.to_numpy())
            assert np.array_equal(agree.fp.to_numpy(),subset.fp.to_numpy())
            assert np.array_equal(agree.fn.to_numpy(),subset.fn.to_numpy())
        if m=='budget' or m=='S1G1D1':
            if b==0:assert (df.used_method=='bicubic').all()
            if b==100:assert (df.used_method=='crackpath').all()
        allrows.append((m,b,len(df),int(mask.sum())))
    assert len(allrows)==46
    return dict(seed=seed,trial=trial,n_selectors=len(allrows),quotas=allrows,joined=True,nested=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--trial',action='store_true');a=p.parse_args()
    result=[audit(seed,a.trial) for seed in ([3407] if a.trial else SEEDS)]
    write_json('tmp/verify_quota.json' if a.trial else 'results/audit/allocation.json',result)
    print('passed',[(v['seed'],v['n_selectors']) for v in result])
