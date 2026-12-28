"""Recovery quotas and component combinations. Path rows are joined through id and chosen_path_key."""
from common import *
import pandas as pd
import gzip,csv
POLICIES=['random','global_entropy','local_entropy','low_confidence','direct_gain','budget']
QUOTAS=[0,25,50,75,100]
MAIN='segformer_x4_plain_real'
def main_folder(seed):
    return Path('results/main')/MAIN/str(seed)
def selected_ranks(decisions,keys):
    ranks=pd.DataFrame(index=decisions.index)
    for key in keys:
        # A preassigned integer tie break; no method sees a mask or a restored value here.
        rank=decisions.groupby('ds',sort=False)[key].rank(method='first',ascending=False)
        ranks[key]=rank.astype('int32')
    ranks['domain_n']=decisions.groupby('ds',sort=False)['id'].transform('size').astype('int32')
    return ranks
def choices(decisions):
    keys=POLICIES+['rank_no_state','rank_no_graph','rank_plain']
    rank=selected_ranks(decisions,keys)
    for budget in QUOTAS:
        cap=((rank.domain_n*budget+50)//100)
        for key in POLICIES:
            yield 'policies',key,budget,'crackpath',rank[key]<=cap
        if budget in (50,100):
            for state,graph,method in [(1,1,'crackpath'),(0,1,'no_state'),(1,0,'no_graph'),(0,0,'plain')]:
                for gate in (0,1):
                    k=('budget' if method=='crackpath' else 'rank_'+method) if gate else 'random'
                    yield 'factors',f'S{state}G{graph}D{gate}',budget,method,rank[k]<=cap
def assemble(seed,save=False,root=None,splits=('test','external')):
    if root is None:root=main_folder(seed)
    x=pd.read_csv(root/'images.csv.gz',keep_default_na=True)
    decisions=pd.read_csv(root/'decisions.csv.gz')
    x=x[x.split.isin(splits)]
    decisions=decisions[decisions.split.isin(splits)].sort_values('id',kind='stable').reset_index(drop=True)
    ids=decisions.id.tolist();assert len(set(ids))==len(ids)
    candidates={m:g.set_index('id').loc[ids].reset_index() for m,g in x.groupby('method',sort=False)}
    placebo=candidates['bicubic']
    if save:
        f=gzip.open(root/'allocation.csv.gz','wt',compresslevel=3)
        f.write('id,experiment,policy,budget,restored,used_method,chosen_path_key\n')
    try:
        for experiment,policy,budget,method,mask in choices(decisions):
            actual=candidates[method].copy()
            assert actual.id.equals(placebo.id)
            actual.loc[~mask]=placebo.loc[~mask]
            actual['used_method']=actual.method
            actual['method']=policy;actual['budget']=budget;actual['restored']=mask.astype('int8')
            actual['experiment']=experiment;actual['seed']=seed
            assert (actual.groupby('ds').restored.sum()==(actual.groupby('ds').size()*budget+50)//100).all()
            assert np.isclose(actual.loc[~mask,'iou'].sum(),placebo.loc[~mask,'iou'].sum())
            if save:
                sub=actual[['id','experiment','method','budget','restored','used_method','path_key']]
                sub.to_csv(f,index=False,header=False)
            yield actual
    finally:
        if save:f.close()
def measure():
    values=[]
    for seed in SEEDS:
        df=pd.read_csv(f'results/efficiency/{seed}/measured_budgets.csv')
        assert (df.restored_tiles==np.floor(df.quota*df.tiles+.5)).all()
        for (bs,selector,quota),g in df.groupby(['bs','selector','quota']):
            values.append(dict(seed=seed,bs=bs,selector=selector,budget=round(100*quota),
                 mean_ms=g.total_ms.sum()/g.tiles.sum(),median_cohort_ms=g.total_ms.median(),fps=1000*g.tiles.sum()/g.total_ms.sum(),
                 peak_mib=g.peak_mib.max(),graph_ms=g.graph_ms.sum()/g.tiles.sum(),decision_ms=g.decision_ms.sum()/g.tiles.sum(),
                 sr_reseg_ms=g.sr_and_segment_ms.sum()/g.tiles.sum()))
    return pd.DataFrame(values)
def equal_time(agg,hardware):
    """Piecewise-linear expected cohort metrics at a common wall-clock budget. No test-score-dependent search."""
    values=[]
    for (seed,ds),g in agg[agg.experiment=='policies'].groupby(['seed','scope']):
        t=hardware[(hardware.seed==seed)&(hardware.bs==4)]
        lookup={(r.selector,r.budget):r.mean_ms for r in t.itertuples()}
        target=lookup['budget',50]
        for method,s in g.groupby('method'):
            s=s.sort_values('budget')
            times=np.array([lookup[('budget' if b in (0,100) else method,b)] for b in s.budget])
            # Handle co-tenant noise by monotone regression over the five fixed costs.
            from sklearn.isotonic import IsotonicRegression
            times=IsotonicRegression().fit_transform(s.budget,times)
            if not times.min()<=target<=times.max():continue
            row=dict(scope=ds,seed=seed,method=method,target_ms=target,interpolated_percent=float(np.interp(target,times,s.budget)))
            for key in ('iou','dice','cldice','boundary_f1','apls','connected','new_break','false_link','utility'):
                row[key]=np.interp(target,times,s[key])
            values.append(row)
    return pd.DataFrame(values)
