"""Cost and timing of ablation and supplementary pipelines, strictly paired by seed and images."""
from common import *
from variant_benchmark import VARIANTS,digest_file
from analysis_tables import write,intervals
from scipy import stats
from statsmodels.stats.multitest import multipletests
import pandas as pd,sys
def read(s,trial):
    where=Path('tmp/variant_cost' if trial else 'results/efficiency')/str(s)/'variants'
    plan=read_json(where/'order.json')
    groups=1 if trial else 8
    assert len(set(plan['ids']))==groups*16 and plan['trial']==trial
    if not trial:
        assert plan['ids']==read_json(where.parent/'e2e_ids.json')
        assert len(plan['methods'])==len(VARIANTS)==len(set(plan['methods'])) and set(plan['methods'])==set(VARIANTS)
    baselines={}
    for v in plan['methods']:
        f=where/v/'times.csv'
        meta=read_json(f.with_name('benchmark.json'))
        assert meta['sha256']==digest_file(f) and meta['groups']==groups and meta['method']==v
        for model,h in meta['weights'].items():assert digest_file(model)==h
        records=pd.read_csv(f)
        assert len(records)==2*groups and not records.duplicated(['group','budget']).any()
        assert set(records.method)=={v} and set(records.budget)=={50,100} and set(records.seed)=={s}
        assert (records.wall_ms>=records.total_ms).all() and (records.observed_sr_images==records.images*records.budget/100).all()
        assert (records.observed_sr_calls==records.observed_sr_images/4).all() and (records.bs==4).all()
        assert all(len(t['flags'])==16*t['budget']//100 for t in meta['decisions'])
        cfg=meta['resource']
        for b,g in records.groupby('budget'):
            count=cfg[str(b)]
            assert len(g)==groups and g.images.sum()==16*groups
            assert count['resident_parameters']>=count['used_parameters']>0 and count['counted_flops']>0
            ids=tuple(g.sort_values('group').before_pixels)
            k='multi' if v.startswith('multi_') else 'native' if v.startswith('native_') else 'shared'
            assert baselines.setdefault(k,ids)==ids,(s,v,b)
            t=dict(seed=s,method=v,budget=b,bs=4,images=int(g.images.sum()),uses_graph=int(cfg['has_graph']),
                specialist=int(cfg['parameters']['second']>0),observed_sr_images=int(g.observed_sr_images.sum()),
                observed_sr_calls=int(g.observed_sr_calls.sum()),peak_mib=g.peak_mib.max(),wall_ms=g.wall_ms.sum(),
                ms_image=g.wall_ms.sum()/g.images.sum(),fps=1000*g.images.sum()/g.wall_ms.sum(),
                p90_ms_cohort=g.wall_ms.quantile(.9),parameters_M=count['used_parameters']/1e6,
                resident_M=count['resident_parameters']/1e6,neural_gflop=count['counted_flops']/1e9,
                graph_parameters=cfg['parameters']['graph'],graph_flops=cfg['flops']['graph'])
            for stage in ['preprocess_ms','base_ms','decision_ms','sr_and_segment_ms','graph_ms']:
                t[stage]=g[stage].sum()/g.images.sum()
            yield t
def run(trial):
    seeds=[3407] if trial else SEEDS
    a=pd.DataFrame(v for s in seeds for v in read(s,trial))
    assert len(a)==len(seeds)*(8 if trial else len(VARIANTS))*2
    for key in ['parameters_M','resident_M','neural_gflop']:
        assert a.groupby(['method','budget'])[key].nunique().max()==1
    assert a[a.method.isin(['primary','matched'])].groupby('budget').parameters_M.nunique().max()==1
    print('variant resources',len(a),int(a.observed_sr_images.sum()),int(a.images.sum()),flush=True)
    if trial:
        print(a[['method','budget','ms_image','parameters_M','neural_gflop']].to_string(index=False))
        return
    write(a,'variant_runtime_seeds')
    write(intervals(a,['method','budget','bs']),'variant_runtime_summary')
    pairs=[]
    for q,df in a.groupby('budget'):
        x={k:d.set_index('seed').loc[list(SEEDS)] for k,d in df.groupby('method')}
        for k,g in x.items():
            if k=='primary':continue
            for metric in ['parameters_M','resident_M','neural_gflop','ms_image','fps','peak_mib','graph_ms']:
                d=g[metric]-x['primary'][metric];sd=d.std(ddof=1);m=d.mean();half=stats.t.ppf(.975,2)*sd/math.sqrt(3)
                test=float(2*stats.t.sf(abs(m)*math.sqrt(3)/sd,2)) if sd>1e-11 and metric in ['ms_image','fps','peak_mib','graph_ms'] else np.nan
                pairs.append(dict(A=k,B='primary',budget=q,metric=metric,delta_A_minus_B=m,delta_sd=sd,delta_lo95=m-half,delta_hi95=m+half,
                            p_seed_t=test,**{f'delta_seed_{s}':d[s] for s in SEEDS}))
    frame=pd.DataFrame(pairs);frame['p_holm']=np.nan
    for q,g in frame.dropna(subset=['p_seed_t']).groupby('budget'):
        frame.loc[g.index,'p_holm']=multipletests(g.p_seed_t.to_numpy(),method='holm')[1]
    write(frame,'paired_variant_runtime')
if __name__=='__main__':run('--trial' in sys.argv)
