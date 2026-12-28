"""Separate, complete-pipeline latency and operator-count accounting."""
from common import *
import pandas as pd
from analysis_tables import intervals,write
from benchmark import METHODS
from networks import MODELS
def counts(kind,profile):
    # Avoid counting a reused segmenter twice in the parameter totals.
    record={}
    if kind in ['real','swinir','finetune']:parts=['segformer','swin' if kind=='swinir' else 'real']
    elif kind in ['learned_fusion','union']:
        parts=['segformer','segformer','real']+(['learned_fusion'] if kind=='learned_fusion' else [])
    elif kind in ['closing','geometry','bicubic','upper_hr']:parts=['segformer']
    elif kind in ['crackpath50','crackpath100']:
        fraction=.5 if kind=='crackpath50' else 1.
        parts=['segformer','real','graph','policy']
        record['neural_gflop']=(profile['segformer']['flops']+int(fraction<1)*profile['policy']['flops']+fraction*sum(profile[v]['flops'] for v in ['segformer','real','graph']))/1e9
    else:parts=[kind]
    record['weights_M']=sum(profile[v]['parameters'] for v in set(parts))/1e6
    record['neural_gflop']=record.get('neural_gflop',sum(profile[v]['flops'] for v in parts)/1e9)
    return record
def efficiency():
    components=[];full=[];baselines=[];timings=[];field=[]
    for seed in SEEDS:
        d=Path('results/efficiency')/str(seed)
        profile={k:read_json(d/(k+'.json')) for k in MODELS+['direct_lr','real','swin','graph','matched','policy','direct_gain','learned_fusion']}
        for k,v in profile.items():
            assert v['seed']==seed and len(v['timings_ms'])==60
            components.append(dict(seed=seed,component=k,weights_M=v['parameters']/1e6,requires_grad_M=v['trainable']/1e6,
                              neural_gflop=v['flops']/1e9,**{t:v[t] for t in ['mean_ms','median_ms','p90_ms','p95_ms','fps','peak_allocated_mib','working_mib','model_mib','active_estimate_mib']}))
        assert profile['graph']['parameters']==profile['matched']['parameters']
        runs=pd.read_csv(d/'e2e.csv')
        assert set(runs.method)==set(METHODS)
        for (name,bs),g in runs.groupby(['method','bs']):
            assert len(g)==8 and g.n.sum()==128
            counter=counts(name,profile)
            full.append(dict(seed=seed,method=name,bs=bs,images=g.n.sum(),peak_mib=g.peak_mib.max(),
                ms_image=g.wall_ms.sum()/g.n.sum(),fps=1000*g.n.sum()/g.wall_ms.sum(),p90_ms_cohort=g.wall_ms.quantile(.90),**counter))
        for quota in (0,25,50,75,100):
            for selector in ('budget','direct_gain','global_entropy','local_entropy','low_confidence','random'):
                named=selector if 0<quota<100 else 'budget'
                scorer={'budget':'policy','direct_gain':'direct_gain'}.get(named) if 0<quota<100 else None
                t=quota/100
                flops=profile['segformer']['flops']+t*sum(profile[v]['flops'] for v in ('segformer','real','graph'))
                if scorer:flops+=profile[scorer]['flops']
                baselines.append(dict(seed=seed,budget=quota,selector=selector,neural_gflop=flops/1e9))
        whole_path=Path('results/whole')/str(seed)
        w=pd.read_csv(whole_path/'decisions.csv.gz')
        assert not (w.base_disagreement>0).any()
        for b in (50,100):
            prefix=str(b)+'_'
            y=dict(seed=seed,budget=b,images=len(w),peak_mib=read_json(whole_path/'complete.json')['peak_mib'])
            for k in ['tiles','restored_tiles','preprocess_ms','base_ms','decision_ms','sr_and_segment_ms','graph_ms','stitch_and_tile_ms','threshold_ms','whole_ms']:
                y[k]=w[prefix+k].mean()
            y['images_per_second']=1000/y['whole_ms'];timings.append(y)
        for path in (Path('results/field')/str(seed)).glob('*/complete.json'):
            t=read_json(path)
            assert t['reference']==False and t['seed']==seed
            field.append(dict(id=path.parent.name,seed=seed,**{k:t[k] for k in ['tiles','restored','base_pixels','post_pixels','new_pixels','deleted_pixels','wall_seconds','pipeline_seconds','peak_mib']}))
    assert len(field)==9
    for label,data,group in [('components',components,['component']),('inference',full,['method','bs']),('quota_flops',baselines,['selector','budget']),('whole_runtime',timings,['budget']),('field',field,['id'])]:
        x=pd.DataFrame(data)
        write(x,label+'_seeds')
        write(intervals(x,group),label+'_summary')
if __name__=='__main__':efficiency()
