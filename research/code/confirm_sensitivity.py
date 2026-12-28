"""Equal-scene and leave-one-scene-out analyses of two external addenda.
Fixed before supplement scoring. No additional model choice."""
from common import *
from confirm_data import MANIFEST,fingerprint
from analysis_tables import KEYS,write,intervals
from cluster_stats import contrasts,ratio
import pandas as pd,datetime,sys
BASE=Path('results/confirmatory')
SIGNATURE=Path('runs/support/sensitivity.json')
CONTROL={'crackpath':['bicubic','union'],'expanded':['bicubic','union','crackpath','expanded_no_graph']}
DRAWS=10000
def freeze():
    counts=[]
    for ds,z in pd.DataFrame(read_json(MANIFEST)).groupby('ds'):
        groups=z.groupby('group').size().sort_values(ascending=False,kind='stable')
        counts.append(dict(ds=ds,groups=len(groups),largest=groups.index[0],size=int(groups.iloc[0])))
    obj=dict(rules=CONTROL,draws=DRAWS,groups=counts,source=fingerprint('code/confirm_sensitivity.py'),
             images=fingerprint(MANIFEST),prerequisite=fingerprint('runs/support/seal.json'))
    if SIGNATURE.exists():
        old=read_json(SIGNATURE);old.pop('time_utc')
        assert old==obj
    else:
        assert not any(BASE.glob('*/complete.json'))
        write_json(SIGNATURE,dict(time_utc=datetime.datetime.now(datetime.UTC).isoformat(timespec='seconds'),**obj))
    return obj
def grouped_stats(x,ds,top):
    agg=[];behind=[];scenes=[]
    names=sorted(x.group.unique());n=len(names)
    rng=np.random.default_rng(26583+digest(ds))
    draw=rng.multinomial(n,np.full(n,1./n),size=DRAWS).astype(float)
    for method,others in CONTROL.items():
        delta=contrasts(x,method,others,KEYS)
        seen=delta.groupby(level='group')
        sums=seen.sum().loc[names].to_numpy(float)
        size=seen.count().loc[names].to_numpy(float)
        assert names==seen.size().sort_index().index.tolist()
        for weighting in ['equal_images','equal_scenes']:
            weights=size if weighting=='equal_images' else np.float64(size>0)
            values=sums if weighting=='equal_images' else np.nan_to_num(ratio(sums,size))
            sample=ratio(draw@values,draw@weights)
            allweight=weights.sum(0)
            total=values.sum(0)
            mean=ratio(total,allweight)
            without=ratio(total-values,allweight-weights)
            for i,(other,key) in enumerate(delta.columns):
                v=sample[:,i];v=v[np.isfinite(v)]
                a=without[:,i]
                p=a[np.isfinite(a)]
                lo,hi=np.quantile(v,[.025,.975]) if len(v) else (np.nan,np.nan)
                record=dict(scope=ds,A=method,B=other,metric=key,weight=weighting,
                   total_scenes=n,eligible_scenes=int((size[:,i]>0).sum()),eligible_images=int(size[:,i].sum()),
                   estimate=mean[i],lo95=lo,hi95=hi,valid_draws=len(v),largest=top,
                   omit_largest=a[names.index(top)],omit_min=p.min() if len(p) else np.nan,
                   omit_max=p.max() if len(p) else np.nan,omissions_kept=len(p))
                agg.append(record)
                for j,g in enumerate(names):
                    behind.append(dict(scope=ds,A=method,B=other,metric=key,weight=weighting,omitted=g,
                                        eligible_omitted=int(size[j,i]),delta=a[j]))
        for i,(other,key) in enumerate(delta.columns):
            for j,g in enumerate(names):
                scenes.append(dict(scope=ds,A=method,B=other,metric=key,group=g,eligible=int(size[j,i]),
                                   delta=sums[j,i]/size[j,i] if size[j,i] else np.nan))
    return agg,behind,scenes
def run():
    cfg=freeze()
    data=pd.concat([pd.read_csv(BASE/str(s)/'images.csv.gz').assign(seed=s) for s in SEEDS],ignore_index=True)
    groupinfo=[];rows=[];loo=[];scenes=[];seeds=[]
    for entry in cfg['groups']:
        ds=entry['ds'];sub=data[data.ds==ds];top=entry['largest']
        a,b,c=grouped_stats(sub,ds,top);rows+=a;loo+=b;scenes+=c
        g=sub[sub.method=='bicubic'].drop_duplicates('id').groupby('group').size()
        assert g.max()==entry['size'] and g[top]==entry['size']
        for k,v in g.items():groupinfo.append(dict(scope=ds,group=k,images=v,share=v/g.sum(),largest=int(k==top)))
        for (s,m),d in sub.groupby(['seed','method']):
            for tag,pop in [('all',d),('omit_largest',d[d.group!=top])]:
                for weight,v in [('equal_images',pop[KEYS]),('equal_scenes',pop.groupby('group')[KEYS].mean())]:
                    seeds.append(dict(scope=ds,population=tag,weight=weight,seed=s,method=m,**v.mean().to_dict()))
    for a,name in [(rows,'contrasts'),(loo,'omissions'),(scenes,'by_scene'),(groupinfo,'group_sizes'),(seeds,'weighted_seeds')]:
        write(pd.DataFrame(a),'confirm_'+name)
    write(intervals(pd.DataFrame(seeds),['scope','population','weight','method']),'confirm_weighted_summary')
    print('confirmation sensitivity',len(rows),len(loo),len(scenes),len(seeds))
if __name__=='__main__':
    for cmd in sys.argv[1:]:
        if cmd=='freeze':print(freeze()['groups'])
        elif cmd=='evaluate':run()
        else:raise ValueError(cmd)
