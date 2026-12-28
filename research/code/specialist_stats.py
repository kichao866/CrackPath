"""Score transfer delta against each model's own initial segmentation and simple controls."""
from common import *
from analysis_tables import compare,write,aggregate,intervals,formal_pvalues,scopes
from specialist_lock import BASE,DEST,AUD,MODELS,NAMES,lock,sha,design
import sys,pandas as pd
PAIRED=['iou','connected','false_link','utility']
def build(kind,seed):
    folder=DEST/kind/str(seed)
    base=BASE/kind/str(seed)
    cfg=read_json(folder/'complete.json')
    assert cfg['seal']==lock(kind,seed) and cfg['methods']==NAMES and not cfg['trial']
    assert cfg['seed']==seed and cfg['model']==kind
    x=pd.read_csv(folder/'images.csv.gz')
    u=pd.read_csv(folder/'decisions.csv.gz')
    baseline=pd.read_csv(base/'images.csv.gz')
    y=x[x.method=='bicubic']
    assert x.method.unique().tolist()==NAMES and not x.duplicated(['id','method']).any()
    assert list(y.id)==list(baseline.id)==list(u.id) and y.id.is_unique
    assert len(y)==6327 and len(x)==cfg['image_method_rows']==6327*len(NAMES)
    assert x.groupby('id').size().eq(len(NAMES)).all()
    assert u.preserve_exchange.eq(1).all() and u.n_nodes.between(0,14).all()
    diff=u.initial_differences.values
    assert int((diff>0).sum())==cfg['initial_images_changed'] and diff.sum()==cfg['initial_pixels_changed']
    for q in ['tp','fp','fn','tn','cldice','connected','false_link','apls','iou']:
        np.testing.assert_allclose(y[q].to_numpy()[diff==0],baseline[q].to_numpy()[diff==0],atol=1.e-10,equal_nan=True)
    x['seed']=seed;x['model']=kind;x['same']=x.id.map(u.set_index('id').initial_differences.eq(0))
    return x,dict(model=kind,seed=seed,peak_mib=cfg['peak_mib'],seconds=cfg['seconds'],
        images=len(y),mismatched_images=cfg['initial_images_changed'],mismatched_pixels=cfg['initial_pixels_changed'],
        feature_shape='x'.join(map(str,cfg['feature_shape'])),cut=cfg['threshold'],checkpoint_epoch=cfg['epoch'],
        batch=cfg['batch'],mean_edited=u.bits_crackpath.ne(0).mean(),exchange_rate=u.bits_exchange.ne(0).mean(),
        mean_nodes=u.n_nodes.mean(),mean_edges=u.n_edges.mean(),mean_preserving=u.preserve_crackpath.mean(),
        sha256=sha(folder/'complete.json'))
def cohorts(x):
    yield from scopes(x[x.split.isin(['test','external'])])
    yield 'Source_validation',x[x.split=='val']
    yield 'CFD_dev',x[x.split=='dev']
def changes(matrix):
    out=[]
    for scope in ('ALL','ID','OOD'):
        for model in MODELS:
            sub=matrix[(matrix.scope==scope)&(matrix.model==model)]
            a=sub[sub.method=='crackpath'].set_index('seed')
            for name in ('bicubic','union'):
                b=sub[sub.method==name].set_index('seed')
                r=dict(scope=scope,model=model,A='crackpath',B=name)
                for metric in ('iou','connected','false_link','micro_iou','fp','fn','utility','new_break'):
                    d=a[metric]-b[metric];assert len(d)==3
                    for s in SEEDS:r[metric+'_'+str(s)]=d.loc[s]
                    r['delta_'+metric]=d.mean() if d.notna().all() else np.nan
                keys=['iou','connected','false_link']
                if any(pd.isna(r['delta_'+k]) for k in keys):result='undefined'
                else:result='pass' if r['delta_iou']>0 and r['delta_connected']>=0 and r['delta_false_link']<=0 else 'fail'
                out.append(dict(**r,direction=result))
    return pd.DataFrame(out)
def run():
    design()
    details=[];sums=[];tests=[]
    for kind in MODELS:
        records=[]
        for seed in SEEDS:
            x,q=build(kind,seed)
            details.append(q);records.append(x)
        x=pd.concat(records,ignore_index=True)
        same=x.groupby('id')['same'].all()
        x['same']=x.id.map(same)
        for key,z in cohorts(x):
            for (s,k),data in z.groupby(['seed','method']):
                def record(name,df):
                    sums.append(dict(model=kind,scope=key,subset=name,method=k,seed=s,**aggregate(df)))
                record('all',data)
                if not data.same.all() and data.same.any():record('parity',data[data.same])
            for name in NAMES:
                if name!='crackpath':
                    tests.extend(dict(model=kind,**e) for e in compare(z,'crackpath',name,'specialist',key,PAIRED))
    from specialist_verify import generate_counts
    generate_counts()
    stats=pd.DataFrame(sums)
    assert len(stats[stats.subset=='all'])==4*12*8*3
    # Missing-target masks do not change which membership was retained for paired primary tests.
    directions=changes(stats[stats.subset=='all'])
    probes=formal_pvalues(tests)
    assert not probes.duplicated(['model','scope','metric','A','B']).any()
    frames={'specialist_seeds':stats,'specialist_summary':intervals(stats,['model','scope','subset','method']),
        'specialist_directions':directions,'specialist_parity':pd.DataFrame(details),'paired_specialist':probes}
    for name,v in frames.items():write(v,name)
    write_json(AUD/'summary.json',dict(input_sha256={r['model']+'_'+str(r['seed']):r['sha256'] for r in details},
        tables={name:sha('results/stats/'+name+'.csv') for name in frames},parity_images=sum(r['mismatched_images'] for r in details),
        parity_pixels=sum(r['mismatched_pixels'] for r in details),queries=len(probes),seed_cells=len(stats),
        counts_sha256=sha(AUD/'paired_counts.csv.gz'),main_signs=directions[directions.scope=='ALL'].direction.value_counts().to_dict()))
    print(directions[directions.scope=='ALL'][['scope','model','A','B','delta_iou','delta_connected','delta_false_link','direction']].to_string(index=False))
if __name__=='__main__':run()
