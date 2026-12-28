"""Cross-fitted graph inputs. Group tests use the 47 contrasts locked before fold training."""
from cross_lock import *
from cross_eval import KEYS,ACTIONS,NAMES,BASELINES,prior
from analysis_tables import aggregate,intervals,TABLE
from certified_stats import partitions
from scipy.stats import t
from statsmodels.stats.multitest import multipletests
import pandas as pd
METRICS=PLAN['metrics']
CONTRASTS={}
for a,b in [('held','seen'),('held','full'),('seen','full')]:
    for m,k in product(MODES_X,ACTIONS):
        CONTRASTS[f'{a}_vs_{b}_{m}_{k}']={f'{a}_{m}_{k}':1,f'{b}_{m}_{k}':-1}
for a,k in product(ARMS,ACTIONS):
    CONTRASTS[f'context_vs_isolated_{a}_{k}']={f'{a}_context_{k}':1,f'{a}_isolated_{k}':-1}
for m in MODES_X:
    CONTRASTS['interaction_'+m]={f'held_{m}_graph':1,f'held_{m}_independent':-1,f'seen_{m}_graph':-1,f'seen_{m}_independent':1}
for a,b in product(KEYS,BASELINES):
    CONTRASTS[a+'_graph_vs_'+b]={a+'_graph':1,b:-1}
COEF=np.array([[v.get(k,0) for k in NAMES] for v in CONTRASTS.values()],np.int64)
assert np.all(COEF.sum(1)==0) and COEF.shape==(47,21)
def signs(z):
    # Common independent signs per parent group. Undefined columns have no contribution.
    present=np.isfinite(z)
    size=present.sum(0)
    a=np.nan_to_num(z);k=len(a)
    observed=np.abs(a.sum(0))
    rng=np.random.default_rng(172932)
    exact=k<=16
    n=(1<<k) if exact else 19999
    counts=np.zeros(z.shape[1],np.int64)
    sequence=hashlib.sha256()
    for j in range(0,n,1024):
        r=min(1024,n-j)
        bits=((np.arange(j,j+r)[:,None]>>np.arange(k))&1).astype(np.int8) if exact else rng.integers(0,2,(r,k),dtype=np.int8)
        sequence.update(np.packbits(bits,bitorder='little').tobytes())
        delta=(bits*2-1).astype(np.float64)@a
        counts+=(np.abs(delta)>=observed-1.e-11*np.maximum(1.,np.abs(a).sum(0))).sum(0)
    correction=int(not exact)
    prob=(counts+correction)/(n+correction)
    prob[size==0]=1.
    adj=multipletests(prob,method='holm')[1]
    return counts,n,prob,adj,size,sequence.hexdigest()
def estimate(label,group,w):
    # i=images, s=seeds, m=choices, v=metrics, k=contrasts
    d=np.einsum('ismv,km->iskv',w,COEF)
    keys=[(k,m) for k in CONTRASTS for m in METRICS]
    byseed=d.reshape(len(group),3,len(keys))
    effect=byseed.mean(axis=1)
    means=pd.DataFrame(effect).groupby(group.to_numpy(),sort=True).mean().to_numpy()
    counts,n,p,adj,sizes,digest=signs(means)
    out=[]
    for i,(key,metric) in enumerate(keys):
        eligible=np.isfinite(effect[:,i])
        r=dict(scope=label,contrast=key,metric=metric,images=int(eligible.sum()),groups=int(sizes[i]),
               groups_drawn=len(means),swaps=n,extreme=int(counts[i]),exact=int(len(means)<=16),bitstream=digest)
        if eligible.any():
            v=byseed[eligible,:,i].mean(0)
            mu=v.mean();sigma=v.std(ddof=1)
            margin=t.ppf(.975,2)*sigma/math.sqrt(3)
            r.update({f'seed_{s}':u for s,u in zip(SEEDS,v,strict=True)})
            r.update(delta=mu,sd=sigma,lo95=mu-margin,hi95=mu+margin,scene_delta=np.nanmean(means[:,i]),
                     p_two_sided=p[i],p_holm=adj[i])
        out.append(r)
    return out

def training():
    history=[]
    for s in SEEDS:
        first=[];orders=[]
        for arm in ARMS:
            for k in MODES_X:
                p=head(s,arm,k)
                c=read_json(p/'config.json');h=read_json(p/'done.json')
                first.append(c['starts'])
                orders.append([item['order'] for item in h['stages']])
                assert c['source']==sha(data(s,arm)/'done.json') and not c['trial'] and c['validation']==sha(val(s)/'done.json')
                vals=[json.loads(q) for q in (p/'records.jsonl').read_text().splitlines()]
                for stage,config in zip(STEPS,h['stages'],strict=True):
                    tab=[v for v in vals if v['stage']==stage]
                    assert len(tab)==config['epochs'] and min(tab,key=lambda t:t['key'])['epoch']==config['selected']
                    for item in tab:
                        history.append(dict(seed=s,arm=arm,mode=k,selected=int(item['epoch']==config['selected']),**item))
        assert len({tuple(v) for v in first})==len({tuple(v) for v in orders})==1
    assert len(history)==648
    return pd.DataFrame(history)
def directions(x):
    out=[]
    for scope in ('ALL','ID','OOD'):
        d=x[x.scope.eq(scope)].groupby('method')[METRICS].mean()
        for k in MODES_X:
            def inc(a):return d.loc[f'{a}_{k}_graph'].utility-d.loc[f'{a}_{k}_independent'].utility
            diff=d.loc['held_'+k+'_graph']-d.loc['seen_'+k+'_graph']
            ok=diff.iou>0 and diff.utility>0 and diff.connected>=0 and diff.false_link<=0
            out.append(dict(scope=scope,mode=k,**diff.to_dict(),held_gain=inc('held'),seen_gain=inc('seen'),
                net_gain=inc('held')-inc('seen'),passes=bool(ok),interaction=bool(inc('held')>0 and inc('held')>inc('seen'))))
    return pd.DataFrame(out)
def facts(path):
    with np.load(path/'facts.npz',allow_pickle=False) as z:return {k:z[k] for k in z.files}
def opportunity(label,s,src,table,mask):
    f={k:v[mask] for k,v in table.items()}
    p,n=f['states'].sum(0)
    def safe(a,b):return float(a)/b if b else np.nan
    def mean(v):return np.asarray(v,float).mean()
    a=f['before'];b=f['after']
    return dict(scope=label,seed=s,source=src,images=len(a),nodes=int(f['n'].sum()),edges=int(f['e'].sum()),sets=int(f['s'].sum()),
            positive=int(f['positive'].sum()),negative=int(f['negative'].sum()),base_iou=mean(a[:,1]),base_u=mean(a[:,0]),
            restored_iou=mean(b[:,1]),restored_u=mean(b[:,0]),maxgain=mean(f['maxgain']),possible=mean(f['maxgain']>0),
            **dict(zip('p00 p01 p10 p11 n00 n01 n10 n11'.split(),[*p,*n],strict=True)),
            repair_rate=safe(p[1],p.sum()),break_rate=safe(p[2],p.sum()),false_rate=safe(n[1],n.sum()),removal_rate=safe(n[2],n.sum()))
def run(trial):
    mark='trial' if trial else seal()
    sources={};packed={};tables={}
    tests=[];details=[];seeds=[]
    if not trial:
        for s in SEEDS:
            for k in (*ARMS,'validation'):
                root=val(s) if k=='validation' else data(s,k)
                u=facts(root);assert sha(root/'facts.npz')==read_json(root/'done.json')['files']['facts.npz']
                details.append(opportunity('validation' if k=='validation' else 'training',s,k,u,slice(None)))
    for extra in (False,True):
        cube=[];frames=[];opportunities=[]
        code='extra' if extra else 'original'
        for s in SEEDS:
            path=target(s,extra) if not trial else Path('tmp/cross_eval')/('extra' if extra else 'main')
            c=read_json(path/'complete.json')
            assert c['seal']==mark and c['methods']==NAMES and c['trial']==trial
            assert c['facts']==sha(path/'facts.npz')
            if not trial:
                assert c['seed']==s and c['prior']==sha(prior(s,extra)/'complete.json')
                for name in ['images.csv.gz','paths.csv.gz','decisions.csv.gz','masks.zst','mask_index.csv.gz','facts.npz','complete.json']:
                    key=path/name
                    sources[str(key)]=sha(key)
            x=pd.read_csv(path/'images.csv.gz')
            decisions=pd.read_csv(path/'decisions.csv.gz')
            ids=x[x.method=='bicubic'][['id','ds','group','split']].reset_index(drop=True)
            assert list(x.method)==NAMES*len(ids) and np.array_equal(x.id,np.repeat(ids.id,len(NAMES)))
            assert ids.id.is_unique and ids.id.equals(decisions.id)
            if not cube:ref=ids
            else:assert ids.equals(ref)
            values=x[METRICS].to_numpy().reshape(len(ids),len(NAMES),len(METRICS))
            assert np.array_equal(np.isfinite(values),np.broadcast_to(np.isfinite(values[:,:1]),values.shape))
            v=facts(path)
            assert np.array_equal(v['id'],ids.id)
            assert np.array_equal(v['n'],decisions.n)
            np.testing.assert_allclose(v['before'][:,:2],values[:,0,[1,0]],atol=1.e-7)
            for k in KEYS:
                chosen=decisions['selected_'+k].to_numpy()>0
                expected=values[np.arange(len(ids)),np.where(chosen,NAMES.index(k+'_graph'),0)]
                assert np.array_equal(expected,values[:,NAMES.index(k+'_half')],equal_nan=True)
                for _,g in decisions.groupby('stratum'):
                    ordered=g.sort_values(['rank_'+k,'id'],ascending=[False,True])
                    assert np.array_equal(ordered['order_'+k],np.arange(len(g)))
                    assert np.array_equal(ordered['selected_'+k],np.arange(len(g))<(len(g)+1)//2)
            cube.append(values);opportunities.append(v);frames.append((x,decisions))
        w=np.stack(cube,axis=1)
        assert np.array_equal(np.isfinite(w),np.broadcast_to(np.isfinite(w[:,:1,:1]),w.shape))
        if not trial:
            path=DIR/(code+'.npz')
            np.savez_compressed(path,values=w,**{k:np.asarray(ref[k].tolist()) for k in ref.columns})
            packed[str(path)]=sha(path)
        for label,ix in ([(code,np.ones(len(ref),bool))] if trial else partitions(ref,extra)):
            mask=np.asarray(ix)
            u=ref[mask]
            tests.extend(estimate(label,u.group,w[mask]))
            for s,(x,d),v in zip(SEEDS,frames,opportunities,strict=True):
                details.append(opportunity(label,s,'deployment',v,mask))
                sample=x[np.repeat(mask,len(NAMES))]
                for m,g in sample.groupby('method',sort=False):
                    agg=aggregate(g)
                    agg['restored_fraction']=0. if m=='bicubic' else d.loc[mask,'selected_'+m[:-5]].mean() if m.endswith('_half') else 1.
                    seeds.append(dict(scope=label,seed=s,method=m,**agg))
    runs=pd.DataFrame(seeds)
    summary=intervals(runs,['scope','method'])
    effects=pd.DataFrame(tests)
    opp=pd.DataFrame(details)
    scopes=2 if trial else 15
    assert len(runs)==scopes*63 and len(summary)==scopes*21 and len(effects)==scopes*282
    print('rows',len(runs),len(summary),len(effects),len(opp),flush=True)
    if trial:return
    assert len(opp)==57
    direction=directions(runs)
    for k,table in [('seeds',runs),('summary',summary),('effects',effects),('opportunity',opp),('checks',direction),('training',training())]:
        f=TABLE/('cross_'+k+'.csv')
        table.to_csv(f,index=False,float_format='%.16g')
        tables[str(f)]=sha(f)
    write_json(DIR/'analysis.json',dict(seal=mark,matrices=packed,sources=sources,tables=tables,
               methods=NAMES,fields=METRICS,contrasts=CONTRASTS))
    print(direction.to_string(index=False))
    print(runs[runs.scope=='ALL'].groupby('method')[METRICS].mean().to_string())
if __name__=='__main__':run('--trial' in sys.argv)
