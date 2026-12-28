"""Post-primary statistics for paired upstream and downstream model changes."""
from common import *
from refit_lock import PLAN,NAMES,MODES_REF,ARMS,STEPS,AUD,before,indexed,seal,sha,data,net,ready
from background_stats import partitions,pack
from analysis_tables import aggregate,intervals,TABLE
from scipy.stats import t
from statsmodels.stats.multitest import multipletests
import pandas as pd,sys
METHODS=[k+'/'+m for k in ARMS for m in NAMES]
METRICS=PLAN['metrics']
CONTRASTS={}
for a in ARMS:
    for u,v in PLAN['comparisons']:CONTRASTS[a+'_'+u+'_vs_'+v]={a+'/'+u:1,a+'/'+v:-1}
for method in PLAN['cross']:CONTRASTS['joint_vs_fixed_'+method]={'joint/'+method:1,'fixed/'+method:-1}
for u,v in [('isolated','transfer'),('context','isolated')]:
    CONTRASTS['interaction_'+u+'_vs_'+v]={'joint/'+u:1,'joint/'+v:-1,'fixed/'+u:-1,'fixed/'+v:1}
COEF=np.array([[v.get(k,0) for k in METHODS] for v in CONTRASTS.values()],np.int64)
assert np.all(COEF.sum(1)==0) and COEF.shape==(45,32)
def signs(z):
    # Common independent signs per parent group. Undefined columns have no contribution.
    present=np.isfinite(z)
    size=present.sum(0)
    a=np.nan_to_num(z);k=len(a)
    observed=np.abs(a.sum(0))
    rng=np.random.default_rng(113197)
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

def directions(x):
    out=[]
    for key in ['ALL','Concrete400_validation','LSU_test']:
        d=x[(x.scope==key)&(x.arm=='joint')].groupby('method')[['utility','iou','false_link']].mean()
        refit,outcome,trans=d.loc['isolated'],d.loc['post'],d.loc['transfer']
        c=d.loc['context'];gate=d.loc['endpoint_gate'];union=d.loc['union']
        r=dict(scope=key,refit_vs_transfer_iou=refit.iou-trans.iou,refit_vs_transfer_u=refit.utility-trans.utility,
              refit_vs_post_iou=refit.iou-outcome.iou,refit_vs_post_u=refit.utility-outcome.utility,refit_vs_post_w=refit.false_link-outcome.false_link,
              context_delta=c.utility-refit.utility,gate_delta=gate.utility-union.utility,gate_risk=gate.false_link-union.false_link)
        r.update(refit=int(r['refit_vs_transfer_iou']>0 and r['refit_vs_transfer_u']>0 and r['refit_vs_post_iou']>=0 and
                           r['refit_vs_post_u']>=0 and r['refit_vs_post_w']<=0),
                 context=int(r['context_delta']>0),completion=int(r['gate_delta']>0 and r['gate_risk']<=0))
        out.append(r)
    return pd.DataFrame(out)
def training():
    history=[]
    for s in SEEDS:
        first=[];orders=[]
        for arm in ARMS:
            for k in MODES_REF:
                p=net(s,arm,k)
                c=read_json(p/'config.json');h=read_json(p/'done.json')
                first.append(c['starts'])
                orders.append([item['order'] for item in h['stages']])
                assert c['source']==sha(data(s,arm)/'done.json') and not c['trial']
                vals=[json.loads(q) for q in (p/'records.jsonl').read_text().splitlines()]
                for stage,config in zip(STEPS,h['stages'],strict=True):
                    tab=[v for v in vals if v['stage']==stage]
                    assert len(tab)==config['epochs'] and min(tab,key=lambda t:t['key'])['epoch']==config['selected']
                    for item in tab:
                        history.append(dict(seed=s,arm=arm,mode=k,selected=int(item['epoch']==config['selected']),**item))
        assert len({tuple(v) for v in first})==len({tuple(v) for v in orders})==1
    assert len(history)==432
    return pd.DataFrame(history)
def compute(trial):
    sig='trial' if trial else seal()
    files={};tables={};projections={}
    runs=[];paired=[];counts=[];stats=[]
    for extra in ([False] if trial else [False,True]):
        items=[];dec=[];uids=None
        cube=[]
        for s in SEEDS:
            blocks=[]
            for arm in ARMS:
                p=Path('tmp/refit_eval') if trial else indexed(s,arm,extra)
                meta=read_json(p/'complete.json')
                assert meta['seal']==sig and meta['methods']==NAMES
                if not trial:
                    assert meta['prior']==sha(before(s,extra)/'complete.json') and meta['arm']==arm and meta['seed']==s
                    for name in ['images.csv.gz','paths.csv.gz','decisions.csv.gz','masks.zst','mask_index.csv.gz','forest_inputs.npz','complete.json']:
                        f=p/name;files[str(f)]=sha(f)
                x=pd.read_csv(p/'images.csv.gz');z=pd.read_csv(p/'decisions.csv.gz')
                assert not x.duplicated(['id','method']).any() and z.id.is_unique
                assert list(x.method)==NAMES*len(z) and np.array_equal(x.id,np.repeat(z.id,len(NAMES)))
                unit=x[x.method=='bicubic'][['id','group','ds','split']].reset_index(drop=True)
                if uids is None:uids=unit
                assert unit.equals(uids)
                values=x[METRICS].to_numpy().reshape(len(z),len(NAMES),len(METRICS))
                if blocks:assert np.array_equal(values[:,0],blocks[0][:,0],equal_nan=True)
                blocks.append(values)
                for df in [x,z]:df['seed']=s;df['arm']=arm
                items.append(x);dec.append(z)
            cube.append(np.concatenate(blocks,axis=1))
        w=np.stack(cube,axis=1)
        assert np.array_equal(np.isfinite(w),np.broadcast_to(np.isfinite(w[:,:1,:1]),w.shape))
        x=pd.concat(items,ignore_index=True);z=pd.concat(dec,ignore_index=True)
        if not trial:
            path=AUD/('extra.npz' if extra else 'original.npz')
            pack(uids,w,path);projections[str(path)]=sha(path)
        for key,take in ([('trial',np.ones(len(uids),bool))] if trial else partitions(uids,extra)):
            use=uids.loc[take]
            assert len(use)>0
            v=x[x.id.isin(use.id)];choices=z[z.id.isin(use.id)]
            for (s,arm),group in choices.groupby(['seed','arm'],sort=False):
                row=dict(scope=key,arm=arm,seed=s,images=len(group))
                for field in ['all_add','all_remove','tail_add','tail_remove','chosen_add','chosen_remove','selected_context','selected_isolated']:
                    row[field]=int(group[field].sum())
                for field in ['residual_linear','residual_pair','endpoint_gate']:
                    for j,q in enumerate(np.bincount(group['decision_'+field],minlength=8)):row[field+'_'+str(j)]=int(q)
                counts.append(row)
                mask=v[(v.seed==s)&(v.arm==arm)]
                for m,g in mask.groupby('method',sort=False):
                    rr=aggregate(g)
                    group_type='isolated' if m=='isolated50' else 'context'
                    rr['restored_fraction']=0. if m=='bicubic' else group['selected_'+group_type].mean() if m.endswith('50') else 1.
                    runs.append(dict(scope=key,arm=arm,seed=s,method=m,**rr))
            paired.extend(estimate(key,use.group,w[np.asarray(take)]))
    full=pd.DataFrame(runs);test=pd.DataFrame(paired);count=pd.DataFrame(counts)
    summ=intervals(full,['scope','arm','method'])
    nscope=1 if trial else 15
    assert len(full)==nscope*96 and len(summ)==nscope*32 and len(test)==nscope*270 and len(count)==nscope*6
    print('shapes',len(full),len(summ),len(test),len(count))
    if trial:
        q=test[test.contrast.str.startswith('joint_vs_fixed')].dropna(subset=['delta'])
        assert (q.delta.abs()<1.e-10).all() and (q.p_holm==1.).all()
        print('MATCHED_TRIAL_OK')
        return
    check=directions(full)
    print(check.to_string(index=False))
    print(full[full.scope=='ALL'].groupby(['arm','method'])[['iou','micro_iou','utility','connected','false_link']].mean().to_string())
    for tag,df in [('seeds',full),('summary',summ),('effects',test),('selection',count),('direction',check),('training',training())]:
        p=TABLE/('refit_'+tag+'.csv');df.to_csv(p,index=False,float_format='%.16g')
        tables[str(p)]=sha(p)
    write_json(AUD/'analysis.json',dict(seal=sig,sources=files,projections=projections,tables=tables,
              methods=METHODS,metrics=METRICS,weights=CONTRASTS,helper=sha('code/refit_verify.py')))
if __name__=='__main__':compute('--trial' in sys.argv)
