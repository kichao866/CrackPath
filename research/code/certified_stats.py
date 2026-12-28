"""Directional checks on two additional collections. All other results remain exploratory."""
from common import *
from certified_lock import OLD,NEW,BASE,ALL,ARMS,INDEX,AUD,seal,sha
from analysis_tables import aggregate,intervals,TABLE
from scipy.stats import t
from statsmodels.stats.multitest import multipletests
import pandas as pd,sys
METHODS=list(ALL)
METRICS=['iou','connected','common_c','false_link','common_w','fp','fn','utility']
PAIRS=[(k,'bicubic') for k in ARMS]+[('protect_cp',k) for k in (*ARMS[1:],'crackpath','union')]
CONTRASTS={a+'-vs-'+b:{a:1,b:-1} for a,b in PAIRS}
COEF=np.array([[v.get(k,0) for k in METHODS] for v in CONTRASTS.values()],np.int64)
assert np.all(COEF.sum(1)==0) and len(COEF)==17
def counts(a):
    if hasattr(np,'bitwise_count'):return np.bitwise_count(a)
    return np.unpackbits(a.reshape(-1,1).copy().view('u1'),axis=1).sum(1).reshape(a.shape)
def raw(path,s):
    x=pd.read_csv(path/'images.csv.gz')
    dec=pd.read_csv(path/'decisions.csv.gz')
    assert not x.duplicated(['id','method']).any() and dec.id.is_unique
    assert list(x.method)==METHODS*len(dec)
    assert np.array_equal(x.id.to_numpy(),np.repeat(dec.id.to_numpy(),len(METHODS)))
    x['seed']=s
    x['changed']=x.path_key.ne('bicubic').astype(int)
    with np.load(path/'routes.npz') as z:
        assert np.array_equal(z['id'],dec.id) and z['method'].tolist()==METHODS
        v=z['state']
    for j,ref in [(0,x.p01+x.p11),(1,x.n11+x.n01)]:
        assert np.array_equal(counts(v[:,:,j]).ravel(),ref)
    for pre,ix,n in [('common_c',3,x.positive_paths),('common_w',4,x.negative_paths)]:
        code=v[:,:,ix];old=code[:,:1]
        x[pre]=counts(code).ravel()/n.replace(0,np.nan)
        x[pre+'_gain']=counts(code&~old).ravel()
        x[pre+'_loss']=counts(old&~code).ravel()
    x['one_ms']=np.repeat(dec.cpu_one_ns.to_numpy()/1.e6,len(METHODS))
    x['all_ms']=np.repeat(dec.cpu_all_ns.to_numpy()/1.e6,len(METHODS))
    for h in ['request_add','request_remove','accept_add','accept_remove']:
        x[h]=0
        for k in ARMS:x.loc[x.method==k,h]=dec[k+'_'+h].to_numpy()
    altered=x[x.method.isin(ARMS)]
    assert not altered[['p10','n01','n10','common_c_loss','common_w_gain','common_w_loss']].to_numpy().any()
    for k in ['add','remove']:
        assert (altered['request_'+k]>=altered['accept_'+k]).all()
    assert np.array_equal(((altered.accept_add+altered.accept_remove)>0).to_numpy(),altered.changed.to_numpy())
    return x
def signs(z):
    # Common independent signs per parent group. Undefined columns have no contribution.
    present=np.isfinite(z)
    size=present.sum(0)
    a=np.nan_to_num(z);k=len(a)
    observed=np.abs(a.sum(0))
    rng=np.random.default_rng(281571)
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
def cube(x):
    blocks=[];uids=None
    for s in SEEDS:
        y=x[x.seed==s]
        ids=y[y.method=='bicubic'].reset_index(drop=True)
        ref=ids[['id','ds','group','split']].copy()
        if uids is None:uids=ref
        assert ref.equals(uids)
        assert y.method.tolist()==METHODS*len(uids)
        blocks.append(y[METRICS].to_numpy(float).reshape(len(ids),len(METHODS),len(METRICS)))
    vals=np.stack(blocks,axis=1)
    assert np.array_equal(np.isfinite(vals),np.broadcast_to(np.isfinite(vals[:,:1,:1,:]),vals.shape))
    return uids,vals
def pack(uids,w,f):
    np.savez_compressed(f,values=w,**{k:np.array(uids[k].tolist()) for k in uids.columns})
def partitions(uids,extra):
    if extra:
        dic={r['id']:r['ds']+'_'+r['original_split'] for r in read_json(INDEX)}
        v=uids.id.map(dic)
        assert v.notna().all()
        for ds in ['Concrete400_validation','LSU_test','Concrete400_train']:yield ds,v==ds
    else:
        yield 'source_val',uids.split=='val'
        yield 'CFD',uids.split=='dev'
        test=uids.split.isin(['test','external'])
        main=test&uids.ds.isin(DOMAINS+PRIMARY_EXTERNAL)
        for ds in DOMAINS+PRIMARY_EXTERNAL+SUPPLEMENTAL:yield ds,test&(uids.ds==ds)
        yield 'ID',main&uids.split.eq('test')
        yield 'OOD',main&uids.split.eq('external')
        yield 'ALL',main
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
def decision(table):
    out=[]
    for label in ('Concrete400_validation','LSU_test'):
        g=table[table.scope==label]
        u=g[g.method=='protect_cp'];v=g[g.method=='bicubic']
        assert len(u)==len(v)==3
        row=dict(scope=label,delta_micro=u.micro_iou.mean()-v.micro_iou.mean(),
                  repairs=int(u.p01.sum()),common_repairs=int(u.common_c_gain.sum()))
        row['violations']=int(u[['p10','n01','n10','common_c_loss','common_w_gain','common_w_loss']].to_numpy().sum())
        row['passed']=int(row['delta_micro']>0 and min(row['repairs'],row['common_repairs'])>0 and row['violations']==0)
        out.append(row)
    return pd.DataFrame(out)
def compute(mode):
    test=mode=='trial'
    mark='trial' if test else seal()
    records=[];pairs=[];sources={};tallies={}
    for fresh in ([False,True] if mode=='all' else [False]):
        frames=[]
        for s in SEEDS:
            folder=Path('tmp/certified/42') if test else (NEW if fresh else OLD)/str(s)
            meta=read_json(folder/'complete.json')
            assert meta['seal']==mark and meta['methods']==METHODS
            assert meta['routes']==sha(folder/'routes.npz')
            frames.append(raw(folder,s))
            for f in ['complete.json','images.csv.gz','decisions.csv.gz','routes.npz','masks.zst','mask_index.csv.gz']:
                name=folder/f
                if name.exists():sources[str(name)]=sha(name)
        x=pd.concat(frames,ignore_index=True)
        uids,w=cube(x)
        if not test:
            file=AUD/('extra.npz' if fresh else 'original.npz')
            if not file.exists():pack(uids,w,file)
            with np.load(file) as v:assert np.array_equal(v['values'],w,equal_nan=True) and np.array_equal(v['id'],uids.id)
            tallies[str(file)]=sha(file)
        for key,use in ([('trial',np.ones(len(uids),bool))] if test else partitions(uids,fresh)):
            sel=uids.loc[use]
            assert len(sel)>0
            d=x[x.id.isin(sel.id)]
            for (s,m),g in d.groupby(['seed','method'],sort=False):
                sums=aggregate(g)
                sums.update(changed=g.changed.mean(),common_c=g.common_c.mean(),common_w=g.common_w.mean())
                for col in ['common_c_gain','common_c_loss','common_w_gain','common_w_loss','request_add','request_remove','accept_add','accept_remove']:
                    sums[col]=int(g[col].sum())
                if m=='protect_cp':
                    sums.update(filter_mean_ms=g.one_ms.mean(),filter_median_ms=g.one_ms.median(),filter_p90_ms=g.one_ms.quantile(.90),
                                joint_filter_mean_ms=g.all_ms.mean())
                records.append(dict(scope=key,seed=s,method=m,**sums))
            pairs.extend(estimate(key,sel.group,w[np.asarray(use)]))
    results=pd.DataFrame(records);contrasts=pd.DataFrame(pairs)
    summary=intervals(results,['scope','method'])
    print(len(results),len(summary),len(contrasts))
    if test:
        assert len(contrasts)==136 and contrasts.p_holm.dropna().between(0,1).all()
        assert (contrasts.p_holm.dropna()>=contrasts.p_two_sided.dropna()-1.e-12).all()
        ties=pd.DataFrame(estimate('tie',uids.group,np.broadcast_to(w[:,:,:1,:],w.shape)))
        assert ties.delta.dropna().abs().max()<1.e-12 and np.allclose(ties.p_holm.dropna(),1.)
        print('mask and sign trial passed')
        return
    print(results[results.scope=='ALL'].groupby('method')[['iou','micro_iou','connected','common_c','false_link','p01','p10','accept_add','accept_remove']].mean().round(7).to_string())
    if mode=='main':return
    assert len(results)==630 and len(contrasts)==2040 and len(summary)==210
    checks=decision(results)
    print(checks.to_string(index=False))
    tables={}
    for name,df in [('effects',contrasts),('seeds',results),('summary',summary),('direction',checks)]:
        out=TABLE/('certified_'+name+'.csv')
        df.to_csv(out,index=False,float_format='%.16g')
        tables[str(out)]=sha(out)
    write_json(AUD/'verification.json',dict(seal=mark,sources=sources,paired_cubes=tallies,tables=tables,
              programs={k:sha('code/'+k) for k in ('analysis_tables.py','certified_verify.py','certified_replay.py')}))
if __name__=='__main__':
    mode=sys.argv[1];assert mode in ['main','all','trial']
    compute(mode)
