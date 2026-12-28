"""Background-weighted supervision. Three paired starts and common signed group reversals.
Input masks are fixed. No test result is fed to the fitting or policy programs.
"""
from common import *
from background_lock import OLD,NEW,PLAN,AUD,SEEDS,METHODS,ARMS,INDEX,seal,sha,model
from analysis_tables import aggregate,intervals,TABLE
from scipy.stats import t
from statsmodels.stats.multitest import multipletests
import pandas as pd,sys
CONTRASTS=PLAN['contrasts']
METRICS=PLAN['metrics']
COEF=np.array([[v.get(k,0) for k in METHODS] for v in CONTRASTS.values()],np.int64)
assert np.all(COEF.sum(1)==0)
def raw(path,s):
    x=pd.read_csv(path/'images.csv.gz')
    dec=pd.read_csv(path/'decisions.csv.gz')
    assert not x.duplicated(['id','method']).any() and dec.id.is_unique
    assert list(x.method)==METHODS*len(dec)
    assert np.array_equal(x.id.to_numpy(),np.repeat(dec.id.to_numpy(),len(METHODS)))
    x['seed']=s
    x['changed']=x.path_key.ne('bicubic').astype(int)
    x['balance']=100*(x.p01-x.p10-x.n01+x.n10)
    for k in METHODS[3:]:
        a=x.loc[x.method==k,'changed'].to_numpy()
        b=dec['bits_'+k].ne(0).to_numpy()
        assert np.array_equal(a,b)
    return x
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
        counts+=(np.abs(delta)>=observed-1.e-12).sum(0)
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
    records=[]
    for label in ['Concrete400_validation','LSU_test']:
        y=table[table.scope==label].set_index(['contrast','metric'])
        data=dict(primary=y.loc[('quarter_gain','utility'),'delta'],edge_delta=y.loc[('quarter_edge_delta','utility'),'delta'])
        for k in ['iou','connected','false_link']:data[k]=y.loc[('quarter_gain',k),'delta']
        good=all(np.isfinite(x) for x in data.values()) and data['primary']>0 and data['edge_delta']>0 and data['iou']>=0 and data['connected']>=0 and data['false_link']<=0
        records.append(dict(scope=label,**data,passed=int(good)))
    return pd.DataFrame(records)
def compute(mode):
    test=mode=='trial'
    stamp='trial' if test else seal()
    records=[];pairs=[];sources={};tallies={}
    for fresh in ([False,True] if mode=='all' else [False]):
        frames=[]
        for s in SEEDS:
            folder=Path('tmp/background_try0/42') if test else (NEW if fresh else OLD)/str(s)
            meta=read_json(folder/'complete.json')
            assert meta['seal']==stamp and meta['methods']==METHODS
            assert meta['polynomials']==sha(folder/'polynomials.npz')
            frames.append(raw(folder,s))
            for f in ['complete.json','images.csv.gz','decisions.csv.gz','polynomials.npz']:
                name=folder/f;sources[str(name)]=sha(name)
        x=pd.concat(frames,ignore_index=True)
        uids,w=cube(x)
        if not test:
            file=AUD/('extra.npz' if fresh else 'original.npz')
            pack(uids,w,file)
            tallies[str(file)]=sha(file)
        for key,use in ([('trial',np.ones(len(uids),bool))] if test else partitions(uids,fresh)):
            sel=uids.loc[use]
            assert len(sel)>0
            d=x[x.id.isin(sel.id)]
            for (s,m),g in d.groupby(['seed','method'],sort=False):
                rowsum=aggregate(g)
                rowsum.update(balance=g.balance.mean(),changed=g.changed.mean())
                records.append(dict(scope=key,seed=s,method=m,**rowsum))
            pairs.extend(estimate(key,sel.group,w[np.asarray(use)]))
    results=pd.DataFrame(records);contrasts=pd.DataFrame(pairs)
    summary=intervals(results,['scope','method'])
    print(len(results),len(summary),len(contrasts))
    if test:
        assert len(contrasts)==55 and contrasts.p_holm.dropna().between(0,1).all()
        assert (contrasts.p_holm.dropna()>=contrasts.p_two_sided.dropna()-1.e-12).all()
        ties=pd.DataFrame(estimate('tie',uids.group,np.broadcast_to(w[:,:,:1,:],w.shape)))
        assert ties.delta.dropna().abs().max()<1.e-12 and np.allclose(ties.p_holm.dropna(),1.)
        rng=np.random.default_rng(0)
        for k in [3,7,16,17,1500]:
            a=rng.normal(size=(k,55));a[:2,1]=np.nan
            cnt,tot,pv,_,_,_=signs(a)
            assert (tot==2**k if k<=16 else tot==19999)
            assert (cnt<=tot).all() and (pv>0).all()
        print('trial sign tests, missing values and ties passed')
        return
    if mode=='main':return
    assert len(results)==495 and len(contrasts)==825 and len(summary)==165
    checks=decision(contrasts)
    print(checks.to_string(index=False))
    curves=[]
    for s in SEEDS:
        for k in ARMS:
            c=model(s,k)
            curves.extend(dict(seed=s,arm=k,**json.loads(line)) for line in (c/'epochs.jsonl').read_text().splitlines())
    assert len(curves)==162
    tables={}
    for name,df in [('effects',contrasts),('seeds',results),('summary',summary),('direction',checks),('training',pd.DataFrame(curves))]:
        out=TABLE/('background_'+name+'.csv')
        df.to_csv(out,index=False,float_format='%.14g')
        tables[str(out)]=sha(out)
    write_json(AUD/'verification.json',dict(seal=stamp,sources=sources,paired_cubes=tallies,tables=tables,
              programs={k:sha('code/'+k) for k in ('analysis_tables.py','background_verify.py','background_replay.py')}))
if __name__=='__main__':
    mode=sys.argv[1];assert mode in ['main','all','trial']
    compute(mode)
