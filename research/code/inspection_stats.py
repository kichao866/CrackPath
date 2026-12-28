"""Region counts per frame and observed route changes. No human time model."""
from inspection_lock import *
from analysis_tables import write
from certified_stats import partitions,counts
from statsmodels.stats.multitest import multipletests
import pandas as pd
TESTS=['blocks','link_only','referred','margin_fails']
T=4.302652729696142
def signs(z):
    # Common independent signs per parent group. Undefined columns have no contribution.
    present=np.isfinite(z)
    size=present.sum(0)
    a=np.nan_to_num(z);k=len(a)
    observed=np.abs(a.sum(0))
    rng=np.random.default_rng(736282)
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

def read(ext,s,d):
    prefix=ext+'_'+str(s)
    f=AUDIT/(prefix+'.npz')
    assert read_json(f.with_suffix('.json'))['archive']==sha(f)
    with np.load(f) as z:
        assert z['methods'].tolist()==METHODS
        data={k:z[k] for k in ('id','ds','split','group','original_split')}
        q=z['values']
        vals=dict(zip(z['names'].tolist(),np.moveaxis(q,-1,0),strict=True))
        sites=z['sites'];r=z['state'];ns=z['ns']
        graphs=z['graph']
    uids=pd.DataFrame(data)
    m=len(uids)
    assert q.shape==(m,6,8) and sites.shape==(m,36) and r.shape==(m,7,2)
    assert np.all(ns>0) and not vals['selected'][:,-1].any()
    with np.load(d/'routes.npz') as src:
        assert np.array_equal(src['id'],uids.id) and np.array_equal(src['state'][:,:7,:2],r)
    x={name:counts(vals[k]) for name,k in [('blocks','selected'),('link_only','links'),('forced','forced'),
        ('loss','loss'),('changes','changed'),('padded','margin')]}
    x.update(entire=(x['changes']>0)*64,referred=x['blocks']>0,extra=x['blocks']>x['forced'],
        naive_fails=vals['naive_fails'],margin_fails=vals['margin_fails'],native_ms=ns[:,:,0]/1.e6,portable_ms=ns[:,:,1]/1.e6)
    x['incident']=counts(np.bitwise_or.reduce(graphs,axis=(2,3))|vals['loss'])
    early=r[:,:1];post=r[:,1:]
    for name,delta,kind,ix in [('break',early[:,:,0]&~post[:,:,0],sites[:,:24],0),
                               ('false',post[:,:,1]&~early[:,:,1],sites[:,24:],1),
                               ('sever',early[:,:,1]&~post[:,:,1],sites[:,24:],1)]:
        events=(delta[:,:,None]>>np.arange(kind.shape[1],dtype=np.uint32))&1
        x[name+'_total']=events.sum(-1)
        assert not ((events>0)&(kind[:,None,:]==0)).any()
        for key in ['changed','margin','selected']+(['links'] if name=='false' else []):
            skipped=((kind[:,None,:]&vals[key][:,:,None])==0)&(events>0)
            if key in ('selected','links'):assert not skipped.any()
            x[name+'_'+key+'_miss']=skipped.sum(-1)
    assert np.all(x['blocks']<=x['incident']) and np.all(x['changes']<=x['padded'])
    assert np.all(x['margin_fails']<=x['naive_fails']) and np.all(x['incident']<=x['entire'])
    # Compare transition counts to the source CSV independently of the route bit strings.
    z=pd.read_csv(d/'images.csv.gz',usecols=['id','method','p10','n01','n10'])
    z=z[z.method.isin(METHODS)]
    assert z.method.tolist()==METHODS*m and np.array_equal(z.id,np.repeat(data['id'],6))
    for a,b in zip(['p10','n01','n10'],['break','false','sever']):
        assert np.array_equal(z[a],x[b+'_total'].ravel())
    return uids,{k:v.astype('float64') for k,v in x.items()}
def summarize(scope,ids,x):
    total=len(ids)
    details=[];summ=[];tests=[]
    for i,name in enumerate(METHODS):
        desc=dict(scope=scope,method=name,images=total,groups=ids.group.nunique())
        block={k:v[:,:,i].sum(0) if k.endswith(('_miss','_total')) else v[:,:,i].mean(0) for k,v in x.items()}
        for j,s in enumerate(SEEDS):
            row=dict(desc,seed=s,**{k:v[j] for k,v in block.items()})
            details.append(row)
        for k,v in block.items():
            mu=v.mean();sd=v.std(ddof=1);d=T*sd/np.sqrt(3)
            summ.append(dict(desc,metric=k,mean=mu,sd=sd,lo95=mu-d,hi95=mu+d))
    columns=[];data=[]
    for i,k in enumerate(METHODS):
        if k=='crackpath':continue
        for metric in TESTS:
            columns.append((k,metric))
            data.append(x[metric][:,:,METHODS.index('crackpath')]-x[metric][:,:,i])
    array=np.stack(data,-1);assert array.shape==(total,3,20)
    scene=pd.DataFrame(array.mean(1)).groupby(ids.group.to_numpy(),sort=True).mean().to_numpy()
    assert np.isfinite(scene).all()
    n,r,p,adj,size,h=signs(scene)
    for i,(k,metric) in enumerate(columns):
        delta=array[:,:,i].mean(0);mean=delta.mean();sd=delta.std(ddof=1)
        d=T*sd/np.sqrt(3)
        tests.append(dict(scope=scope,A='crackpath',B=k,metric=metric,images=total,groups=size[i],
            delta=mean,sd=sd,lo95=mean-d,hi95=mean+d,group_delta=scene[:,i].mean(),extreme=n[i],signs=r,
            p_two=p[i],holm=adj[i]))
    return details,summ,tests,h
def main():
    stamp=seal()
    sources_out={};signs_out={};all_rows=[];summary=[];tests=[]
    for ext in ['original','acquisition']:
        frames=[]
        for tag,s,d in sources():
            if tag!=ext:continue
            f=AUDIT/(ext+'_'+str(s)+'.json')
            assert read_json(f)['seal']==stamp
            for path in [f,f.with_suffix('.npz')]:sources_out[str(path)]=sha(path)
            ids,v=read(ext,s,d)
            if frames:assert ids.equals(index)
            else:index=ids
            frames.append(v)
        x={k:np.stack([f[k] for f in frames],axis=1) for k in frames[0]}
        for label,part in partitions(index,ext=='acquisition'):
            if label in ['source_val','CFD']:continue
            details,summ,flips,h=summarize(label,index[part],{k:v[part] for k,v in x.items()})
            all_rows.extend(details);summary.extend(summ);tests.extend(flips);signs_out[label]=h
    tables={}
    assert len(all_rows)==234 and len(tests)==260 and len(signs_out)==13
    for name,rows in [('seeds',all_rows),('summary',summary),('effects',tests)]:
        key='inspection_'+name
        write(pd.DataFrame(rows),key)
        f='results/stats/'+key+'.csv'
        tables[f]=sha(f)
    write_json(AUDIT/'analysis.json',dict(files=sources_out,tables=tables,signs=signs_out,seal=stamp,tests=sha(AUDIT/'tests.json')))
    t=pd.DataFrame(all_rows)
    print(t[t.scope=='ALL'].groupby('method')[['blocks','link_only','referred','extra','naive_fails','margin_fails',
        'break_total','false_total','break_margin_miss','false_margin_miss','native_ms']].mean().round(6).to_string())
if __name__=='__main__':main()
