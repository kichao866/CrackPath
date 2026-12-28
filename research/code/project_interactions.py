"""Retrospective diagnosis on all frozen subsets, never used by a deployed decision.
Uniformly weight all settings of the remaining bits within each image. Exact for the
stored float32 utilities, using float64 arithmetic. See the addendum to docs/09.
"""
import sys,math,hashlib,os,argparse,functools
from pathlib import Path
import numpy as np,pandas as pd
from exhaustive_review import recover,load
from common import ROOT,SEEDS,DOMAINS,write_json,read_json
from analysis_tables import write,intervals,scopes
SAVE=Path('results/audit/interactions')
EPS=1.e-5
def sign(v):return (v>EPS).astype(int)-(v< -EPS).astype(int)
@functools.lru_cache(None)
def bits(n):
    pos=1<<np.arange(n,dtype=np.int32)
    i,j=np.triu_indices(n,k=1)
    pairs=pos[i]|pos[j]
    order=np.array([k.bit_count() for k in range(1<<n)],dtype=np.int32)
    return pos,i,j,pairs,order
def spectrum(x,n):
    """Normalized inner products against products of (-1)^z_j."""
    v=np.array(x,dtype='float64',copy=True)
    assert len(v)==1<<n
    for i in range(n):
        t=v.reshape(-1,2,1<<i)
        l=t[:,0,:].copy()
        t[:,0]+=t[:,1]
        np.subtract(l,t[:,1],out=t[:,1])
    return v/len(v)
def supersets(x,n):
    # v[s] = sum(x[t] for t such that s is a subset of t).
    v=np.array(x,copy=True)
    for i in range(n):
        t=v.reshape(-1,2,1<<i)
        t[:,0]+=t[:,1]
    return v
def contrast(u,left,right,k):
    near=k & ~(left|right)
    return u[near|left|right]-u[near|left]-u[near|right]+u[near]
def moments(u,n,cp):
    pos,i,j,pair,order=bits(n)
    co=spectrum(u,n)
    var=co**2
    V=float(var[1:].sum())
    assert abs(V-u.var())<2.e-14
    L=float(var[pos].sum());Q=float(var[pair].sum());H=float(var[order>=3].sum())
    assert abs(V-L-Q-H)<1.e-13 and abs(co[0]-u.mean())<2.e-14
    m=4*co[pair];v=supersets(var,n)
    sq=16*v[pair]
    zero=contrast(u,pos[i],pos[j],0)
    deployed=contrast(u,pos[i],pos[j],cp)
    assert np.all(sq+1.e-16>=m*m)
    return (V,L,Q,H),np.column_stack([i,j,zero,m,sq,deployed])
def direct(u,n,k,record):
    a,b=int(record[0]),int(record[1]);left=1<<a;right=1<<b
    contexts=np.arange(1<<n)
    contexts=contexts[(contexts&(left|right))==0]
    d=u[contexts+left+right]-u[contexts+left]-u[contexts+right]+u[contexts]
    assert len(d)==1<<(n-2)
    p=int(np.searchsorted(contexts,k&~(left|right)))
    err=max(abs(np.array([d[0],d.mean(),np.mean(d*d),d[p]])-record[2:6]))
    assert err<5.e-13,err
    return float(err),len(d)
def unit():
    rng=np.random.default_rng(2026)
    count=0
    for n in range(15):
        for kind in ('empty','linear','pair','triple','random'):
            x=np.arange(1<<n);z=((x[:,None]>>np.arange(n))&1)
            u=np.full(1<<n,.25)
            if kind=='linear':u+=z@rng.normal(size=n)/20
            if kind=='pair' and n>=2:u+=.15*z[:,0]*z[:,1]
            if kind=='triple' and n>=3:u+=.24*z[:,0]*z[:,1]*z[:,-1]
            if kind=='random':u=rng.normal(size=1<<n)
            cp=int(rng.integers(len(u)))
            (V,L,Q,H),a=moments(u,n,cp)
            if kind in ('empty','linear'):assert Q+H<1.e-24
            if kind=='pair':assert H<1.e-24
            if kind=='triple' and n>=3:
                np.testing.assert_allclose(a[0,2:5],[0.,.12,.0288],atol=1e-12)
            for r in a:direct(u,n,cp,r);count+=1
            if n<=6:
                labels=1.-2.*z
                c=np.array([(u*np.prod(labels[:,mask.astype(bool)],1)).mean() for mask in z])
                np.testing.assert_allclose(c,spectrum(u,n),atol=1.e-13)
    print('unit all pairs',count,flush=True)
    return count
def process(seed,trial):
    root=Path('results/exhaustive')/str(seed)
    ops=Path('results/operations')/str(seed)
    image,offset=load(root)
    with np.load(ops/'candidates.npz') as z:
        dat={k:z[k] for k in ['id','n','e','pair','I_pred','plan','rewards']}
    indices={name:i for i,name in enumerate(dat['id'])}
    assert image.id.is_unique and set(image.id)==set(indices)
    rows=[];records=[];loc=[0];checks=contexts=0;worst=0.
    rng=np.random.default_rng(seed)
    with (root/'utility.zst').open('rb') as f:
        for nr,r in enumerate(image.itertuples(index=False)):
            if trial and nr>=trial:break
            k=indices[r.id];n=int(r.n);e=int(r.e)
            assert dat['n'][k]==n and dat['e'][k]==e and dat['plan'][k,0]==r.bits_crackpath
            u=recover(f,offset,nr,n).astype('float64')
            (V,L,Q,H),a=moments(u,n,int(r.bits_crackpath))
            pos,i,j,pair,_=bits(n)
            edge=dat['pair'][k,:e].astype('int64')
            index=(edge[:,0]*(2*n-1-edge[:,0]))//2+edge[:,1]-edge[:,0]-1
            assert np.array_equal(i[index],edge[:,0]) and np.array_equal(j[index],edge[:,1]) and len(set(index))==e
            pred=np.full(len(a),np.nan)
            pred[index]=dat['I_pred'][k,:e]
            if len(a):
                ix=int(rng.integers(len(a)))
                err,q=direct(u,n,int(r.bits_crackpath),a[ix])
                worst=max(worst,err);checks+=1;contexts+=q
            if e:
                actions=dat['rewards'][k,:,0].astype('float64')
                independent=actions[1+n:1+n+e]-actions[1+edge[:,0]]-actions[1+edge[:,1]]+actions[0]
                np.testing.assert_allclose(independent,a[index,2],atol=4.e-7)
            E=float((a[index,3]**2).sum()/16)
            assert 0<=E<=Q+1.e-13
            rec=dict(seed=seed,id=r.id,group=r.group,ds=r.ds,split='test' if r.ds in DOMAINS else 'external',
                n=n,edges=e,possible=len(pair),subsets=len(u),variance=V,single=L,pairs=Q,in_graph=E,missing=Q-E,higher=H)
            for label,ii in [('all',np.arange(len(a))),('edge',index)]:
                b=a[ii]
                z,m,sq,c=b[:,2:6].T
                sz,sm,sc=[sign(x) for x in (z,m,c)]
                v={ 'zero_nonzero':np.count_nonzero(sz),'context_nonzero':np.count_nonzero(sm),
                   'deployed_nonzero':np.count_nonzero(sc),'opposite_mean':np.sum(sz*sm<0),
                   'opposite_deployed':np.sum(sz*sc<0),'zero_unseen':np.sum((sz==0)&(sm!=0)),
                   'changed_class':np.sum(sz!=sm),'contextual':np.sum(sq-m*m>EPS**2),
                   'second_moment':sq.sum(),'scatter':(sq-m*m).sum(),'empty_error':((z-m)**2).sum()}
                for key,value in v.items():rec[label+'_'+key]=value
            rec['edge_prediction_empty_error']=float(((pred[index]-a[index,2])**2).sum())
            rec['edge_prediction_mean_error']=float(((pred[index]-a[index,3])**2).sum())
            rows.append(rec)
            records.append(np.column_stack((a,pred)))
            loc.append(loc[-1]+len(pair))
    info=pd.DataFrame(rows);raw=np.concatenate(records)
    assert len(raw)==info.possible.sum() and np.isfinite(raw[:,-1]).sum()==info.edges.sum()
    if not trial:
        SAVE.mkdir(exist_ok=True,parents=True)
        fn=SAVE/f'{seed}.npz'
        np.savez_compressed(fn,id=np.array(info.id.tolist()),offset=np.asarray(loc),i=raw[:,0].astype('uint8'),
            j=raw[:,1].astype('uint8'),empty=raw[:,2].astype('float32'),average=raw[:,3].astype('float32'),
            second=raw[:,4].astype('float32'),deployed=raw[:,5].astype('float32'),pred=raw[:,6].astype('float32'))
    audit=dict(seed=seed,images=len(info),subsets=int(info.subsets.sum()),possible=len(raw),included=int(info.edges.sum()),
             direct_pairs=checks,direct_contexts=contexts,max_abs_error=worst)
    print(audit,flush=True)
    return info,audit
def ratio(a,b):return float(a)/b if b else np.nan
def summarize(g,label,s):
    sums=g.select_dtypes(include='number').sum()
    active=g[g.variance>EPS**2]
    rec=dict(seed=s,scope=label,images=len(g),groups=g.group.nunique(),active=len(active),subsets=int(sums.subsets),
        available=int(sums.possible),included=int(sums.edges),edge_density=ratio(sums.edges,sums.possible))
    for key in ('single','pairs','in_graph','missing','higher'):
        rec[key+'_share']=ratio(sums[key],sums.variance)
        rec[key+'_image_mean']=(active[key]/active.variance).mean()
    rec['graph_pair_coverage']=ratio(sums.in_graph,sums.pairs)
    rec['graph_projection_residual']=rec['missing_share']+rec['higher_share']
    for tag,count in [('edge',sums.edges),('all',sums.possible)]:
        for key in ('zero_nonzero','context_nonzero','deployed_nonzero','opposite_mean','opposite_deployed','zero_unseen','changed_class','contextual'):
            name=tag+'_'+key
            rec[name+'_fraction']=ratio(sums[name],count)
        # E_{joint pair and context}(I^2) = E_pair(Var(I | pair)) + E_pair(mean(I | pair)^2).
        rec[tag+'_context_scatter']=ratio(sums[tag+'_scatter'],sums[tag+'_second_moment'])
        rec[tag+'_empty_rms_bias']=math.sqrt(ratio(sums[tag+'_empty_error'],count))
    for key in ('empty','mean'):rec['prediction_'+key+'_rmse']=math.sqrt(ratio(sums['edge_prediction_'+key+'_error'],sums.edges))
    return rec
def main(trial):
    checks=unit()
    info={};rows=[];images=[]
    for s in ((3407,) if trial else SEEDS):
        d,c=process(s,trial)
        info[str(s)]=c
        images.append(d)
        for name,g in scopes(d):rows.append(summarize(g,name,s))
    t=pd.DataFrame(rows)
    display=t[t.scope=='ALL'] if 'ALL' in set(t.scope) else t
    print(display[['seed','active','edge_density','single_share','pairs_share','in_graph_share','higher_share','graph_pair_coverage','edge_context_scatter']].round(7).T,flush=True)
    if trial:return
    p=pd.concat(images,ignore_index=True)
    p.to_csv(SAVE/'images.csv.gz',index=False,float_format='%.15g',compression=dict(method='gzip',compresslevel=6,mtime=0))
    ex=read_json('results/audit/exhaustive.json')
    for s in SEEDS:
        assert info[str(s)]['subsets']==ex[str(s)]['enumerated']
    np.testing.assert_allclose(t[['single_share','in_graph_share','missing_share','higher_share']].sum(axis=1),1.,atol=1.e-9)
    write(t,'interaction_projection_seeds')
    write(intervals(t,['scope']),'interaction_projection_summary')
    checksums={}
    for name in [Path('code/project_interactions.py'),SAVE/'images.csv.gz']+[SAVE/f'{s}.npz' for s in SEEDS]:
        with name.open('rb') as f:checksums[str(name)]=hashlib.file_digest(f,'sha256').hexdigest()
    write_json(SAVE/'verification.json',dict(seeds=info,unit=checks,eps=EPS,hashes=checksums))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--trial',type=int,default=0)
    a=p.parse_args()
    main(a.trial)
