"""Paired inference for frozen laser transfer. Keep each sensor and grid in a separate family.
The image gets equal weight for effects. Registered groups get equal weight in the sign tests.
A group with no eligible triplets in a contrast is absent from that test only.
"""
from laser_lock import *
from laser_eval import freeze
from analysis_tables import aggregate,intervals,TABLE
from statsmodels.stats.multitest import multipletests
from scipy.stats import t
from functools import lru_cache
from collections import defaultdict
import pandas as pd,sys
MET=PLAN['metrics']
OUTLIER='sample_000800'
def div(a,b):
    a,b=np.broadcast_arrays(a,b)
    return np.divide(a,b,where=b>0,out=np.full(a.shape,np.nan))
def ratio(x,y):return np.nan if y<=0 else x/y
@lru_cache(3)
def draws(n):
    exact=n<=16
    if exact:bits=((np.arange(1<<n)[:,None]>>np.arange(n))&1).astype(np.int8)
    else:bits=np.random.default_rng(657901).integers(0,2,(19999,n),dtype=np.int8)
    h=hashlib.sha256(np.packbits(bits,bitorder='little').tobytes()).hexdigest()
    return bits*2-1,h
def inference(sensor,grid,group,comparisons):
    # Each entry is a contrast × metric over aligned observations, in [frame,seed] order.
    out=[];p=[]
    for (key,metric),v in comparisons.items():
        assert v.shape==(len(group),3)
        active=np.isfinite(v).all(1)
        w=v[active]
        estimates=pd.Series(w.mean(1)).groupby(group[active],sort=True).mean().to_numpy()
        a=len(estimates)
        signs,digest=draws(a)
        n=len(signs)
        tol=1e-11*max(1.,np.abs(estimates).sum())
        if a:
            sim=signs@estimates
            hit=int((np.abs(sim)>=abs(estimates.sum())-tol).sum())
        else:hit=n
        prob=(hit+(a>16))/(n+(a>16))
        p.append(prob)
        row=dict(sensor=sensor,grid=grid,contrast=key,metric=metric,images=len(w),groups=a,swaps=n,extreme=hit,exact=int(a<=16),bitstream=digest)
        if a:
            val=w.mean(0);mu=val.mean();sd=val.std(ddof=1);ci=t.ppf(.975,2)*sd/math.sqrt(3)
            row.update({f'seed_{s}':k for s,k in zip(SEEDS,val,strict=True)})
            row.update(delta=mu,sd=sd,lo95=mu-ci,hi95=mu+ci,scene_delta=estimates.mean(),p_two_sided=prob)
        out.append(row)
    corrected=multipletests(p,method='holm')[1]
    for r,q in zip(out,corrected,strict=True):
        if r['groups']:r['p_holm']=q
        r['family_size']=len(out)
    return out
def paired(x,samples,grid):
    wanted=METHODS[grid]
    a={}
    for sensor in SENSORS:
        part=samples[samples.ds==sensor].sort_values('sample')
        ids=part.id.to_numpy()
        g=x[(x.ds==sensor)].set_index(['id','method','seed'])
        arr={}
        for name in wanted:
            triplet=[]
            for s in SEEDS:
                z=g.xs((name,s),level=('method','seed')).loc[ids]
                assert np.array_equal(z.group.values,part.group.values)
                triplet.append(z[MET].to_numpy(float))
            arr[name]=np.stack(triplet,axis=1)
        group=part.group.to_numpy()
        a[sensor]=part,arr
        pairs=PLAN['common']+(PLAN['native_extra'] if grid=='native' else [])
        tests={(u+'_vs_'+v,k):(arr[u]-arr[v])[:,:,i] for u,v in pairs for i,k in enumerate(MET)}
        yield from inference(sensor,grid,group,tests)
    (p0,x0),(p1,x1)=(a[q] for q in SENSORS[1:])
    assert p0[['sample','group']].values.tolist()==p1[['sample','group']].values.tolist()
    d={k:x1[k]-x0[k] for k in wanted}
    d['interaction']=d['crackpath']-d['bicubic']
    tests={('range_minus_intensity_'+key,k):z[:,:,i] for key,z in d.items() for i,k in enumerate(MET)}
    yield from inference('IR-pair',grid,p0.group.to_numpy(),tests)

def bitdiff(a,b):
    return sum((int(j)&~int(i)).bit_count() for i,j in zip(a,b,strict=True))
def pop(a):return sum(int(i).bit_count() for i in a)
def route_counts(z,sel,names):
    flags=z['flags'][sel].astype('int64')
    P,N,use,before,cap=flags.T
    sets=z['states'][sel].astype('int64')
    p0,n0,c0,w0=sets[:,0].T
    assert not np.any((p0&use)&~cap) and not np.any(cap&~use) and not np.any(cap&~before)
    for k,m in enumerate(names):
        p,n,c,w=sets[:,k].T
        yield dict(method=m,P=P.sum(),N=N.sum(),excluded=P.sum()-pop(use),included=pop(use),
           eligible_missed=pop(use&~p0),no_same_label=pop(use&~p0&~before),
           insufficient_support=pop(use&~p0&before&~cap),bound=pop(cap&~p0),repaired=bitdiff(p0,p),
           repaired_included=pop(use&p&~p0),repaired_excluded=pop((~use)&p&~p0),broken=bitdiff(p,p0),
           new_false=bitdiff(n0,n),removed=bitdiff(n,n0),common_repaired=bitdiff(c0,c),
           common_broken=bitdiff(c,c0),common_new_false=bitdiff(w0,w),common_removed=bitdiff(w,w0),
           common_C=ratio(pop(c),P.sum()),common_W=ratio(pop(w),N.sum()),
           common_C_frame=np.nanmean(div([int(q).bit_count() for q in c],P)) if P.sum() else np.nan,
           common_W_frame=np.nanmean(div([int(q).bit_count() for q in w],N)) if N.sum() else np.nan)
def cvm(z,sel,names):
    # Subset selection is on the global image axis. Trace indices are global as well.
    ref=z['index'];a=sel[ref];ids=ref[a]
    mask=sel[z['trace'][:,0]]
    row=z['trace'][mask].astype('i8');r=z['routes'][mask].astype('i8')
    image,branch,start,end,length,valid,own,_,cap=row.T
    y0=r[:,0,2]
    assert not np.any(y0&~cap)
    def count(b):return np.bincount(image,weights=b,minlength=len(sel))[ids]
    base=count(valid)
    total=z['total'][a]
    tally=z['hits'][a]
    assert np.array_equal(total[:,0].sum(-1),count(length))
    val={}
    reports=[];width=[]
    for k,m in enumerate(names):
        y=r[:,k,2];rate=div(count(y),base)
        val[m]={'branch':rate}
        reports.append(dict(method=m,images=len(ids),route_frames=np.isfinite(rate).sum(),branches=len(row),
            vertices=length.sum(),eligible=valid.sum(),excluded=len(valid)-valid.sum(),
            passed=y.sum(),pooled=ratio(y.sum(),valid.sum()),frame=np.nanmean(rate) if np.isfinite(rate).any() else np.nan,
            repaired=(y&~y0).sum(),broken=(y0&~y).sum(),missed=valid.sum()-y0.sum(),
            no_same_label=(valid&~own).sum(),insufficient_support=(valid&own&~cap).sum(),
            bound=(cap&~y0).sum()))
        for u,source in enumerate(z['width'].tolist()):
            for j,binname in enumerate(['missing',*PLAN['widths']]):
                n=total[:,u,j]
                b=dict(method=m,source=source,bin=j,interval=binname,frames=(n>0).sum(),vertices=n.sum())
                for v,measure in enumerate(['exact','supported']):
                    hit=tally[:,k,v,u,j];rate=div(hit,n)
                    b[measure+'_hits']=hit.sum()
                    b[measure+'_pooled']=ratio(hit.sum(),n.sum())
                    b[measure+'_frame']=np.nanmean(rate) if n.sum() else np.nan
                    if j:val[m][f'{source}_{j}_{measure}']=rate
                width.append(b)
    return reports,width,ids,val,z['width_joint'][a].sum(0)
def cvm_paired(vec,groups):
    c={}
    for u,v in PLAN['vector_pairs']:
        for k in vec[0][u]:
            c[(u+'_vs_'+v,k)]=np.stack([d[u][k]-d[v][k] for d in vec],axis=1)
    return inference('3DCrack-CVM','native',groups,c)

def go(trial=False):
    sig='trial' if trial else freeze()
    root=TMP/'rehearsal' if trial else RAW
    store=TMP/'trial_stats' if trial else TABLE;store.mkdir(exist_ok=True,parents=True)
    records=read_json(TMP/'trial.json' if trial else INDEX)
    uid=[r['id'] for r in records];samples=pd.DataFrame(records)
    totals=defaultdict(list);vec=[];groups=None
    joint=None
    for grid in GRIDS:
        names=METHODS[grid];frames=[]
        for s in SEEDS:
            folder=root/grid/str(42 if trial else s)
            cfg=read_json(folder/'complete.json')
            assert cfg['frozen']==sig and cfg['methods']==names and cfg['images']==len(uid) and cfg['trial']==trial
            assert all(sha(folder/k)==h for k,h in cfg['summary'].items())
            x=pd.read_csv(folder/'images.csv.gz')
            assert x.id.tolist()==np.repeat(uid,len(names)).tolist() and x.method.tolist()==names*len(uid)
            x['seed']=s
            frames.append(x)
            with np.load(folder/'links.npz') as z:
                assert z['id'].tolist()==uid and z['methods'].tolist()==names
                sets={ds:(samples.ds==ds).to_numpy() for ds in SENSORS}
                if not trial and OUTLIER in samples['sample'].to_numpy():sets['3DCrack-without-800']=sets['3DCrack']&(samples['sample'].to_numpy()!=OUTLIER)
                for label,sel in sets.items():
                    q=dict(sensor=label,grid=grid,seed=s)
                    active=x.loc[np.repeat(sel,len(names))]
                    for k in route_counts(z,sel,names):
                        method=k['method'];part=active[active.method==method]
                        assert k['P']==part.positive_paths.sum() and k['N']==part.negative_paths.sum()
                        assert all(k[a]==part[b].sum() for a,b in [('repaired','p01'),('broken','p10'),('new_false','n01'),('removed','n10')])
                        assert k['eligible_missed']==k['no_same_label']+k['insufficient_support']+k['bound']
                        if method=='rooted':
                            assert k['repaired_included']<=k['bound'] and k['broken']==k['new_false']==k['removed']==0
                        totals['routes'].append(dict(**q,**k))
                        totals['seeds'].append(dict(**q,method=method,**aggregate(part)))
                    if grid=='native' and label.startswith('3DCrack'):
                        with np.load(folder/'vectors.npz') as z2:
                            assert z2['id'].tolist()==uid and z2['methods'].tolist()==names
                            branches,width,ids,values,cross=cvm(z2,sel,names)
                        totals['vectors'].extend(dict(**q,**u) for u in branches)
                        totals['width'].extend(dict(**q,**u) for u in width)
                        if label=='3DCrack':
                            vec.append(values)
                            g=samples.group.to_numpy()[ids]
                            if groups is not None:assert np.array_equal(groups,g)
                            groups=g
                            if joint is not None:assert np.array_equal(joint,cross)
                            joint=cross
                        if s==SEEDS[0]:
                            for i,j in np.ndindex(5,5):
                                totals['width_pairs'].append(dict(sensor=label,range_bin=i,map_bin=j,instances=cross[i,j]))
        totals['effects'].extend(paired(pd.concat(frames,ignore_index=True),samples,grid))
    totals['effects'].extend(cvm_paired(vec,groups))
    assert len(totals['effects'])==471  # 324 + 96 + 51
    keys=['sensor','grid','method']
    for k in ('seeds','routes','vectors','width'):
        by=keys+(['source','bin','interval'] if k=='width' else [])
        frame=intervals(pd.DataFrame(totals[k]),by)
        assert (frame.seed_count==3).all()
        totals['mean' if k=='seeds' else k+'_mean']=frame
    means=totals['mean']
    def extract(name,sensor):
        return means.loc[(means.sensor==sensor)&(means.grid=='native')&(means.method==name)].iloc[0]
    for ds in SENSORS:
        p=extract('crackpath',ds)
        r=pd.DataFrame(totals['routes'])
        roots=r[(r.grid=='native')&(r.sensor==ds)&(r.method=='rooted')]
        v=pd.DataFrame(totals['vectors'])
        for control in ['bicubic','union']:
            b=extract(control,ds)
            d={}
            for k in ['micro_iou','connected','false_link']:
                d[k]=p[k+'_mean']-b[k+'_mean'] if p[k+'_n']==b[k+'_n']==3 else np.nan
            complete=all(np.isfinite(v) for v in d.values())
            passed=complete and d['micro_iou']>0 and d['connected']>=0 and d['false_link']<=0
            totals['directions'].append(dict(sensor=ds,grid='native',comparison='crackpath_vs_'+control,**d,defined=int(complete),passes=int(passed)))
        for route,part in [('raster',roots),('CVM',v[(v.sensor==ds)&(v.method=='rooted')])]:
            if not len(part):continue
            fixed=part['repaired_included' if route=='raster' else 'repaired'].sum();bound=part.bound.sum()
            assert fixed<=bound and part.broken.sum()==0
            totals['limits'].append(dict(sensor=ds,reference=route,bound=bound,repaired=fixed,
                excluded=part.excluded.sum(),outside=part.repaired_excluded.sum() if route=='raster' else 0,
                nonzero=int(fixed>0),attained=int(fixed==bound),zero_bound=int(bound==0),
                common_new_false=part.common_new_false.sum() if route=='raster' else np.nan))
    sizes={}
    for k,o in totals.items():
        d=pd.DataFrame(o)
        d.to_csv(store/('laser_'+k+'.csv'),index=False,float_format='%.12g')
        sizes[k]=len(d)
    if not trial:
        write_json(AUD/'analysis.json',dict(frozen=sig,sizes=sizes,sha256={k:sha(store/('laser_'+k+'.csv')) for k in sizes}))
    print('laser tables',sizes,flush=True)
    print(pd.DataFrame(totals['directions']).to_string(index=False))
    print(pd.DataFrame(totals['limits']).to_string(index=False))
if __name__=='__main__':go('--trial' in sys.argv)
