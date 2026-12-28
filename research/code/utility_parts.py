"""After-the-fact separation of pixel and path components in frozen combination outcomes.
Utility is reevaluated at float64 precision. Every rounded value is matched to
the published archive, and every pixel score is reconstructed from additive counts.
"""
import os,sys,math,hashlib,argparse,cv2
from common import *
from project_interactions import spectrum,bits,contrast,EPS,SAVE,ratio
from operation_review import labels
from predictions import Reader
from metrics import reference
from exhaustive_review import recover,load
from analysis_tables import intervals,write,scopes
from _subset_paths import utility
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
cv2.setNumThreads(0)
def linear_counts(start,single):
    v=np.zeros(1<<len(single),dtype='int64')
    v[0]=start
    for j,x in enumerate(single):
        n=1<<j
        v[n:n*2]=v[:n]+int(x)-int(start)
    return v
def components(values,area,n,edges):
    pos,i,j,pairs,degree=bits(n)
    u=values[:,0];fp=values[:,6];fn=values[:,7]
    for col in (fp,fn):
        predicted=linear_counts(col[0],col[pos])
        assert np.array_equal(predicted,col)
    tp=area-fn
    assert tp.min()>=0 and fp.min()>=0 and fn.min()>=0
    expected_iou=np.divide(tp,area+fp,out=np.ones_like(tp),where=(area+fp)>0)
    expected_dice=np.divide(2*tp,area+tp+fp,out=np.ones_like(tp),where=(area+tp+fp)>0)
    assert np.array_equal(values[:,1],expected_iou) and np.array_equal(values[:,2],expected_dice)
    overlap=.45*expected_dice+.15*expected_iou
    paths=.25*np.maximum(0.,values[:,3])+.15*np.maximum(0.,values[:,5])-.20*np.maximum(0.,values[:,4])
    assert abs(overlap+paths-u).max()<5.e-15
    ex=pos[edges[:,0]]|pos[edges[:,1]]
    classes=np.zeros(len(u),dtype=np.uint8)
    classes[pos]=1;classes[pairs]=3;classes[ex]=2;classes[degree>=3]=4
    coeff=[spectrum(v,n) for v in (overlap,paths,u)]
    a,b,c=coeff
    assert abs(c-a-b).max()<5.e-15
    rec={}
    for series,weights in [('pixels',a*a),('routes',b*b),('twice_cov',2*a*b),('both',c*c)]:
        totals=np.bincount(classes,weights=weights,minlength=5)
        rec[series]=totals[1:].sum()
        for name,value in zip(('linear','on_edge','off_edge','high'),totals[1:],strict=True):rec[series+'_'+name]=value
    assert abs(rec['both']-rec['pixels']-rec['routes']-rec['twice_cov'])<1.e-13
    ia,ib,ic=[contrast(v,pos[edges[:,0]],pos[edges[:,1]],0) for v in (overlap,paths,u)]
    assert np.all(abs(ia+ib-ic)<1.e-13)
    pa,pb,pc=[abs(z)>EPS for z in (ia,ib,ic)]
    rec.update(edges=len(edges),pixel_active=pa.sum(),route_active=pb.sum(),total_active=pc.sum(),
        coexist=(pa&pb).sum(),opposite=(pa&pb&(ia*ib<0)).sum(),active_with_route=(pc&pb).sum(),
        intensity_pixels=float((ia*ia).sum()),intensity_routes=float((ib*ib).sum()),
        intensity_mixed=float((2*ia*ib).sum()),intensity_total=float((ic*ic).sum()),
        active_empty=0)
    if area==0:
        assert (paths==0).all()
        count=int((fp==0).sum())
        assert count<=1 and np.all((u==0)|(abs(u-.6)<1.e-14))
        if count==1 and n>0:
            # Only one plan suppresses all unmatched positives. Every nonconstant
            # coefficient has magnitude 0.60 / 2^n, even when there are no cracks.
            assert np.all(abs(abs(c)-.6/len(u))<1.e-14)
            assert abs(rec['both_linear']/rec['both']-n/(2**n-1))<1.e-13
            rec['active_empty']=1
        else:assert rec['both']==0
    return rec
def one_seed(job):
    seed,trial=job
    base=Path('results/exhaustive')/str(seed)
    root=Path('results/operations')/str(seed)
    rows,offset=load(base)
    with np.load(root/'candidates.npz') as z:
        q={k:z[k] for k in ['id','pair','n','e','offset']}
    where={str(k):i for i,k in enumerate(q['id'])}
    source={r['id']:r for r in select(['test','external'])}
    if trial:
        small=rows.groupby('ds').head(trial)
        rows=pd.concat([small,rows[rows.ds=='S2DS']]).drop_duplicates('id')
    allrows=[];start=time.monotonic()
    with Reader(Path('results/main/segformer_x4_plain_real')/str(seed)) as reader,(root/'regions.zst').open('rb') as regions,(base/'utility.zst').open('rb') as v:
        for k,r in enumerate(rows.itertuples()):
            uid=r.id;j=where[uid];n=int(q['n'][j]);e=int(q['e'][j])
            assert n==r.n and e==r.e
            rgb,y=read_pair(source[uid]);ref=reference(y)
            a=reader.read(uid,'bicubic')
            labels_map=labels(regions,q['offset'],j)
            exact=utility(a,labels_map,y,ref.paths(),ref.coords(),n)
            stored=recover(v,offset,r.Index,n)
            assert np.array_equal(stored,exact[:,0].astype('float32')),uid
            metrics=components(exact,int(y.sum()),n,q['pair'][j,:e].astype('int32'))
            allrows.append(dict(id=uid,seed=seed,ds=r.ds,group=r.group,split=source[uid]['split'],n=n,area=int(y.sum()),subsets=1<<n,**metrics))
            if k%1000==999:print(seed,k+1,round(time.monotonic()-start,1),flush=True)
    return pd.DataFrame(allrows)
def agg(scope,label,g):
    gsum=g.select_dtypes(include='number').sum()
    result=dict(seed=int(g.seed.iloc[0]),scope=scope,subset=label,images=len(g),groups=g.group.nunique(),
        active_empty=int(gsum.active_empty),edges=int(gsum.edges),combinations=int(gsum.subsets),
        area_positive=int((g.area>0).sum()),active=int((g.both>EPS**2).sum()))
    for src in ('pixels','routes','twice_cov','both'):
        total=float(gsum[src])
        result[src+'_variance']=total
        result[src+'_share']=ratio(total,gsum.both)
        if src=='twice_cov':continue
        for tier in ('linear','on_edge','off_edge','high'):
            result[src+'_'+tier+'_within']=ratio(gsum[src+'_'+tier],total)
            result[src+'_'+tier+'_absolute']=gsum[src+'_'+tier]
    for k in ('pixel_active','route_active','total_active','coexist','opposite','active_with_route'):
        result[k]=int(gsum[k])
        result[k+'_fraction']=ratio(gsum[k],gsum.edges)
    result['route_given_active']=ratio(gsum.active_with_route,gsum.total_active)
    for key in ('pixels','routes','mixed'):
        result['pair_intensity_'+key]=ratio(gsum['intensity_'+key],gsum.intensity_total)
    result['empty_contribution']=ratio(g.loc[g.area==0,'both'].sum(),gsum.both)
    return result
def run(trial,workers):
    seeds=[3407] if trial else list(SEEDS)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        runs=list(pool.map(one_seed,[(s,trial) for s in seeds]))
    parts=pd.concat(runs,ignore_index=True)
    existing=pd.read_csv(SAVE/'images.csv.gz',usecols=['id','seed','variance','edges'])
    check=parts.merge(existing,on=['id','seed'],validate='one_to_one')
    assert len(check)==len(parts) and (check.edges_x==check.edges_y).all()
    error=abs(check.both-check.variance).max()
    assert error<1.e-7
    out=[]
    for d in runs:
        for ds,g in scopes(d):
            for name,z in [('all',g),('with_crack',g[g.area>0]),('empty',g[g.area==0])]:
                if len(z):out.append(agg(ds,name,z))
    report=pd.DataFrame(out)
    print(report.loc[(report.scope.isin(['S2DS','ALL']))&(report.subset!='empty'),['scope','seed','subset','pixels_share','routes_share','both_linear_within','empty_contribution','route_active_fraction']].round(6).to_string(index=False),flush=True)
    if trial:
        print('trial checked',len(check),float(error),flush=True)
        return
    assert len(parts)==len(existing)==3*5801
    assert parts.subsets.sum()==sum(z['enumerated'] for z in read_json('results/audit/exhaustive.json').values())
    assert (report.both_variance>=0).all()
    for g in report.itertuples():
        if g.both_variance>0:
            assert abs(g.pixels_share+g.routes_share+g.twice_cov_share-1)<1.e-10
            assert abs(g.both_linear_within+g.both_on_edge_within+g.both_off_edge_within+g.both_high_within-1)<1.e-10
    save=SAVE/'parts.csv.gz'
    parts.to_csv(save,index=False,float_format='%.15g',compression=dict(method='gzip',compresslevel=5,mtime=0))
    write(report,'utility_parts_seeds')
    write(intervals(report,['scope','subset']),'utility_parts_summary')
    files=[save,Path('code/utility_parts.py'),Path('code/subset_paths.cpp'),Path('code/project_interactions.py')]
    sig={}
    for f in files:
        with f.open('rb') as h:sig[str(f)]=hashlib.file_digest(h,'sha256').hexdigest()
    write_json(SAVE/'parts_check.json',dict(images=len(parts),exact_float32_reproduction=int(parts.subsets.sum()),
        checked_fp_fn_vectors=2*len(parts),largest_variance_difference=float(error),
        empty_changed=int(parts.active_empty.sum()),empty=int((parts.area==0).sum()),sha256=sig))
    print('component checks',len(parts),int(parts.subsets.sum()),'variance gap',float(error))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--trial',type=int,default=0)
    p.add_argument('--workers',type=int,default=3,choices=[1,2,3])
    a=p.parse_args()
    run(a.trial,a.workers)
