"""Retrospective, exact IoU bounds. No fitting, probability threshold selection or new predictions.
Uses the archived integer TP, FP and FN and the ordered first-order operation responses.
"""
from common import *
from analysis_tables import write,scopes,intervals
import pandas as pd,sys
ROOTDIR=Path('results/audit/interactions')
ALLKEY='segformer_x4_plain_real'
COLS=['id','ds','group','split','method','area','tp','fp','fn','iou','height_px','width_px']
def table(folder):
    x=pd.read_csv(folder/'images.csv.gz',usecols=COLS)
    assert not x.duplicated(['id','method']).any()
    assert (x.tp+x.fn==x.area).all()
    return {k:g.set_index('id') for k,g in x.groupby('method',sort=False)}
def jaccard(tp,fp,t):
    a,b,y=np.broadcast_arrays(np.asarray(tp),np.asarray(fp),np.asarray(t))
    assert ((a>=0)&(b>=0)&(a<=y)).all()
    return np.divide(a,b+y,out=np.ones_like(a,dtype=float),where=(b+y)>0)
def fractional(t,tp,fp,dt,df):
    # Independent region moves. Solve max (tp+dt·x)/(t+fp+df·x).
    # Dinkelbach tests by cross multiplication. No floating-point comparator.
    assert dt.shape==df.shape and dt.ndim==2 and len(dt)==len(t)
    assert np.max(t+fp+np.maximum(df,0).sum(axis=1))<2**30
    r=(df<0) & (t[:,None]==0)
    # Blank targets: removing all removable predicted positives is exact, even when
    # several other ways of obtaining a zero IoU are tied.
    num=tp+(r*dt).sum(axis=1)
    den=t+fp+(r*df).sum(axis=1)
    first=np.zeros_like(t)
    for it in range(1,dt.shape[1]+4):
        pick=(dt*den[:,None] > df*num[:,None])
        take=np.where((t>0)[:,None],pick,r)
        nn=tp+(dt*take).sum(axis=1);dd=t+fp+(df*take).sum(axis=1)
        assert (dd>=t).all() and (nn>=0).all() and (nn<=t).all()
        inc=nn*den-num*dd
        assert (inc>=0).all()
        first[(first==0)&(inc==0)]=it
        num=nn;den=dd
        if (inc==0).all():break
    assert (first>0).all() and not inc.any()
    return jaccard(num,den-t,t),first,((1<<np.arange(dt.shape[1]))*take).sum(axis=1)
def test():
    rng=np.random.default_rng(1240)
    for n in range(9):
        # All moves remove or add disjoint regions with known label counts.
        t=rng.integers(0,31,size=(164,n+1));t[:20]=0
        other=rng.integers(0,31,size=(164,n+1));other[:8,-1]=0
        old=rng.integers(0,2,size=t.shape)
        area=t.sum(axis=1);tp=(t*old).sum(axis=1);fp=(other*old).sum(axis=1)
        dn=(1-2*old)[:,:n]
        dt=dn*t[:,:n];df=dn*other[:,:n]
        val,it,bits=fractional(area,tp,fp,dt,df)
        opts=(np.arange(1<<n)[:,None]>>np.arange(n))&1
        j=jaccard(tp[:,None]+dt@opts.T,fp[:,None]+df@opts.T,area[:,None])
        np.testing.assert_array_equal(val,j.max(axis=1))
        np.testing.assert_array_equal(val,j[np.arange(len(t)),bits])
    return 164*9
def trial(s):
    main=table(Path('results/main')/ALLKEY/str(s))
    ideal=table(Path('results/exhaustive')/str(s))
    listed=table(Path('results/support')/str(s))
    path=Path('results/operations')/str(s)/'candidates.npz'
    with np.load(path,allow_pickle=False) as a:
        ids=a['id'].tolist();n=a['n'];nodes=a['x'];rewards=a['rewards'];plans=a['plan'];library=a['sub']
    A,B,U,C=[main[k].loc[ids] for k in ['bicubic','real','union','crackpath']]
    L=listed['only_listed'].loc[ids];Z=[ideal[k].loc[ids] for k in ['ideal_iou','ideal_full']]
    ca=lambda x:x.to_numpy('int64')
    T=ca(A.area);tp=ca(A.tp);fp=ca(A.fp)
    for d in (A,B,U,C,L,*Z):
        assert (T==ca(d.area)).all() and d.index.tolist()==ids
    assert len(A)==5801
    # Check saved single actions, signs and sizes. Invalid slots set neither TP nor FP.
    act=np.arange(nodes.shape[1])[None,:]<n[:,None]
    assert (library[:,1:15][act]==np.broadcast_to(1<<np.arange(14),act.shape)[act]).all()
    cnt=rewards[:,:15,7:9].astype('int64')
    assert (cnt==rewards[:,:15,7:9]).all()
    assert (cnt[:,0,0]==fp).all() and (cnt[:,0,1]==ca(A.fn)).all()
    dt=np.where(act,cnt[:,0,1,None]-cnt[:,1:,1],0)
    df=np.where(act,cnt[:,1:,0]-cnt[:,0,0,None],0)
    change=dt+df
    assert (np.sign(change)==nodes[...,0]).all()
    assert (np.abs(change)==np.rint(np.expm1(nodes[...,1]))).all()
    assert (dt*df>=0).all()
    actual=(plans[:,0,None]>>np.arange(act.shape[1]))&1
    assert (actual<=act).all()
    assert (tp+(dt*actual).sum(axis=1)==ca(C.tp)).all()
    assert (fp+(df*actual).sum(axis=1)==ca(C.fp)).all()
    assert (tp+np.maximum(dt,0).sum(axis=1)==ca(L.tp)).all()
    assert (fp+np.maximum(df,0).sum(axis=1)==ca(L.fp)).all()
    ua=ca(U.tp);fi=fp+ca(B.fp)-ca(U.fp)
    assert (ca(U.fp)>=np.maximum(fp,ca(B.fp))).all()
    assert (ua>=np.maximum(tp,ca(B.tp))).all() and (ua<=tp+ca(B.tp)).all()
    assert (fi>=0).all()
    attainable_tp=ca(L.tp);attainable_fp=fp+np.minimum(df,0).sum(axis=1)
    assert (ua>=attainable_tp).all() and (fi<=attainable_fp).all()
    best_bits,iterations,mask=fractional(T,tp,fp,dt,df)
    j=lambda v:jaccard(ca(v.tp),ca(v.fp),T)
    box=jaccard(ua,fi,T)
    good=jaccard(attainable_tp,attainable_fp,T)
    oracle,util=map(j,Z);actual=j(C)
    np.testing.assert_array_equal(oracle,best_bits)
    assert np.all(1>=box) and np.all(box>=good) and np.all(good>=oracle)
    assert np.all(oracle>=util) and np.all(oracle>=actual) and np.all(oracle>=j(A))
    missed=(T-ua)/np.maximum(1,T+fi);fixed=fi/np.maximum(1,T+fi)
    src=A[['ds','group','split','area']].copy().reset_index()
    data=src.assign(seed=s,n=n,iterations=iterations,max_iou_bits=mask,
        base=j(A),union=j(U),pixel_box=box,pixel_list=good,region=oracle,utility_oracle=util,model=actual,
        unreachable_fn=missed,fixed_fp=fixed,unlisted=box-good,grouped=good-oracle,
        objective=oracle-util,selection=util-actual,decision=oracle-actual,
        missed=T-ua,immutable=fi,branch_empty=(ca(U.tp)+ca(U.fp)==0).astype(int),
        base_empty=(tp+fp==0).astype(int),no_hit=(ua==0).astype(int),no_move=(n==0).astype(int),
        selected_empty=(ca(C.tp)+ca(C.fp)==0).astype(int),no_signal=(box==0).astype(int))
    data['error_sum']=data[['unreachable_fn','fixed_fp','unlisted','grouped','objective','selection']].sum(axis=1)
    np.testing.assert_allclose(1-data.model,data.error_sum,rtol=0,atol=1.e-14)
    return data
def run():
    ncases=test()
    s=[trial(s) for s in SEEDS]
    raw=pd.concat(s,ignore_index=True)
    assert len(raw)==17403 and not raw.duplicated(['id','seed']).any()
    summaries=[]
    for x in s:
        for ds,g in scopes(x):
            for part,t in [('all',g),('positive',g[g.area>0]),('empty',g[g.area==0])]:
                if not len(t):continue
                ret=t.drop(columns=['max_iou_bits','seed']).mean(numeric_only=True).to_dict()
                ret.update(scope=ds,subset=part,seed=int(t.seed.iloc[0]),images=len(t),groups=t.group.nunique(),
                    invisible_share=(ret['unreachable_fn']+ret['fixed_fp'])/ret['error_sum'],
                    candidate_share=ret['unlisted']/ret['error_sum'],group_share=ret['grouped']/ret['error_sum'],
                    decision_share=ret['decision']/ret['error_sum'],recovered_ceiling=(ret['model']-ret['base'])/(ret['region']-ret['base']) if ret['region']>ret['base'] else np.nan)
                error=sum(ret[k] for k in ['invisible_share','candidate_share','group_share','decision_share'])
                assert abs(error-1)<1.e-12
                summaries.append(ret)
    a=pd.DataFrame(summaries)
    print(a.loc[(a.scope.isin(['ALL','ID','OOD']))&(a.subset=='all'),['scope','seed','model','region','pixel_list','pixel_box','invisible_share','decision_share']].round(5).to_string(index=False),flush=True)
    ROOTDIR.mkdir(parents=True,exist_ok=True)
    out=ROOTDIR/'support_limits.csv.gz'
    raw.to_csv(out,index=False,float_format='%.16g',compression=dict(method='gzip',mtime=0))
    write(a,'support_limits_seeds')
    write(intervals(a,['scope','subset']),'support_limits_summary')
    def sha(p):
        with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
    write_json(ROOTDIR/'support_limits.json',dict(test_cases=ncases,images=len(raw),nodes=int(raw.n.sum()),subsets=int((2**raw.n).sum()),
        exact_optima=len(raw),max_iterations=int(raw.iterations.max()),max_abs_error=float((raw.error_sum+raw.model-1).abs().max()),
        sha256={str(k):sha(k) for k in (out,Path('code/support_limits.py'))}))
if __name__=='__main__':
    if '--unit' in sys.argv:print(test(),'exact synthetic maxima')
    else:run()
