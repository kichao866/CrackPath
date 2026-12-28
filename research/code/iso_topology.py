"""Path diagnostics at a matched expected number of false-positive pixels.
Thresholds are applied to a frozen confidence field. Only the source-calibrated
version is a transferable operating point. The empirical estimate uses test
ROC curves and is kept in separate files. No weights or regional plans change.
"""
from common import *
from paired import directory,unpack,cachekey
from raw import evaluate_rows,Output
from predictions import Reader
from budgets import main_folder
from concurrent.futures import ProcessPoolExecutor
from protocol import PROTOCOL,RUN_ROOT
import cv2,pandas as pd,sys,zstandard as zstd
cv2.setNumThreads(0)
DEST=Path('results/iso_topology')
NAMES=['real','direct_lr','learned_fusion','geometry','union','closing','independent','pair','crackpath']
def rates(hist):
    return np.column_stack([np.r_[a[::-1].cumsum()[::-1],0] for a in hist])
def source_cut(hist,target,cut):
    fp=rates(hist)[:,0]
    ix=np.flatnonzero(abs(fp-target)==abs(fp-target).min())
    return int(ix[np.argmin(abs(ix-cut))])
def bracketing(hist,target):
    values=rates(hist)
    counts,ix=np.unique(values[:,0],return_index=True)
    assert counts[0]<=target<=counts[-1]
    l=int(np.searchsorted(counts,target,side='right'))-1
    h=int(np.searchsorted(counts,target))
    alpha=float((target-counts[l])/(counts[h]-counts[l])) if l!=h else 0.
    low,high=map(int,ix[[l,h]])
    expected=(1.-alpha)*values[low]+alpha*values[high]
    assert abs(expected[0]-target)<1.e-6
    return low,high,alpha,float(expected[1])
def thresholds(seed):
    folder=main_folder(seed)
    cut=read_json(folder/'complete.json')['threshold']
    with np.load(folder/'hist.npz') as h:
        hist={(str(ds),str(split),str(method)):v for (ds,split,method),v in zip(h['keys'],h['counts'])}
    val={k:sum(a for (ds,s,m),a in hist.items() if s=='val' and k==m) for k in ['bicubic']+NAMES}
    source_goal=rates(val['bicubic'])[cut,0]
    out=[]
    for ds in DOMAINS+EXTERNAL:
        split='test' if ds in DOMAINS else 'external'
        goal=rates(hist[ds,split,'bicubic'])[cut,0]
        for k in NAMES:
            source=source_cut(val[k],source_goal,cut)
            counts=hist[ds,split,k]
            low,high,weight,tp=bracketing(counts,goal)
            out.append(dict(seed=seed,ds=ds,split=split,method=k,reference_cut=cut,source_target=int(source_goal),target=int(goal),
                        source=source,low=low,high=high,mix=weight,expected_tp=tp,
                        low_fp=int(rates(counts)[low,0]),high_fp=int(rates(counts)[high,0]),
                        low_tp=int(rates(counts)[low,1]),high_tp=int(rates(counts)[high,1]),
                        source_fp=int(rates(counts)[source,0]),source_tp=int(rates(counts)[source,1])))
    return pd.DataFrame(out)
def init(seed,cal):
    global META,PATH,READER,CUT,EXTRA
    cv2.setNumThreads(0)
    PATH=directory('segformer',seed)
    CUT=read_json(PATH/'meta.json')['thr']
    EXTRA=read_json(PATH/'extras/meta.json')
    READER=Reader(main_folder(seed))
    META={ds:dict(zip(df.method,df.to_dict('records'))) for ds,df in cal.groupby('ds')}
def evaluate(r):
    uid=r['id']
    x,y=read_pair(r)
    p,q,*_=unpack(PATH/cachekey(r))
    base=(p>=CUT).astype('uint8')
    ext=np.frombuffer(zstd.ZstdDecompressor().decompress((PATH/'extras'/cachekey(r)).read_bytes()),dtype=np.uint8).reshape(2,512,512)
    maps=dict(real=q,learned_fusion=ext[0],direct_lr=ext[1],union=np.maximum(p,q),
              closing=cv2.morphologyEx(p,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(7,7))))
    geo=READER.read(uid,'geometry')
    maps['geometry']=np.where(geo!=base,np.uint8(CUT),p)
    for k in ('independent','pair','crackpath'):
        maps[k]=np.where(READER.read(uid,k)!=base,q,p)
    out={'bicubic':base}
    for name in NAMES:
        scores=maps[name]
        assert np.array_equal(scores>=EXTRA.get(name,CUT),READER.read(uid,name)>0)
        cfg=META[r['ds']][name]
        for key in ['low','high','source']:
            out[name+'_'+key]=(scores>=cfg[key]).astype('uint8')
    return evaluate_rows(r,x,y,out,'bicubic')
def check_rows(x,cal):
    stats=x.groupby(['ds','method'])[['tp','fp']].sum()
    for r in cal.itertuples(index=False):
        for key in ['source','low','high']:
            actual=stats.loc[(r.ds,r.method+'_'+key)]
            assert int(actual.fp)==getattr(r,key+'_fp') and int(actual.tp)==getattr(r,key+'_tp')
        assert stats.loc[(r.ds,'bicubic')].fp==r.target
        assert abs(r.low_fp*(1-r.mix)+r.high_fp*r.mix-r.target)<1.e-6
def run(seed):
    assert PROTOCOL==2 and (RUN_ROOT/'release.json').exists()
    root=DEST/str(seed)
    if (root/'complete.json').exists():return
    grid=thresholds(seed)
    records=select(['test','external'])
    t=time.monotonic()
    with Output(root) as out,ProcessPoolExecutor(7,initializer=init,initargs=(seed,grid)) as pool:
        grid.to_csv(root/'calibration.csv',index=False)
        totals=[]
        for i,res in enumerate(pool.map(evaluate,records,chunksize=3)):
            out.write(res)
            totals.extend((v['ds'],v['method'],v['tp'],v['fp']) for v in res[0])
            if i%500==0:print(seed,i,len(records),round(time.monotonic()-t,1),round(space(11.),1),flush=True)
        assert len(records)==out.count
        check_rows(pd.DataFrame(totals,columns=['ds','method','tp','fp']),grid)
        out.finish(dict(seed=seed,methods=NAMES,seconds=time.monotonic()-t,mode='diagnostic postprocessing'))
def mix_results(x,cal,empirical):
    from metrics import METRICS
    keys=['tp','fp','fn','tn']
    response=METRICS+['p00','p01','p10','p11','n00','n01','n10','n11','new_break','recovered','new_false','false_removed']
    # Linear mixture of whole-map scores. A conditional metric is defined only if
    # it exists for both supported outcomes. Micro rates are recomputed from expected counts.
    ref=x[x.method=='bicubic'].set_index('id')
    yield ref.reset_index()
    for name in NAMES:
        if empirical:
            lo=x[x.method==name+'_low'].set_index('id').loc[ref.index]
            hi=x[x.method==name+'_high'].set_index('id').loc[ref.index]
            w=lo.ds.map(cal[cal.method==name].set_index('ds').mix).to_numpy()[:,None]
            assert np.isfinite(w).all()
            a,b=[v[response].to_numpy(dtype=float) for v in (lo,hi)]
            merged=np.where(w==0,a,np.where(w==1,b,(1.-w)*a+w*b))
            out=lo.drop(columns=response).join(pd.DataFrame(merged,index=lo.index,columns=response))
            np.testing.assert_allclose(out.groupby('ds').fp.sum().sort_index(),ref.groupby('ds').fp.sum().sort_index(),rtol=1.e-11,atol=1.e-6)
        else:out=x[x.method==name+'_source'].set_index('id').loc[ref.index].copy()
        out['method']=name
        yield out.reset_index()
def analyse():
    from analysis_tables import load,write,summarise,from_df,pair_frame,formal_pvalues
    table=load(DEST)
    frames=[];tests=[]
    for empirical in [False,True]:
        label='within_dataset_iso_fp' if empirical else 'source_calibrated'
        mixed=[]
        for seed in SEEDS:
            cal=pd.read_csv(DEST/str(seed)/'calibration.csv')
            x=table[table.seed==seed]
            check_rows(x,cal)
            mixed.extend(mix_results(x,cal,empirical))
        y=pd.concat(mixed,ignore_index=True)
        assert not y.duplicated(['seed','method','id']).any()
        frames.extend(from_df(y,label))
        tests.extend(pair_frame(y,'crackpath',['bicubic']+NAMES,label))
    s,summary=summarise(frames,'topology_fp')
    write(formal_pvalues(tests),'paired_topology_fp')
    z=s[s.experiment=='within_dataset_iso_fp'].groupby(['seed','scope']).fp_total
    assert (z.max()-z.min()).abs().max()<1.e-5
    print('iso FP verified',len(s),'rows',flush=True)
def unit():
    rng=np.random.default_rng(42)
    for n in range(6):
        z=rng.integers(0,10,(2,256))
        z[0,:n*30]=0
        for k in range(0,int(z[0].sum())+1):
            i,j,w,p=bracketing(z,k)
            assert i>=j and 0<=w<=1 and 0<=p<=z[1].sum()
    print('ROC interpolation passed')
if __name__=='__main__':
    for opt in sys.argv[1:]:
        if opt=='unit':unit()
        elif opt=='analyse':analyse()
        elif opt=='batch':
            for s in [3407,42,2026]:
                while not Path(f'results/operations/{s}/complete.json').exists():time.sleep(30)
                run(s)
            analyse()
        else:run(int(opt))
