"""Paired control for the effect of the structuring element and of component assignment."""
from common import *
from closure_lock import OLD,NEW,PRIOR,SECOND,METHODS,AUD,INDEX,seal,sha
from analysis_tables import aggregate,intervals,compare,formal_pvalues,TABLE
from certified_stats import partitions
import pandas as pd,sys
METRICS=['iou','connected','common_c','false_link','common_w','fp','fn','utility']
def frame(folder,s):
    x=pd.read_csv(folder/'images.csv.gz')
    r=pd.read_csv(folder/'decisions.csv.gz')
    assert r.id.is_unique and list(x.method)==list(METHODS)*len(r)
    assert np.array_equal(x.id,np.repeat(r.id.to_numpy(),len(METHODS)))
    x['seed']=s
    def field(k):return np.asarray([[int(v) for v in row] for row in r[[m+'_'+k for m in METHODS]].values],np.uint64)
    def count(v):return np.asarray([int(t).bit_count() for t in v.ravel()])
    x['n_components']=field('n_components').ravel()
    for tag,sign,size in [('common_c','p',x.positive_paths),('common_w','n',x.negative_paths)]:
        before=field('nearest_'+sign);w=field('common_'+sign)
        assert np.array_equal(count(before),x[sign+'01']+x[sign+'11'])
        assert np.array_equal(count(before&~before[:,:1]),x[sign+'01'])
        assert np.array_equal(count(before[:,:1]&~before),x[sign+'10'])
        x[tag]=count(w)/size.replace(0,np.nan)
        x[tag+'_gain']=count(w&~w[:,:1])
        x[tag+'_loss']=count(w[:,:1]&~w)
    u=x[x.method.isin(['protect_fill','protect_cp'])]
    assert not u[['p10','n01','n10','common_c_loss','common_w_gain','common_w_loss']].to_numpy().any()
    x['changed']=x.path_key.ne('bicubic').astype(int)
    return x
def rows(data):
    for (s,m),g in data.groupby(['seed','method'],sort=False):
        a=aggregate(g)
        for k in ['n_components','changed','common_c','common_w']:a[k]=g[k].mean()
        for k in ['common_c_gain','common_c_loss','common_w_gain','common_w_loss']:a[k]=int(g[k].sum())
        yield dict(seed=s,method=m,**a)
def contrasts(key,d):
    for k in METHODS:
        if k=='protect_fill':continue
        vals=list(compare(d,'protect_fill',k,'closure',key,METRICS))
        assert len(vals)==len(METRICS),(key,k,[u['metric'] for u in vals])
        yield from vals
def compute(mode):
    test=mode=='trial'
    mark='trial' if test else seal()
    tab=[];pairs=[];files={};aux={}
    for fresh in ([False,True] if mode=='all' else [False]):
        frames=[]
        for s in SEEDS:
            folder=Path('tmp/closure') if test else (NEW if fresh else OLD)/str(s)
            info=read_json(folder/'complete.json')
            assert info['methods']==list(METHODS) and info['seal']==mark
            x=frame(folder,s)
            if not test:
                assert info['source']==sha((SECOND if fresh else PRIOR)/str(s)/'complete.json')
                for name in ['complete.json','images.csv.gz','decisions.csv.gz','masks.zst','mask_index.csv.gz','paths.csv.gz']:
                    p=folder/name
                    files[str(p)]=sha(p)
                # A compact, lossless projection for auditing counts without mask files.
                keys=['id','ds','group','split','positive_paths','negative_paths']
                units=x.loc[x.method=='bicubic',keys].reset_index(drop=True)
                for k in METHODS:
                    y=x[x.method==k].reset_index(drop=True)
                    assert y[keys].equals(units[keys])
                    for key in ('tp','fp','fn','utility'):
                        units[k+'_'+key]=y[key].astype(float if key=='utility' else np.int64)
                f=AUD/(('extra' if fresh else 'original')+f'_{s}.csv.gz')
                units.to_csv(f,index=False,float_format='%.12g',compression={'method':'gzip','mtime':1})
                aux[str(f)]=sha(f)
            frames.append(x)
        x=pd.concat(frames,ignore_index=True)
        uids=x[(x.method=='bicubic')&(x.seed==42)].reset_index(drop=True)
        assert uids.id.is_unique
        for key,which in ([('trial',np.ones(len(uids),bool))] if test else partitions(uids,fresh)):
            d=x[x.id.isin(uids.loc[which].id)]
            assert len(d)==int(which.sum())*len(SEEDS)*len(METHODS)
            tab.extend(dict(scope=key,**r) for r in rows(d))
            pairs.extend(contrasts(key,d))
    main=pd.DataFrame(tab);summary=intervals(main,['scope','method'])
    paired=formal_pvalues(pairs)
    n=1 if test else 15 if mode=='all' else 12
    assert (len(main),len(summary),len(paired))==(24*n,8*n,56*n)
    assert paired.p_holm.between(0,1).all()
    print('counts',len(main),len(summary),len(paired))
    print(main[main.scope==('trial' if test else 'ALL')].groupby('method')[['iou','micro_iou','connected','false_link','p01','p10','n01','n10','fp','fn']].mean().round(7).to_string())
    if mode!='all':return
    tables={}
    for key,d in [('closure_seeds',main),('closure_summary',summary),('paired_closure',paired)]:
        p=TABLE/(key+'.csv')
        d.to_csv(p,index=False,float_format='%.16g');tables[str(p)]=sha(p)
    write_json(AUD/'checks.json',dict(seal=mark,sources=files,projections=aux,tables=tables,
                programs={k:sha('code/'+k) for k in ['certified_stats.py','closure_verify.py']}))
if __name__=='__main__':
    mode=sys.argv[1];assert mode in ['trial','main','all']
    compute(mode)
