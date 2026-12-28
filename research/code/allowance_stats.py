"""Equal per-frame spatial limit. This quota does not change the number of calls to the restorer."""
from allowance_lock import *
from allowance_eval import TRIAL,FIELDS
from certified_stats import partitions,counts
from analysis_tables import intervals,TABLE
from statsmodels.stats.multitest import multipletests
from scipy.stats import t
import pandas as pd
METRICS=PLAN['metrics']
PAIR=PLAN['comparisons']
ALL=MODELS+['veto_'+m for m in MODELS]
VALUE=FIELDS+['blocks','retained','greedy','additive','zones','proposal','referred','partial','nonempty','time_ms','shared','states']
def signs(z):
    # Common independent signs per parent group. Undefined columns have no contribution.
    present=np.isfinite(z)
    size=present.sum(0)
    a=np.nan_to_num(z);k=len(a)
    observed=np.abs(a.sum(0))
    rng=np.random.default_rng(261117)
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


def read_data(ext,s,mark):
    folder=(TRIAL if mark=='trial' else RAW)/ext/str(s)
    info=read_json(folder/'complete.json')
    assert info['seal']==mark and info['facts']==sha(folder/'facts.npz')
    with np.load(folder/'facts.npz') as z:
        assert z['names'].tolist()==NAMES and z['columns'].tolist()==FIELDS and z['models'].tolist()==MODELS and z['caps'].tolist()==CAPS
        obs=pd.DataFrame({k:z[k] for k in ['id','ds','group','split','original_split']})
        v=z['measures'];tot=counts(z['blocks'])
        evidence=z['benefit'];time_ms=z['work'][:,:,0]/1.e6
        shared=z['work'][:,:,1];states=z['work'][:,:,2];nz=np.diff(z['index']).reshape(len(obs),len(MODELS))
    assert (tot<=np.array(CAPS)).all()
    data=np.zeros((len(obs),len(CAPS),len(ALL),len(VALUE)),dtype=float)
    for j,key in enumerate(MODELS):
        base=v[:,0,:];full=v[:,NAMES.index(key+'_64')]
        pixel=evidence[:,j,-1,0]
        work=time_ms[:,j]
        for c,cap in enumerate(CAPS):
            direct=v[:,NAMES.index(key+'_'+str(cap))]
            gain,greedy,naive=evidence[:,j,c].T
            assert np.all((gain>=greedy)&(gain>=naive)&(gain<=pixel))
            paid=tot[:,j,c]
            accept=tot[:,j,-1]<=cap
            assert np.all(gain[accept]==pixel[accept])
            for method in (j,j+len(MODELS)):
                if method==j:
                    nums=direct;blocks=paid;kept=gain
                    g,y=greedy,naive
                else:
                    nums=np.where(accept[:,None],full,base);blocks=accept*tot[:,j,-1];kept=accept*pixel
                    g=y=np.full(len(obs),np.nan)
                data[:,c,method]=np.column_stack([nums,blocks,kept,g,y,nz[:,j],pixel,blocks>0,(kept>0)&(kept<pixel),
                                                  kept>0,work if method==j else np.full(len(obs),np.nan),shared[:,j],states[:,j]])
    return obs,data
def ratio(a,b):return a/b if b>0 else np.nan
def summarize(scope,seed,group,values):
    for j,m in enumerate(ALL):
        for i,k in enumerate(CAPS):
            arr=values[:,i,j];r=dict(scope=scope,seed=seed,method=m,cap=k,n_images=len(arr),groups=group.nunique())
            d=dict(zip(VALUE,arr.T,strict=True))
            for field,v in d.items():
                if np.isfinite(v).any():r[field]=np.nanmean(v)
            for f in ['p01','p10','n01','n10','blocks','retained','proposal','tp','fp','fn']:
                r[f+'_total']=int(d[f].sum())
            r['pixel_share']=ratio(r['retained_total'],r['proposal_total'])
            r['coverage']=r['blocks']/64
            r['micro_iou']=ratio(r['tp_total'],r['tp_total']+r['fp_total']+r['fn_total'])
            r['risk_frames']=np.count_nonzero(d['p10']+d['n01'])
            r['nonempty_frames']=int(d['nonempty'].sum());r['partial_frames']=int(d['partial'].sum())
            r['referred_frames']=int(d['referred'].sum())
            r['max_blocks']=int(d['blocks'].max())
            yield r
def estimate(scope,group,a):
    cols=[];values=[]
    for i,cap in enumerate(CAPS[:-1]):
        for m,b in PAIR:
            d=a[:,:,i,ALL.index(m)]-a[:,:,i,ALL.index(b)]
            for k in METRICS:
                cols.append((cap,m,b,k));values.append(d[:,:,VALUE.index(k)])
    byseed=np.stack(values,axis=-1)
    avg=byseed.mean(axis=1)
    scene=pd.DataFrame(avg).groupby(group.to_numpy(),sort=True).mean().to_numpy()
    hits,n,p,q,size,h=signs(scene)
    for i,(k,m,b,tgt) in enumerate(cols):
        ok=np.isfinite(avg[:,i])
        r=dict(scope=scope,cap=k,method=m,control=b,metric=tgt,images=ok.sum(),groups=size[i],drawn=len(scene),
               swaps=n,extreme=hits[i],exact=int(len(scene)<=16),bitstream=h)
        if ok.any():
            v=byseed[ok,:,i].mean(0);mu=v.mean();sd=v.std(ddof=1);margin=t.ppf(.975,2)*sd/math.sqrt(3)
            r.update({f'seed_{s}':c for s,c in zip(SEEDS,v,strict=True)})
            r.update(delta=mu,sd=sd,lo95=mu-margin,hi95=mu+margin,scene_delta=np.nanmean(scene[:,i]),p_two_sided=p[i],p_holm=q[i])
        yield r
def run(trial=False):
    mark='trial' if trial else seal()
    seeds=[];effects=[];inputs={}
    for ext in ('original','acquisition'):
        triplets=[read_data(ext,s,mark) for s in SEEDS]
        for s in SEEDS:
            d=(TRIAL if trial else RAW)/ext/str(s)
            for f in ['complete.json','facts.npz','images.csv.gz']:inputs[str(d/f)]=sha(d/f)
        u=triplets[0][0]
        assert all(obs.equals(u) for obs,a in triplets)
        x=np.stack([a for obs,a in triplets],axis=1)
        for scope,take in partitions(u,ext=='acquisition'):
            if scope in ('source_val','CFD'):continue
            group=u.group[take];w=x[take.to_numpy()];assert len(w)
            for i,s in enumerate(SEEDS):seeds.extend(summarize(scope,s,group,w[:,i]))
            effects.extend(estimate(scope,group,w))
    records=pd.DataFrame(seeds);contrasts=pd.DataFrame(effects)
    summary=intervals(records,['scope','cap','method'])
    assert len(contrasts)==3120 and len(records)==1638 and len(summary)==546
    directions=[]
    for key in ['veto_crackpath','union','independent']:
        v=contrasts[(contrasts.scope=='ALL')&(contrasts.method=='crackpath')&(contrasts.control==key)&(contrasts.cap==2)].set_index('metric')
        d=v.delta.to_dict()
        good=all(np.isfinite(d[k]) for k in ['iou','utility','connected','false_link'])
        passes=good and d['iou']>0 and d['utility']>0 and d['connected']>=0 and d['false_link']<=0 and (key!='veto_crackpath' or d['retained']>0)
        directions.append(dict(scope='ALL',cap=2,method='crackpath',control=key,**d,defined=int(good),passes=int(passes)))
    store=TRIAL/'tables' if trial else TABLE;store.mkdir(exist_ok=True,parents=True)
    out={}
    for k,x in dict(seeds=records,summary=summary,effects=contrasts,directions=pd.DataFrame(directions)).items():
        p=store/('allowance_'+k+'.csv');x.to_csv(p,index=False,float_format='%.12g')
        out[str(p)]=sha(p)
    if not trial:
        write_json(AUD/'analysis.json',dict(seal=mark,files=inputs,tables=out))
        print(pd.DataFrame(directions).to_string(index=False))
    print('allowance tables',len(seeds),len(summary),len(effects))
if __name__=='__main__':run('--trial' in sys.argv)
