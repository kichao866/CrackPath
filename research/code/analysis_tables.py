"""Three-seed descriptive statistics, GT-stratified slices and paired parent-level tests."""
from common import *
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests
from budgets import *
from metrics import METRICS
import warnings
from functools import reduce
TABLE=Path('results/stats')
NAMES=METRICS+['new_break','recovered','new_false','false_removed']
KEYS=['iou','dice','cldice','apls','connected','new_break','false_link','utility']
GROUP=['experiment','scope','method','budget','stratum','level']
def write(t,name):
    TABLE.mkdir(parents=True,exist_ok=True)
    t.to_csv(TABLE/(name+'.csv'),index=False,float_format='%.10g')
def ratio(x,y):
    return float(x)/y if y>0 else np.nan
def aggregate(g):
    values=g[NAMES].mean(numeric_only=False).to_dict()
    aux=g[['tp','fp','fn','tn','p00','p01','p10','p11','n00','n01','n10','n11']].sum().to_dict()
    tp,fp,fn,tn=[aux[k] for k in ('tp','fp','fn','tn')]
    values.update(n_images=len(g),n_groups=g.group.nunique(),micro_iou=ratio(tp,tp+fp+fn),micro_dice=ratio(2*tp,2*tp+fp+fn),
                  fpr=ratio(fp,fp+tn),fp_total=fp,fn_total=fn,gt_positive=int((g.area>0).sum()),
                  positive_iou=g.loc[g.area>0,'iou'].mean(),positive_dice=g.loc[g.area>0,'dice'].mean(),
                  micro_connected=ratio(aux['p01']+aux['p11'],sum(aux[k] for k in ['p00','p01','p10','p11'])),
                  micro_false_link=ratio(aux['n01']+aux['n11'],sum(aux[k] for k in ['n00','n01','n10','n11'])),
                  micro_new_break=ratio(aux['p10'],aux['p10']+aux['p11']),
                  micro_recovery=ratio(aux['p01'],aux['p00']+aux['p01']),
                  n_route_images=g.connected.notna().sum(),n_negative_route_images=g.false_link.notna().sum(),
                  restored_fraction=g.restored.mean() if 'restored' in g else np.nan)
    values.update({k:aux[k] for k in aux if k[0] in 'pn' and len(k)==3})
    return values
def scopes(x):
    for name,g in x.groupby('ds',sort=False):yield name,g
    # Keep the extra public UAV collection separate from every aggregate endpoint.
    core=x[~x.ds.isin(SUPPLEMENTAL)]
    for group,split in [('ID','test'),('OOD','external')]:
        g=core[core.split==split]
        if len(g) and g.ds.nunique()>1:yield group,g
    if core.ds.nunique()>1:yield 'ALL',core
def reduce_frame(x,seed,exp,budget=100,stratum='all',level='all'):
    for scope,t in scopes(x):
        for m,g in t.groupby('method',sort=False):
            vals=aggregate(g)
            if exp=='segmentation':
                for k in ['new_break','recovered','new_false','false_removed','micro_new_break','micro_recovery','p00','p01','p10','p11','n00','n01','n10','n11']:vals[k]=np.nan
            yield dict(seed=seed,experiment=exp,scope=scope,method=m,budget=budget,stratum=stratum,level=str(level),**vals)
def intervals(data,groups=GROUP):
    # Student t selection over independent starts, no seed-by-image pseudo-replication.
    count=data.groupby(groups,dropna=False).seed.nunique()
    assert count.max()<=3
    cols=[k for k in data.select_dtypes(include='number').columns if k not in groups+['seed']]
    sub=data.groupby(groups,dropna=False)[cols]
    mean=sub.mean();sd=sub.std(ddof=1);n=sub.count()
    t=pd.DataFrame(stats.t.ppf(.975,np.where(n>1,n-1,np.nan)),index=n.index,columns=n.columns)
    margin=t*sd/np.sqrt(n.where(n>0))
    frames=[count.rename('seed_count'),mean.add_suffix('_mean'),sd.add_suffix('_sd'),(mean-margin).add_suffix('_lo95'),(mean+margin).add_suffix('_hi95'),n.add_suffix('_n')]
    return pd.concat(frames,axis=1).reset_index()
def strata(x):
    width=np.select([x.area==0,x.crack_width<=3,x.crack_width<=10],['empty','thin_le3','medium_3_10'],'wide_gt10')
    length=np.select([x.area==0,x.length<=250,x.length<=650],['empty','short_le250','medium_250_650'],'long_gt650')
    gaps=np.select([x.area==0,x.base_gap_count==0,x.base_gap_count<=2],['empty','zero','1_2'],'3_plus')
    clutter=np.select([x.bg_edge_density<=.03,x.bg_edge_density<=.12],['low_le03','mid_03_12'],'high_gt12')
    for name,levels in [('width',width),('length',length),('gaps',gaps),('background',clutter)]:
        for level in np.unique(levels):yield name,level,x[levels==level]
def compare(x,a,b,experiment,scope,metrics=KEYS):
    """Pair at image and seed, average starts then group by original image. Ties retained."""
    y=x[x.method.isin([a,b])]
    index=['id','group','seed']
    ya=y[y.method==a].set_index(index);yb=y[y.method==b].set_index(index)
    assert ya.index.is_unique and yb.index.is_unique
    if len(ya)==0 or len(yb)==0:return
    q=ya[metrics]-yb[metrics]
    for key in metrics:
        d=q[key].dropna()
        if len(d)<3:continue
        ds=d.groupby(level='seed').mean()
        by_image=d.groupby(level=['group','id']).agg(['count','mean'])
        groups=by_image[by_image['count']==3]['mean'].groupby(level='group').mean()
        if len(groups)<2 or len(ds)<3:continue
        if (groups.abs()<1.e-12).all():p=1.
        else:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                p=stats.wilcoxon(groups.to_numpy(),zero_method='pratt',alternative='two-sided',method='asymptotic').pvalue
        sd=ds.std(ddof=1)
        dmean=ds.mean();half=stats.t.ppf(.975,2)*sd/np.sqrt(3)
        seed_p=2*stats.t.sf(abs(dmean)/sd*np.sqrt(3),2) if sd>1e-12 else (1. if abs(dmean)<1e-12 else np.nan)
        yield dict(experiment=experiment,scope=scope,metric=key,A=a,B=b,n_original_groups=len(groups),n_complete_images=int((by_image['count']==3).sum()),
                   delta_A_minus_B=dmean,delta_lo95=dmean-half,delta_hi95=dmean+half,p_paired_seed_t=seed_p,
                   p_paired_group_wilcoxon=p,group_mean_delta=groups.mean(),nonzero_groups=int((groups!=0).sum()))
def pair_frame(x,a,others,exp,metrics=KEYS):
    for scope,g in scopes(x):
        for b in others:
            if a!=b:yield from compare(g,a,b,exp,scope,metrics)
def formal_pvalues(rows):
    p=pd.DataFrame(rows);p['p_holm']=np.nan
    for _,g in p.dropna(subset=['p_paired_group_wilcoxon']).groupby(['experiment','scope']):
        p.loc[g.index,'p_holm']=multipletests(g.p_paired_group_wilcoxon.to_numpy(),method='holm')[1]
    return p
def load(folder):
    dfs=[]
    for seed in SEEDS:
        path=Path(folder)/str(seed)
        assert (path/'complete.json').exists(),path
        df=pd.read_csv(path/'images.csv.gz')
        assert len(df)==read_json(path/'complete.json')['image_method_rows']
        df=df[df.split.isin(['test','external'])].copy();df['seed']=seed
        assert not df.duplicated(['id','method']).any(),path
        dfs.append(df)
    return pd.concat(dfs,ignore_index=True)
def summarise(frames,name):
    s=pd.DataFrame(frames)
    assert len(s)>0
    write(s,name+'_seeds')
    v=intervals(s);write(v,name+'_summary')
    return s,v

def from_df(x,exp,budget=100):
    for seed,g in x.groupby('seed'):yield from reduce_frame(g,seed,exp,budget)
def main_analysis():
    frames=[];pairs=[]
    x=load(Path('results/main')/MAIN)
    frames.extend(from_df(x,'repair'))
    pairs.extend(pair_frame(x,'crackpath',x.method.unique(),'repair'))
    for seed,g in x[x.method.isin(['crackpath','real','bicubic','learned_fusion','pair'])].groupby('seed'):
        for col,key,t in strata(g):
            frames.extend(reduce_frame(t,seed,'strata',100,col,key))
    for condition in sorted(Path('results/transfer').glob('*')):
        if condition.is_dir() and all((condition/str(seed)/'complete.json').exists() for seed in SEEDS):
            df=load(condition);exp='transfer_'+condition.name
            frames.extend(from_df(df,exp))
            pairs.extend(pair_frame(df,'crackpath',['bicubic'],exp))
    summarise(frames,'graph')
    write(formal_pvalues(pairs),'paired_graph')
def segmentation_analysis():
    ref=load(Path('results/main')/MAIN)
    common=ref[ref.method.isin(['crackpath'])]
    frames=[];pairs=[]
    for d in sorted(Path('results/segmentation').glob('*')):
        if not all((d/str(seed)/'complete.json').exists() for seed in SEEDS):continue
        data=load(d)
        frames.extend(from_df(data,'segmentation'))
        pairs.extend(pair_frame(pd.concat([common,data],ignore_index=True),'crackpath',[d.name],'segmentation',[k for k in KEYS if k!='new_break']))
    summarise(frames,'segmentation')
    write(formal_pvalues(pairs),'paired_segmentation')
def budget_analysis():
    frames=[];pairs=[]
    sub=['method','id','group','seed','ds','split']+KEYS
    temp={}
    for seed in SEEDS:
        for x in assemble(seed,True):
            exp=x.experiment.iloc[0];q=int(x.budget.iloc[0])
            frames.extend(reduce_frame(x,seed,exp,q))
            if q in (25,50,75):temp.setdefault((exp,q),[]).append(x[sub])
    for (exp,q),arr in temp.items():
        df=pd.concat(arr,ignore_index=True)
        m='budget' if exp=='policies' else 'S1G1D1'
        pairs.extend(pair_frame(df,m,df.method.unique(),exp+str(q)))
    s,v=summarise(frames,'budget');write(formal_pvalues(pairs),'paired_budget')
    if all((Path('results/efficiency')/str(seed)/'measured_budgets.csv').exists() for seed in SEEDS):
        t=measure();write(t,'timing_seeds')
        write(intervals(t,['bs','selector','budget']),'timing_summary')
        equal=equal_time(s,t)
        write(equal,'matched_ms_seeds');write(intervals(equal,['scope','method']),'matched_ms_summary')
def matched_fp():
    """Validation-calibrated cut, plus diagnostic linear interpolation on each empirical ROC at fixed FP.
    These are distinct from the fixed operating-point scores in graph/segmentation tables.
    """
    results=[]
    roots=[Path('results/main')/MAIN]+[p for p in Path('results/segmentation').glob('*') if all((p/str(s)/'hist.npz').exists() for s in SEEDS)]
    for seed in SEEDS:
        hist={}
        for path in roots:
            with np.load(path/str(seed)/'hist.npz') as b:
                for (ds,split,name),cnt in zip(b['keys'],b['counts']):
                    hist[ds,split,name]=cnt
        swin=Path('results/transfer/segformer_x4_plain_swin')/str(seed)/'hist.npz'
        if swin.exists():
            with np.load(swin) as b:
                for (ds,split,name),cnt in zip(b['keys'],b['counts']):
                    if name=='swinir':hist[ds,split,name]=cnt
        methods=set(k[2] for k in hist)
        thr=read_json(main_folder(seed)/'complete.json')['threshold']
        def rates(a):
            fp,tp=[np.r_[x[::-1].cumsum()[::-1],0] for x in a]
            return fp,tp
        def totals(a,i,j):
            P=a[1].sum();N=a[0].sum()
            return dict(tp=j,fp=i,fpr=ratio(i,N),fn=P-j,iou=ratio(j,P+i),dice=ratio(2*j,P+i+j),precision=ratio(j,i+j),recall=ratio(j,P))
        def table(name,domains):
            return sum(v for (ds,split,m),v in hist.items() if m==name and (ds,split) in domains)
        val=set((d,s) for d,s,m in hist if s=='val')
        base_val=table('bicubic',val)
        goal=rates(base_val)[0][thr]
        for m in sorted(methods):
            a=table(m,val);assert np.array_equal(a.sum(1),base_val.sum(1))
            fp,_=rates(a)
            # Use the deployed reference threshold when there are tied FP counts.
            ids=np.flatnonzero(np.abs(fp-goal)==np.min(np.abs(fp-goal)))
            calibrated=int(ids[np.argmin(np.abs(ids-thr))])
            test=sorted(set((d,s) for d,s,n in hist if s in ('test','external') and n==m))
            lookup={d:[(d,s)] for d,s in test}
            core=[(d,s) for d,s in test if d not in SUPPLEMENTAL]
            lookup.update({'ID':[(d,s) for d,s in core if s=='test'],'OOD':[(d,s) for d,s in core if s=='external'],'ALL':core})
            for scope,ds in lookup.items():
                v=table(m,ds);ref=table('bicubic',ds)
                assert np.array_equal(v.sum(1),ref.sum(1))
                target=int(rates(ref)[0][thr])
                fp,tp=rates(v)
                common=dict(scope=scope,method=m,seed=seed,target_fp=target,source_target_fp=int(goal))
                results.append(dict(**common,mode='source_calibrated',threshold=calibrated,**totals(v,fp[calibrated],tp[calibrated])))
                # At an FP tie choose the largest available TP, and interpolate between adjacent counts.
                vals,idx=np.unique(fp,return_index=True)
                tpi=np.interp(target,vals,tp[idx])
                left=max(0,int(np.searchsorted(vals,target,side='right'))-1)
                right=min(len(vals)-1,int(np.searchsorted(vals,target)))
                alpha=0. if left==right else float((target-vals[left])/(vals[right]-vals[left]))
                assert np.isclose(target,(1-alpha)*vals[left]+alpha*vals[right])
                assert np.isclose(tpi,(1-alpha)*tp[idx[left]]+alpha*tp[idx[right]])
                results.append(dict(**common,mode='empirical_iso_fp',threshold=np.nan,
                                    threshold_low_fp=int(idx[left]),threshold_high_fp=int(idx[right]),mix_high_fp=alpha,
                                    low_fp=int(vals[left]),high_fp=int(vals[right]),**totals(v,target,tpi)))
    out=pd.DataFrame(results);write(out,'matched_fp_seeds');write(intervals(out,['scope','method','mode']),'matched_fp_summary')
def whole_analysis():
    x=load('results/whole')
    summarise(list(from_df(x,'whole')),'whole')
    pairs=list(pair_frame(x,'crackpath100',['bicubic','crackpath50'],'whole'))
    write(formal_pvalues(pairs),'paired_whole')
    data=[]
    for seed in SEEDS:
        a=pd.read_csv(f'results/whole/{seed}/decisions.csv.gz')
        for pct in (50,100):
            times=a[f'{pct}_whole_ms']
            data.append(dict(seed=seed,budget=pct,images=len(a),tiles=a.tiles.sum(),restored=a[f'{pct}_restored_tiles'].sum(),mean_ms=times.mean(),median_ms=times.median(),p90_ms=times.quantile(.90),fps=1000/times.mean()))
    write(pd.DataFrame(data),'whole_timing')
if __name__=='__main__':
    import sys
    jobs=dict(graph=main_analysis,budget=budget_analysis,segmentation=segmentation_analysis,fp=matched_fp,whole=whole_analysis)
    for job in (sys.argv[1:] or list(jobs)):
        print('analysing',job,flush=True);jobs[job]()
