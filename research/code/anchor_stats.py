"""Primary-controlled post-hoc analysis. Hold assignment fixed at each domain's 50% quota."""
from anchor_eval import DEV,TEST,NAMES,ARMS,ORDER,MAIN,main_folder,seal
from common import *
from analysis_tables import KEYS,reduce_frame,formal_pvalues,write,intervals,pair_frame,aggregate,scopes,summarise
from budgets import selected_ranks
from scipy.stats import spearmanr
import pandas as pd,sys
def assigned(root,trial=False):
    records=pd.read_csv(root/'images.csv.gz')
    d=pd.read_csv(root/'decisions.csv.gz').sort_values('id',kind='stable').reset_index(drop=True)
    batches={m:v.set_index('id').loc[d.id].reset_index() for m,v in records.groupby('method',sort=False)}
    assert set(batches)==set(NAMES)
    if not trial:
        old=main_folder(int(root.name)) if root.parent==TEST else Path('results/dev2')/MAIN/root.name
        origin=pd.read_csv(old/'images.csv.gz')
        for name in ['bicubic','crackpath','geometry']:
            ref=origin[origin.method==name].set_index('id').loc[d.id].reset_index()
            cols=[*KEYS,'tp','fp','fn','tn','boundary_f1','covered','longest_gap','length_error']
            pd.testing.assert_frame_equal(ref[cols],batches[name][cols],check_exact=True,check_dtype=False)
        prev=pd.read_csv(old/'decisions.csv.gz').set_index('id').loc[d.id].reset_index()
        np.testing.assert_allclose(prev.budget,d.budget,atol=1e-14,rtol=1e-12)
    ranks=selected_ranks(d,['budget'])
    for q in (50,100):
        use=ranks.budget<=(ranks.domain_n*q+50)//100
        frames=[]
        for m in NAMES:
            # Pure geometry does not consume restoration budget and is included as the unmodified method at 100% only.
            if m=='geometry' and q!=100:continue
            a=batches[m].copy()
            if m not in ('geometry','bicubic'):a.loc[~use]=batches['bicubic'].loc[~use]
            a['source_method']=a.method
            a['restored']=use.astype(int) if m not in ('geometry','bicubic') else 0
            a['method']=m;a['budget']=q
            if m in ARMS:assert (a.groupby('ds').restored.sum()==(a.groupby('ds').size()*q+50)//100).all()
            frames.append(a)
        yield q,pd.concat(frames,ignore_index=True)
def factorial(x):
    keys=['id','group','seed','ds','split']
    p,l,c,b=[x[x.method==m].set_index(keys)[KEYS] for m in ARMS]
    assert p.index.is_unique and p.index.equals(l.index) and p.index.equals(c.index) and p.index.equals(b.index)
    for name,hi,lo in [('local',.5*(l+b),.5*(p+c)),('counts',.5*(b+c),.5*(p+l)),('interaction',b-l,c-p)]:
        yield name,pd.concat([hi.reset_index().assign(method=name+'_high'),lo.reset_index().assign(method=name+'_low')],ignore_index=True)
def node_metrics(s):
    root=TEST/str(s)
    with np.load(root/'predicted.npz') as f:data=dict(f)
    with np.load(Path('results/operations')/str(s)/'candidates.npz') as v:
        assert np.array_equal(data['id'],v['id'])
        n=v['n'].astype(int);e=v['e'].astype(int);assert np.array_equal(n,data['n']) and np.array_equal(e,data['e'])
        size=np.rint(np.expm1(v['x'][...,1])).astype(int)
        ref=v['rewards'][:,:,0].astype(np.float64);p=v['pair'].astype(int)
    n_valid=np.arange(size.shape[1])[None]<n[:,None]
    e_valid=np.arange(p.shape[1])[None]<e[:,None]
    singles=ref[:,1:1+size.shape[1]]-ref[:,:1]
    pairs=np.take_along_axis(ref,1,1+n[:,None]+np.arange(p.shape[1])[None])
    interactions=pairs-ref[:,:1]-np.take_along_axis(singles,p[...,0],1)-np.take_along_axis(singles,p[...,1],1)
    truth=data['truth'][:,2:]/np.maximum(1,size)
    assert np.all((truth>=0)&(truth<=1))
    records=select(['test','external'])
    df=pd.DataFrame([{k:v[k] for k in ['id','ds','split','group']} for v in records])
    assert df.id.tolist()==data['id'].tolist()
    nodes=(data['contact'][...,:2]>0).any(-1)
    edges=(abs(data['effects'][...,12:14])>1.e-4).any(-1)
    for scope,g in scopes(df):
        z=df.index.isin(g.index)[:,None]
        for m in ARMS:
            for tag,valid,targets,est in [('ownership',n_valid,truth,data[m+'_ownership']),
                                    ('nodes',n_valid,singles,data[m+'_node']),
                                    ('pairs',e_valid,interactions,data[m+'_interaction'])]:
                for level,filter in [('all',valid),('anchor_change',valid&(edges if tag=='pairs' else nodes))]:
                    flag=filter&z
                    a=targets[flag];b=est[flag]
                    if not len(a):continue
                    sel=abs(a)>1.e-5
                    yield dict(seed=s,scope=scope,method=m,head=tag,subset=level,count=len(a),mae=np.mean(abs(a-b)),bias=(b-a).mean(),
                               rho=spearmanr(a,b).statistic if np.ptp(a)>0 and np.ptp(b)>0 else np.nan,
                               sign_acc=np.mean(np.sign(a[sel])==np.sign(b[sel])) if sel.any() and tag!='ownership' else np.nan)
def run():
    stamp=seal()
    results=[];dev=[];nodes=[];pooled={};paired=[];effects=[]
    cols=['id','group','ds','split','seed','method']+KEYS
    for s in ORDER:
        for base in [DEV,TEST]:
            dest=base/str(s)
            meta=read_json(dest/'complete.json')
            assert meta['seal']==stamp and not meta['trial']
            allr=[]
            for q,x in assigned(dest):
                x['seed']=s
                if base==DEV:
                    for (part,m),g in x.groupby(['split','method']):dev.append(dict(seed=s,budget=q,split=part,method=m,**aggregate(g)))
                else:
                    results.extend(reduce_frame(x,s,'observed',q))
                    pooled.setdefault(q,[]).append(x[cols])
                allr.append(x[['id','budget','method','source_method','restored','path_key']])
            pd.concat(allr,ignore_index=True).to_csv(dest/'allocation.csv.gz',index=False)
        nodes.extend(node_metrics(s))
    for q,frames in pooled.items():
        x=pd.concat(frames,ignore_index=True)
        exp='observed_q'+str(q)
        for arm in ARMS:
            vs=['bicubic','crackpath']
            if arm=='local_counts':vs+=['plain_counts','local_score','local_single','local_pair']
            paired.extend(pair_frame(x,arm,vs,exp))
        paired.extend(pair_frame(x,'local_then_geometry',['crackpath','local_counts']+(['geometry'] if q==100 else []),exp))
        for name,contrast in factorial(x):
            high=name+'_high';low=name+'_low'
            paired.extend(pair_frame(contrast,high,[low],exp))
            for scope,sub in scopes(contrast):
                for seed,z in sub.groupby('seed'):
                    tmp=z.groupby('method')[KEYS].mean()
                    effects.append(dict(seed=seed,budget=q,scope=scope,effect=name,**(tmp.loc[high]-tmp.loc[low]).to_dict()))
    write(formal_pvalues(paired),'paired_observed')
    for name,values,dimensions in [('observed_effects',effects,['budget','scope','effect']),
                           ('observed_development',dev,['split','method','budget']),
                           ('observed_heads',nodes,['scope','method','head','subset'])]:
        df=pd.DataFrame(values);write(df,name+'_seeds');write(intervals(df,dimensions),name+'_summary')
    _,u=summarise(results,'observed')
    print(u[(u.scope=='ALL')&(u.budget==100)][['method','iou_mean','connected_mean','false_link_mean','utility_mean']].round(6).to_string(index=False))
if __name__=='__main__':
    if '--trial' in sys.argv:
        for q,a in assigned(Path('tmp/anchor_eval/3407'),True):
            print(q,len(a))
            for name,t in factorial(a.assign(seed=3407)):assert len(t)==160
    else:run()
