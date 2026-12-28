"""Quantify conditional execution, score drift and mask instability relative to the cached experiment.
All comparisons are paired within the same seed, quota and dataset. Records refer to the main six sets only.
"""
from common import *
import pandas as pd
from budgets import main_folder,selected_ranks,QUOTAS
from predictions import Reader
from analysis_tables import write,summarise,intervals,scopes,aggregate,pair_frame,formal_pvalues,KEYS
DEST=Path('results/online')
def flags_for(q):return f'flags{q}'
def live(q):return f'live{q}'
def decisions(seed,bs):
    qdir=DEST/str(bs)/str(seed);target=main_folder(seed)
    om=read_json(qdir/'complete.json')
    assert om['images']==4502 and om['batch']==bs and not om['trial']
    t=pd.read_csv(qdir/'decisions.csv.gz')
    assert len(t)==t.id.nunique()==4502
    df=pd.read_csv(target/'decisions.csv.gz')
    df=df[df.id.isin(t.id)].sort_values('id').reset_index(drop=True)
    ranks=selected_ranks(df,['budget'])
    df['rank']=ranks.budget;df['size']=ranks.domain_n
    assert len(df)==4502
    df=df.set_index('id').loc[t.id].reset_index()
    assert (t.ds==df.ds).all()
    frame=pd.read_csv(qdir/'cohorts.csv')
    assert len(frame)==30 and frame.groupby('ds').budget.nunique().eq(5).all()
    assert (frame.tiles==frame.ds.map(t.groupby('ds').size())).all()
    assert (frame.observed_sr_images==frame.restored_tiles).all()
    assert (frame.observed_calls==(frame.restored_tiles+bs-1)//bs).all()
    assert (frame.restored_tiles==(frame.tiles*frame.budget+50)//100).all()
    assert frame[frame.budget==0].graph_ms.eq(0).all() and frame[frame.budget==0].sr_and_segment_ms.eq(0).all()
    assert not frame.duplicated(['budget','ds']).any()
    for q in QUOTAS:
        n=(df['size']*q+50)//100;df[f'saved{q}']=(df['rank']<=n).astype(int)
        t[f'saved{q}']=df[f'saved{q}']
        assert (t[f'restored{q}'].groupby(t.ds).sum()==t[f'saved{q}'].groupby(t.ds).sum()).all()
        assert (t[flags_for(q)]>=0).all() and (t[flags_for(q)]<1<<14).all()
        assert (t.loc[t[f'restored{q}']==0,flags_for(q)]==0).all()
    tmp=[]
    with Reader(qdir) as active,Reader(target) as original:
        for i,r in enumerate(t.itertuples(index=False)):
            a=original.read(r.id,'bicubic')
            b=original.read(r.id,'crackpath')
            pre=active.read(r.id,live(0))
            for q in QUOTAS:
                on=getattr(r,'restored'+str(q));orig=getattr(r,'saved'+str(q))
                y=active.read(r.id,live(q))
                if not on:assert np.array_equal(y,pre)
                mask=b if orig else a
                diff=int((y!=mask).sum())
                tmp.append(dict(seed=seed,batch=bs,id=r.id,ds=r.ds,group=df.group[i],split=df.split[i],budget=q,online=on,cached=orig,
                      same_allocation=int(on==orig),both_selected=int(on and orig),
                      flags_match=int(getattr(r,flags_for(q))==df.bits_crackpath[i]) if on and orig else np.nan,
                      different_pixels=diff,pixel_disagreement=diff/y.size,identical_mask=int(diff==0)))
    frame['ms_per_image']=frame.wall_ms/frame.tiles
    frame['fps_incl_cut']=1000/frame.ms_per_image
    return pd.DataFrame(tmp),frame
def analyse():
    outputs=[];summary=[];pairs=[];settings=[];ci=[]
    for bs in [4,8]:
        print('auditing online',bs,flush=True)
        contrast={q:[] for q in QUOTAS}
        for s in SEEDS:
            df,wall=decisions(s,bs);settings.append(wall)
            df.to_csv(DEST/str(bs)/str(s)/'agreement.csv.gz',index=False,float_format='%.10g')
            x=pd.read_csv(DEST/str(bs)/str(s)/'images.csv.gz')
            cache=pd.read_csv(main_folder(s)/'images.csv.gz')
            ref={m:cache[cache.method==m].set_index('id') for m in ['bicubic','crackpath']}
            for q in QUOTAS:
                u=df[df.budget==q].copy()
                for scope,k in scopes(u):
                    sel=k.both_selected.eq(1)
                    summary.append(dict(seed=s,batch=bs,budget=q,scope=scope,images=len(k),restored=int(k.online.sum()),
                        changed_allocations=int((k.same_allocation==0).sum()),same_allocation=k.same_allocation.mean(),
                        flags_match_if_both=k.flags_match.mean(),identical_mask=k.identical_mask.mean(),
                        mean_pixel_disagreement=k.pixel_disagreement.mean(),p99_pixel_disagreement=k.pixel_disagreement.quantile(.99),
                        mean_pixel_disagreement_selected=k[sel].pixel_disagreement.mean(),max_pixel_disagreement=k.pixel_disagreement.max()))
                a=x[x.method==live(q)].copy();a['method']='online'
                b=pd.concat([ref[m].loc[u[u.cached==i].id.tolist()] for i,m in enumerate(['bicubic','crackpath'])]).reset_index()
                b['method']='cached'
                assert set(a.id)==set(b.id) and len(b)==len(a)==4502
                combined=pd.concat([a,b],ignore_index=True)
                combined['seed']=s
                for scope,k in scopes(combined):
                    for m,c in k.groupby('method'):
                        outputs.append(dict(experiment=f'online_bs{bs}',seed=s,scope=scope,method=m,budget=q,stratum='all',level='all',**aggregate(c)))
                contrast[q].append(combined[['id','group','seed','ds','split','method',*KEYS]])
            print('checked',s,bs,flush=True)
        for q,fs in contrast.items():
            pairs.extend(pair_frame(pd.concat(fs,ignore_index=True),'online',['cached'],f'online_bs{bs}_q{q}'))
    allframes,v=summarise(outputs,'online')
    q=pd.DataFrame(summary);write(q,'online_agreement_seeds')
    write(intervals(q,['scope','batch','budget']),'online_agreement_summary')
    write(formal_pvalues(pairs),'paired_online')
    write(pd.concat(settings,ignore_index=True),'online_wall')
    print(q[q.scope=='ALL'].groupby(['batch','budget'])[['same_allocation','flags_match_if_both','identical_mask','mean_pixel_disagreement']].mean().to_string())
if __name__=='__main__':analyse()
