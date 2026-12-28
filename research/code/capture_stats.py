"""Keep real acquisition cohorts separate. Frame counts never stand for independent field sites."""
from common import *
from capture_lock import CFG,INDEX,seal,AUD
from journal_lock import sha
from capture_large import TARGETS
from analysis_tables import aggregate,compare,write,intervals,formal_pvalues
import pandas as pd,sys
from predictions import Reader
import cv2
cv2.setNumThreads(0)
STEPS=['acquisition','capture_full']
PLAN={'acquisition':CFG['standard']['methods'],'capture_full':TARGETS}
METRICS=['iou','connected','false_link','new_break','utility','cldice','fp','fn']
CATS={'gopro':'ground_GoPro','iphone':'ground_iPhone','osmo':'ground_Osmo','uav_mixed':'UAV_mixed'}
for k,v in [('low','3_10m'),('mid','15_30m'),('high','35_100m')]:CATS['uav_'+k+'_altitude']='UAV_'+v
def bucket(r):
    a=r['acquisition']
    return CATS[a['source_family'] if a['source_family'] in CATS else a['analysis_category']]
def subsets(items,stage):
    scope='LSU_test' if stage=='acquisition' else 'LSU_whole'
    if stage=='acquisition':
        for orig in ['validation','train']:
            yield 'cohort','Concrete400_'+orig,[r for r in items if r['ds']=='Concrete400' and r['original_split']==orig]
    outdoor=[r for r in items if r['ds']=='LSU']
    yield 'cohort',scope,outdoor
    for cat in sorted({bucket(r) for r in outdoor}):
        yield 'platform',cat,[r for r in outdoor if bucket(r)==cat]
    for group in sorted({r['source_group'] for r in outdoor}):
        yield 'block',group,[r for r in outdoor if r['source_group']==group]
def validate(stage,rows,mark):
    out=[];dec=[];meta={}
    ids={r['id'] for r in rows}
    root=Path('results')/stage
    for seed in SEEDS:
        path=root/str(seed)
        cfg=read_json(path/'complete.json')
        assert cfg['seal']==mark and not cfg['trial'] and cfg['methods']==PLAN[stage]
        t=pd.read_csv(path/'images.csv.gz')
        assert len(t)==cfg['image_method_rows']==len(ids)*len(PLAN[stage]) and set(t.id)==ids
        assert not t.duplicated(['method','id']).any() and (t.groupby('id').size()==len(PLAN[stage])).all()
        assert (t['group']==t.id.map({r['id']:r['group'] for r in rows})).all()
        assert t.groupby('id')[['area','positive_paths','negative_paths','endpoints']].nunique().eq(1).all().all()
        if stage=='capture_full':
            for q in ['height','width']:
                assert (t[q+'_px']==t.id.map({r['id']:r[q] for r in rows})).all()
            assert (t.area==t.id.map({r['id']:r['crack_pixels'] for r in rows})).all()
        else:assert (t.width_px==512).all() and (t.height_px==512).all()
        d=pd.read_csv(path/'decisions.csv.gz')
        assert d.id.is_unique and set(d.id)==ids
        meta[seed]=cfg
        t['seed']=seed;out.append(t)
        d['seed']=seed;dec.append(d)
    return pd.concat(out,ignore_index=True),pd.concat(dec,ignore_index=True),meta
def lift(rows,dec,meta):
    seen=0;nall=0;nhalf=0;nmask=0
    for s in SEEDS:
        whole=Path('results/capture_full')/str(s)
        small=Path('results/acquisition')/str(s)
        tiles=pd.read_csv(whole/'tiles.csv.gz')
        assert len(tiles)==meta[s]['tiles']==meta[s]['sr_processed']
        assert tiles.bits.between(0,2**14-1).all()
        data=dec[dec.seed==s].set_index('id')
        assert len(data)==len(rows)==tiles.id.nunique()
        groups={uid:part for uid,part in tiles.groupby('id')}
        with Reader(whole) as large,Reader(small) as standard:
            for r in rows:
                uid=r['id'];q=groups[uid];h,w=r['height'],r['width']
                x=data.loc[uid]
                assert (x.h,x.w)==(h,w) and len(q)==x.tiles
                assert list(q.tile)==list(range(len(q)))
                assert int(q.selected50.sum())==x.restored50==(len(q)+1)//2
                pick=np.argsort(-q.priority.to_numpy(),kind='stable')[:(len(q)+1)//2]
                np.testing.assert_array_equal(np.sort(pick),np.flatnonzero(q.selected50))
                assert q.y.between(0,h//4-128).all() and q.x.between(0,w//4-128).all()
                for name in ['bicubic','union','crackpath']:
                    z=cv2.resize(standard.read(uid,name),(w,h),interpolation=cv2.INTER_NEAREST)
                    assert np.array_equal(z,large.read(uid,'standard_'+name))
                    nmask+=1
                seen+=1;nall+=len(q);nhalf+=int(x.restored50)
    return dict(whole_seed_frames=seen,tiles=nall,selected_50=nhalf,replayed_projection=nmask)
def extended(g):
    t=aggregate(g)
    pos=g.area>0;neg=~pos
    t.update(empty=int(neg.sum()),missed_images=int((pos&(g.tp==0)).sum()),
        missed_given_positive=(g.loc[pos,'tp']==0).mean(),blank_predicted_positive=(g.loc[neg,'fp']>0).mean(),
        pooled_pixels=(g.width_px*g.height_px).sum(),annotated_pixels=g.area.sum(),pooled_gt_share=g.area.sum()/(g.width_px*g.height_px).sum(),
        route_opportunities=g.positive_paths.sum(),negative_opportunities=g.negative_paths.sum())
    return t
def decision(t):
    out=[]
    for label in CFG['primary_checks']:
        d=t[t.scope==label].set_index(['method','seed'])
        for a,bs in CFG['contrasts'].items():
            for b in bs:
                keys=['micro_iou','connected','false_link']
                x=d.loc[a].loc[list(SEEDS),keys];y=d.loc[b].loc[list(SEEDS),keys]
                assert len(x)==len(y)==3
                z=x-y;u=dict(scope=label,A=a,B=b)
                for k in keys:
                    v=z[k]
                    for s in SEEDS:u[k+'_s'+str(s)]=v.loc[s]
                    u['delta_'+k]=v.mean() if v.notna().all() else np.nan
                ok=bool(z.notna().all(axis=None))
                status=('pass' if u['delta_micro_iou']>0 and u['delta_connected']>=0 and u['delta_false_link']<=0 else 'fail') if ok else 'undefined'
                out.append(dict(**u,estimable=int(ok),direction=status))
    assert len(out)==6
    return pd.DataFrame(out)
def run():
    mark=seal();kept=read_json(INDEX)
    summaries=[];pairs=[];modes=[];meta={};projection={}
    for stage in STEPS:
        sample=[r for r in kept if stage=='acquisition' or r['ds']=='LSU']
        x,d,details=validate(stage,sample,mark)
        if stage=='capture_full':projection=lift(sample,d,details)
        n=0
        for scale,scope,sub in subsets(sample,stage):
            assert sub
            u=x[x.id.isin({r['id'] for r in sub})]
            assert len(u)==len(sub)*3*len(PLAN[stage])
            for (method,s),g in u.groupby(['method','seed']):
                summaries.append(dict(experiment=stage,level=scale,scope=scope,method=method,seed=s,**extended(g)))
            n+=1
            if scale!='cohort':continue
            for family,contrasts in [('directional_comparators',CFG['contrasts']),('secondary',CFG['standard' if stage=='acquisition' else 'entire']['secondary'])]:
                for a,bs in contrasts.items():
                    for b in bs:pairs.extend(compare(u,a,b,stage+'_'+family,scope,METRICS))
        meta[stage]=dict(images=len(sample),methods=PLAN[stage],scopes=n,raw_rows=len(x),input_sha={str(s):sha(Path('results')/stage/str(s)/'complete.json') for s in SEEDS})
        print(stage,len(x),n,flush=True)
    tab=pd.DataFrame(summaries)
    assert not tab.duplicated(['experiment','scope','method','level','seed']).any()
    write(tab,'capture_seeds');write(intervals(tab,['experiment','level','scope','method']),'capture_summary')
    dir_table=decision(tab);write(dir_table,'capture_directions')
    paired=formal_pvalues(pairs);write(paired,'paired_capture')
    print(dir_table[['scope','A','B','delta_micro_iou','delta_connected','delta_false_link','direction']].to_string(index=False))
    print(tab[(tab.level=='cohort')&tab.method.isin(['bicubic','union','crackpath','sr_joint','sr_fixed','geo','direct512','standard_crackpath'])].groupby(['scope','method'])[['micro_iou','iou','connected','false_link']].mean().round(5).to_string())
    write_json(AUD/'capture_audit.json',dict(seal=mark,stages=meta,whole_checks=projection,seed_rows=len(tab),comparisons=len(paired),
        reserved_checks=len(dir_table),directions=dir_table.direction.value_counts().to_dict(),
        tables={k:sha('results/stats/'+k+'.csv') for k in ['capture_seeds','capture_summary','capture_directions','paired_capture']}))
if __name__=='__main__':run()
