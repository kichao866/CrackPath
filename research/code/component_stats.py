"""Merge all-pixel incidence counts back onto the exact image/seed pairs."""
from common import *
from journal_lock import PLAN,MAIN,RAW,sha,lock_program
from component_audit import SUPPORT,CFG,AUDIT
from analysis_tables import scopes,write,intervals,pair_frame,formal_pvalues
import pandas as pd,sys
BASES=['gt','pred','gt_holes','pred_holes']
MEAS=['edges','matched','missed','extra','split_components','merged','split_excess','merge_excess']
METRICS=['component_error','hole_error','missed','extra','split_components','merged','association_error']
OTHER=['unmatched_gt','unmatched_pred','split_any','merge_any','split_or_merge','count_agrees_bad_match','one_minus_match_F1']
def gather(arm):
    sig=lock_program('topology')
    root=MAIN if arm=='main' else RAW
    parts=[]
    for s in SEEDS:
        name='component_'+arm+'_'+str(s)
        meta=read_json(AUDIT/(name+'.json'))
        path=AUDIT/(name+'.csv.gz')
        assert meta['program']==sig and sha(path)==meta['sha256']
        for f,h in meta['files'].items():assert sha(f)==h
        frame=pd.read_csv(path)
        idx=['id','ds','group','split','method']
        d=pd.read_csv(root/str(s)/'images.csv.gz',usecols=idx+['area','tp','fp'])
        d=d[d.split.isin(['test','external'])&d.method.isin(meta['methods'])]
        assert len(frame)==meta['rows']==len(d)==5801*len(meta['methods'])
        assert (frame.seed==s).all()
        merged=frame.merge(d,on=idx,validate='one_to_one',suffixes=('','_ref'))
        assert len(frame)==len(merged)
        assert (merged.tp==merged.tp_ref).all() and (merged.area==merged.area_ref).all()
        assert (merged.pred_area==merged.fp+merged.tp).all()
        assert (merged.groupby('id')[['gt','gt_holes','area']].nunique()==1).all().all()
        parts.append(frame)
    return pd.concat(parts,ignore_index=True)
def rates(t):
    z={}
    for a,b in [('split_components','gt'),('missed','gt'),('merged','pred'),('extra','pred'),('matched','gt'),('matched','pred')]:
        z['pooled_'+a+'_per_'+b]=t[a].sum()/t[b].sum() if t[b].sum() else np.nan
    return z
def prepare(raw,t):
    v=raw[['id','seed','ds','split','group','method']+BASES].copy()
    for k in MEAS:v[k]=raw[('split' if k=='split_components' else k)+'_'+str(t)]
    v['component_error']=(v['gt']-v['pred']).abs()
    v['hole_error']=(v.gt_holes-v.pred_holes).abs()
    v['unmatched_gt']=v['gt']-v.matched
    v['unmatched_pred']=v['pred']-v.matched
    v['association_error']=v.unmatched_gt+v.unmatched_pred
    v['one_minus_match_F1']=(v.association_error/(v['gt']+v.pred)).fillna(0.)
    v['count_agrees_bad_match']=((v.component_error==0)&(v.association_error>0)).astype(int)
    v['split_any']=(v['split_components']>0).astype(int)
    v['merge_any']=(v.merged>0).astype(int)
    v['split_or_merge']=((v.merge_any+v.split_any)>0).astype(int)
    assert (v['missed']<=v.unmatched_gt).all() and (v.extra<=v.unmatched_pred).all()
    assert (v['association_error']>=v.component_error).all()
    assert (v.one_minus_match_F1.between(0,1)).all()
    return v
def analyse(arm):
    raw=gather(arm)
    if arm=='joint':raw=pd.concat([raw,gather('main').query('method in ["bicubic","crackpath"]')],ignore_index=True)
    rows=[];tests=[]
    for t in SUPPORT:
        part=prepare(raw,t)
        experiment='components_'+arm+'_support'+str(t)
        for scope,q in scopes(part):
            for (s,method),r in q.groupby(['seed','method']):
                cols=list(dict.fromkeys(BASES+MEAS+METRICS+OTHER))
                vals=r[cols].mean().to_dict()
                vals['merge_on_multi_gt']=r.loc[r['gt']>=2,'merge_any'].mean()
                vals['split_on_gt']=r.loc[r['gt']>0,'split_any'].mean()
                vals['extra_on_empty']=r.loc[r['gt']==0,'extra'].mean()
                rows.append(dict(seed=s,scope=scope,experiment=experiment,method=method,support=t,n_images=len(r),n_groups=r.group.nunique(),**vals,**rates(r)))
        comparisons=({'crackpath':CFG['methods']} if arm=='main' else {
            'sr_joint':['sr_fixed','crackpath','bicubic'],
            'transfer_joint':['transfer_fixed','crackpath','union_joint','sr_joint'],
            'transfer_fixed':['union_fixed','sr_fixed']})
        for a,bs in comparisons.items():tests.extend(pair_frame(part,a,bs,experiment,METRICS))
    tab=pd.DataFrame(rows);key='component_'+arm
    write(tab,key+'_seeds');write(intervals(tab,['scope','experiment','method','support']),key+'_summary')
    pairs=formal_pvalues(tests)
    write(pairs,'paired_'+key)
    assert tab.seed.nunique()==3 and tab.groupby(['scope','method','support']).size().eq(3).all()
    print(key,len(tab),len(pairs),flush=True)
    print(tab.query("scope=='ALL' and support==1").groupby('method')[METRICS].mean().round(4).to_string())
if __name__=='__main__':analyse(sys.argv[1])
