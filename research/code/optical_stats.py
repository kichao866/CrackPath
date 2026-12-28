"""Paired-field summaries. Uncertainty intervals here only quantify start-to-start variation."""
from common import *
from optical_lock import PLAN,RAW,TMP,STORE,GEOM,seal,sha
from optical_eval import NAMES,LABELS,SHIFT,row,data
from analysis_tables import aggregate,intervals,ratio,write
from collections import Counter
import sys,pandas as pd
def strata(d):
    yield 'cohort','all',d
    for name,use in [('tight',d.tight.eq(1)),('positive',(d.both+d.same_only)>0),('blank',(d.both+d.same_only)==0),
       ('positive_both',((d.both+d.coarse_only)>0)&((d.both+d.dense_only)>0))]:
        if use.any():yield 'cohort',name,d.loc[use]
    for k in ('pair','group'):
        for v,sub in d.groupby(k):yield k,v,sub
def counts(tp,fp,fn):
    return dict(tp=int(tp),fp=int(fp),fn=int(fn),micro_iou=ratio(tp,tp+fp+fn),micro_dice=ratio(2*tp,2*tp+fp+fn))
def load(s,folder,mark,tests):
    cfg=read_json(folder/'complete.json')
    assert cfg['seed']==s and cfg['seal']==mark and cfg['windows']==len(tests)
    assert cfg['labels']==LABELS and cfg['methods']==NAMES
    x=pd.read_csv(folder/'images.csv.gz');d=pd.read_csv(folder/'decisions.csv.gz')
    h=pd.read_csv(folder/'shifts.csv.gz')
    ids=[row(t,k)['id'] for t in tests for k in LABELS]
    assert list(d.id)==ids and d.id.is_unique
    assert len(h)==len(d)*len(SHIFT)*(len(NAMES)+1) and set(h.id)==set(ids)
    assert set(h.method)==set(NAMES+['other_label']) and set(zip(h.dx,h.dy))==set(SHIFT)
    assert not h.duplicated(['id','dx','dy','method']).any()
    assert len(x)==cfg['image_method_rows']==len(ids)*len(NAMES) and set(x.id)==set(ids) and set(x.method)==set(NAMES)
    assert not x.duplicated(['id','method']).any()
    assert d.groupby('source')[['lr_sha256','dense_sha256','both','coarse_only','dense_only','bits_crackpath','bits_exchange']].nunique().eq(1).all().all()
    assert set(d.reference)==set(LABELS)
    d['same_only']=np.where(d.reference=='coarser',d.coarse_only,d.dense_only)
    u=d.set_index('id')
    assert x.area.eq(x.id.map(u.both+u.same_only)).all()
    assert x.group.eq(x.id.map(u.group)).all()
    assert (h.tp+h.fn).groupby([h.id,h.dx,h.dy]).nunique().eq(1).all()
    assert (h.tp+h.fp).groupby([h.id,h.method]).nunique().eq(1).all()
    assert (x.tp+x.fp).groupby([x.id.map(u.source),x.method]).nunique().eq(1).all()
    return x,d,h
def run(trial=False):
    mark='trial' if trial else seal()
    tests=data(trial);seeds=SEEDS
    totals=[];shifts=[];paired=[];agreements=[];source={}
    for s in seeds:
        folder=(TMP/'trial' if trial else RAW)/str(s)
        x,d,h=load(s,folder,mark,tests)
        source[str(s)]=sha(folder/'complete.json')
        for k in LABELS:
            for level,key,b in strata(d[d.reference==k]):
                label=dict(reference=k,level=level,scope=key)
                q=x[x.id.isin(b.id)]
                assert len(q)==len(b)*len(NAMES)
                if s==seeds[0]:
                    z=b.both+b.dense_only+b.coarse_only
                    hit=(b.both+b.coarse_only)>0;alt=(b.both+b.dense_only)>0
                    agreements.append(dict(**label,n=len(b),frames=b.pair.nunique(),blocks=b.group.nunique(),
                        both_blank=int((~hit&~alt).sum()),both_positive=int((hit&alt).sum()),coarse_positive_only=int((hit&~alt).sum()),
                        dense_positive_only=int((alt&~hit).sum()),at_least_one=int((hit|alt).sum()),mean_iou_nonempty=(b.both/z.where(z>0)).mean(),
                        **counts(b.both.sum(),b.coarse_only.sum(),b.dense_only.sum())))
                by={}
                for name,part in q.groupby('method'):
                    vals=aggregate(part)
                    vals.update(blank_predicted_positive=(part.loc[part.area==0,'fp']>0).mean(),
                        zero_tp_positive=(part.loc[part.area>0,'tp']==0).mean())
                    by[name]=vals
                    totals.append(dict(**label,method=name,seed=s,**vals))
                for a in ('crackpath','exchange','denser_input','real'):
                    for ref in ('bicubic','union'):
                        metrics=['micro_iou','connected','false_link','iou','cldice','new_break','fp','fn']
                        paired.append(dict(**label,A=a,B=ref,seed=s,**{v:by[a][v]-by[ref][v] for v in metrics}))
                if level=='cohort':
                    p=h[h.id.isin(b.id)]
                    for (m,dx,dy),part in p.groupby(['method','dx','dy']):
                        shifts.append(dict(**label,method=m,dx=dx,dy=dy,seed=s,n_images=len(part),**counts(*part[['tp','fp','fn']].sum())))
    frames=pd.DataFrame(totals);report={}
    def save(v,file):
        if not trial:
            write(v,file)
            report[file]=sha(Path('results/stats')/(file+'.csv'))
        else:
            path=TMP/'trial_stats';path.mkdir(exist_ok=True,parents=True)
            v.to_csv(path/(file+'.csv'),index=False,float_format='%.10g')
    for f,y,g in [('optical',frames,['method']),('optical_delta',pd.DataFrame(paired),['A','B']),
                  ('optical_shift',pd.DataFrame(shifts),['method','dx','dy'])]:
        save(y,f+'_seeds')
        save(intervals(y,['reference','level','scope',*g]),f+'_summary')
    save(pd.DataFrame(agreements),'optical_annotations')
    if not trial:write_json(STORE/'summary.json',dict(seal=mark,windows=len(tests),folders=source,rows=len(frames),tables=report))
    print(pd.DataFrame(agreements).query("scope=='all'").to_string(index=False))
    print(frames[frames.scope.isin(['all','tight'])].groupby(['scope','reference','method'])[
        ['micro_iou','iou','connected','false_link','n_route_images','n_negative_route_images']].mean().to_string())
if __name__=='__main__':run('--trial' in sys.argv)
