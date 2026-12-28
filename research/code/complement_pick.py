"""Development-only ranking of added post-restoration training arms."""
from complement_pairs import *
import pandas as pd
def effects(x,arm):
    assert set(x.split)<=set(['val','dev'])
    vals={m:g.set_index('id').sort_index() for m,g in x.groupby('method')}
    assert not x.duplicated(['method','id']).any()
    sums=[]
    for key in ['union','transferred']:
        a=vals[arm+'_'+key];r=vals['regular_'+key]
        assert a.index.equals(r.index) and (a.area==r.area).all()
        assert (a.false_link.isna()==r.false_link.isna()).all()
        j=float((a.iou-r.iou).mean());u=float((a.utility-r.utility).mean())
        f=float((a.false_link-r.false_link).mean())
        if not np.isfinite(f):f=0.
        fp=float((a.fp.sum()-r.fp.sum())/max(1,r.area.sum()))
        score=.5*(j+u)-.30*max(0.,f)-.25*max(0.,fp)
        assert np.isfinite(score)
        sums.append(dict(method=key,images=len(a),delta_iou=j,delta_U=u,delta_F=f,delta_FP_T=fp,
                         negative_images=int(r.false_link.notna().sum()),score=float(score)))
    return sums
def choose_arm(data):
    assert len(data)==3*2*2*len(ARMS)
    d=data.groupby(['arm','seed','split']).score.mean().unstack()
    t=d.assign(gain=.55*d.val+.45*d.dev).reset_index()
    best=-float('inf');choice=None;rank={}
    for arm in ARMS:
        a=t[t.arm==arm]
        assert set(a.seed)==set(ORDER)
        val=float(a.gain.mean()-.2*a.gain.std(ddof=1))
        rank[arm]=val
        if arm in CFG['selection']['eligible_augmented'] and val>best:
            best=val;choice=arm
    assert rank['regular']==0 and choice!=None
    return t,dict(choice=choice,scores=rank,improved=best>0)
def run():
    lock=initial_lock()
    files=[];records=[]
    for s in ORDER:
        d=root('screen',s)
        assert read_json(d/'complete.json')['seal']==lock
        files.extend(d/k for k in ['complete.json','images.csv.gz','masks.zst'])
        x=pd.read_csv(d/'images.csv.gz')
        assert set(x.id)=={r['id'] for r in available('screen')}
        assert x.id.nunique()==526 and len(x)==526*13
        for part,g in x.groupby('split'):
            for k in ARMS:
                for row in effects(g,k):records.append(dict(seed=s,arm=k,split=part,**row))
    data=pd.DataFrame(records)
    per_seed,answer=choose_arm(data)
    for table,name in [(data,'dev_details.csv'),(per_seed,'dev_scores.csv')]:
        file=CP/name
        if WHICH.exists():
            assert file.read_text()==table.to_csv(index=False)
        else:table.to_csv(file,index=False)
        files.append(file)
    spec=dict(**answer,fit_lock=lock,hashes={str(f):sha(f) for f in files})
    if WHICH.exists():
        saved=read_json(WHICH);saved.pop('locked_utc');assert saved==spec
    else:
        assert not list(CP.glob('graphs/*/*/done.json'))
        write_json(WHICH,dict(locked_utc=now(),**spec))
    print(answer,graph_lock(),flush=True)
def unit():
    d=pd.read_csv('tmp/complement_score/3407/images.csv.gz')
    z=[]
    for k in ARMS:
        for r in effects(d,k):
            assert r['score']==0.
            for s in ORDER:
                for name in ['val','dev']:z.append(dict(seed=s,arm=k,split=name,**r))
    t=pd.DataFrame(z)
    assert choose_arm(t)[1]['choice']=='appearance'
    t.loc[t.arm=='both','score']=1.
    assert choose_arm(t)[1]['choice']=='both'
    t.loc[t.arm=='both','score']=-1.
    t.loc[t.arm=='appearance','score']=-.1
    t.loc[t.arm=='gaps','score']=-.2
    assert choose_arm(t)[1]['choice']=='appearance' and not choose_arm(t)[1]['improved']
    print('development comparison checks passed')
if __name__=='__main__':unit() if '--unit' in sys.argv else run()
