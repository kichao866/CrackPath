"""Pre-registered estimate of extra positive support selected with source validation and CFD only."""
from support_rules import *
from metrics import reference,transitions
from operations import make_graph
from budgets import MAIN
from paired import directory,cachekey,unpack
from gap_filter import export,estimate
from concurrent.futures import ProcessPoolExecutor
import datetime,pandas as pd,sys
def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def now():return datetime.datetime.now(datetime.UTC).isoformat(timespec='seconds')
def freeze():
    files=['support_plan.json','support_rules.py','support_dev.py','gap_filter.py','operations.py','metrics.py']
    plan=read_json('code/support_plan.json')
    assert plan['grid']==dict(width=list(WIDTHS),minimum_area=list(MIN_AREA),alpha=list(FRACTIONS),plus_unchanged=True)
    cfg=dict(text=plan,base=sha('runs/crackpath2/release.json'),index=sha('data/index/manifest.json'),
             files={k:sha('code/'+k) for k in files})
    path=DIR/'plan.json'
    if path.exists():
        prev=read_json(path);prev.pop('locked_utc');assert prev==cfg
    else:
        assert not any(TEST.glob('*/complete.json')) and not any(VERIFY.glob('*/complete.json'))
        assert not any(DIR.glob('*/development.npz'))
        DIR.mkdir(exist_ok=True,parents=True)
        write_json(path,dict(locked_utc=now(),**cfg))
    return sha(path)
def read_model(seed):
    with np.load(DIR/str(seed)/'trees.npz') as v:return dict(v)
def seed_inputs(seed,split):
    base=directory('segformer',seed)
    thr=read_json(base/'meta.json')['thr']
    if split=='train':
        with np.load(Path('runs/crackpath2')/str(seed)/'full/replay/train.npz') as t:
            mapping={k:(int(act),float(delta)) for k,act,delta in zip(t['id'],t['action'],t['delta'][:,0])}
    else:
        rem=Path('results/dev2')/MAIN/str(seed)
        d=pd.read_csv(rem/'decisions.csv.gz')
        x=pd.read_csv(rem/'images.csv.gz').pivot(index='id',columns='method',values='utility')
        mapping={k:(int(act),float(x.crackpath[k]-x.bicubic[k])) for k,act in zip(d.id,d.bits_crackpath)}
    rows=select('train') if split=='train' else select(['val','dev'])
    assert set(mapping)=={r['id'] for r in rows}
    return [(r,base,thr,*mapping[r['id']]) for r in rows]
def pair(row):
    r,folder,thr,key,expected=row
    assert r['split'] in ['train','val','dev']
    x,y=read_pair(r)
    p,q,f,f1=unpack(folder/cachekey(r))
    lr=degrade(x,r['id'])
    pre,width,area=pre_only(p,f,lr,thr)
    g,o,a,b=make_graph(p,q,f,f1,lr,thr)
    assert key>=0 and key<1<<len(g['nodes'])
    m=apply(a,o,key)
    ref=reference(y)
    old,pa=ref.quick(a);current,pm=ref.quick(m)
    assert abs((current[0]-old[0])-expected)<5.e-7,(r['id'],current[0]-old[0],expected)
    return pre,width,area,thr,p,q,m,ref,np.array(old),pa,np.array(current),pm
def dev_one(row):
    pre,w,a,t,p,q,m,ref,old,pa,cp,pm=pair(row)
    defs=[cp]
    for alpha in FRACTIONS:
        nextmask=m|extension(p,q,t,alpha)
        they=ref.quick(nextmask)[0]
        defs.append(they)
    return np.stack(defs),[w,a],pre
def make_development(s,trial=False):
    where=DIR/str(s)
    if (where/'development.npz').exists() and not trial:return
    jobs=seed_inputs(s,'dev')
    if trial:jobs=jobs[:18]+jobs[-18:]
    with ProcessPoolExecutor(5) as pool:
        scores,wh,pre=zip(*pool.map(dev_one,jobs,chunksize=5))
    a=np.array(scores);q=np.array(wh)
    assert a.shape==(len(jobs),7,9)
    assert np.isfinite(a).all() and ((a[:,:,4]<0)==(a[:,:1,4]<0)).all()
    print(s,'val/dev',a.shape,round(q[:,0].mean(),4),flush=True)
    if trial:return
    where.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(where/'dev_temp.npz',id=np.array([j[0]['id'] for j in jobs]),part=np.array([j[0]['split'] for j in jobs]),
                        scores=a,width=q[:,0],area=q[:,1],pre=np.array(pre))
    (where/'dev_temp.npz').replace(where/'development.npz')
def grade(s,v,cfg):
    i=0 if cfg==OFF else 1+FRACTIONS.index(cfg['alpha'])
    use=(v['width']<=cfg['width'])&(v['area']>=cfg['area'])
    base=v['scores'][:,0]
    updated=np.where(use[:,None],v['scores'][:,i],base)
    change=updated-base
    for split in ('val','dev'):
        keep=v['part']==split
        neg=keep&(base[:,4]>=0)
        assert np.any(neg)
        yield dict(seed=s,split=split,n=int(keep.sum()),active=int((keep&use).sum()),delta_u=float(change[keep,0].mean()),
                 delta_iou=float(change[keep,1].mean()),delta_false=float(change[neg,4].mean()),score=float(change[keep,0].mean()*.55+change[keep,1].mean()*.45))
def choose_rule():
    expected=freeze()
    output=DIR/'selected.json'
    if output.exists():
        saved=read_json(output)
        assert saved['plan']==expected and saved['grid']==sha(DIR/'grid.csv')
        return saved['selected']
    data={s:dict(np.load(DIR/str(s)/'development.npz')) for s in SEQUENCE}
    summary=[];detail=[]
    for i,cfg in enumerate([OFF]+CANDIDATES):
        rows=[d for s in SEQUENCE for d in grade(s,data[s],cfg)]
        detail.extend([dict(id=i,**r) for r in rows])
        tab=pd.DataFrame(rows)
        split=tab.groupby('split').mean(numeric_only=True)
        check=bool(((split.delta_iou>=-.001)&(split.delta_u>=-.001)&(split.delta_false<=.015)).all())
        y=tab.pivot(index='seed',columns='split',values='score')
        score=.55*y.val+.45*y.dev
        item=dict(id=i,eligible=check,**cfg,mean=score.mean(),sd=score.std(),criterion=score.mean()-.2*score.std())
        for part in ('val','dev'):
            for field in ['delta_u','delta_iou','delta_false','active']:item[part+'_'+field]=split.loc[part,field]
        summary.append(item)
    grid=pd.DataFrame(summary)
    assert len(grid)==73 and grid.eligible.iloc[0]
    best=int(grid[grid.eligible].criterion.idxmax())
    cfg=([OFF]+CANDIDATES)[best]
    grid.to_csv(DIR/'grid.csv',index=False)
    pd.DataFrame(detail).to_csv(DIR/'details.csv',index=False)
    write_json(output,dict(selected=cfg,plan=expected,grid=sha(DIR/'grid.csv'),summary=summary[best],locked_utc=now()))
    print('selected on source and CFD',summary[best],flush=True)
    return cfg
def fit_one(item):
    row,cfg=item
    pre,w,a,t,p,q,m,ref,old,pa,cp,pm=pair(row)
    def target(current,after):
        states=transitions(pa,after,ref.paths())
        n=int(ref.details()[5])
        rates=[float((k==num).mean()) if len(k) else 0. for k in (states[:n],states[n:]) for num in [1,2]]
        return [current[0]-old[0],current[1]-old[1],*rates]
    grown=m|extension(p,q,t,cfg['alpha']) if eligible(w,a,cfg) else m
    u,path=ref.quick(grown)
    return pre,np.asarray(target(cp,pm)+target(u,path))
def train(s,cfg,trial=False):
    from sklearn.ensemble import ExtraTreesRegressor
    folder=Path('tmp/support_try') if trial else DIR/str(s)
    folder.mkdir(parents=True,exist_ok=True)
    if not trial and (folder/'done.json').exists():
        obj=read_json(folder/'done.json')
        assert obj['rule']==cfg and obj['weights']==sha(folder/'trees.npz')
        return
    jobs=seed_inputs(s,'train')
    if trial:jobs=jobs[:40]+jobs[-40:]
    with ProcessPoolExecutor(5) as pool:
        x,y=zip(*pool.map(fit_one,[(r,cfg) for r in jobs],chunksize=6))
    x=np.array(x,np.float32);y=np.array(y)
    model=ExtraTreesRegressor(n_estimators=128,min_samples_leaf=16,max_depth=10,max_features=.60,n_jobs=3,random_state=s)
    model.fit(x,y)
    export(model,folder)
    with np.load(folder/'trees.npz') as obj:z=estimate(dict(obj),x)
    np.testing.assert_allclose(model.predict(x),z,atol=1.e-10)
    np.savez_compressed(folder/'training.npz',x=x,y=y,id=np.asarray([r[0]['id'] for r in jobs]))
    write_json(folder/'done.json',dict(seed=s,rule=cfg,features=x.shape[1],rows=len(x),labels=y.shape[1],tree_settings=model.get_params(),
            weights=sha(folder/'trees.npz'),time_utc=now()))
    print('fit',s,x.shape,y.shape,flush=True)
def run():
    for cmd in sys.argv[1:]:
        if cmd=='trial':
            make_development(3407,True)
            train(3407,CANDIDATES[36],True)
        elif cmd=='develop':
            print('frozen',freeze(),flush=True)
            for s in SEQUENCE:make_development(s)
            cfg=choose_rule()
            for s in SEQUENCE:train(s,cfg)
        else:raise ValueError(cmd)
if __name__=='__main__':run()
