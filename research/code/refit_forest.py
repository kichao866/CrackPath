"""Fit a frozen local policy's optional residual completion and endpoint fallback on training images only."""
from common import *
from refit_actions import decision,targets,flatten,forest,forest_read,choose_residual,ACTIONS
from refit_cache import records,location
from refit_fit import restore
from refit_lock import completion,ready,data,net,sha,PLAN
from examples import inputs
from metrics import reference
from concurrent.futures import ProcessPoolExecutor
from sklearn.ensemble import ExtraTreesRegressor
import cv2,sys,sklearn,torch
def init(s,arm,source,trial):
    global CACHE,MODEL,META,CFG
    torch.set_num_threads(1);cv2.setNumThreads(0)
    META=read_json(source/'ready.json');CACHE=source
    MODEL,_=restore(s,arm,'context',Path('tmp/refit_fit/context') if trial else None)
    CFG=read_json('runs/crackpath2/release.json')['search']
def example(r):
    assert r['split']=='train' and r['ds'] in DOMAINS
    (g,ops,a,b),y=inputs(r,CACHE,META)
    from paired import unpack,cachekey
    p,q,_,_=unpack(CACHE/cachekey(r))
    masks,x,meta,_=decision(g,ops,a,b,p,q,MODEL,CFG)
    ref=reference(y);u=[float(ref.quick(masks[name])[0][0]) for name in ACTIONS]
    label=targets(u)
    assert np.isfinite(label).all()
    # Reconstruction over four executed states must agree with direct application.
    j=choose_residual(label,meta['available'])
    for pick,n in zip(j[1:],[4,8]):assert abs(u[pick]-max(u[:n]))<1e-12
    return x,u,label,meta['available']
def run(s,arm,trial):
    stamp='trial' if trial else completion()
    src=Path('tmp/refit_try') if trial else data(s,arm)
    dest=Path('tmp/refit_forest') if trial else ready(s,arm)
    if not trial and (dest/'done.json').exists():
        check=read_json(dest/'done.json')
        assert check['lock']==stamp and all(sha(dest/f)==h for f,h in check['files'].items())
        return
    space(11.2);dest.mkdir(exist_ok=True,parents=True)
    phase='try' if trial else 'train'
    path=location(s,arm,phase)
    assert sha(path/'ready.json')==sha(src/'cost.json')
    rows=[r for r in records(phase) if r['split']=='train']
    assert len(rows)==(8 if trial else 2431)
    saved=Path('tmp/refit_fit/context') if trial else net(s,arm,'context')
    t=time.monotonic()
    with ProcessPoolExecutor(2 if trial else 6,initializer=init,initargs=(s,arm,path,trial)) as pool:
        outputs=[]
        for i,record in enumerate(pool.map(example,rows,chunksize=6),1):
            outputs.append(record)
            if i%500==0:print('tail',s,arm,i,round(time.monotonic()-t,1),flush=True)
    x,actual,y,allowed=map(np.asarray,zip(*outputs))
    model=ExtraTreesRegressor(n_estimators=128,min_samples_leaf=1 if trial else 16,max_depth=10,
        max_features=.5,random_state=s,n_jobs=1).fit(x,y)
    np.savez_compressed(dest/'forest.npz',**flatten(model))
    f=forest_read(dest/'forest.npz')
    z=np.stack([forest(f,row) for row in x])
    np.testing.assert_allclose(model.predict(x),z,atol=1.e-13,rtol=1.e-13)
    np.savez_compressed(dest/'training.npz',id=np.asarray([r['id'] for r in rows]),features=x,
                         outcomes=actual,targets=y,available=allowed,predicted=z)
    files={k:sha(dest/k) for k in ['training.npz','forest.npz']}
    write_json(dest/'done.json',dict(lock=stamp,seed=s,arm=arm,trial=trial,rows=len(rows),parameters=model.get_params(),
        trees=len(f['roots']),nodes=len(f['nodes']),sklearn=sklearn.__version__,features=x.shape[1],actions=ACTIONS,
        local=sha(saved/'joint.pt'),files=files,seconds=time.monotonic()-t,settings=PLAN['completion_fit']))
    print('forest',s,arm,x.shape,len(f['nodes']),time.monotonic()-t,flush=True)
if __name__=='__main__':run(int(sys.argv[1]),sys.argv[2],'--trial' in sys.argv)
