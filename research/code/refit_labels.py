"""Construct local transition labels on both matched branches. No development or test images."""
from common import *
from refit_lock import data,labels,sha
from refit_cache import location,records
from examples import make_example,inputs,collate
from operations import MAX_E,MAX_N
from metrics import reference
from _subset_paths import utility
from background_algebra import transform,direct
from concurrent.futures import ProcessPoolExecutor
import cv2,sys
cv2.setNumThreads(0)
def init(path,meta):
    global CACHE,META
    CACHE=path;META=meta
    cv2.setNumThreads(0)
def one(task):
    i,r=task
    assert r['split'] in ('train','val') and r['ds'] in DOMAINS
    g,states=make_example(r,CACHE,META,META['ms'][r['id']])
    (f,regions,a,b),y=inputs(r,CACHE,META)
    ref=reference(y)
    n=len(g['nodes']);e=len(g['pairs'])
    for k in ['nodes','pairs','sets']:assert np.array_equal(g[k],f[k])
    vals=utility(a,regions,y,ref.paths(),ref.coords(),n)
    np.testing.assert_allclose(g['rewards'][:,[0,1,2,3,4,5,7,8]],vals[g['sets']],rtol=1.e-7,atol=1.e-7)
    u=vals[:,0].astype(float)
    assert len(u)==1<<n and np.isfinite(u).all()
    ids=1<<np.arange(n)
    ij=g['pairs'].astype(np.int64)
    edge_ids=(1<<ij[:,0])|(1<<ij[:,1])
    exact=transform(u,0.)
    np.testing.assert_allclose(exact[edge_ids],g['interaction'],rtol=1.e-7,atol=3.e-7)
    weights=transform(u,.25)
    beta=weights[edge_ids]
    alpha=weights[ids].copy()
    for v in ij.T:np.add.at(alpha,v,-.25*beta)
    # Verify the reparameterisation over all library choices, including empty edges.
    bits=g['sets'].astype(np.int64)
    x=((bits[:,None]&ids)>0).astype(np.float64)
    y1=x[:,ij[:,0]];y2=x[:,ij[:,1]]
    pred=x@alpha+(y1*y2)@beta
    target=x@weights[ids]+(y1*y2-.25*(y1+y2))@beta
    np.testing.assert_allclose(pred,target,rtol=0,atol=1.e-12)
    check=[0]
    if i%137==0:check.extend([*ids,*edge_ids])
    else:
        if n:check.append(ids[i%n])
        if e:check.append(edge_ids[i%e])
    for key in check:assert abs(direct(u,n,int(key),.25)-weights[key])<2.e-12
    node=np.zeros(MAX_N,np.float32);node[:n]=alpha
    edge=np.zeros(MAX_E,np.float32);edge[:e]=beta
    paths=np.asarray([[i,*item[1:]] for item in states],np.float64).reshape(-1,9)
    return g,node,edge,paths,len(u),len(check)
def run(s,arm,trial):
    phase='try' if trial else 'train'
    root=Path('tmp/refit_try') if trial else data(s,arm)
    root.mkdir(exist_ok=True,parents=True)
    target=root/'done.json'
    sig='trial' if trial else labels()
    if target.exists() and not trial:
        done=read_json(target)
        assert done['lock']==sig and all(sha(root/k)==h for k,h in done['files'].items())
        return
    cache=location(s,arm,phase)
    meta=read_json(cache/'ready.json');assert meta['lock']==sig
    write_json(root/'cost.json',meta)
    files=['cost.json'];summary={}
    start=time.monotonic()
    with ProcessPoolExecutor(2 if trial else 7,initializer=init,initargs=(cache,meta)) as pool:
        for split in ['train','val']:
            items=[r for r in records(phase) if r['split']==split]
            assert len(items)==(8 if trial else 2431 if split=='train' else 408)
            result=[]
            for i,entry in enumerate(pool.map(one,enumerate(items),chunksize=5),1):
                result.append(entry)
                if i%400==0:print('targets',s,arm,split,i,round(time.monotonic()-start,2),round(space(11.2),2),flush=True)
            gs,alpha,beta,paths,nsub,checks=zip(*result)
            t=collate(gs)
            path=np.concatenate(paths)
            assert len(path)==t['state_counts'].sum()
            tmp=root/'batches.tmp'
            with tmp.open('wb') as f:
                np.savez_compressed(f,id=np.asarray([r['id'] for r in items]),**t,
                        alpha=np.stack(alpha),beta=np.stack(beta),path_table=path)
            file=split+'.npz'
            tmp.replace(root/file);files.append(file)
            summary[split]=dict(images=len(items),subsets=sum(nsub),states=len(path),library=int(t['s'].sum()),direct_checks=sum(checks),
                        nodes=int(t['n'].sum()),edges=int(t['e'].sum()),counts=t['state_counts'].sum(0).tolist())
            print(split,summary[split],flush=True)
    write_json(target,dict(lock=sig,seed=s,arm=arm,trial=trial,summary=summary,files={k:sha(root/k) for k in files},
                    seconds=time.monotonic()-start,paths='image_index route start end length negative state old_gap new_gap'))
if __name__=='__main__':run(int(sys.argv[1]),sys.argv[2],'--trial' in sys.argv)
