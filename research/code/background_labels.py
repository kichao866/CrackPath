"""Recreate only training graphs; all subset utilities are consumed in memory per sample."""
from common import *
from background_lock import design,PLAN,ARMS,AUD,sha
from background_algebra import direct,transform,tests
from examples import inputs,example_path
from paired import directory
from metrics import reference
from operations import MAX_N,MAX_E
from _subset_paths import utility
from concurrent.futures import ProcessPoolExecutor
import sys,cv2
cv2.setNumThreads(0)
def init(seed):
    global PATH,META,TRAIN
    PATH=directory('segformer',seed)
    META=read_json(example_path(seed)/'paired_meta.json')
    assert META['thr']==read_json(PATH/'meta.json')['thr']
    with np.load(example_path(seed)/'train.npz') as f:
        TRAIN={k:f[k] for k in ['id','x','n','e','s','pair','sub','rewards','inter']}
def one(job):
    i,r=job
    assert r['split']=='train' and r['ds'] in DOMAINS and TRAIN['id'][i]==r['id']
    (g,reg,a,b),y=inputs(r,PATH,META)
    n=len(g['nodes']);e=len(g['pairs']);s=len(g['sets'])
    assert n==TRAIN['n'][i] and e==TRAIN['e'][i] and s==TRAIN['s'][i]
    np.testing.assert_array_equal(TRAIN['sub'][i,:s],g['sets'])
    np.testing.assert_array_equal(TRAIN['x'][i,:n],g['nodes'])
    np.testing.assert_array_equal(TRAIN['pair'][i,:e],g['pairs'])
    ref=reference(y)
    all_values=utility(a,reg,y,ref.paths(),ref.coords(),n)
    cols=[0,1,2,3,4,5,7,8]
    np.testing.assert_allclose(TRAIN['rewards'][i,:s][:,cols],all_values[g['sets']],atol=1.e-7,rtol=1.e-7)
    u=all_values[:,0].astype(np.float64)
    assert np.isfinite(u).all() and len(u)==1<<n
    p=g['pairs'].astype('int64')
    codes=1<<np.arange(n)
    edges=(1<<p[:,0])|(1<<p[:,1])
    node=np.zeros((3,MAX_N));edge=np.zeros((3,MAX_E))
    checks=0
    for j,m in enumerate(ARMS):
        prior=PLAN['arms'][m]
        v=transform(u,prior)
        node[j,:n]=v[codes];edge[j,:e]=v[edges]
        # Independent finite differences on every image, plus full matrices on a fixed sample.
        active=[0]
        if i%151==0:active.extend([*codes,*edges])
        else:
            if n:active.append(codes[i%n])
            if e:active.append(edges[(5*i+3)%e])
        for k in active:
            assert abs(v[k]-direct(u,n,int(k),prior))<2.e-12
            checks+=1
        if prior==.5:assert abs(v[0]-u.mean())<1.e-12
    np.testing.assert_allclose(edge[0,:e],TRAIN['inter'][i,:e],rtol=1.e-7,atol=3.e-7)
    np.testing.assert_allclose(node[0,:n],u[codes]-u[0],rtol=0,atol=1.e-14)
    return n,e,s,checks,node,edge
def run(seed,trial=False):
    stamp=design()
    q=AUD/f'{seed}.json';dest=AUD/f'{seed}.npz'
    if q.exists():
        assert read_json(q)['targets']==sha(dest) and read_json(q)['script']==sha(__file__)
        return
    rows=select('train')
    assert len(rows)==2431
    if trial:
        init(seed)
        for i in [0,1,2,151,400,1001,2222,2430]:print(seed,i,one((i,rows[i]))[:4])
        return
    space(12)
    start=time.monotonic()
    data=[]
    with ProcessPoolExecutor(8,initializer=init,initargs=(seed,)) as pool:
        for i,out in enumerate(pool.map(one,enumerate(rows),chunksize=8)):
            if (i+1)%500==0:print(seed,'labels',i+1,round(time.monotonic()-start,1),flush=True)
            data.append(out)
    n,e,s,checks,node,edge=map(np.array,zip(*data))
    np.savez_compressed(dest,id=np.array([r['id'] for r in rows]),n=n,e=e,s=s,node=node,edge=edge)
    proof=dict(design=stamp,seed=seed,images=len(rows),subsets=sum(1<<int(a) for a in n),
        regions=int(n.sum()),pairs=int(e.sum()),library_checked=int(s.sum()),direct=int(checks.sum()),
        script=sha(__file__),algebra=sha('code/background_algebra.py'),targets=sha(dest))
    write_json(q,proof)
    print('verified',seed,proof,flush=True)
if __name__=='__main__':
    print('synthetic',tests())
    for seed in SEEDS:run(seed,'--trial' in sys.argv)
