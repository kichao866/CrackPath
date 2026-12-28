"""Supplemental context-aware re-scoring after the main freeze.
The only model-fitting inputs are the training split's paired graph and interventions.
The image descriptors below have no access to reference routes, masks, dataset name, or seed.
"""
from common import *
from operations import MAX_N,make_graph,budget_inputs
from paired import unpack,cachekey,directory
from examples import collate_one
from gap_filter import export,estimate
from concurrent.futures import ProcessPoolExecutor
import numpy as np,cv2,sys,torch
from policy import score_candidates,choose,incidence,to_inputs
from learn import load_heads
BASE=Path('runs/context')
REPORT=Path('results/development_report')
# Order in the portable forest. Raw magnitudes and asinh versions protect the
# regression of small changes from rare very long breaks or very large regions.
FIELDS=['utility','iou','dice','connected','wrong','coverage','purity','iou_robust','utility_robust','new_false','new_break']
SCALE=np.array([1.,1.,1.,.25,.25,.15,.025,.012,.012,.15,.15])
def signature(region,pred,prob):
    """Number and strength of attached foreground components, with the edit removed.
    The collar has 48 pixels of context and is deliberately local.
    """
    n,labels,stats,_=cv2.connectedComponentsWithStats(pred,connectivity=8)
    ring=cv2.dilate(region,np.ones((3,3),np.uint8))&pred
    touches,ct=np.unique(labels[ring>0],return_counts=True)
    order=np.argsort(-stats[touches,4],kind='stable')
    sizes=stats[touches[order],4]
    denom=max(region.sum(),1)
    res=[len(touches),np.log1p((sizes>10).sum()),np.log1p(ct.sum()),np.log1p(sizes.sum()/denom)]
    for j in range(2):
        if j>=len(touches):res.extend([0.]*6);continue
        k=order[j];hit=touches[k];v=prob[labels==hit]
        res.extend([np.log1p(sizes[j]),np.log1p(ct[k]),v.mean(),v.max(),(v>.8).mean(),
                    np.log1p(sizes[j]/denom)])
    return res
def descriptors(p,q,lr,thr,graph,ops,a,b):
    x=graph['nodes'];raw=graph['global_x']
    p=p.astype('float32')/255.;q=q.astype('float32')/255.
    gray=cv2.resize(cv2.cvtColor(lr,cv2.COLOR_RGB2GRAY),(512,512),interpolation=cv2.INTER_CUBIC).astype(np.float32)/255.
    texture=[cv2.GaussianBlur(gray,(0,0),r)-gray for r in (1.5,4.,11.)]
    grad=cv2.magnitude(cv2.Sobel(gray,cv2.CV_32F,1,0),cv2.Sobel(gray,cv2.CV_32F,0,1))
    fg=float(a.sum());fg2=float(b.sum());prob1=float(p.sum());prob2=float(q.sum())
    confident=float(p[a>0].sum());uncertain=float((p*(1-p)).sum())
    anybase=cv2.dilate(a,np.ones((5,5),np.uint8))
    areas=np.bincount(ops.ravel()).astype(float)
    rows=[]
    for i,z in enumerate(x):
        yy,xx=np.where(ops==(i+1));area=areas[i+1]
        assert len(xx)==area==round(math.expm1(float(z[1])))
        sy=slice(max(0,int(yy.min())-48),int(yy.max())+49)
        sx=slice(max(0,int(xx.min())-48),int(xx.max())+49)
        sl=(sy,sx)
        region=(ops[sl]==i+1).astype('uint8')
        inside=region>0
        added=z[0]>0
        outside=(1-region)
        old=a[sl]*outside;new=b[sl]*outside
        s0=signature(region,old,p[sl]);s1=signature(region,new,q[sl])
        pp=p[yy,xx];qq=q[yy,xx];gg=gray[yy,xx]
        h=list(z)+list(raw)+s0+s1
        h+=[np.log1p(v) for v in (fg,fg2,prob1,prob2,confident,uncertain)]
        h+=[area/max(1,fg),area/max(1,fg2),area/max(1,prob1),area/max(1,prob2),
            (fg2-fg)/max(1.,fg+fg2),confident/max(1,fg),confident/max(1,prob1)]
        for v in (pp,qq,gg,grad[yy,xx],*(t[yy,xx] for t in texture)):
            h.extend([v.min(),v.max(),v.mean(),v.std()])
        for rad in [2,5,11]:
            kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*rad+1,2*rad+1))
            ring=(cv2.dilate(region,kernel)>0)&~inside
            for value in [p[sl],q[sl],gray[sl]]:
                pix=value[ring]
                h.extend((pix.mean(),pix.std()) if len(pix) else (0.,0.))
            h.append(old[ring].mean() if ring.any() else 0.)
        cover=cv2.dilate(region,np.ones((5,5),np.uint8))
        overlap=(cover&anybase[sl]).sum()/max(1,cover.sum())
        h.extend([float(overlap),float((old>0).sum()/max(1,area)),(gg<gray.mean()).mean(),
                  np.log1p(cover.sum()-area),float((pp-qq).mean()*z[0])])
        rows.append(h)
    return np.asarray(rows,np.float32).reshape(-1,FEATURES)
FEATURES=56+20+32+13+28+21+5
def example(inp):
    r,folder,cut=inp
    p,q,f,g=unpack(folder/cachekey(r))
    # Decode the input only. Reference pixels are not passed into feature creation.
    bgr=cv2.imread(r['img'],cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
    rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
    if rgb.shape[:2]!=(512,512):rgb=cv2.resize(rgb,(512,512),interpolation=cv2.INTER_AREA if min(rgb.shape[:2])>=512 else cv2.INTER_CUBIC)
    lr=degrade(rgb,r['id'])
    graph,ops,a,b=make_graph(p,q,f,g,lr,cut)
    graph['pre'],graph['global_x']=budget_inputs(lr,p,f,cut)
    desc=descriptors(p,q,lr,cut,graph,ops,a,b)
    return desc,graph['sets']
def create(seed,split,workers=4,trial=False):
    assert split in ['train','val','dev']
    folder=directory('segformer',seed)
    dest=BASE/str(seed);dest.mkdir(parents=True,exist_ok=True)
    path=dest/('context_'+split+'.npz')
    if path.exists() and not trial:return
    cut=read_json(folder/'meta.json')['thr']
    refs=select(split)
    with np.load(f'runs/graph_data/{seed}/{split}.npz') as d:
        x=d['x'];n=d['n'];sub=d['sub'];raw=d['raw']
        assert d['id'].tolist()==[r['id'] for r in refs]
    if trial:refs=refs[::max(1,len(refs)//35)]
    ids={r['id']:i for i,r in enumerate(select(split))}
    table=np.zeros((len(refs),MAX_N,FEATURES),np.float32)
    start=time.time()
    with ProcessPoolExecutor(workers) as pool:
        for i,(desc,sets) in enumerate(pool.map(example,[(r,folder,cut) for r in refs],chunksize=6)):
            j=ids[refs[i]['id']];a=len(desc)
            assert a==n[j]
            np.testing.assert_allclose(desc[:,:56],x[j,:a],rtol=1e-5,atol=1.e-6,err_msg=refs[i]['id'])
            if a:np.testing.assert_allclose(desc[0,56:76],raw[j],rtol=1e-5,atol=1.e-6,err_msg=refs[i]['id'])
            assert np.array_equal(sets,sub[j,:len(sets)])
            table[i,:a]=desc
    assert np.isfinite(table).all()
    print(seed,split,len(refs),'context',round(time.time()-start,2),flush=True)
    if not trial:
        np.savez_compressed(dest/'writing.npz',id=np.array([r['id'] for r in refs]),x=table)
        (dest/'writing.npz').replace(path)
def forest(seed):
    with np.load(BASE/str(seed)/'trees.npz',allow_pickle=False) as src:return dict(src)
def train(seed):
    from sklearn.ensemble import ExtraTreesRegressor
    dest=BASE/str(seed)
    if (dest/'done.json').exists():return
    with np.load(dest/'context_train.npz') as a,np.load(f'runs/graph_data/{seed}/train.npz') as b:
        assert a['id'].tolist()==b['id'].tolist()==[r['id'] for r in select('train')]
        valid=np.arange(MAX_N)[None,:]<b['n'][:,None]
        x=a['x'][valid]
        d=(b['rewards'][:,1:MAX_N+1]-b['base'][:,None])[valid].astype(float)
        area=np.rint(np.expm1(x[:,1].astype(float)))
        assert np.array_equal(abs(d[:,7]-d[:,8]),area)
        purity=-(d[:,7]+d[:,8])/area
        target=np.c_[d[:,:6],purity,np.arcsinh(d[:,1]/.004),np.arcsinh(d[:,0]/.004),np.maximum(d[:,4],0),np.maximum(-d[:,3],0)]
    config=dict(n_estimators=128,max_features=.35,min_samples_leaf=18,max_depth=14,random_state=seed,n_jobs=3)
    model=ExtraTreesRegressor(**config).fit(x,target*SCALE)
    export(model,dest)
    np.testing.assert_allclose(estimate(forest(seed),x),model.predict(x),rtol=1.e-7,atol=1.e-9)
    summary=dict(seed=seed,train=len(select('train')),nodes=len(x),features=FEATURES,scales=SCALE.tolist(),fields=FIELDS,config=config,
                 increased_false_link=(d[:,4]>0).sum().item(),new_break=(d[:,3]<0).sum().item())
    write_json(dest/'done.json',summary);print(summary,flush=True)
def run():
    assert Path('runs/crackpath2/release.json').exists()
    cv2.setNumThreads(0);torch.set_num_threads(1)
    for seed in (3407,42,2026):
        for split in ('train','val','dev'):create(seed,split)
        train(seed)
if __name__=='__main__':
    if '--trial' in sys.argv:
        for split in ('train','val','dev'):create(3407,split,trial=True)
    else:run()
