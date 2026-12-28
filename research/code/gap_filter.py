"""Exploratory risk control for endpoint completion.
Train once per seed using the pre-restoration mask, the input luminance and the pre-restoration
probability map only. The same regressor can be evaluated on a frozen post-edit mask.
"""
from common import *
import cv2,sys,pandas as pd
from operations import geometric
from metrics import reference
from paired import directory,unpack,cachekey
from concurrent.futures import ProcessPoolExecutor
cv2.setNumThreads(0)
ROOT_F=Path('runs/gap_filter')
def features(base,p,lr,geo=None):
    if geo is None:geo=geometric(base,None)
    n,ops,st,cent=cv2.connectedComponentsWithStats(geo&(1-base),connectivity=8)
    if n==1:return ops,None
    probability=p.astype(np.float32)/255.
    g=cv2.resize(cv2.cvtColor(lr,cv2.COLOR_RGB2GRAY),(512,512),interpolation=cv2.INTER_CUBIC)/255.
    num,cc,stats,cnt=cv2.connectedComponentsWithStats(base,connectivity=8)
    xrows=[]
    for j in range(1,n):
        x,y,w,h,count=st[j]
        loc=np.s_[max(0,y-14):y+h+14,max(0,x-14):x+w+14]
        region=ops[loc]==j
        side=base[loc].astype(bool)
        prob=probability[loc]
        near=cv2.dilate(region.astype(np.uint8),np.ones((5,5),'uint8')).astype(bool)&side
        ids=np.unique(cc[loc][near])
        areas=np.sort(stats[ids,4])
        bb=np.sort(np.max(stats[ids,2:4],axis=1))
        gg=g[loc];v=gg[region];q=prob[region]
        end=gg[near] if near.any() else v
        p0=prob[near] if near.any() else q
        row=[count,max(w,h),min(w,h),count/(w*h),len(ids),int(areas[0]) if len(areas) else 0,
             int(areas[-1]) if len(areas) else 0,int(bb[0]) if len(bb) else 0,int(bb[-1]) if len(bb) else 0,
             n-1,num-1,side.mean(),near.sum(),p0.mean(),p0.max(),p0.std(),
             q.min(),q.max(),q.mean(),q.std(),p0.mean()-q.mean(),v.mean(),v.std(),v.min(),v.max(),
             end.mean(),end.std(),v.mean()-end.mean(),abs(v.mean()-end.mean())]
        for r in (2,5,12):
            rim=cv2.dilate(region.astype(np.uint8),np.ones((r*2+1,r*2+1),'uint8')).astype(bool)
            bg=rim&~region&~side
            ref=gg[bg] if bg.any() else v
            support=rim&side
            row.extend([bg.sum()/rim.sum(),support.sum()/rim.sum(),ref.mean()-v.mean(),ref.mean()-end.mean(),
                        ref.std(),(ref.mean()-v.mean())/(.02+ref.std()),prob[rim].mean(),prob[rim].std()])
        xrows.append(row)
    data=np.array(xrows,dtype=np.float32)
    assert data.shape[1]==53 and np.isfinite(data).all()
    return ops,data
def train_example(z):
    row,path,cut=z
    p,*_=unpack(path/cachekey(row))
    a=(p>=cut).astype('uint8')
    rgb,y=read_pair(row)
    ops,x=features(a,p,degrade(rgb,row['id']))
    if x is None:return None
    ref=reference(y)
    actions=[]
    for start in range(0,len(x),30):
        nx=min(len(x)-start,30)
        roi=np.where((ops>start)&(ops<=start+nx),ops-start,0).astype(np.int32)
        keys=np.int32([0]+[1<<i for i in range(nx)])
        values=np.array(ref.actions(a,roi,keys))
        delta=values[1:]-values[0:1]
        actions.extend(delta)
    z=np.array(actions)
    pixels=np.bincount(ops.ravel())[1:]
    np.testing.assert_allclose(z[:,7]-z[:,8],pixels)
    return x,z,np.repeat(row['id'],len(x))
def read_model(seed):
    with np.load(ROOT_F/str(seed)/'trees.npz',allow_pickle=False) as q:
        return {k:q[k] for k in q.files}
def export(forest,dest):
    # Portable numeric arrays, no pickles or arbitrary code required at inference time.
    trees=[m.tree_ for m in forest.estimators_]
    ix=np.zeros(len(trees)+1,dtype=np.int32)
    ix[1:]=np.cumsum([t.node_count for t in trees])
    np.savez_compressed(dest/'pending.npz',start=ix[:-1],left=np.concatenate([t.children_left+i for t,i in zip(trees,ix)]),
        right=np.concatenate([t.children_right+i for t,i in zip(trees,ix)]),
        feat=np.concatenate([t.feature for t in trees]),thr=np.concatenate([t.threshold for t in trees]),
        value=np.concatenate([t.value[:,:,0] for t in trees]))
    (dest/'pending.npz').replace(dest/'trees.npz')
def estimate(model,x):
    ix=np.broadcast_to(model['start'][None],(len(x),len(model['start'])))
    q=np.arange(len(x))[:,None]
    for _ in range(32):
        feat=model['feat'][ix]
        leaf=feat<0
        if leaf.all():return model['value'][ix].mean(axis=1)
        go_left=x[q,feat]<=model['thr'][ix]
        ix=np.where(leaf,ix,np.where(go_left,model['left'][ix],model['right'][ix]))
    raise RuntimeError('tree depth exceeds bound')
def fit(seed):
    from sklearn.ensemble import ExtraTreesRegressor
    dest=ROOT_F/str(seed);dest.mkdir(exist_ok=True,parents=True)
    if (dest/'done.json').is_file():return
    folder=directory('segformer',seed)
    cut=read_json(folder/'meta.json')['thr']
    rows=select('train')
    with ProcessPoolExecutor(6) as pool:
        data=[v for v in pool.map(train_example,[(r,folder,cut) for r in rows],chunksize=6) if v is not None]
    x,z,ids=[np.concatenate(v) for v in zip(*data)]
    np.savez_compressed(dest/'samples.npz',id=ids,x=x,deltas=z)
    # Each term uses true single-bridge interventions. Include change in purity as an auxiliary output.
    target=np.stack((z[:,0],z[:,1],z[:,2],z[:,3],z[:,4],-(z[:,7]+z[:,8])/x[:,0]),axis=1)
    scale=np.array([1.,1.,1.,.25,.20,.025])
    assert set(ids).issubset(set(r['id'] for r in rows))
    cfg=dict(n_estimators=144,min_samples_leaf=22,max_features=.7,max_depth=11,random_state=seed,n_jobs=3)
    forest=ExtraTreesRegressor(**cfg)
    forest.fit(x,target*scale)
    export(forest,dest)
    model=read_model(seed)
    np.testing.assert_allclose(estimate(model,x),forest.predict(x),atol=1.e-9)
    summary=dict(seed=seed,split='train',rows=len(rows),eligible=len(data),proposals=len(x),feature_count=x.shape[1],
        changes=target.mean(axis=0).tolist(),scale=scale.tolist(),config=cfg,
        leaves=int((model['feat']<0).sum()),nodes=int(len(model['feat'])))
    write_json(dest/'done.json',summary);print(summary,flush=True)
# Expected utility, IoU and Dice. A risk surcharge equal to the original 0.20 risk weight
# is evaluated as a separate control. No test-time labels or fitted development thresholds.
def controlled(model,a,p,lr,geo):
    ops,x=features(a,p,lr,geo)
    if x is None:return a.copy(),a.copy(),(0,0,0)
    raw=estimate(model,x)
    expected=.65*raw[:,0]+.25*raw[:,1]+.10*raw[:,2]
    def keep(z):
        flag=np.r_[False,z>0.]
        return a|flag[ops].astype(np.uint8),int(flag.sum())
    standard,k=keep(expected)
    safe,j=keep(expected-raw[:,4])
    assert (safe<=standard).all() and (standard<=geo).all()
    return standard,safe,(len(x),k,j)
def dev_one(t):
    row,folder,thr=t
    p,*_=unpack(folder/cachekey(row))
    a=(p>=thr).astype('uint8')
    rgb,y=read_pair(row)
    ref=reference(y);full=geometric(a,None)
    normal,safe,counts=controlled(MODEL,a,p,degrade(rgb,row['id']),full)
    out=[]
    base=np.array(ref.quick(a)[0])
    for name,m,num in zip(['geometry','filtered','guarded'],[full,normal,safe],counts):
        deltas=np.array(ref.quick(m)[0])-base
        out.append(dict(id=row['id'],split=row['split'],ds=row['ds'],method=name,n_links=num,delta_utility=deltas[0],
            delta_iou=deltas[1],delta_dice=deltas[2],delta_connected=deltas[3] if base[3]>=0 else np.nan,
            delta_false_link=deltas[4] if base[4]>=0 else np.nan))
    return out
def dev(seed):
    global MODEL
    MODEL=read_model(seed)
    folder=directory('segformer',seed);cut=read_json(folder/'meta.json')['thr']
    rows=select(['val','dev'])
    with ProcessPoolExecutor(6) as pool:
        records=[v for l in pool.map(dev_one,[(r,folder,cut) for r in rows],chunksize=6) for v in l]
    df=pd.DataFrame(records);df['seed']=seed
    out=Path('results/development_report');out.mkdir(exist_ok=True,parents=True)
    df.to_csv(out/f'link_filter_{seed}.csv.gz',index=False)
    print(df.groupby(['split','method'])[['n_links','delta_utility','delta_iou','delta_connected','delta_false_link']].mean().round(6),flush=True)
if __name__=='__main__':
    for s in map(int,sys.argv[1:]):fit(s);dev(s)
