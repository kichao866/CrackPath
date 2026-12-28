"""Supplementary intervention: admit short tangent links outside the SR disagreement.
The original model and every primary experiment retain signed disagreement-only nodes.
"""
from common import *
from operations import *
from examples import make_example,collate
from paired import directory,cachekey,unpack
from concurrent.futures import ProcessPoolExecutor
from protocol import PROTOCOL
from metrics import reference
import torch,sys
from torch import nn
from learn import stage,load_heads,create
from policy import choose,to_inputs
from calibrate import choose_all
import pandas as pd
LINKS=Path('runs/extension')
GRID=[dict(mix=m,l2=0.,sign=0.,edge_scale=1.,safety=t) for m in (.30,.60) for t in (0.,.25,.65)]
def augmented(p0,p1,f0,f1,lr,thr):
    a=(p0>=thr).astype('uint8');b=(p1>=thr).astype('uint8')
    p=p0.astype('float32')/255.;q=p1.astype('float32')/255.
    gray=cv2.resize(cv2.cvtColor(lr,cv2.COLOR_RGB2GRAY),(512,512),interpolation=cv2.INTER_CUBIC).astype(np.float32)/255.
    fs0=skeleton_fields(a);fs1=skeleton_fields(b)
    c0=cv2.connectedComponents(a,connectivity=8)[1];c1=cv2.connectedComponents(b,connectivity=8)[1]
    bridge=geometric(a,b)&(1-a)
    n,labels,st,center=cv2.connectedComponentsWithStats(bridge,connectivity=8)
    ops=np.zeros(a.shape,np.int32);info=[];extra=[]
    # Keep the five largest generated links. All other changed pixels remain eligible as SR nodes.
    for k in np.argsort(-st[1:,4],kind='stable')[:5]+1:
        x,y,w,h,area=st[k].tolist()
        if area<2:continue
        cx,cy=center[k].tolist()
        ys,xs=np.nonzero(labels[y:y+h,x:x+w]==k);ys+=y;xs+=x
        info.append((1,x,y,w,h,area,cx,cy,xs,ys));ops[ys,xs]=len(info)
    added=len(info)
    if not added:
        normal,ops,a,b=make_graph(p0,p1,f0,f1,lr,thr)
        normal['nodes']=np.pad(normal['nodes'],((0,0),(0,4)))
        return normal,ops,a,b
    b2=b.copy();b2[ops>0]=0
    _,secondary=choose_ops(a,b2,fs0,fs1)
    for reg in secondary[:MAX_N-added]:
        xs,ys=reg[-2:]
        assert not np.any(ops[ys,xs])
        info.append(reg);ops[ys,xs]=len(info)
    x,meta=node_attributes(info,gray,p,q,f0,f1,fs0,fs1,c0,c1,thr/255.)
    pairs,edges=edge_attributes(meta)
    sides=cv2.distanceTransform(1-a,cv2.DIST_L2,3)
    for i,(sign,cx,cy,w,h,area,mx,my,xs,ys) in enumerate(info):
        if i>=added:
            extra.append((0.,0.,0.,0.));continue
        y0=max(0,cy-4);x0=max(0,cx-4)
        part=np.s_[y0:cy+h+4,x0:cx+w+4]
        interior=(ops[part]==i+1).astype('uint8')
        rim=cv2.dilate(interior,np.ones((7,7),'uint8'))>0
        bg=gray[part][rim&(interior==0)&(a[part]==0)]
        contrast=float(bg.mean()-gray[ys,xs].mean()) if len(bg) else 0.
        extra.append((1.,float(b[ys,xs].mean()),min(1.,float(sides[ys,xs].max())/10.),contrast))
    x=np.concatenate((x,np.float32(extra)),axis=1)
    comb=subsets(len(info),pairs,x[:,0])
    return dict(nodes=x,edges=edges,pairs=pairs,sets=comb),ops,a,b
def single(args):
    row,folder,meta,cost=args
    graph,paths=make_example(row,folder,meta,cost,builder=augmented)
    return graph
def sample(seed):
    assert PROTOCOL==2
    folder=directory('segformer',seed)
    meta=read_json(folder/'meta.json')
    costs=read_json(folder/'cost_ms.json')
    d=LINKS/str(seed)/'inputs'
    d.mkdir(exist_ok=True,parents=True)
    write_json(d/'paired_meta.json',meta)
    for split in ('train','val','dev'):
        f=d/(split+'.npz')
        if f.exists():continue
        space(11)
        rows=select(split)
        with ProcessPoolExecutor(7) as pool:
            data=collate(list(pool.map(single,[(r,folder,meta,costs[r['id']]) for r in rows],chunksize=5)))
        assert np.array_equal((data['x'][:,:,56]>0).sum(1)<=5,np.ones(len(rows),bool))
        link=(data['x'][:,:,56]>0)
        value=data['rewards'][:,1:1+MAX_N,0]-data['rewards'][:,0:1,0]
        rank=np.where(np.arange(MAX_SETS)<data['s'][:,None],data['rewards'][:,:,0],-1.e3)
        save=dict(seed=seed,split=split,images=len(rows),images_with_links=int(link.any(1).sum()),proposed=int(link.sum()),
            link_positive=int((value[link]>1.e-5).sum()),link_negative=int((value[link]<-1.e-5).sum()),
            link_mean=float(value[link].mean()),candidate_best=float((rank.max(1)-rank[:,0]).mean()),
            sets=int(data['s'].sum()),nodes=int(data['n'].sum()),edges=int(data['e'].sum()))
        write_json(f.with_suffix('.json'),save);print(save,flush=True)
        np.savez_compressed(d/'temporary.npz',id=np.array([r['id'] for r in rows]),**data)
        (d/'temporary.npz').replace(f)
    write_json(d/'done.json',dict(ready=True))
def subset(seed,split,device='cpu'):
    d=LINKS/str(seed)/'inputs'
    with np.load(d/(split+'.npz')) as z:
        assert z['id'].tolist()==[r['id'] for r in select(split)]
        return {k:torch.as_tensor(z[k],device=device) for k in z if k!='id'}
def model(source):
    obj=source
    first=obj.node_in[0]
    layer=nn.Linear(60,128)
    with torch.no_grad():
        layer.bias.copy_(first.bias)
        layer.weight.zero_()
        layer.weight[:,:56].copy_(first.weight)
        obj.xmu=torch.cat((obj.xmu,torch.zeros(4)))
        obj.xsd=torch.cat((obj.xsd,torch.ones(4)))
    obj.node_in[0]=layer
    return obj
def load(seed):
    net=model(create('full'))
    blob=torch.load(LINKS/str(seed)/'net/graph.pt',map_location='cpu',weights_only=True)
    net.load_state_dict(blob['graph'])
    return net.eval()
def fit(seed):
    assert PROTOCOL==2
    torch_setup(seed,.15)
    d=LINKS/str(seed)/'net'
    d.mkdir(exist_ok=True,parents=True)
    if (d/'done.json').exists():return
    init,_=load_heads(seed,replay=False)
    net=model(init).cuda()
    train=subset(seed,'train','cuda');val=subset(seed,'val','cuda')
    # Preserve all 56 existing feature scales. Normalise the three link-specific values among links.
    x=train['x']
    links=x[:,:,56]>0
    assert int(links.sum())>0
    sd=x[links][:,57:].std(0).clamp_min(.05)
    net.xsd[57:].copy_(sd)
    config=dict(seed=seed,protocol=2,extension='link graph',initializer='full/joint.pt',dims=60,
        optimizer='AdamW',lr=1.5e-4,epochs=6,batch_size=4,accumulation=4,precision='AMP-bfloat16',max_links=5,
        parameters=sum(p.numel() for p in net.parameters()),n=len(train['n']),val=len(val['n']))
    write_json(d/'config.json',config)
    stage('graph',net,None,train,val,d,6,lr=config['lr'])
    write_json(d/'done.json',dict(ok=True))
def score_choice(args):
    r,path,thr,choices=args
    rgb,y=read_pair(r)
    p,q,f,g=unpack(path/cachekey(r))
    graph,ops,a,b=augmented(p,q,f,g,degrade(rgb,r['id']),thr)
    ref=reference(y)
    raw,ix=np.unique(np.asarray([0]+choices,dtype=np.int32),return_inverse=True)
    return np.array(ref.actions(a,ops,raw))[ix]
def calibrate(seed):
    torch.set_num_threads(1)
    dest=LINKS/str(seed)/'net'
    head=load(seed)
    path=directory('segformer',seed);thr=read_json(path/'meta.json')['thr'];rows=[]
    for split in ('val','dev'):
        data=subset(seed,split)
        choices=choose_all(head,data,GRID)
        ids=select(split)
        with ProcessPoolExecutor(7) as pool:
            actual=np.stack(list(pool.map(score_choice,[(r,path,thr,c.tolist()) for r,c in zip(ids,choices)],chunksize=5)))
        np.testing.assert_allclose(actual[:,0],data['base'].numpy(),atol=1.e-4,rtol=1.e-6)
        np.savez_compressed(dest/('cal_'+split+'.npz'),ids=np.array([r['id'] for r in ids]),choices=choices,actions=actual)
        for key,setting in enumerate(GRID):
            delta=actual[:,key+1]-actual[:,0]
            u,iou,dice=delta[:,:3].mean(0)
            value=.65*u+.25*iou+.10*dice
            rows.append(dict(seed=seed,split=split,key=key,params=setting,metric=float(value),delta_utility=float(u),
                 delta_iou=float(iou),delta_connected=float(delta[actual[:,0,3]>=0,3].mean()),
                 delta_false_link=float(delta[actual[:,0,4]>=0,4].mean())))
    write_json(dest/'calibration.json',rows)
    for split in ['val','dev']:print(max((r for r in rows if r['split']==split),key=lambda t:t['metric']),flush=True)
def freeze():
    matrix=[r for s in SEEDS for r in read_json(LINKS/str(s)/'net/calibration.json')]
    scores=[]
    for k,g in enumerate(GRID):
        vals=np.array([[next(t['metric'] for t in matrix if t['seed']==s and t['key']==k and t['split']==split) for split in ('val','dev')] for s in SEEDS])
        perf=vals@np.array([.7,.3])
        scores.append(dict(key=k,params=g,selection=float(perf.mean()-.2*perf.std(ddof=1)),source_val=float(vals[:,0].mean()),cfd_dev=float(vals[:,1].mean())))
    scores.sort(key=lambda t:-t['selection'])
    f=LINKS/'decision.json'
    if f.exists():assert read_json(f)==scores[0]
    write_json(f,scores[0])
    p=Path('results/development_report');p.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(matrix).to_csv(p/'links_dev.csv',index=False)
    write_json(p/'links_grid.json',scores)
    print(scores[0])
if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='freeze':freeze()
    else:
        for seed in map(int,sys.argv[2:]):
            if mode=='sample':sample(seed)
            elif mode=='fit':fit(seed);calibrate(seed)
            elif mode=='calibrate':calibrate(seed)
            else:raise ValueError(mode)
