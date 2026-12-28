"""Prespecified hyperparameter search on validation and CFD only. No use of test or external results."""
from common import *
from protocol import RUN_ROOT,REVISION,search_file
from learn import create,load_heads,load_data,modeldir
from policy import *
from paired import directory,unpack,cachekey
from operations import make_graph,apply
from metrics import reference,ACTION
from concurrent.futures import ProcessPoolExecutor
import argparse,sys
GRID=[dict(mix=m,l2=l,sign=s,edge_scale=e) for m in (.25,.55,.85) for l,s in [(0.,0.),(.0002,0.),(-.0002,0.),(0.,.001),(.00025,.0015)] for e in (1.,3.)]
if REVISION:
    # Evaluate fixed, modest correction weights on source validation and CFD only.
    GRID=[dict(mix=m,l2=l,sign=0.,edge_scale=e,safety=t) for m in (.30,.60,.90) for l in (0.,.0002) for e in (1.,2.) for t in (0.,.25,.65,1.25)]
def evaluate_one(args):
    row,folder,meta,choices=args
    p,q,f,g=unpack(folder/cachekey(row));rgb,y=read_pair(row)
    lr=degrade(rgb,row['id'])
    graph,ops,a,b=make_graph(p,q,f,g,lr,meta['thr'])
    ref=reference(y)
    groups,ix=np.unique(np.int32([0]+choices),return_inverse=True)
    result=np.array(ref.actions(a,ops,groups))
    return result[ix],np.array(ref.quick(b)[0])
@torch.inference_mode()
def choose_all(net,d,configs,device='cpu'):
    net.to(device)
    outs=[]
    for start in range(0,len(d['n']),48):
        b={k:d[k][start:start+48].to(device) for k in ('x','edge','pair','n','e','s','sub')}
        z=net.encode(**{k:b[k] for k in ('x','edge','pair','n','e')})
        outs.append(torch.stack([choose(net,b,cfg,z)[0] for cfg in configs],1).cpu().numpy())
    return np.concatenate(outs)
def make(seed):
    torch.set_num_threads(1)
    head,_=load_heads(seed)
    folder=directory('segformer',seed);meta=read_json(folder/'meta.json')
    results=[]
    for split in ['val','dev']:
        rows=select(split)
        data=load_data(seed,split,'cpu')
        choices=choose_all(head,data,GRID)
        with ProcessPoolExecutor(10) as pool:
            raw,sr=zip(*pool.map(evaluate_one,[(r,folder,meta,c.tolist()) for r,c in zip(rows,choices)],chunksize=6))
        raw=np.stack(raw);sr=np.stack(sr)
        assert np.allclose(raw[:,0],data['base'].numpy(),atol=1e-3)
        for k,params in enumerate(GRID):
            scores=raw[:,1+k]-raw[:,0]
            u,iou,dice=scores[:,:3].mean(0)
            gain=.65*u+.25*iou+.10*dice
            results.append(dict(split=split,seed=seed,key=k,params=params,metric=float(gain),u=float(u),iou=float(iou),dice=float(dice),
                        active=float((choices[:,k]>0).mean()),recover_all_delta=float((sr[:,0]-raw[:,0,0]).mean())))
        print(split,sorted([x for x in results if x['split']==split],key=lambda x:-x['metric'])[:2],flush=True)
        np.savez_compressed(modeldir(seed)/('cal_'+split+'.npz'),choices=choices,actions=raw,sr=sr,ids=np.array([r['id'] for r in rows]))
    write_json(modeldir(seed)/'calibration.json',results)
def freeze():
    allrows=[row for s in SEEDS for row in read_json(modeldir(s)/'calibration.json')]
    table=[]
    for k,cfg in enumerate(GRID):
        vals=np.array([[next(v['metric'] for v in allrows if v['seed']==s and v['split']==x and v['key']==k) for x in ('val','dev')] for s in SEEDS])
        val=vals@np.array([.7,.3])
        table.append(dict(key=k,params=cfg,selection=float(val.mean()-.2*val.std(ddof=1)),source_val=float(vals[:,0].mean()),cfd_dev=float(vals[:,1].mean())))
    table.sort(key=lambda x:-x['selection'])
    print(table[:4])
    write_json(RUN_ROOT/'grid.json',table)
    write_json(search_file(),table[0]['params'])
if __name__=='__main__':
    if sys.argv[1]=='freeze':freeze()
    else:make(int(sys.argv[1]))
