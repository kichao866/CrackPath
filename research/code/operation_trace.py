"""Post-hoc examination of frozen decisions. No model fitting, selection or calibration.
Records the complete candidate library (including the empty plan) and exact sparse edits.
The audit executes after the normal held-out evaluation is sealed.
"""
from common import *
from protocol import RUN_ROOT,PROTOCOL
from operations import make_graph,apply,MAX_N,MAX_E,MAX_SETS
from learn import load_heads
from examples import path_assignment
from metrics import reference,transitions,ACTION
from policy import choose,to_inputs,score_candidates,adjust_edge,adjust_node
from paired import directory,unpack,cachekey
from predictions import Reader,compress
from budgets import main_folder
import cv2,torch,sys,gzip,csv,zstandard as zstd,pandas as pd
from concurrent.futures import ProcessPoolExecutor
DEST=Path('results/operations')

def boot(seed,params,trial):
    global FOLDER,CUT,HEAD,PARAMS,READER
    cv2.setNumThreads(0);torch.set_num_threads(1)
    FOLDER=directory('segformer',seed)
    CUT=read_json(FOLDER/'meta.json')['thr']
    HEAD=load_heads(seed,replay=False)[0]
    READER=None if trial else Reader(main_folder(seed))
    PARAMS=params

@torch.inference_mode()
def predict(r,rgb):
    p,q,f,g=unpack(FOLDER/cachekey(r))
    graph,ops,a,b=make_graph(p,q,f,g,degrade(rgb,r['id']),CUT)
    graph.update(pre=np.zeros((10,32,32),np.float32),global_x=np.zeros(20,np.float32))
    d=to_inputs([graph])
    z=HEAD.encode(**{k:d[k] for k in ('x','edge','pair','n','e')})
    keys=d['sub']
    combos=HEAD.combine(z,keys)
    predicted=score_candidates(HEAD,z,keys,**PARAMS)
    plan=[int(choose(HEAD,d,PARAMS,z,key)[0].item()) for key in ['multi','pair','independent']]
    out={k:d[k][0].numpy() for k in ['x','edge','pair','n','e','s','sub']}
    for k,t in [('node_pred',adjust_node(z)),('I_pred',adjust_edge(z)),('state_pred',z['state'].softmax(-1)),
               ('node_sum',combos['node_sum']),('pair_sum',combos['pair_sum']),('multi_pred',combos['group']),
               ('score',predicted),('impact',z['impact'])]:
        out[k]=t[0].numpy()
    out['plan']=np.int32(plan)
    return out,ops,a,b

def one(inp):
    r,bits,check=inp
    uid=r['id'];rgb,y=read_pair(r)
    data,ops,a,b=predict(r,rgb)
    n,e,s=[int(data[k]) for k in ('n','e','s')]
    plan=data['plan']
    if READER:
        assert np.array_equal(bits,plan),uid
        assert np.array_equal(a,READER.read(uid,'bicubic')) and np.array_equal(b,READER.read(uid,'real'))
        for key,v in zip(['crackpath','pair','independent'],plan):
            assert np.array_equal(apply(a,ops,v),READER.read(uid,key)),(uid,key)
    # Counterfactual ground truth is consulted only after predictions have been made and checked.
    ref=reference(y);base,old=ref.quick(a);full,new=ref.quick(b)
    state=transitions(old,new,ref.paths())
    votes=path_assignment(ref,ops,state,n)
    data['votes']=np.pad(votes,((0,MAX_N-n),(0,0),(0,0))).astype(np.int16)
    data['full']=np.float32(full)
    key=np.r_[data['sub'][:s],plan].astype('int32')
    unique,index=np.unique(key,return_inverse=True)
    actual=np.asarray(ref.actions(a,ops,unique))[index]
    np.testing.assert_allclose(actual[0],base,atol=2.e-6)
    if check is not None:np.testing.assert_allclose(actual[-3:],check,atol=2.e-5,rtol=2.e-6)
    data['rewards']=np.pad(actual[:s].astype('float32'),((0,MAX_SETS-s),(0,0)))
    data['deployed']=actual[-3:].astype('float32')
    assert np.all(ops<=n) and np.all((a!=b)[ops>0])
    block=zstd.ZstdCompressor(level=5,write_checksum=True).compress(ops.astype('uint8'))
    return uid,data,block

def run(seed,trial=False):
    assert PROTOCOL==2
    torch.set_num_threads(1)
    if trial:
        rows=select('val')[::17]+select('dev')[::8]
        dest=Path('tmp/trace_try')/str(seed)
        params=dict(mix=.3,edge_scale=1.,safety=.25,sign=0.,l2=0.)
        args=[(r,None,None) for r in rows]
    else:
        root=main_folder(seed)
        release=read_json(RUN_ROOT/'release.json')
        params=release['search']
        assert params==read_json(root/'complete.json')['params']
        rows=select(['test','external'])
        dest=DEST/str(seed)
        if (dest/'complete.json').exists():return
        d=pd.read_csv(root/'decisions.csv.gz').set_index('id')
        keys=['bits_crackpath','bits_pair','bits_independent']
        m=pd.read_csv(root/'images.csv.gz',usecols=['id','method']+ACTION)
        m=m.set_index(['method','id'])[ACTION].fillna(-1)
        ids=[r['id'] for r in rows]
        flags=d.loc[ids,keys].to_numpy()
        chk=np.stack([m.loc[name].loc[ids].to_numpy() for name in ['crackpath','pair','independent']],axis=1)
        args=list(zip(rows,flags,chk))
    dest.mkdir(exist_ok=True,parents=True)
    data=[];uids=[];pointers=[0]
    t=time.monotonic()
    with (dest/'regions.zst.part').open('wb') as stream,ProcessPoolExecutor(6,initializer=boot,initargs=(seed,params,trial)) as pool:
        for k,(uid,d,b) in enumerate(pool.map(one,args,chunksize=4)):
            stream.write(b);pointers.append(stream.tell())
            data.append(d);uids.append(uid)
            if k%500==0:print('audit',seed,k,len(rows),round(time.monotonic()-t,1),round(space(10.),1),flush=True)
    assert uids==[r['id'] for r in rows]
    joint={k:np.stack([r[k] for r in data]) for k in data[0]}
    del data
    np.savez_compressed(dest/'partial.npz',id=np.asarray(uids),offset=np.int64(pointers),**joint)
    (dest/'partial.npz').replace(dest/'candidates.npz')
    (dest/'regions.zst.part').replace(dest/'regions.zst')
    totals={k:int(joint[k].sum()) for k in ['n','e','s']}
    write_json(dest/'complete.json',dict(seed=seed,images=len(rows),totals=totals,seconds=time.monotonic()-t,
            mode='diagnostic after scoring',columns=ACTION,plan_order=['crackpath','pair','independent'],
            params=params,encoding='Zstandard frames of uint8 512 by 512 node map. Index j runs from 1 to n. Selection bit j-1.'))
    print(len(rows),totals,flush=True)
if __name__=='__main__':
    for opt in sys.argv[1:]:
        if opt=='trial':run(3407,True)
        elif opt=='batch':
            for seed in (3407,42,2026):
                while not (main_folder(seed)/'complete.json').exists():time.sleep(30)
                run(seed)
        else:run(int(opt))
