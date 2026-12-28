"""Use a fixed pre-only selector and unchanged proposals in all exploratory cells."""
from anchor_model import *
from anchor_data import ORDER,features,directory,cachekey,unpack,make_graph,targets
from anchor_train import seal
from operations import apply,geometric
from examples import inputs_from_arrays
from budgets import main_folder,MAIN
from predictions import Writer,Reader
from raw import Output,evaluate_rows
from concurrent.futures import ProcessPoolExecutor
import sys,pandas as pd,cv2
DEV=Path('results/observed_dev')
TEST=Path('results/observed')
EXTRA=['local_single','local_pair','local_then_geometry']
NAMES=['bicubic','crackpath','geometry',*ARMS,*EXTRA]
CFG=dict(mix=.30,l2=0.,sign=0.,edge_scale=1.,safety=0.)
def init(s,dev,trial):
    global PAIRS,THR,CONTROL,MODELS,SAVED
    torch.set_num_threads(1);cv2.setNumThreads(0)
    folder=Path('results/dev2')/MAIN/str(s) if dev else main_folder(s)
    PAIRS=directory('segformer',s)
    THR=read_json(PAIRS/'meta.json')['thr']
    SAVED=None if dev else Reader(folder)
    CONTROL=pd.read_csv(folder/'decisions.csv.gz').set_index('id').to_dict('index')
    MODELS={}
    for a in ARMS:
        if not trial:MODELS[a]=read_net(s,a)
        else:
            m=AnchorGraph(a)
            st=torch.load(Path('tmp/anchor_train')/str(s)/a/'final.pt',weights_only=True,map_location='cpu')
            m.load_state_dict(st['model']);MODELS[a]=m.eval()
@torch.inference_mode()
def infer(models,g,v):
    b=real([g],[v])
    result={};out={}
    for name,net in models.items():
        z=net.encode(**{k:b[k] for k in ('x','edge','pair','n','e')})
        for style,label in [('multi',name)]+([('independent','local_single'),('pair','local_pair')] if name=='local_counts' else []):
            key,estimated=choose(net,b,CFG,z,style=style)
            assert 0<=int(key.item())<(1<<len(g['nodes']))
            result[label]=int(key.item()),float(estimated.item())
        out[name+'_ownership']=z['owner'].sigmoid()[0].numpy()
        out[name+'_node']=invgain(z['node'][0,:,0],N_GAIN).numpy()
        out[name+'_interaction']=invgain(z['inter'][0,:,0],E_GAIN).numpy()
        out[name+'_stable']=np.float32([z['stable_logit'].sigmoid().item(),z['m_log'].expm1().item()])
    return result,out
def evaluate(r):
    k=r['id'];rgb,y=read_pair(r)
    p,q,f,f1=unpack(PAIRS/cachekey(r));lr=degrade(rgb,k)
    g,o,a,b=inputs_from_arrays(p,q,f,f1,lr,THR)
    n=len(g['nodes']);e=len(g['pairs'])
    old=CONTROL[k]
    assert old['n_nodes']==n and old['n_edges']==e
    t=time.monotonic()
    v=features(p,q,lr,g,o,a,b)
    made=time.monotonic()
    chosen,records=infer(MODELS,g,v)
    done=time.monotonic()
    masks=dict(bicubic=a,crackpath=apply(a,o,old['bits_crackpath']),geometry=geometric(a,None))
    if SAVED is not None:
        for name,m in masks.items():np.testing.assert_array_equal(SAVED.read(k,name),m)
    meta=dict(id=k,ds=r['ds'],group=r['group'],split=r['split'],budget=old['budget'],n_nodes=n,n_edges=e,
              bits_crackpath=old['bits_crackpath'],feature_ms=1.e3*(made-t),four_models_ms=1.e3*(done-made))
    for label,(bits,gain) in chosen.items():
        masks[label]=apply(a,o,bits)
        meta['bits_'+label]=bits
        meta['gain_'+label]=gain
    masks['local_then_geometry']=geometric(masks['local_counts'],None)
    masks={name:masks[name] for name in NAMES}
    records.update(n=n,e=e,truth=targets(o,a,y,n),contact=v['ax'],effects=v['ae'])
    return evaluate_rows(r,rgb,y,masks,'bicubic',meta=meta),records
def run(s,development,trial=False):
    assert development or not trial
    base=Path('tmp/anchor_eval') if trial else DEV if development else TEST
    dest=base/str(s)
    stamp='trial' if trial else seal()
    if not trial and (dest/'complete.json').exists():
        assert read_json(dest/'complete.json')['seal']==stamp
        return
    rows=select(['val','dev'] if development else ['test','external'])
    if trial:rows=rows[:40]+rows[-40:]
    t=time.monotonic();extra=[]
    with Output(dest) as out,ProcessPoolExecutor(6,initializer=init,initargs=(s,development,trial)) as pool:
        if out.masks is None:out.masks=Writer(dest,out.stack)
        for i,(result,record) in enumerate(pool.map(evaluate,rows,chunksize=3)):
            out.write(result);extra.append(record)
            if i%400==399:print(base,s,i+1,len(rows),round(time.monotonic()-t,2),round(space(10.5),2),flush=True)
        np.savez_compressed(dest/'predicted.npz',id=np.array([r['id'] for r in rows]),
                         **{k:np.stack([v[k] for v in extra]) for k in extra[0]})
        assert out.count==len(rows)
        out.finish(dict(seed=s,development=development,trial=trial,methods=NAMES,seconds=time.monotonic()-t,seal=stamp))
    print('observed',s,base,len(rows),'done',flush=True)
if __name__=='__main__':
    for k in sys.argv[1:]:
        if k=='trial':run(3407,True,True)
        elif k=='dev':
            for s in ORDER:run(s,True)
        elif k=='test':
            for s in ORDER:run(s,False)
        else:raise ValueError(k)
