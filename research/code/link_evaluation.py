"""Frozen, exploratory ×4 controls for short endpoint links.
Keep these results separate from the prespecified signed disagreement-only model.
"""
from common import *
from protocol import PROTOCOL, RUN_ROOT
from paired import directory,cachekey,unpack
from budgets import main_folder
from link_graph import augmented,load as load_model,LINKS,GRID
from policy import choose,to_inputs
from operations import apply,geometric
from raw import Output,evaluate_rows
from predictions import Reader
from concurrent.futures import ProcessPoolExecutor
import torch,sys,cv2
import pandas as pd
TARGET=Path('results/extension')

def boot(seed,params,trial):
    global READER,FOLDER,THR,PARAMS,NET
    cv2.setNumThreads(0)
    torch.set_num_threads(1)
    READER=None if trial else Reader(main_folder(seed))
    FOLDER=directory('segformer',seed)
    THR=read_json(FOLDER/'meta.json')['thr']
    PARAMS=params
    NET=load_model(seed)

@torch.inference_mode()
def predict(row,rgb):
    uid=row['id']
    p,q,f,g=unpack(FOLDER/cachekey(row))
    t=time.perf_counter()
    graph,ops,a,b=augmented(p,q,f,g,degrade(rgb,uid),THR)
    graph.update(pre=np.zeros((10,32,32),np.float32),global_x=np.zeros(20,np.float32))
    d=to_inputs([graph])
    z=NET.encode(**{k:d[k] for k in ('x','edge','pair','n','e')})
    bits,reward=choose(NET,d,PARAMS,z,'multi')
    bits=int(bits.item())
    ms=(time.perf_counter()-t)*1000
    simple=int(choose(NET,d,PARAMS,z,'independent')[0].item())
    links=int((graph['nodes'][:,56]>0).sum())
    assert links<=5 and (graph['nodes'][:links,56]>0).all()
    mask=(1<<links)-1
    info=dict(id=uid,ds=row['ds'],split=row['split'],group=row['group'],n_nodes=len(graph['nodes']),
        n_edges=len(graph['edges']),n_links=links,n_link_pixels=int(((ops>0)&(ops<=links)).sum()),
        bits_link_graph=bits,bits_link_independent=simple,chosen_nodes=bits.bit_count(),
        chosen_links=(bits&mask).bit_count(),independent_links=(simple&mask).bit_count(),
        estimated_u=float(reward.item()),local_ms=ms)
    preds=dict(bicubic=a,geometry=geometric(a,b))
    if READER is not None:
        assert np.array_equal(READER.read(uid,'bicubic'),a)
        assert np.array_equal(READER.read(uid,'geometry'),preds['geometry'])
        cp=READER.read(uid,'crackpath')
        preds.update(crackpath=cp,geometry_after=geometric(cp,b))
    preds.update(link_independent=apply(a,ops,simple),link_graph=apply(a,ops,bits))
    # For added endpoints without radiometric support, use the operating threshold.
    prob={k:np.where(m==a,p,np.where(m>0,np.maximum(q,np.uint8(THR)),q)) for k,m in preds.items()}
    prob['geometry']=np.where(preds['geometry']==a,p,np.uint8(THR))
    if 'crackpath' in prob:
        prob['geometry_after']=np.where(preds['geometry_after']==cp,prob['crackpath'],np.uint8(THR))
    return preds,info,prob

def one(row):
    rgb,y=read_pair(row)
    pred,info,prob=predict(row,rgb)
    return evaluate_rows(row,rgb,y,pred,'bicubic',meta=info,probs=prob,thresholds=dict.fromkeys(prob,THR))

def run(seed,trial=False):
    assert PROTOCOL==2
    if trial:
        dest=Path('tmp/graph_eval/links')/str(seed)
        params=GRID[0];rows=select('val')[:32]+select('dev')[:16]
    else:
        assert (main_folder(seed)/'complete.json').is_file()
        release=read_json(RUN_ROOT/'release.json')
        params=read_json(LINKS/'decision.json')['params']
        assert release['link_extension']['params']==params
        dest=TARGET/str(seed)
        if (dest/'complete.json').exists():return
        rows=select(['test','external'])
    torch.set_num_threads(1)
    cut=read_json(directory('segformer',seed)/'meta.json')['thr']
    t=time.monotonic()
    with Output(dest) as output,ProcessPoolExecutor(6,initializer=boot,initargs=(seed,params,trial)) as pool:
        for j,result in enumerate(pool.map(one,rows,chunksize=5)):
            output.write(result)
            if j%250==0:print(seed,j,len(rows),round(time.monotonic()-t,2),round(space(11.),1),flush=True)
        assert len(rows)==output.count
        output.finish(dict(seed=seed,params=params,threshold=cut,seconds=time.monotonic()-t,exploratory=True))

def analyse():
    from analysis_tables import load,from_df,summarise,formal_pvalues,pair_frame,write,scopes
    x=load(TARGET)
    checks=[]
    for s in SEEDS:
        f=pd.read_csv(main_folder(s)/'images.csv.gz')
        q=x[(x.seed==s)&x.method.isin(['bicubic','geometry','crackpath'])]
        k=['id','method']
        fields=['tp','fp','fn','p00','p01','p10','p11','n00','n01','n10','n11','utility','apls','cldice','boundary_f1']
        v=q.set_index(k)[fields]
        pd.testing.assert_frame_equal(v,f.set_index(k).loc[v.index,fields])
        d=pd.read_csv(TARGET/str(s)/'decisions.csv.gz')
        assert (d.chosen_links<=d.n_links).all() and (d.n_links<=5).all()
        for scope,r in scopes(d):
            checks.append(dict(seed=s,scope=scope,images=len(r),eligible=int((r.n_links>0).sum()),links=r.n_links.sum(),
                graph_links=r.chosen_links.sum(),independent_links=r.independent_links.sum(),pixels=r.n_link_pixels.sum()))
    write(pd.DataFrame(checks),'link_usage')
    summarise(list(from_df(x,'link_extension')),'link_extension')
    tests=list(pair_frame(x,'link_graph',['bicubic','geometry','crackpath','geometry_after','link_independent'],'link_extension'))
    tests.extend(pair_frame(x,'geometry_after',['geometry','crackpath'],'link_extension'))
    write(formal_pvalues(tests),'paired_link_extension')

if __name__=='__main__':
    for cmd in sys.argv[1:]:
        if cmd=='analyse':analyse()
        elif cmd=='trial':run(3407,True)
        elif cmd=='batch':
            for s in [3407,42,2026]:
                while not (main_folder(s)/'complete.json').exists():time.sleep(25)
                run(s)
            analyse()
        else:run(int(cmd))
