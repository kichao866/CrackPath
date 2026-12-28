"""Post-freeze diagnostic for a safety-oriented region verifier.
The original branch, verifier alone, mixture and risk ablations are all replayed without labels.
"""
from common import *
from context_model import BASE,forest,descriptors,budget_inputs,SCALE
from context_search import search,columns,forest_scores,digest_file,PLAN
from predictions import Writer,Reader
from raw import Output,evaluate_rows
from policy import choose,to_inputs
from paired import directory,unpack,cachekey
from operations import make_graph,apply
from learn import load_heads
from budgets import main_folder
from concurrent.futures import ProcessPoolExecutor
import torch,cv2,sys,pandas as pd
DEST=Path('results/context')
def parameters():
    sel=read_json(BASE/'selected.json')
    assert read_json(BASE/'plan.json')['definition']==PLAN
    assert sel['plan']==digest_file(BASE/'plan.json')
    for k,v in read_json(BASE/'plan.json')['code'].items():assert digest_file('code/'+k)==v
    a,b=sel['params']['blend'],sel['params']['risk']
    return dict(tree_only=(1.,0.),graph_with_risk=(0.,b),context_no_risk=(a,0.),context=(a,b))
def start(seed,trial):
    global NET,TREE,PARAMS,FOLDER,CUT,REF,OPTIONS
    cv2.setNumThreads(0);torch.set_num_threads(1)
    OPTIONS=parameters()
    assert read_json(BASE/'selected.json')['weights'][str(seed)]==digest_file(BASE/str(seed)/'trees.npz')
    NET=load_heads(seed)[0];TREE=forest(seed)
    PARAMS=read_json('runs/crackpath2/search.json')
    FOLDER=directory('segformer',seed)
    CUT=read_json(FOLDER/'meta.json')['thr']
    REF=None if trial else Reader(main_folder(seed))
@torch.inference_mode()
def plans(p,q,f,g,lr,cut,net,tree,params,options):
    graph,ops,initial,_=make_graph(p,q,f,g,lr,cut)
    graph['pre'],graph['global_x']=budget_inputs(lr,p,f,cut)
    b=to_inputs([graph])
    z=net.encode(**columns(b))
    flags,estimate=choose(net,b,params,z)
    baseline=apply(initial,ops,flags[0].item())
    masks=dict(bicubic=initial,crackpath=baseline)
    audit=dict(n_nodes=len(graph['nodes']),bits_crackpath=flags.item(),predicted_crackpath=estimate.item())
    desc=descriptors(p,q,lr,cut,graph,ops,initial,(q>=cut).astype('uint8'))
    features=np.zeros((1,14,desc.shape[1]),np.float32);features[0,:len(desc)]=desc
    v,h,_=forest_scores(tree,features,b['n'].numpy())
    for name,(a,l) in options.items():
        bits,scores=search(net,z,b,v,h,params,a,l)
        masks[name]=apply(initial,ops,bits.item())
        audit['bits_'+name]=bits.item();audit['predicted_'+name]=scores.item()
    return masks,audit
def score(r):
    p,q,f,g=unpack(FOLDER/cachekey(r))
    rgb,y=read_pair(r);lr=degrade(rgb,r['id'])
    begin=time.monotonic();masks,details=plans(p,q,f,g,lr,CUT,NET,TREE,PARAMS,OPTIONS)
    elapsed=time.monotonic()-begin
    if REF is not None:
        for m in ['bicubic','crackpath']:assert np.array_equal(REF.read(r['id'],m),masks[m])
    return evaluate_rows(r,rgb,y,masks,'bicubic',meta=dict(id=r['id'],cpu_ms=1000*elapsed,**details))
def run(s,trial=False):
    dest=Path('tmp/context_try' if trial else DEST)/str(s)
    if not trial and (dest/'complete.json').exists():return
    rows=select('val')[:26]+select('dev')[:26] if trial else select(['test','external'])
    settings=parameters()
    with Output(dest) as out,ProcessPoolExecutor(5,initializer=start,initargs=(s,trial)) as pool:
        if out.masks is None:out.masks=Writer(dest,out.stack)
        tic=time.monotonic()
        for i,result in enumerate(pool.map(score,rows,chunksize=5)):
            out.write(result)
            if i%500==499:print(s,i+1,len(rows),round(time.monotonic()-tic,2),round(space(10),2),flush=True)
        assert out.count==len(rows)
        out.finish(dict(seed=s,trial=trial,methods=settings,freeze=digest_file(BASE/'selected.json'),main=False))
def stats():
    from analysis_tables import load,from_df,pair_frame,formal_pvalues,summarise,write
    df=load(DEST)
    rows=list(from_df(df,'context'))
    _,v=summarise(rows,'context')
    tests=list(pair_frame(df,'context',['bicubic','crackpath','tree_only','graph_with_risk','context_no_risk'],'context'))
    write(formal_pvalues(tests),'paired_context')
    print(v[v.scope=='ALL'][['method','iou_mean','dice_mean','connected_mean','new_break_mean','false_link_mean','utility_mean']].round(6).to_string(index=False),flush=True)
if __name__=='__main__':
    for arg in sys.argv[1:]:
        if arg=='batch':
            for s in [3407,42,2026]:
                while not (main_folder(s)/'complete.json').exists() or not (Path('results/risk_sweep')/str(s)/'complete.json').exists():time.sleep(30)
                run(s)
            stats()
        elif arg=='trial':run(3407,True)
        elif arg=='stats':stats()
        else:run(int(arg))
