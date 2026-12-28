"""Full and transfer evaluations with a strict pre-SR policy boundary. Post-SR quantities never enter ranking."""
from common import *
from protocol import DEV_ROOT,search_file,PROTOCOL
from paired import directory,unpack,cachekey,build,model_hash,checkpoint
import argparse,sys,torch,cv2,zstandard
from concurrent.futures import ProcessPoolExecutor,ThreadPoolExecutor
from operations import make_graph,apply,budget_inputs,geometric
from policy import to_inputs,choose,policy_scores,adjust_node
from raw import evaluate_rows,Output
from learn import load_heads,load_direct,VARIANTS
import fusion
cv2.setNumThreads(0)
def extra_input(folder,row):
    p,q,*_=unpack(folder/cachekey(row))
    rgb,_=read_pair(row)
    return np.stack((p,q)),degrade(rgb,row['id'])
@torch.inference_mode()
def fusion_direct(seed,rows,folder):
    """Run learned fusion and native-low-resolution direct inference separately from graph search."""
    path=folder/'extras';path.mkdir(exist_ok=True)
    use=[row for row in rows if not (path/cachekey(row)).exists()]
    if not use:return
    gate,cut=fusion.load(seed,'cuda')
    net,meta=checkpoint('segformer',seed)
    direct_meta=read_json(Path('runs/direct_lr')/str(seed)/'calibration.json')
    assert direct_meta['checkpoint']==model_hash('segformer',seed)
    write_json(path/'meta.json',dict(learned_fusion=cut,direct_lr=direct_meta['thr']))
    with ThreadPoolExecutor(5) as pool:
        for i in range(0,len(use),128):
            block=use[i:i+128];it=pool.map(lambda r:extra_input(folder,r),block)
            for j in range(0,len(block),8):
                sub=block[j:j+8]
                probs,lr=zip(*(next(it) for _ in sub))
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    a=gate(torch.as_tensor(np.stack(probs),device='cuda'))
                    b=net(input_tensor(torch.as_tensor(np.stack(lr),device='cuda')))
                    b=torch.nn.functional.interpolate(b,(512,512),mode='bilinear',align_corners=False)
                y=(torch.cat((a,b),1).sigmoid()*255).round().byte().cpu().numpy()
                for k,r in enumerate(sub):
                    tmp=path/(cachekey(r)+'.part')
                    tmp.write_bytes(zstandard.ZstdCompressor(level=2).compress(y[k].tobytes()))
                    tmp.replace(path/cachekey(r))
def context(folder,seed,params,mode):
    torch.set_num_threads(1)
    heads,gate=load_heads(seed)
    direct=load_direct(seed)
    ctx=dict(folder=folder,seed=seed,params=params,mode=mode,meta=read_json(folder/'meta.json'),gate=gate,direct=direct,heads={'full':heads})
    if mode=='main':
        ctx['altgates']={}
        for v in VARIANTS:
            if v!='full':
                net,p=load_heads(seed,v)
                ctx['heads'][v]=net;ctx['altgates'][v]=p
        ctx['heads']['separate'],_=load_heads(seed,'full','graph')
        ctx['extras']=read_json(folder/'extras/meta.json')
    return ctx
def init_cpu(folder,seed,params,mode):
    global CTX
    cv2.setNumThreads(0)
    CTX=context(folder,seed,params,mode)
def pre_only(ctx,lr,p0,latent0):
    pre,raw=budget_inputs(lr,p0,latent0,ctx['meta']['thr'])
    inp={k:torch.from_numpy(v[None]) for k,v in [('pre',pre),('raw',raw)]}
    scores=policy_scores(ctx['gate'],ctx['direct'],inp)
    return pre,raw,{k:float(v.item()) for k,v in scores.items()}
@torch.inference_mode()
def inference(ctx,row,rgb):
    # Deliberately accepts no ground truth. The offline budget table uses a precomputed counterfactual
    # for every image. deployment.py exercises true conditional execution.
    start=time.perf_counter()
    folder=ctx['folder'];meta=ctx['meta'];thr=meta['thr'];mode=ctx['mode']
    p,q,f,g=unpack(folder/cachekey(row))
    lr=degrade(rgb,row['id'],meta['scale'],meta['mode'])
    pstart=time.perf_counter()
    pre,raw,scores=pre_only(ctx,lr,p,f)
    decision=dict(id=row['id'],ds=row['ds'],split=row['split'],group=row['group'],**scores,
                  random=digest(str(ctx['seed'])+'|'+row['id'])/2**32,pre_cpu_ms=(time.perf_counter()-pstart)*1000.)
    start=time.perf_counter()
    graph,ops,a,b=make_graph(p,q,f,g,lr,thr)
    graph.update(pre=pre,global_x=raw)
    d=to_inputs([graph])
    decision.update(n_nodes=len(graph['nodes']),n_edges=len(graph['edges']),candidates=len(graph['sets']),diff=int((a!=b).sum()),represented=int((ops>0).sum()))
    plans={};net=ctx['heads']['full']
    z=net.encode(**{k:d[k] for k in ('x','edge','pair','n','e')})
    bit,score=choose(net,d,ctx['params'],z,'multi')
    plans['crackpath']=int(bit.item())
    decision.update(estimated_u=float(score.item()),local_ms=1000.*(time.perf_counter()-start),chosen_nodes=plans['crackpath'].bit_count())
    restored='swinir' if meta['restore']=='swin' else 'real'
    preds={'bicubic':a,restored:b};probs={'bicubic':p,restored:q}
    thresholds={'bicubic':thr,restored:thr}
    if mode in ('main','dev'):
        for name in ['pair','independent']:
            plans[name]=int(choose(net,d,ctx['params'],z,name)[0].item())
        preds.update(union=a|b,closing=cv2.morphologyEx(a,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(7,7))),
                     geometry=geometric(a,b))
        probs.update(union=np.maximum(p,q),closing=cv2.morphologyEx(p,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(7,7))))
        # Geometric links have only a binary decision. Assign an added link exactly
        # the operating-point score, the least confidence that preserves this edit.
        probs['geometry']=np.where(preds['geometry']!=a,np.uint8(thr),p)
        thresholds.update(union=thr,closing=thr,geometry=thr)
    if mode=='main':
        extras=np.frombuffer(zstandard.ZstdDecompressor().decompress((folder/'extras'/cachekey(row)).read_bytes()),dtype='uint8').reshape(2,512,512)
        for i,name in enumerate(['learned_fusion','direct_lr']):
            thresholds[name]=ctx['extras'][name];probs[name]=extras[i]
            preds[name]=(extras[i]>=thresholds[name]).astype('uint8')
        for v,other in ctx['heads'].items():
            if v=='full':continue
            plans[v]=int(choose(other,d,ctx['params'])[0].item())
        from policy import deployed_rank
        for v,gate in ctx['altgates'].items():
            decision['rank_'+v]=float(deployed_rank(gate(d['pre'],d['raw'])).item())
    for name,bits in plans.items():
        selected=apply(a,ops,bits)
        decision['bits_'+name]=bits
        preds[name]=selected
        # Continuous extension of the exact binary operation using the selected source's confidence.
        if name in ('crackpath','pair','independent','no_I','no_state','matched','no_graph','plain','separate'):
            probs[name]=np.where(selected!=a,q,p);thresholds[name]=thr
    return preds,probs,thresholds,decision
def one(row):
    rgb,y=read_pair(row)
    masks,probs,thresholds,decision=inference(CTX,row,rgb)
    return evaluate_rows(row,rgb,y,masks,'bicubic',meta=decision,probs=probs,thresholds=thresholds)
def run(a):
    seed=a.seed;kind=a.backbone
    folder=directory(kind,seed,a.scale,a.degradation,a.sr)
    condition=f'{kind}_x{a.scale}_{a.degradation}_{a.sr}'
    dest=Path('results')/(DEV_ROOT if a.mode=='dev' else a.mode)/condition/str(seed)
    if a.trial:dest=Path('tmp/graph_eval')/condition/str(seed)
    if (dest/'complete.json').exists() and not a.trial:return
    if a.mode=='main' and PROTOCOL==2:
        from decision_replay import controls
        controls(seed)
    if a.mode=='dev':rows=select(['val','dev'])
    elif a.mode=='main':rows=select(['val','dev','test','external'])
    elif a.sr=='swin':rows=select(['val','test','external']) # source calibration of the equal-FP diagnostic
    else:rows=select(['test','external'])
    if a.trial:rows=select('val')[:24]+select('dev')[:16]
    if a.mode=='dev':params=dict(mix=.5,l2=0.,sign=0.,edge_scale=1.)
    else:params=read_json(search_file())
    if not a.cached:
        torch_setup(seed,.29)
        assert (Path('runs')/kind/str(seed)/'done.json').exists()
        build(kind,seed,rows,a.scale,a.degradation,a.sr,8)
        if a.mode=='main':fusion_direct(seed,rows,folder)
        torch.cuda.empty_cache()
    assert model_hash(kind,seed)==read_json(folder/'meta.json')['checkpoint']
    torch.set_num_threads(1)
    t0=time.monotonic()
    with Output(dest) as output,ProcessPoolExecutor(a.workers,initializer=init_cpu,initargs=(folder,seed,params,a.mode)) as pool:
        for i,result in enumerate(pool.map(one,rows,chunksize=4)):
            output.write(result)
            if (i+1)%250==0:print('scored',i+1,len(rows),round(time.monotonic()-t0,2),round(space(),1),flush=True)
        assert len(rows)==output.count
        output.finish(dict(condition=condition,seed=seed,model=kind,params=params,protocol=PROTOCOL,seconds=time.monotonic()-t0,threshold=read_json(folder/'meta.json')['thr']))
    if a.clean and not a.trial and a.mode=='transfer':
        assert folder.resolve().parent==(ROOT/'cache/pairs').resolve()
        assert condition!='segformer_x4_plain_real'
        for p in folder.glob('*.zst'):p.unlink()
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('seed',type=int);p.add_argument('--mode',choices=['dev','main','transfer'],default='dev')
    p.add_argument('--degradation',default='plain');p.add_argument('--scale',default=4,type=int)
    p.add_argument('--sr',default='real',choices=['real','swin']);p.add_argument('--backbone',default='segformer')
    p.add_argument('--workers',type=int,default=10);p.add_argument('--trial',action='store_true')
    p.add_argument('--cached',action='store_true');p.add_argument('--clean',action='store_true')
    run(p.parse_args())
