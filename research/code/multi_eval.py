"""Run both image-level specialists and operation policies. The new-break reference stays within a pair."""
from multi_graph import graph_lock,ROOT_M,ORDER,FITS,ARMS,folder,EXPOSURES,load,data_folder,cache_path,now,fingerprint,MANIFEST
from common import *
from paired import unpack,cachekey
from support_rules import eligible,pre_only,extension
from operations import make_graph,apply,budget_inputs,geometric
from policy import choose,policy_scores,to_inputs
from protocol import PROTOCOL,search_file
from learn import load_heads,load_direct
from raw import Output,evaluate_rows
from predictions import Reader,Writer
from concurrent.futures import ProcessPoolExecutor
import torch,cv2,sys
METHODS=['bicubic','real','union','geometry','transferred','adapted','expanded','expanded_no_graph']
OUT={k:Path('results/multiscale_'+k) for k in ('dev','test','confirm')}
def seal():
    frozen=graph_lock()
    assert PROTOCOL==2
    files=[Path('code')/k for k in ['multi_eval.py','multi_stats.py','multi_execute.py','raw.py','predictions.py','analysis_tables.py']]
    files+=[search_file(),ROOT_M/'exposures.json',Path('runs/support/selected.json'),Path('runs/support/sensitivity.json')]
    for s in ORDER:
        for a in ARMS:
            f=folder(a,s)
            assert read_json(f/'done.json')['epochs']==6
            files.extend([f/'best.pt',f/'config.json',f/'done.json'])
        for ex in EXPOSURES:
            d=data_folder(ex,s);q=read_json(d/'done.json')
            assert q['plan']==frozen
            assert read_json(d/'paired_meta.json')['checkpoint']==fingerprint(folder(ex+'_bi',s)/'best.pt')
            assert read_json(d/'paired_meta.json')['second']==fingerprint(folder(ex+'_sr',s)/'best.pt')
            files.extend([d/'config.json',d/'done.json',d/'paired_meta.json'])
            for k,v in q['weights'].items():
                src=d/(k+'.pt');assert fingerprint(src)==v;files.append(src)
            for split in ['train','val','dev']:files.append(d/(split+'.npz'))
    spec=dict(graph_plan=frozen,code={str(p):fingerprint(p) for p in files},methods=METHODS)
    p=ROOT_M/'seal.json'
    if p.exists():
        old=read_json(p);old.pop('locked_utc')
        assert old==spec
    else:
        assert all(not any(base.glob('*/*/complete.json')) for base in OUT.values())
        assert not any(Path('results/confirmatory').glob('*/complete.json'))
        write_json(p,dict(locked_utc=now(),**spec))
    return fingerprint(p)
def init(ex,s,stage,trial):
    global FOLDER,CUT,NET,PREV,PARS,RULE,OLD,S
    torch.set_num_threads(1);cv2.setNumThreads(0)
    S=s
    FOLDER=Path('tmp/multi_graph')/str(s) if trial else cache_path(ex,s)
    CUT=read_json(FOLDER/'meta.json')['thr']
    NET=load(ex,s,trial)
    PREV=(*load_heads(s),load_direct(s))
    PARS=read_json(search_file());RULE=read_json('runs/support/selected.json')['selected']
    OLD=Reader(Path('results/segmentation/finetune')/str(s)) if ex=='native' and stage!='confirm' else None
@torch.inference_mode()
def infer(k,x):
    p,q,f,h=unpack(FOLDER/(k+'.zst'));lr=degrade(x,k)
    # Only the first stream is visible when computing the allocation score.
    pre,raw=budget_inputs(lr,p,f,CUT)
    pre_inputs={key:torch.from_numpy(v[None]) for key,v in [('pre',pre),('raw',raw)]}
    _,w,size=pre_only(p,f,lr,CUT)
    inc=eligible(w,size,RULE)
    dec=dict(random=digest(str(S)+'|'+k)/2**32,width=w,pre_area=size,trigger=int(inc))
    for code,(_,gate,direct) in [('transferred',PREV),('adapted',NET)]:
        d=policy_scores(gate,direct,pre_inputs)
        for name,val in d.items():dec[code+'_'+name]=val.item()
    graph,ops,a,b=make_graph(p,q,f,h,lr,CUT)
    graph.update(pre=pre,global_x=raw)
    z=to_inputs([graph])
    preds=dict(bicubic=a,real=b,union=a|b,geometry=geometric(a,b))
    dec.update(n_nodes=len(graph['nodes']),n_edges=len(graph['edges']),n_sets=len(graph['sets']))
    for method,net in [('transferred',PREV[0]),('adapted',NET[0])]:
        flag,score=choose(net,z,PARS)
        bits=int(flag.item());assert 0<=bits<(1<<dec['n_nodes'])
        dec['bits_'+method]=bits;dec['estimated_'+method]=float(score.item())
        preds[method]=apply(a,ops,bits)
    extra=extension(p,q,CUT,RULE['alpha']) if inc else np.zeros_like(a)
    preds.update(expanded=preds['adapted']|extra,expanded_no_graph=a|extra)
    assert list(preds)==METHODS
    assert not np.any((preds['expanded']!=preds['adapted'])&(1-b))
    # Continuation of the selected per-pixel confidence for equal-FP diagnostics.
    probs=dict(bicubic=p,real=q,union=np.maximum(p,q),geometry=np.where(preds['geometry']!=a,np.uint8(CUT),p))
    for code in ['transferred','adapted','expanded','expanded_no_graph']:
        probs[code]=np.where(preds[code]!=a,q,p)
    if OLD is not None:
        np.testing.assert_array_equal(OLD.read(k,'finetune'),b)
    return preds,probs,dec
def item(r):
    rgb,y=read_pair(r)
    masks,probs,d=infer(r['id'],rgb)
    meta={k:r[k] for k in ['id','ds','group','split']};meta.update(d)
    return evaluate_rows(r,rgb,y,masks,'bicubic',meta=meta,probs=probs,thresholds={k:CUT for k in METHODS})
def run(ex,s,stage,trial=False):
    assert not trial or stage=='dev'
    stamp='trial' if trial else seal()
    target=Path('tmp/multi_eval') if trial else OUT[stage]
    dest=target/ex/str(s)
    if not trial and (dest/'complete.json').exists():
        assert read_json(dest/'complete.json')['seal']==stamp
        return
    rows=read_json(MANIFEST) if stage=='confirm' else select(['val','dev'] if stage=='dev' else ['test','external'])
    if trial:rows=rows[:64]
    base=Path('tmp/multi_graph')/str(s) if trial else cache_path(ex,s)
    assert all((base/cachekey(r)).is_file() for r in rows)
    t=time.monotonic()
    with Output(dest) as out,ProcessPoolExecutor(5,initializer=init,initargs=(ex,s,stage,trial)) as pool:
        if out.masks is None:out.masks=Writer(dest,out.stack)
        for j,v in enumerate(pool.map(item,rows,chunksize=4)):
            out.write(v)
            if j%500==499:print('multi',ex,s,stage,j+1,len(rows),round(time.monotonic()-t,2),round(space(10.2),1),flush=True)
        assert out.count==len(rows)
        out.finish(dict(methods=METHODS,trial=trial,stage=stage,seed=s,exposure=ex,seal=stamp,protocol=PROTOCOL,
              seconds=time.monotonic()-t,threshold=read_json(base/'meta.json')['thr']))
    if stage=='test' and not trial:
        assert base.parent.resolve()==(ROOT/'cache/multiscale'/ex).resolve()
        for r in rows:(base/cachekey(r)).unlink()
    print('evaluation complete',ex,s,stage,flush=True)
if __name__=='__main__':
    if sys.argv[1]=='seal':print(seal())
    elif sys.argv[1]=='trial':run('native',3407,'dev',True)
    else:run(sys.argv[2],int(sys.argv[3]),sys.argv[1])
