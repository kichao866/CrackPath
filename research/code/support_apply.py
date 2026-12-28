"""Frozen support expansion and pre-restoration rankers. No per-collection calibration."""
from support_rules import *
from support_dev import sha,now,read_model,freeze,choose_rule
from confirm_data import MANIFEST,EVIDENCE
from confirm_pairs import target
from protocol import PROTOCOL,search_file
from paired import directory,cachekey,unpack
from budgets import main_folder
from operations import make_graph,geometric
from predictions import Reader,Writer
from raw import Output,evaluate_rows
from concurrent.futures import ProcessPoolExecutor
import pandas as pd,torch,sys
REPEAT=['bicubic','real','union','crackpath','geometry']
SPLITS={'dev':DEV,'test':TEST,'confirm':VERIFY}
PREDNAMES=['utility','iou','recovered','broken','wrong','fixed']
def seal():
    assert PROTOCOL==2
    plan=freeze();rule=choose_rule()
    files=[DIR/'selected.json',DIR/'details.csv',MANIFEST,EVIDENCE,Path('results/audit/confirmation_archives.json'),search_file()]
    for name in ['confirm_fetch','confirm_data','confirm_pairs','support_apply','support_stats','eval_graph','policy','paired','predictions','raw']:
        files.append(Path('code')/(name+'.py'))
    for s in SEQUENCE:
        root=DIR/str(s)
        obj=read_json(root/'done.json')
        assert obj['seed']==s and obj['rule']==rule and obj['weights']==sha(root/'trees.npz')
        for name in ['done.json','trees.npz','training.npz','development.npz']:files.append(root/name)
        for name in ['complete.json','decisions.csv.gz']:files.append(main_folder(s)/name)
    cfg=dict(plan=plan,rule=rule,files={str(f):sha(f) for f in files},methods=MODES,assignment=RANKERS,
       partition='support_dev uses released graph search, not the pre-calibration mi=0.5 used in development.npz')
    k=DIR/'seal.json'
    if k.exists():
        old=read_json(k);old.pop('locked_utc');assert old==cfg
    else:
        assert not any((x/str(s)/'complete.json').exists() for x in SPLITS.values() for s in SEQUENCE)
        write_json(k,dict(locked_utc=now(),**cfg))
    return sha(k)
def init(s,stage,trial,stamp):
    global FOLDER,K,RULE,TREE,READER,DEC,NET,SEED
    cv2.setNumThreads(0);torch.set_num_threads(1)
    SEED=s
    TREE=read_model(s)
    RULE=read_json(DIR/'selected.json')['selected']
    FOLDER=target(s) if stage=='confirm' else directory('segformer',s)
    meta=read_json(FOLDER/'meta.json');K=meta['thr']
    if stage=='confirm' or trial:
        from eval_graph import context
        NET=context(FOLDER,s,read_json(search_file()),'transfer')
    if stage=='confirm':
        assert meta['seal']==stamp
        READER=None
    else:
        READER=Reader(main_folder(s))
        DEC=pd.read_csv(main_folder(s)/'decisions.csv.gz').set_index('id').to_dict('index')
        if not trial:NET=None
def evaluate(r):
    k=r['id'];x,y=read_pair(r);lr=degrade(x,k)
    p,q,f,h=unpack(FOLDER/cachekey(r))
    if NET is not None:
        from eval_graph import inference
        ref,_,_,d=inference(NET,r,x)
        if READER is not None:
            for name in ['n_nodes','n_edges','bits_crackpath','budget','random','direct_gain','cost_ms']:
                np.testing.assert_allclose(DEC[k][name],d[name],atol=5.e-8,rtol=1.e-7)
    else:d=DEC[k]
    t=time.perf_counter()
    z,width,area=pre_only(p,f,lr,K)
    scores=infer_ranks(TREE,z[None],np.array([d['cost_ms']]))
    pre_ms=(time.perf_counter()-t)*1.e3
    g,o,a,b=make_graph(p,q,f,h,lr,K)
    assert len(g['nodes'])==d['n_nodes'] and len(g['edges'])==d['n_edges']
    bit=int(d['bits_crackpath'])
    assert 0<=bit<(1<<len(g['nodes']))
    edited=apply(a,o,bit)
    geom=geometric(a,b)
    out,diag=masks(p,q,K,o,a,edited,geom,width,area,RULE)
    assert diag['new_pixels']==diag['listed']+diag['unlisted']
    if NET is not None:
        for name in ['bicubic','real','crackpath']:np.testing.assert_array_equal(ref[name],out[name])
    if READER is not None:
        for name in REPEAT:np.testing.assert_array_equal(READER.read(k,name),out[name])
    meta=dict(id=k,ds=r['ds'],split=r['split'],group=r['group'],seed=SEED,bits_crackpath=bit,
          n_nodes=d['n_nodes'],n_edges=d['n_edges'],random=d['random'],direct_gain=d['direct_gain'],budget=d['budget'],
          cost_ms=d['cost_ms'],pre_features_and_trees_cpu_ms=pre_ms,**diag)
    for m,vals in scores.items():
        for key in ('regressed','adjusted'):meta[m+'_'+key]=float(vals[key][0])
        for key,value in zip(PREDNAMES,vals['values'][0]):meta[m+'_estimated_'+key]=float(value)
    return evaluate_rows(r,x,y,out,'bicubic',meta=meta)
def run(s,stage,trial=False):
    assert not trial or stage=='dev'
    stamp='trial' if trial else seal()
    dest=(Path('tmp/support_eval') if trial else SPLITS[stage])/str(s)
    if not trial and (dest/'complete.json').exists():
        assert read_json(dest/'complete.json')['seal']==stamp
        return
    rows=read_json(MANIFEST) if stage=='confirm' else select(['val','dev'] if stage=='dev' else ['test','external'])
    if trial:rows=rows[:32]+rows[-32:]
    if stage=='confirm':
        assert all((target(s)/cachekey(r)).is_file() for r in rows)
    t=time.monotonic()
    with Output(dest) as out,ProcessPoolExecutor(5,initializer=init,initargs=(s,stage,trial,stamp)) as pool:
        if out.masks is None:out.masks=Writer(dest,out.stack)
        for i,result in enumerate(pool.map(evaluate,rows,chunksize=4)):
            out.write(result)
            if (i+1)%500==0:print('support',stage,s,i+1,len(rows),round(time.monotonic()-t,2),round(space(10),2),flush=True)
        assert len(rows)==out.count
        out.finish(dict(stage=stage,seed=s,trial=trial,methods=MODES,seconds=time.monotonic()-t,seal=stamp,
                   protocol=PROTOCOL,params=read_json(search_file()),threshold=read_json(directory('segformer',s)/'meta.json')['thr']))
    print('scored',stage,s,len(rows),flush=True)
if __name__=='__main__':
    for cmd in sys.argv[1:]:
        if cmd=='trial':run(3407,'dev',True)
        elif cmd=='seal':print('sealed',seal(),flush=True)
        elif cmd in SPLITS:
            for s in SEQUENCE:run(s,cmd)
        else:raise ValueError(cmd)
