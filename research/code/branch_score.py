"""Score the paired 2x2 study. Optional base and FT mask verification happens after inference."""
from common import *
from branch_data import STUDY,fix,folder,sha,stamp
from branch_fit import POSTS,OBJECTIVES,CELLS,load_final
from paired import directory,unpack,cachekey,model_hash
from examples import inputs_from_arrays
from operations import apply
from policy import to_inputs,choose,deployed_rank
from learn import load_heads
from raw import Output,evaluate_rows
from predictions import Reader,Writer
from budgets import main_folder
import pandas as pd,torch,cv2,sys
from concurrent.futures import ProcessPoolExecutor
DEV=Path('results/branch_development')
TEST=Path('results/branch_evaluation')
METHODS=['bicubic','real','finetune','crackpath','transfer_only',*CELLS]
def begin(seed,mode):
    global PRE,POST,THR,NETS,STD,REF,FT,OPT
    torch.set_num_threads(1);cv2.setNumThreads(0)
    PRE=directory('segformer',seed)
    POST=Path('tmp/branch_try')/str(seed) if mode=='trial' else folder(seed)
    THR=read_json(POST/'meta.json')['thr']
    STD=load_heads(seed,replay=False)
    NETS={k:load_final(seed,k,trial=mode=='trial') for k in CELLS}
    OPT=read_json('runs/crackpath2/release.json')['search']
    assert OPT['mix']==.3 and OPT['safety']==0
    has_base=(main_folder(seed)/'complete.json').exists()
    baseline=Path('results/segmentation/finetune')/str(seed)
    assert mode!='test' or (has_base and (baseline/'complete.json').exists())
    REF=Reader(main_folder(seed)) if has_base else None
    FT=Reader(baseline) if (baseline/'complete.json').exists() else None
@torch.inference_mode()
def infer(p,q,f,g,qs,gs,lr,thr,nets,standard,settings):
    pred={};detail={}
    for post,alt,features in [('shared',q,g),('specialized',qs,gs)]:
        graph,ops,base,direct=inputs_from_arrays(p,alt,f,features,lr,thr)
        if post=='shared':
            pred['bicubic']=base;pred['real']=direct;reference='crackpath'
        else:
            np.testing.assert_array_equal(pred['bicubic'],base)
            pred['finetune']=direct;reference='transfer_only'
        b=to_inputs([graph])
        detail['regions_'+post]=len(graph['nodes'])
        detail['candidates_'+post]=len(graph['sets'])
        for k in [reference,*[post+'_'+i for i in OBJECTIVES]]:
            model,gate=standard if k==reference else nets[k]
            val=gate(b['pre'],b['raw'])
            rank=deployed_rank(val)
            bits,score=choose(model,b,settings)
            plan=int(bits.item())
            pred[k]=apply(base,ops,plan)
            detail.update({'bits_'+k:plan,'score_'+k:float(score[0]),'policy_'+k:float(rank[0])})
    assert detail['policy_crackpath']==detail['policy_transfer_only']
    return {m:pred[m] for m in METHODS},detail
def score(row):
    uid=row['id']
    p,q,f,g=unpack(PRE/cachekey(row))
    p1,qs,f1,gs=unpack(POST/cachekey(row))
    assert np.array_equal(p,p1) and np.array_equal(f,f1)
    rgb,y=read_pair(row);lr=degrade(rgb,uid)
    t=time.monotonic();pred,d=infer(p,q,f,g,qs,gs,lr,THR,NETS,STD,OPT)
    meta=dict(id=uid,ds=row['ds'],split=row['split'],seconds=time.monotonic()-t,**d)
    if REF:
        for k in ('bicubic','real','crackpath'):
            if (uid,k) in REF.mapping:assert np.array_equal(pred[k],REF.read(uid,k)),(uid,k)
    meta['ft_px_diff']=int(np.count_nonzero(pred['finetune']!=FT.read(uid,'finetune'))) if FT else -1
    return evaluate_rows(row,rgb,y,pred,'bicubic',meta=meta)
def run(seed,mode):
    if mode=='trial':
        dest=Path('tmp/branch_scores')/str(seed)
        rows=select(['val','dev'])[:64]
        seal='trial'
    elif mode=='dev':
        fix()
        dest=DEV/str(seed)
        rows=select(['val','dev'])
        seal=sha(STUDY/'plan.json')
    else:
        assert mode=='test'
        seal=freeze(check=True)
        rows=select(['test','external'])
        dest=TEST/str(seed)
    if (dest/'complete.json').exists() and mode!='trial':
        assert read_json(dest/'complete.json')['design']==seal
        return
    t0=time.monotonic()
    with Output(dest) as out, ProcessPoolExecutor(5,initializer=begin,initargs=(seed,mode)) as pool:
        if out.masks is None:out.masks=Writer(dest,out.stack)
        different=0;pixels=0;checked=0
        for i,item in enumerate(pool.map(score,rows,chunksize=4)):
            out.write(item)
            if item[2]['ft_px_diff']>=0:
                checked+=1
                different+=int(item[2]['ft_px_diff']>0);pixels+=item[2]['ft_px_diff']
            if i%500==0:print(mode,seed,i,len(rows),round(time.monotonic()-t0,1),round(space(10),1),flush=True)
        assert out.count==len(rows) and out.nrows==len(METHODS)*len(rows)
        out.finish(dict(seed=seed,mode=mode,design=seal,methods=METHODS,seconds=time.monotonic()-t0,ft_checked=checked,
                        ft_changed_images=different,ft_changed_pixels=pixels,primary=False))
    print('FT mask recheck',seed,checked,different,pixels,flush=True)
def freeze(check=False):
    fix()
    common=STUDY/'seal.json'
    if check:assert common.exists()
    files=[STUDY/'plan.json',Path('runs/crackpath2/gate.json'),Path('runs/crackpath2/release.json')]
    for seed in SEEDS:
        for name in CELLS:
            root=STUDY/str(seed)/name
            assert read_json(root/'done.json')['joint']==sha(root/'joint.pt')
            files.extend(root/k for k in ('joint.pt','config.json','done.json'))
        files.extend(Path('runs')/k/str(seed)/'best.pt' for k in ['finetune','segformer'])
        files.extend([STUDY/str(seed)/'pairs/paired_meta.json',DEV/str(seed)/'complete.json',DEV/str(seed)/'images.csv.gz'])
    values={str(f):sha(f) for f in files}
    if common.exists():
        assert values==read_json(common)['files']
    else:
        write_json(common,dict(stamp=stamp(),files=values,cells=CELLS,select=False,summary='Keep all conditions. No changes to the primary experiment.'))
    return sha(common)
if __name__=='__main__':
    key=sys.argv[1]
    if key=='trial':run(3407,'trial')
    elif key=='seal':print(freeze())
    elif key in ['dev','test']:run(int(sys.argv[2]),key)
    else:raise ValueError(key)
