"""Source benchmarks. Checkpoints carry an independently fitted source-validation threshold."""
from common import *
import cv2,torch,sys,argparse
from networks import checkpoint,MODELS
from raw import evaluate_rows,Output
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
cv2.setNumThreads(0)
def outcome(args):
    row,p,thr,kind=args
    rgb,gt=read_pair(row)
    pred=(p>=thr).astype('uint8')
    return evaluate_rows(row,rgb,gt,{kind:pred},kind,probs={kind:p},thresholds={kind:thr})
def segmented_base(row):
    from paired import unpack,cachekey
    folder,thr=BASE
    return outcome((row,unpack(folder/cachekey(row))[0],thr,'segformer'))
def identical_source(root,seed,rows,workers):
    from paired import directory,model_hash
    global BASE
    folder=directory('segformer',seed)
    meta=read_json(folder/'meta.json')
    assert meta['checkpoint']==model_hash('segformer',seed)
    BASE=folder,meta['thr']
    with Output(root) as out,ProcessPoolExecutor(workers) as pool:
        for values in pool.map(segmented_base,rows,chunksize=4):out.write(values)
        assert len(rows)==out.count
        out.finish(dict(model='segformer',seed=seed,threshold=meta['thr'],epoch=meta['epoch'],base_reference='self',
                        new_break_applicable=False,input='identical paired bicubic probabilities',checkpoint=meta['checkpoint']))
def view(row,kind):
    if kind=='finetune':
        return cv2.cvtColor(cv2.imread('cache/sr/real/'+row['id']+'.png'),cv2.COLOR_BGR2RGB)
    x,_=read_pair(row)
    return x if kind=='upper_hr' else up(degrade(x,row['id']))
@torch.inference_mode()
def run(kind,seed,fast=False,devonly=False,workers=8):
    torch_setup(seed,.48 if kind in ['facs','geo'] else .28)
    assert (Path('runs')/kind/str(seed)/'done.json').exists()
    folder=Path('results')/('development' if devonly else 'segmentation')/kind/str(seed)
    if fast:folder=Path('tmp/trial_eval')/kind/str(seed)
    if (folder/'complete.json').exists() and not fast:return
    # Workers initially forked on CPU, never initialise CUDA in subprocesses.
    rows=select(['val','dev'] if devonly else ['val','dev','test','external'])
    if fast:rows=select('val')[:24]
    if kind=='segformer' and not fast and not devonly and Path(f'results/main/segformer_x4_plain_real/{seed}/complete.json').is_file():
        return identical_source(folder,seed,rows,workers)
    base='segformer' if kind in ('upper_hr','finetune') else kind
    net,blob=checkpoint(base,seed,run=Path('runs')/kind/str(seed))
    if kind!='geo':net.to(memory_format=torch.channels_last)
    bs=2 if kind in ['facs','geo'] else 8
    timings=[];t0=time.monotonic()
    with Output(folder) as out,ProcessPoolExecutor(workers) as pool,ThreadPoolExecutor(4) as reads:
        pending=[]
        for i in range(0,len(rows),128):
            space(9.5)
            block=rows[i:i+128];it=reads.map(lambda r:view(r,kind),block)
            for j in range(0,len(block),bs):
                sub=block[j:j+bs]
                batch=torch.as_tensor(np.stack([next(it) for _ in sub]),device='cuda')
                s=time.perf_counter()
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    z=net(input_tensor(batch))
                p=(z[:,0].sigmoid()*255).round().byte().cpu().numpy()
                timings.append((time.perf_counter()-s)*1000/len(sub))
                for k,r in enumerate(sub):
                    pending.append(pool.submit(outcome,(r,p[k],blob['thr'],kind)))
                while len(pending)>64:out.write(pending.pop(0).result())
            if i%512==0:print(kind,seed,i+len(block),len(rows),round(time.perf_counter()-t0,1),flush=True)
        for future in pending:out.write(future.result())
        assert out.count==len(rows)
        out.finish(dict(model=kind,seed=seed,threshold=blob['thr'],epoch=blob['epoch'],batch=bs,median_ms_per_image=float(np.median(timings)),
                        seconds=time.perf_counter()-t0,peak_MB=torch.cuda.max_memory_allocated()/1e6,base_reference='self',new_break_applicable=False))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('kind',choices=MODELS+['upper_hr','finetune'])
    p.add_argument('seed',type=int);p.add_argument('--trial',action='store_true');p.add_argument('--devonly',action='store_true')
    a=p.parse_args()
    run(a.kind,a.seed,a.trial,a.devonly)
