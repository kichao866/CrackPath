"""New noise stress on source validation and CFD. No model selection here."""
from noise_gate import *
from paired import pack,cachekey,unpack,checkpoint,model_hash,encode,batch_restore,restore_model
from predictions import Reader,Writer
from protocol import PROTOCOL,search_file
from raw import Output,evaluate_rows
import eval_graph as model
import torch
from concurrent.futures import ThreadPoolExecutor
import argparse
def records(trial):
    v=select(['val','dev'])
    assert len(v)==526 and sum(r['split']=='dev' for r in v)==118
    if trial:
        allrows=select(['val','dev','test','external'])
        start=next(i for i in range(0,len(allrows)-31,8) if all(r['split']=='val' for r in allrows[i:i+32]))
        return allrows[start:start+32]
    return v
def prefix(k,s):
    assert k in (*MODES_EXTRA,'plain') and s in SEEDS
    return Path('cache/noise_shift')/k/str(s)
def target(k,s):
    if k=='plain':return Path('tmp/noise_trial')/str(s)
    return ROOT_OUT/k/str(s)
def rgb_only(r,k):
    x=extra(photo(r),r['id'],k)
    return up(x),x
def binding(s,k):
    assert PROTOCOL==2
    return dict(seed=s,challenge=k,model_sha256=model_hash('segformer',s),noise_lock='trial' if k=='plain' else check_lock(),
                learned_gate='trial' if k=='plain' else sha(WEIGHT))
def as_input(r,k):
    b,x=rgb_only(r,k)
    return b,x,hashlib.sha256(x.tobytes()).hexdigest()
@torch.inference_mode()
def pairs(s,k):
    trial=k=='plain'
    if not trial:load_gate()
    entries=records(trial)
    folder=prefix(k,s);folder.mkdir(exist_ok=True,parents=True)
    torch_setup(s,.17)
    net,blob=checkpoint('segformer',s);sr=restore_model('real')
    # The evaluator receives the already degraded LR tile. Its scale=1,plain stage
    # is the identity; the actual degradation and 4x factor are in the saved record.
    meta=dict(**binding(s,k),scale=1,mode='plain',actual_scale=4,restore='real',thr=int(blob['thr']))
    if (folder/'meta.json').exists():assert read_json(folder/'meta.json')==meta
    else:write_json(folder/'meta.json',meta)
    t=time.monotonic();digests={};pending=[]
    with ThreadPoolExecutor(3) as pool, ThreadPoolExecutor(2) as writers:
        for i in range(0,len(entries),128):
            temp=entries[i:i+128];space(11.5)
            it=pool.map(lambda row:as_input(row,k),temp)
            for j in range(0,len(temp),8):
                block=temp[j:j+8]
                pre,lr,ids=zip(*(next(it) for _ in block))
                hi=torch.as_tensor(np.stack(pre),device='cuda')
                after=batch_restore(sr,'real',torch.as_tensor(np.stack(lr),device='cuda'))
                a,f=encode(net,hi);b,g=encode(net,after)
                a,b,f,g=[v.cpu().numpy() for v in (a,b,f,g)]
                for h,r in enumerate(block):
                    digests[r['id']]=ids[h]
                    pending.append(writers.submit(pack,folder/cachekey(r),a[h],b[h],f[h],g[h]))
                    if len(pending)>12:pending.pop(0).result()
        for p in pending:p.result()
    assert len(digests)==len(entries)
    write_json(folder/'observations.json',digests)
    print('new pairs',s,k,len(entries),round(time.monotonic()-t,1),int(torch.cuda.max_memory_allocated()/2**20),flush=True)
def start_worker(folder,s,k):
    global CTX,DIG,MODE
    torch.set_num_threads(1);cv2.setNumThreads(0)
    CTX=model.context(folder,s,read_json(search_file()),'transfer')
    DIG=read_json(folder/'observations.json');MODE=k
@torch.inference_mode()
def one(r):
    uid=r['id']
    rgb,mask=read_pair(r);lr=extra(rgb,uid,MODE)
    h=hashlib.sha256(lr.tobytes()).hexdigest()
    assert h==DIG[uid] and np.array_equal(degrade(lr,uid,1,'plain'),lr)
    preds,prob,thr,dec=model.inference(CTX,r,lr)
    assert list(preds)==['bicubic','real','crackpath']
    dec.update(noise_ticks=noise_ticks(lr),lr_sha256=h)
    return evaluate_rows(r,rgb,mask,preds,'bicubic',meta=dec,probs=prob,thresholds=thr)
def remove_pairs(s,k):
    folder=prefix(k,s);loc=target(k,s)/'complete.json'
    assert loc.exists() and read_json(loc)['seed']==s and not folder.is_symlink()
    assert folder.resolve()==ROOT/'cache/noise_shift'/k/str(s)
    for r in records(k=='plain'):
        p=folder/cachekey(r)
        assert p.resolve().parent==folder.resolve() and not p.is_symlink() and p.suffix=='.zst'
        if p.exists():p.unlink()
def check_trial(s):
    trial=target('plain',s)
    root=Path('results/main/segformer_x4_plain_real')/str(s)
    def index(d):
        with gzip.open(d/'images.csv.gz','rt') as f:return {(r['id'],r['method']):r['path_key'] for r in csv.DictReader(f)}
    a,b=index(trial),index(root);n=0
    with Reader(trial) as before,Reader(root) as after:
        for key,val in a.items():
            uid,tag=key
            m=before.read(uid,val)
            ref=after.read(uid,b[key])
            assert np.array_equal(m,ref),(uid,tag)
            n+=1
    assert n==32*3
    print('Plain replay, bit-identical masks',n)
    write_json('results/audit/noise_trial.json',dict(seed=s,images=32,compared_masks=n,changed_pixels=0,
        trial_program=sha('code/noise_shift.py'),inputs=sha('code/noise_gate.py'),predecessor=sha(root/'complete.json')))
def score(s,k):
    trial=k=='plain'
    entries=records(trial);folder=prefix(k,s);dest=target(k,s)
    if not trial:load_gate()
    torch.set_num_threads(1);cv2.setNumThreads(0)
    meta=read_json(folder/'meta.json');key=binding(s,k)
    for m,v in key.items():assert meta[m]==v
    assert all((folder/cachekey(r)).exists() for r in entries)
    t=time.monotonic()
    with Output(dest) as out,ProcessPoolExecutor(4,initializer=start_worker,initargs=(folder,s,k)) as pool:
        if out.masks is None:out.masks=Writer(dest,out.stack)
        for v in pool.map(one,entries,chunksize=4):out.write(v)
        assert out.count==len(entries) and out.nrows==3*len(entries)
        out.finish(dict(**key,trial=trial,model='segformer',condition='shift_'+k,threshold=meta['thr'],protocol=2,
             observed_digest=sha(folder/'observations.json'),scale=4,seconds=time.monotonic()-t))
    if trial:check_trial(s)
    remove_pairs(s,k)
    print('new scores',s,k,len(entries),round(time.monotonic()-t,1),flush=True)
def queue(gpu,trial):
    if not trial:
        load_gate()
        proof=read_json('results/audit/noise_trial.json')
        assert proof['trial_program']==sha('code/noise_shift.py') and proof['inputs']==sha('code/noise_gate.py')
    for s,k in ([(3407,'plain')] if trial else itertools.product(RULE['seeds'],MODES_EXTRA)):
        if not trial and (target(k,s)/'complete.json').exists():
            d=read_json(target(k,s)/'complete.json')
            assert all(d[n]==v for n,v in binding(s,k).items())
            remove_pairs(s,k)
            continue
        for job in ['pairs','score']:
            if job=='pairs':
                while True:
                    m=int(subprocess.check_output(['nvidia-smi','-i',str(gpu),'--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True))
                    if m>=8400 and shutil.disk_usage('.').free>12.5*2**30:break
                    time.sleep(30)
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu) if job=='pairs' else '',CP_LIMIT='.17',CP_PROTOCOL='2')
            print(iso_utc(),job,s,k,round(space(11.5),2),flush=True)
            subprocess.run([sys.executable,'-u','code/noise_shift.py',job,'--seed',str(s),'--mode',k],env=env,check=True)
    print('Noise shift complete',trial,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['trial','all','pairs','score']);p.add_argument('--gpu',type=int,default=0)
    p.add_argument('--mode',choices=list(MODES_EXTRA)+['plain']);p.add_argument('--seed',type=int,choices=SEEDS)
    a=p.parse_args()
    if a.action in ['trial','all']:queue(a.gpu,a.action=='trial')
    else:
        assert a.seed and a.mode
        (pairs if a.action=='pairs' else score)(a.seed,a.mode)
