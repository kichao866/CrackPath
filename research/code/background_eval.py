"""Run both scoring orders with identical inputs. Recover selected bits from integer scores."""
from common import *
from background_lock import OLD,NEW,MAIN,AUD,INDEX,PLAN,ARMS,METHODS,sha,seal
from background_algebra import poly,encode,UNIT
from background_fit import create,encoded,restore
from operations import MAX_N,MAX_E,apply
from examples import inputs_from_arrays
from policy import to_inputs,choose
from learn import load_heads
from crackpath import invgain,N_GAIN,E_GAIN
from paired import directory,unpack,cachekey
from predictions import Writer,Reader
from raw import Output,evaluate_rows
from concurrent.futures import ProcessPoolExecutor
import cv2,torch,tempfile,sys
cv2.setNumThreads(0)
def init(seed,path,fresh,trial,prior):
    global ORIG,NETS,BEFORE,CUT,ARGS,URLS,IS_NEW
    cv2.setNumThreads(0);torch.set_num_threads(1);torch.manual_seed(seed)
    URLS=Path(path);IS_NEW=fresh
    ORIG=Reader(Path(prior))
    CUT=read_json(directory('segformer',seed)/'meta.json')['thr']
    ARGS=read_json('runs/crackpath2/release.json')['search']
    BEFORE=load_heads(seed,replay=False)[0]
    NETS=[create().eval() if trial else restore(seed,k) for k in ARMS]
@torch.inference_mode()
def select_edits(p,q,f,h,lr):
    # All predictions, including the original controls, precede access to any target.
    g,regions,a,b=inputs_from_arrays(p,q,f,h,lr,CUT)
    batch=to_inputs([g])
    z=encoded(BEFORE,batch)
    masks=dict(bicubic=a,real=b,union=a|b)
    n=len(g['nodes']);e=len(g['pairs'])
    ij=np.asarray(g['pairs'],dtype=np.int64)
    rec=dict(n=n,e=e)
    for name,style in [('independent','independent'),('crackpath','multi')]:
        value=int(choose(BEFORE,batch,ARGS,z,style)[0].item())
        masks[name]=apply(a,regions,value)
        rec['bits_'+name]=value
    fixed=np.zeros((len(NETS),MAX_N+MAX_E),np.int64)
    edges=np.zeros((MAX_E,2),np.uint8)
    edges[:e]=ij
    for k,(arm,net) in enumerate(zip(ARMS,NETS,strict=True)):
        u=encoded(net,batch)
        va=invgain(u['node'][0,:n,0],N_GAIN).numpy()
        vb=invgain(u['inter'][0,:e,0],E_GAIN).numpy()
        fixed[k,:n]=encode(va)
        fixed[k,MAX_N:MAX_N+e]=encode(vb)
        x,y=poly(va,vb,ij,PLAN['arms'][arm])
        ybest=int(np.argmax(y))
        rec['best_'+arm]=int(y[ybest])
        rec['ties_'+arm]=int(np.sum(y==y[ybest]))
        assert rec['best_'+arm]>=0 and (rec['best_'+arm]>0)==(ybest!=0)
        for name,value in [(arm+'_linear',x),(arm+'_pair',ybest)]:
            rec['bits_'+name]=value
            masks[name]=apply(a,regions,value)
    assert list(masks)==METHODS and ij.shape==(e,2)
    return masks,rec,fixed,edges
def one(task):
    i,row=task
    src=URLS/(str(i)+'.zst' if IS_NEW else cachekey(row))
    rgb,y=read_pair(row)
    masks,rec,fixed,edges=select_edits(*unpack(src),degrade(rgb,row['id']))
    for name in PLAN['controls']:
        assert np.array_equal(masks[name],ORIG.read(row['id'],name)),(row['id'],name)
    vals=evaluate_rows(row,rgb,y,masks,'bicubic',meta=dict(id=row['id'],ds=row['ds'],group=row['group'],**rec))
    return vals,fixed,edges
def run(s,fresh,trial,cores):
    mark='trial' if trial else seal()
    prior=(Path('results/acquisition') if fresh and not trial else MAIN)/str(s)
    root=((Path('tmp')/f'background_try{int(fresh)}') if trial else NEW if fresh else OLD)/str(s)
    if not trial and (root/'complete.json').exists():
        assert read_json(root/'complete.json')['seal']==mark
        return
    assert (prior/'complete.json').exists()
    if fresh and not trial:
        from capture_lock import seal as capture
        assert read_json(prior/'complete.json')['seal']==capture()
    rows=select('val',DOMAINS)[:8] if trial else read_json(INDEX) if fresh else select(['val','dev','test','external'])
    assert len(rows)==(8 if trial else 852 if fresh else 6327)
    space(11)
    shm=Path('/dev/shm')
    if not shm.is_dir() or shutil.disk_usage(shm).free<8*2**30:shm=Path('tmp')
    with tempfile.TemporaryDirectory(prefix='CrackPath_background_',dir=shm) as scratch:
        start=time.monotonic()
        if fresh:
            path=Path(scratch)
            subprocess.run([sys.executable,'-u','code/exchange_eval.py','prepare',str(s),scratch,str(int(trial))],check=True)
            assert [r['id'] for r in rows]==read_json(path/'prepared.json')['ids']
        else:path=directory('segformer',s)
        prior_visible=os.environ.get('CUDA_VISIBLE_DEVICES','')
        os.environ['CUDA_VISIBLE_DEVICES']=''
        try:
            score=[];links=[]
            with Output(root) as out,ProcessPoolExecutor(cores,initializer=init,initargs=(s,path,fresh,trial,prior)) as pool:
                assert out.masks is None
                out.masks=Writer(root,out.stack)
                for i,(data,ints,ij) in enumerate(pool.map(one,enumerate(rows),chunksize=5)):
                    out.write(data)
                    score.append(ints);links.append(ij)
                    if (i+1)%500==0:print(s,i+1,len(rows),round(time.monotonic()-start,2),round(space(10.5),2),flush=True)
                assert out.count==len(rows) and out.nrows==len(rows)*len(METHODS)
                f=root/'polynomials.npz'
                np.savez_compressed(f,fixed=np.stack(score),pair=np.stack(links),id=np.asarray([r['id'] for r in rows]))
                out.finish(dict(seed=s,source=sha(prior/'complete.json'),seal=mark,trial=trial,acquisition=fresh,
                    units=UNIT,polynomials=sha(f),methods=METHODS,seconds=time.monotonic()-start))
        finally:os.environ['CUDA_VISIBLE_DEVICES']=prior_visible
    print('done',s,len(rows),root,flush=True)
if __name__=='__main__':
    mode=sys.argv[1];assert mode in ['main','extra']
    trial='--trial' in sys.argv
    for s in ([42] if trial else SEEDS):run(s,mode=='extra',trial,2 if trial else 7)
