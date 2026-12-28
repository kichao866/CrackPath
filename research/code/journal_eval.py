"""Out-of-sample post branches, source-set FP points and CP2 transfer.
One temporary per-seed cache. All final masks and both path directions are archived.
"""
from common import *
from journal_lock import PLAN,ARMS,BASE,folder,sha,lock_weights,MAIN,RAW
from journal_fit import model,forward,calibration
from protocol import PROTOCOL
from operations import apply
from paired import directory,unpack
from branch_data import transfer_lut
from examples import inputs_from_arrays
from learn import load_heads
from policy import choose,to_inputs
from raw import Output,evaluate_rows,histogram
from predictions import Reader,Writer
from concurrent.futures import ThreadPoolExecutor,ProcessPoolExecutor
import torch,cv2,sys,zstandard,tempfile
cv2.setNumThreads(0)
METHODS=['bicubic']+[q+'_'+a for a in ARMS for q in ['sr','fp','union','transfer']]
def rows(trial=False):
    return select('val',DOMAINS)[:8] if trial else select(['val','dev','test','external'])
def pack(file,q,h):
    assert q.dtype==np.uint8 and q.shape==(512,512) and h.shape==(4,16,16)
    file.write_bytes(zstandard.ZstdCompressor(level=2).compress(q.tobytes()+h.astype('<f2').tobytes()))
def unpack_post(file):
    data=zstandard.ZstdDecompressor().decompress(file.read_bytes())
    q=np.frombuffer(data,dtype=np.uint8,count=512**2).reshape(512,512)
    h=np.frombuffer(data,dtype='<f2',offset=512**2).reshape(4,16,16).astype('float32')
    return q,h
def read(r):
    x,y=read_pair(r)
    return x,y,degrade(x,r['id'])
@torch.inference_mode()
def branch(temp,arm,s,trial):
    device='cpu' if trial else 'cuda'
    dest=temp/arm
    dest.mkdir(exist_ok=True)
    seg,sr,b=model(arm,s,device=device,trained=not trial)
    seg.eval();sr.eval()
    if trial:b['fp_cut']=b['thr']
    start=time.perf_counter()
    post={};hist=np.zeros((2,256),dtype='int64')
    records=rows(trial)
    # Preserve validation order, precision and batch shape when checking the chosen cut.
    subsets=[[r for r in records if r['split']=='val'],[r for r in records if r['split']!='val']]
    with ThreadPoolExecutor(4) as reads,ThreadPoolExecutor(3) as writes:
        pending=[]
        for pool in subsets:
            for base in range(0,len(pool),128):
                sub=pool[base:base+128]
                inputs=reads.map(read,sub)
                for i in range(0,len(sub),4):
                    part=sub[i:i+4]
                    hr,ys,lr=zip(*(next(inputs) for _ in part))
                    x=torch.as_tensor(np.stack(lr),device=device)
                    (z,h),_,v=forward(seg,sr,x,features=True)
                    q=(z[:,0].sigmoid()*255).round().byte().cpu().numpy()
                    h=h.cpu().numpy();rgb=v.byte().permute(0,2,3,1).cpu().numpy()
                    for r,y,ref,p,f,t in zip(part,ys,hr,q,h,rgb):
                        if r['split']=='val':hist+=histogram(p,y)
                        err=ref.astype('int32')-t
                        uid=r['id']
                        assert uid not in post
                        post[uid]=dict(sse=int(np.square(err).sum(dtype='int64')),sae=int(np.abs(err).sum(dtype='int64')))
                        pending.append(writes.submit(pack,dest/(uid+'.zst'),p,f))
                        if len(pending)>36:pending.pop(0).result()
                if base%1024==0:
                    assert shutil.disk_usage(temp).free>2*2**30
                    print('post',arm,s,len(post),round(time.perf_counter()-start,2),flush=True)
        for job in pending:job.result()
    if not trial:
        ref=np.load(folder(arm,s)/'hist.npz')['hist']
        assert np.array_equal(ref,hist),(arm,s,'replayed validation histogram differs',int(np.abs(ref-hist).sum()))
        assert all(b[k]==a for k,a in calibration(hist,b['fp_goal']).items())
    assert len(post)==len(records)
    write_json(dest/'measure.json',post)
    return dict(thr=b['thr'],matched=b['fp_cut'],epoch=b['epoch'],val_hist_check=not trial,
        parameters=sum(p.numel() for p in seg.parameters())+sum(p.numel() for p in sr.parameters()),
        seconds=round(time.perf_counter()-start,5))
def begin(temp,s):
    global SOURCE,PRE,HEAD,SEARCH,CUT,INFO,TEMP,POST,ALIGN
    torch.set_num_threads(1);cv2.setNumThreads(0)
    TEMP=temp
    SOURCE=directory('segformer',s)
    PRE=Reader(MAIN/str(s));HEAD=load_heads(s,replay=False)[0]
    SEARCH=read_json('runs/crackpath2/release.json')['search']
    CUT=read_json(SOURCE/'meta.json')['thr']
    INFO=read_json(temp/'info.json')
    POST={k:read_json(temp/k/'measure.json') for k in ARMS}
    ALIGN={k:transfer_lut(CUT,INFO[k]['thr']) for k in ARMS}
@torch.inference_mode()
def predict(uid,lr):
    p,_,f,_=unpack(SOURCE/(uid+'.zst'))
    a=(p>=CUT).astype('uint8')
    masks={'bicubic':a}
    rec={}
    probs={'bicubic':p};cuts={'bicubic':CUT}
    for arm in ARMS:
        q,h=unpack_post(TEMP/arm/(uid+'.zst'))
        shifted=ALIGN[arm][q]
        g,ops,b,c=inputs_from_arrays(p,shifted,f,h,lr,CUT)
        assert np.array_equal(b,a) and np.array_equal(c,q>=INFO[arm]['thr'])
        state,score=choose(HEAD,to_inputs([g]),SEARCH)
        bits=int(state.item())
        assert 0<=bits<(1<<len(g['nodes']))
        m=apply(a,ops,bits)
        fixed=INFO[arm]['matched']
        for label,mask,prob,cut in [('sr',c,q,INFO[arm]['thr']),('fp',(q>=fixed).astype('uint8'),q,fixed),
                   ('union',a|c,np.maximum(p,shifted),CUT),('transfer',m,np.where(m!=a,shifted,p),CUT)]:
            name=label+'_'+arm
            masks[name]=mask;probs[name]=prob;cuts[name]=cut
        rec.update({arm+'_'+k:v for k,v in dict(nodes=len(g['nodes']),edges=len(g['edges']),sets=len(g['sets']),
            selection=bits,estimate=float(score.item()),**POST[arm][uid]).items()})
    assert list(masks)==METHODS
    return masks,rec,probs,cuts
def score(r):
    uid=r['id'];rgb,y,lr=read(r)
    masks,rec,probs,cuts=predict(uid,lr)
    assert np.array_equal(masks['bicubic'],PRE.read(uid,'bicubic'))
    return evaluate_rows(r,rgb,y,masks,'bicubic',meta=dict(id=uid,ds=r['ds'],group=r['group'],split=r['split'],**rec),probs=probs,thresholds=cuts)
def evaluate(temp,s,trial):
    torch.set_num_threads(1)
    result=Path('tmp/paired_check')/str(s) if trial else RAW/str(s)
    meta=read_json(temp/'info.json')
    if not trial:assert meta['seal']==lock_weights()
    tests=rows(trial)
    start=time.perf_counter()
    with Output(result) as out,ProcessPoolExecutor(2 if trial else 5,initializer=begin,initargs=(temp,s)) as pool:
        if out.masks is None:out.masks=Writer(result,out.stack)
        for i,item in enumerate(pool.map(score,tests,chunksize=4)):
            out.write(item)
            if i%500==499:
                print('matched comparisons',s,i+1,round(time.perf_counter()-start,2),round(space(10.5),2),flush=True)
        assert out.count==len(tests) and out.nrows==len(METHODS)*len(tests)
        out.finish(dict(protocol=PROTOCOL,study='joint_sr',seed=s,methods=METHODS,**meta,seconds=time.perf_counter()-start))
def run(s,trial=False):
    assert PROTOCOL==2
    stamp='trial' if trial else lock_weights()
    if (RAW/str(s)/'complete.json').exists() and not trial:
        assert read_json(RAW/str(s)/'complete.json')['seal']==stamp
        return
    space(11)
    if trial:torch.set_num_threads(3)
    else:torch_setup(s,.22)
    root=Path('/dev/shm')
    if not root.is_dir() or shutil.disk_usage(root).free<10*2**30:
        space(15);root=Path('tmp')
    with tempfile.TemporaryDirectory(prefix='CrackPath_joint_',dir=root) as name:
        temp=Path(name).resolve()
        info={arm:branch(temp,arm,s,trial) for arm in ARMS}
        info.update(seal=stamp,trial=trial)
        write_json(temp/'info.json',info)
        # Keep CUDA out of worker processes.
        subprocess.run([sys.executable,'-u',__file__,'_cpu',str(s),str(temp),str(int(trial))],
            env={**os.environ,'CUDA_VISIBLE_DEVICES':''},check=True)
    print('scores complete',s,flush=True)
if __name__=='__main__':
    if sys.argv[1]=='_cpu':evaluate(Path(sys.argv[3]),int(sys.argv[2]),bool(int(sys.argv[4])))
    else:run(int(sys.argv[1]),'--trial' in sys.argv)
