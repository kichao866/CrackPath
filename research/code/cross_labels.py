"""Fold-specific segmentation scores, executed sparse libraries and exact context labels.
Only source train and validation are used. Delete temporary feature pairs on normal or error exit.
"""
from cross_lock import *
from paired import encode,pack,prepare,cachekey
from networks import checkpoint
from examples import collate,example_path
from concurrent.futures import ProcessPoolExecutor,ThreadPoolExecutor
import refit_labels as lab
import tempfile,torch,cv2
cv2.setNumThreads(0)
def items(arm,trial):
    allrows=select('val' if arm=='validation' else 'train')
    if not trial:return allrows
    return [allrows[i] for i in np.linspace(0,len(allrows)-1,18,dtype=int)]
def folder(s,arm,trial):
    if trial:return Path('tmp/cross_labels')/str(s)/arm
    return val(s) if arm=='validation' else data(s,arm)
def completed(root,mark):
    target=root/'done.json'
    if target.exists() and mark!='trial':
        t=read_json(target)
        assert t['lock']==mark and all(sha(root/k)==h for k,h in t['files'].items())
        return True
    return False
def assignments(rows,arm):
    index=read_json(DIR/'splits.json')['fold']
    if arm in ('full','validation'):return {r['id']:-1 for r in rows}
    assert arm in ('seen','held')
    by={r['id']:(index[r['id']]+int(arm=='seen'))%3 for r in rows}
    assert set(by.values())==set(FOLDS)
    assert all((index[i]==j)==(arm=='held') for i,j in by.items())
    return by
@torch.inference_mode()
def generate(s,tmp,trial,active):
    begun=time.monotonic()
    folders={arm:tmp/arm for arm in active}
    folds={arm:assignments(items(arm,trial),arm) for arm in active}
    for d in folders.values():d.mkdir()
    sources={}
    for f in FOLDS:
        root=seg(f,s) if not trial or (seg(f,s)/'done.json').is_file() else Path('runs/segformer')/str(s)
        net,b=checkpoint('segformer',s,run=root)
        config=read_json(root/'config.json')
        if not trial:assert config['fold_excluded']==f
        sources[f]=dict(source=f,epoch=b['epoch'],threshold=b['thr'],model=sha(root/'best.pt'),root=str(root))
        with ThreadPoolExecutor(4) as reads,ThreadPoolExecutor(3) as saves:
            queue=[]
            for arm in active:
                choose=[r for r in items(arm,trial) if folds[arm][r['id']]==f]
                for j in range(0,len(choose),96):
                    assert shutil.disk_usage(tmp).free>3*2**30
                    batch=choose[j:j+96]
                    it=reads.map(lambda r:prepare(r,4,'plain','real'),batch)
                    for k in range(0,len(batch),8):
                        rr=batch[k:k+8]
                        x,_,z=zip(*(next(it) for _ in rr))
                        assert all(y is not None for y in z),'Real-ESRGAN training views are required'
                        # Hold CUDA batch shape fixed, even on the last 1 or 3 images of a fold.
                        def padded(v):return torch.as_tensor(np.stack(v+(v[-1],)*(8-len(v))),device='cuda')
                        p,h=encode(net,padded(x))
                        q,g=encode(net,padded(z))
                        for r,*v in zip(rr,*[a[:len(rr)].cpu().numpy() for a in (p,q,h,g)],strict=True):
                            queue.append(saves.submit(pack,folders[arm]/cachekey(r),*v))
                            if len(queue)>30:queue.pop(0).result()
                print('pairs',s,f,arm,len(choose),round(time.monotonic()-begun,1),flush=True)
            for task in queue:task.result()
        del net,b
    write_json(tmp/'networks.json',sources)
def init(cache,cost,cuts):
    global CUT
    CUT=cuts
    lab.init(cache,dict(scale=4,mode='plain',ms=cost))
def label(task):
    lab.META['thr']=CUT[task[1]['id']]
    return lab.one(task)
def original(s,split,rows,t,trial):
    table=example_path(s)/(split+'.npz')
    with np.load(table,allow_pickle=False) as saved:
        assert set(saved.files)==set(t)|{'id'}
        order={v:i for i,v in enumerate(saved['id'])}
        ix=[order[r['id']] for r in rows]
        if not trial:assert ix==list(range(len(order)))
        for k,x in t.items():
            q=saved[k][ix]
            assert q.dtype==x.dtype and q.shape==x.shape and q.tobytes()==x.tobytes(),(s,split,k)
    return sha(table)
def cpu(s,tmp,arm,trial):
    mark='trial' if trial else labels()
    root=folder(s,arm,trial)
    if completed(root,mark):return
    root.mkdir(exist_ok=True,parents=True)
    start=time.monotonic();split='val' if arm=='validation' else 'train'
    cache=directory('segformer',s)
    costs=read_json(cache/'cost_ms.json')
    rows=items(arm,trial)
    assert len(rows)==(18 if trial else 408 if split=='val' else 2431)
    folds=assignments(rows,arm)
    using=arm in ('seen','held')
    if using:
        cache=tmp/arm
        info={int(k):v for k,v in read_json(tmp/'networks.json').items()}
    else:
        m=read_json(cache/'meta.json')
        info={-1:dict(source=-1,epoch=m['epoch'],threshold=m['thr'],model=m['checkpoint'],root=str(Path('runs/segformer')/str(s)))}
    cuts={k:info[v]['threshold'] for k,v in folds.items()}
    ids=np.asarray([r['id'] for r in rows])
    assert all(k in costs and (cache/(k+'.zst')).is_file() for k in ids)
    work=[]
    with ProcessPoolExecutor(2 if trial else 6,initializer=init,initargs=(cache,costs,cuts)) as pool:
        for i,entry in enumerate(pool.map(label,enumerate(rows),chunksize=4),1):
            work.append(entry)
            if i%500==0:print('labels',s,arm,i,round(time.monotonic()-start,2),round(space(11.1),2),flush=True)
    gs,alpha,beta,paths,nsub,checks=zip(*work)
    t=collate(gs)
    old=None if using else original(s,split,rows,t,trial)
    path=np.concatenate(paths)
    assert len(path)==t['state_counts'].sum()
    file=split+'.npz';out=root/'batches.tmp'
    space(11)
    with out.open('wb') as f:np.savez_compressed(f,id=ids,**t,alpha=np.stack(alpha),beta=np.stack(beta),path_table=path)
    out.replace(root/file)
    u=t['rewards'][:,:,0]
    oracle=np.where(np.arange(u.shape[1])<t['s'][:,None],u,-np.inf).max(1)-t['base'][:,0]
    assert (oracle>=0).all()
    fact=root/'facts.npz'
    np.savez_compressed(fact,id=ids,source=np.int8([folds[x] for x in ids]),thr=np.uint8([cuts[x] for x in ids]),
            n=t['n'],e=t['e'],s=t['s'],states=t['state_counts'],before=t['base'],after=t['full'],cost=t['labels'][:,5],
            maxgain=oracle,positive=(t['inter']>1e-5).sum(1),negative=(t['inter']<-1e-5).sum(1))
    summary=dict(images=len(rows),subsets=sum(nsub),states=len(path),library=int(t['s'].sum()),direct_checks=sum(checks),
                 nodes=int(t['n'].sum()),edges=int(t['e'].sum()),counts=t['state_counts'].sum(0).tolist(),
                 oracle=float(np.mean(oracle,dtype=np.float64)),base_U=float(np.mean(t['base'][:,0],dtype=np.float64)))
    write_json(root/'done.json',dict(lock=mark,seed=s,arm=arm,trial=trial,summary=summary,networks=info,original=old,
              files={k:sha(root/k) for k in [file,'facts.npz']},seconds=time.monotonic()-start,
              paths='image_index route start end length negative state old_gap new_gap'))
    print('complete',s,arm,summary,flush=True)
def run(s,trial):
    assert s in SEEDS
    mark='trial' if trial else labels()
    space(11.5)
    active=[a for a in (*ARMS,'validation') if not completed(folder(s,a,trial),mark)]
    if not active:return
    shm=Path('/dev/shm')
    assert shm.is_dir() and shutil.disk_usage(shm).free>8*2**30
    with tempfile.TemporaryDirectory(prefix='CrackPath_cross_',dir=shm) as loc:
        tmp=Path(loc)
        env={**os.environ,'CUDA_VISIBLE_DEVICES':''}
        todo=[a for a in active if a in ('held','seen')]
        if todo:
            # A fresh process releases the GPU before the all-subsets pass begins.
            subprocess.run([sys.executable,'-u',__file__,'_pairs',str(s),loc,str(int(trial)),*todo],check=True)
        for arm in active:
            subprocess.run([sys.executable,'-u',__file__,'_cpu',str(s),loc,str(int(trial)),arm],env=env,check=True)
if __name__=='__main__':
    if sys.argv[1]=='_pairs':
        s=int(sys.argv[2]);torch_setup(s,.2)
        generate(s,Path(sys.argv[3]),bool(int(sys.argv[4])),sys.argv[5:])
    elif sys.argv[1]=='_cpu':cpu(int(sys.argv[2]),Path(sys.argv[3]),sys.argv[5],bool(int(sys.argv[4])))
    else:run(int(sys.argv[1]),'--trial' in sys.argv)
