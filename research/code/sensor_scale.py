"""Post-confirmation diagnostic on the original grid of 569 extra photographs.
No training, no label-adaptive thresholds. Frozen predictions, original annotations.
Two runs per seed: original dimensions with synthetic x4 LR (full); observed pixels
treated as native LR, project 4x scores back by area (native). See docs/12.
"""
from common import *
from raw import Output,evaluate_rows
from predictions import Reader,Writer
from concurrent.futures import ProcessPoolExecutor
import csv,gzip,sys,argparse,cv2,multiprocessing
cv2.setNumThreads(0)
DATA='results/audit/confirmation.json'
PLAN=Path('results/audit/sensor_plan.json')
BASE=['bicubic','real','union','crackpath50','crackpath']
OLD=['bicubic','crackpath','union']
METHODS=dict(full=BASE+['direct512']+['standard_'+v for v in OLD],native=BASE)
ORDER=(3407,42,2026)
TILE_COLUMNS='tile y x priority selected50 bits'.split()
BS=8
LIMIT=48
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def freeze():
    files=[DATA,'runs/multiscale/seal.json','runs/crackpath2/release.json','weights/realesr-general-x4v3.pth']
    files+=['code/'+k for k in ('sensor_scale.py','sensor_stats.py','deployment.py','policy.py','metrics.py','paths.cpp','operations.py','raw.py','common.py','predictions.py')]
    for s in SEEDS:
        d=Path('results/confirmatory')/str(s)
        files.extend(d/k for k in ('complete.json','masks.zst','mask_index.csv.gz'))
        files.append(Path('runs/segformer')/str(s)/'best.pt')
    info=dict(design='Post-confirmation diagnostic. Native annotation grid. No adaptation.',
         datasets={'Masonry':100,'YTU-CrackIS':469},seeds=ORDER,methods=METHODS,block=LIMIT,micro_batch=BS,images=569,patch=128,stride=112,
         hashes={str(p):sha(p) for p in files})
    check=json.loads(json.dumps(info))
    if PLAN.exists():
        old=read_json(PLAN);old.pop('locked_utc')
        assert old==check
    else:
        assert not list(Path('results').glob('sensor_*/*/complete.json'))
        write_json(PLAN,dict(locked_utc=time.strftime('%FT%TZ',time.gmtime()),**info))
    return sha(PLAN)
def observe(x,kind):
    assert x.ndim==3 and x.shape[2]==3 and x.dtype==np.uint8
    assert min(x.shape[:2])>=512 and not(x.shape[0]%4 or x.shape[1]%4)
    if kind=='full':return cv2.resize(x,(x.shape[1]//4,x.shape[0]//4),interpolation=cv2.INTER_AREA)
    return x
def combine(scores,locations,shape,kind):
    if kind=='full':
        from deployment import stitch
        return stitch(scores,locations,shape)
    # Projections are uint8, matching the UAV experiment, no second interpolation.
    h,w=shape
    t=(1.-np.abs(np.linspace(-1,1,128,dtype=np.float32)))*8.
    t=t.clip(.05,1.);win=np.outer(t,t)
    a=np.zeros((h,w),np.float32);cnt=np.zeros_like(a)
    for p,(y,x) in zip(scores,locations,strict=True):
        q=np.s_[y:y+128,x:x+128]
        a[q]+=p*win;cnt[q]+=win
    assert (cnt>0).all()
    return np.rint(a/cnt).clip(0,255).astype('uint8')
def shrink(x):
    return np.stack([cv2.resize(a,(128,128),interpolation=cv2.INTER_AREA) for a in x])
def predict(pipe,x,kind):
    from deployment import tiles
    t=time.perf_counter()
    lr=observe(x,kind);patches,loc=tiles(lr);n=len(loc)
    parts=[]
    for i in range(0,n,LIMIT):
        parts.append(pipe.segment(pipe.preprocess(patches[i:i+LIMIT])))
    p0,f0=(np.concatenate(q) for q in zip(*parts))
    del parts
    selected,priority=pipe.select(patches,p0,f0,(n+1)//2)
    chosen=np.zeros(n,dtype='bool');chosen[selected]=True
    assert chosen.sum()==(n+1)//2 and np.isfinite(priority).all()
    maps={k:[] for k in BASE};bits=[]
    if kind=='full':maps['direct512']=[]
    for i in range(0,n,LIMIT):
        sl=slice(i,i+LIMIT);v=patches[sl];u=p0[sl];m=len(v)
        q,g=pipe.segment(v,True)
        merged,flags=pipe.edit(v,u,f0[sl],q,g,np.arange(m))
        bits.extend(map(int,flags))
        base=dict(bicubic=u,real=q,union=np.maximum(u,q),crackpath=merged)
        if kind=='full':
            raw=np.stack([x[4*y:4*y+512,4*r:4*r+512] for y,r in loc[sl]])
            base['direct512']=pipe.segment(raw)[0]
        else:base={k:shrink(a) for k,a in base.items()}
        for key,a in base.items():maps[key].append(a)
        maps['crackpath50'].append(np.where(chosen[sl,None,None],base['crackpath'],base['bicubic']))
    assert n==len(bits)
    del p0,f0
    masks={}
    for k in list(maps):
        image=combine(np.concatenate(maps.pop(k)),loc,x.shape[:2],kind)
        masks[k]=(image>=pipe.thr).astype('uint8')
    assert np.all(masks['union']>=masks['bicubic']) and np.all(masks['union']>=masks['real'])
    rows=[(i,y,col,float(priority[i]),int(chosen[i]),bits[i]) for i,(y,col) in enumerate(loc)]
    return masks,rows,time.perf_counter()-t
def init(seed):
    global origin
    cv2.setNumThreads(0)
    origin=Reader(Path('results/confirmatory')/str(seed))
def footprint(y,shape):
    size=(shape[1],shape[0])
    t=cv2.resize(y.astype('float32'),size,interpolation=cv2.INTER_AREA)
    if not t.any():return 0.,0.
    return float((t*t).sum()/t.sum()),float(t[t>=.25].sum()/t.sum())
def filedata(folder,r):return folder/(r['id']+'.npz')
def score(job):
    r,kind,folder=job
    rgb,y=read_pair(r,True)
    with np.load(filedata(folder,r),allow_pickle=False) as f:
        assert str(f['id'])==r['id']
        masks={name:np.unpackbits(f[name],bitorder='little',count=y.size).reshape(y.shape) for name in BASE+(['direct512'] if kind=='full' else [])}
        count=len(f['tiles']);secs=float(f['elapsed']);nsel=int(f['tiles'][:,4].sum())
    if kind=='full':
        for k in OLD:masks['standard_'+k]=cv2.resize(origin.read(r['id'],k),(y.shape[1],y.shape[0]),interpolation=cv2.INTER_NEAREST)
    assert list(masks)==METHODS[kind]
    assert y.shape==(r['height'],r['width']) and y.sum()==r['crack_pixels']
    decision=dict(id=r['id'],ds=r['ds'],group=r['group'],h=y.shape[0],w=y.shape[1],tiles=count,restored50=nsel,
                 joint_all_seconds=secs,gt_pixels=int(y.sum()))
    if kind=='full':
        for label,shape in [('standard',(128,128)),('quarter',(y.shape[0]//4,y.shape[1]//4))]:
            a,b=footprint(y,shape)
            decision[label+'_mean_occupancy']=a;decision[label+'_share_ge025']=b
    return evaluate_rows(r,rgb,y,masks,'bicubic',meta=decision)
def store(file,masks,tiles,stamp,seed,kind,elapsed):
    uid=file.stem
    assert all(v in (0,1) for v in np.unique(masks['bicubic']))
    tmp=file.with_suffix('.building.npz')
    np.savez_compressed(tmp,id=uid,tiles=np.asarray(tiles,dtype='float64'),seed=seed,kind=kind,seal=stamp,elapsed=elapsed,
            **{k:np.packbits(v,bitorder='little') for k,v in masks.items()})
    tmp.replace(file)
def write_tiles(f,r,folder,stamp,seed,kind):
    with np.load(filedata(folder,r),allow_pickle=False) as z:
        assert str(z['seal'])==stamp and int(z['seed'])==seed and str(z['kind'])==kind
        data=z['tiles']
        assert len(data)>0 and int(data[:,4].sum())==(len(data)+1)//2
        inds=np.argsort(-data[:,3],kind='stable')[:(len(data)+1)//2]
        assert np.array_equal(np.sort(inds),np.flatnonzero(data[:,4]))
        for j,(t,y,x,p,a,b) in enumerate(data):
            assert t==j and 0<=b<2**14
            f.writerow([r['id'],j,int(y),int(x),p,int(a),int(b)])
        return len(data)
def execute(seed,kind,trial=False,workers=3):
    import torch
    from deployment import Pipeline
    torch_setup(seed,.15)
    release='trial' if trial else freeze()
    rows=read_json(DATA)
    assert len(rows)==len({r['id'] for r in rows})==569
    if trial:rows=[next(r for r in rows if r['ds']==ds) for ds in ('YTU-CrackIS','Masonry')]
    run=('sensor_try_' if trial else 'sensor_')+kind
    dest=Path('tmp' if trial else 'results')/run/str(seed)
    folder=Path('tmp')/'sensor_cache'/run/str(seed)
    if not trial and (dest/'complete.json').exists():
        assert read_json(dest/'complete.json')['sensor_seal']==release
        return
    folder.mkdir(parents=True,exist_ok=True)
    start=time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    model=Pipeline(seed,bs=BS,threads=5)
    model.infer(np.zeros((BS,128,128,3),dtype='uint8'),.5)
    calls=[]
    hook=model.model.register_forward_pre_hook(lambda mod,args:calls.append(len(args[0])))
    ntiles=0;pending=[]
    with Output(dest) as out,ProcessPoolExecutor(workers,mp_context=multiprocessing.get_context('spawn'),initializer=init,initargs=(seed,)) as pool:
        if out.masks is None:out.masks=Writer(dest,out.stack)
        with gzip.open(dest/'tiles.csv.gz.part','wt',newline='',compresslevel=4) as file:
            writer=csv.writer(file,lineterminator='\n')
            writer.writerow(['id']+TILE_COLUMNS)
            for nr,r in enumerate(rows):
                path=filedata(folder,r)
                if trial or not path.exists():
                    while shutil.disk_usage(ROOT).free<11*2**30:time.sleep(30)
                    x=cv2.imread(r['img'],cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
                    x=cv2.cvtColor(x,cv2.COLOR_BGR2RGB)
                    calls.clear()
                    with torch.inference_mode():
                        masks,data,duration=predict(model,x,kind)
                    assert sum(calls)==len(data)
                    if trial and r['ds']=='YTU-CrackIS':
                        if kind=='native':
                            from uav_native import predict as predict_native
                            p,items,_=predict_native(model,x)
                            for a,b in [('bicubic','bicubic'),('crackpath50','crackpath50'),('crackpath100','crackpath')]:
                                np.testing.assert_array_equal(p[a]>=model.thr,masks[b])
                            assert np.allclose(data,items)
                        else:
                            m,info,pre,_,_,_=model.whole(observe(x,'full'),x.shape[:2],1.)
                            np.testing.assert_array_equal(pre>=model.thr,masks['bicubic'])
                            np.testing.assert_array_equal(m>=model.thr,masks['crackpath'])
                    store(path,masks,data,release,seed,kind,duration)
                    del masks,x
                ntiles+=write_tiles(writer,r,folder,release,seed,kind)
                pending.append(pool.submit(score,(r,kind,folder)))
                if len(pending)>workers+3:out.write(pending.pop(0).result())
                if trial or nr%10==0:
                    print(kind,seed,nr+1,'of',len(rows),'tiles',ntiles,'sec',round(time.monotonic()-start,2),
                          'peak',round(torch.cuda.max_memory_allocated()/2**20,1),'free',round(space(),2),flush=True)
        for job in pending:out.write(job.result())
        assert out.count==len(rows) and out.nrows==out.count*len(METHODS[kind])
        out.finish(dict(seed=seed,sensor_seal=release,trial=trial,kind=kind,threshold=model.thr,methods=METHODS[kind],
            tiles=ntiles,sr_processed=ntiles,shared=True,patch=128,stride=112,seconds=time.monotonic()-start,
            peak_mib=torch.cuda.max_memory_allocated()/2**20,block=LIMIT,microbatch=BS))
    hook.remove();model.close()
    assert (dest/'complete.json').is_file() and (dest/'masks.zst').stat().st_size>0
    # Keep compact slot files until completion. Only remove this run's own recomputable copies.
    assert folder.resolve().is_relative_to(ROOT/'tmp/sensor_cache')
    for r in rows:
        temp=filedata(folder,r)
        assert temp.resolve().parent==folder.resolve() and not temp.is_symlink()
        temp.unlink()
    print('sensor finished',kind,seed,ntiles,flush=True)
def jobs(gpu,parts,seeds):
    for kind in parts:
        for s in seeds:
            file=Path('results')/('sensor_'+kind)/str(s)/'complete.json'
            if file.is_file():continue
            while True:
                free=int(subprocess.check_output(['nvidia-smi',f'--id={gpu}','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True))
                if free>7800 and shutil.disk_usage(ROOT).free>12*2**30:break
                time.sleep(25)
            env=dict(os.environ,CP_PROTOCOL='2',CUDA_VISIBLE_DEVICES=str(gpu),CP_LIMIT='.15')
            subprocess.run([sys.executable,'-u','code/sensor_scale.py',kind,'--seeds',str(s)],env=env,check=True)
            assert file.is_file()
    print('sensor queue complete',parts,seeds,flush=True)
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',nargs='+',choices=['freeze','full','native'])
    p.add_argument('--trial',action='store_true')
    p.add_argument('--seeds',nargs='+',type=int,choices=SEEDS,default=list(ORDER))
    p.add_argument('--gpu',type=int)
    a=p.parse_args()
    if a.stage==['freeze']:print(freeze());return
    if a.gpu is not None:
        assert not a.trial and 'freeze' not in a.stage
        jobs(a.gpu,a.stage,a.seeds);return
    assert len(a.seeds)==1
    for part in a.stage:
        assert part in METHODS
        execute(a.seeds[0],part,a.trial)
if __name__=='__main__':main()
