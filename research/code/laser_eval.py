"""Transfer to laser intensity and range. No updates of weights, thresholds or normalisation."""
from laser_lock import *
from laser_decode import amend
from laser_vectors import route_table,vector_table,save_vectors
from rooted import fill
from raw import Output,evaluate_rows
from predictions import Writer
from concurrent.futures import ProcessPoolExecutor
import sensor_scale as sensor
import gzip,csv,tempfile,cv2
cv2.setNumThreads(0)
def freeze(new=False):
    seal()
    return bind(AUD/'frozen.json',[AUD/'seal.json',AUD/'annotation_check.json',AUD/'annotation_amendment.json',
        *scripts('inspection.py laser_decode.py laser_verify.py')],'Lock decoder amendment and verification scripts',new)
def samples(trial=False):
    if not trial:return read_json(INDEX)
    # Model rehearsals use already seen validation images. The artificial traces test only routing.
    dst=TMP/'trial_images';dst.mkdir(exist_ok=True,parents=True)
    out=[]
    for j,v in enumerate(select('val')[:6]):
        name=SENSORS[j%3]
        pair=j if j%3==0 else j-(j%3-1)
        rgb,y=read_pair(select('val')[pair])
        h,w=(624,512) if j%3==0 else (1000,472)
        label=cv2.resize(y,(w,h),interpolation=cv2.INTER_NEAREST)*255
        photo=cv2.resize(rgb,(w,h),interpolation=cv2.INTER_CUBIC)
        if j%3==2:photo=255-photo
        image=dst/f's{j}.png';mask=dst/f's{j}_y.png';lines=None
        assert cv2.imwrite(str(image),photo[:,:,::-1]) and cv2.imwrite(str(mask),label)
        if j%3==0:
            lines=str(dst/f'lines{j}.json')
            segs=[[[i+6,i+4] for i in range(27)],[[10,20],[11,20]],[[i,400] for i in range(314,470)]]
            write_json(lines,dict(type='FeatureCollection',properties=dict(image=dict(width_px=w,height_px=h)),features=[
                dict(geometry=dict(type='LineString',coordinates=p),properties=dict(width_mm=[(i%20) for i in range(len(p))],
                     width_mm_rangeimg=[i%29 for i in range(len(p))])) for p in segs]))
        out.append(dict(id='trial'+str(j),group='group'+str(pair),ds=name,source_group='group'+str(pair),sample=str(pair),
                     split='external',img=str(image),mask=str(mask),cvm=lines,vector_audit=dict(vertices=185)))
    return out
def stage(s,t,trial):
    import torch
    from deployment import Pipeline
    from protocol import PROTOCOL
    assert PROTOCOL==2
    torch_setup(s,.225)
    # Native IR has 472 columns, above a 128 px patch but below the synthetic HR guard.
    # The native observation is the input, exactly as in sensor.observe.
    original=sensor.observe
    def observe(x,mode):
        if mode=='native' and x.shape==(1000,472,3) and x.dtype==np.uint8:return x
        return original(x,mode)
    sensor.observe=observe
    net=Pipeline(s,bs=sensor.BS,threads=4)
    docs=read_json(TMP/'trial.json') if trial else samples()
    old=read_json('runs/crackpath2/release.json')
    assert net.params==old['search']
    start=time.monotonic()
    for grid in GRIDS:
        if not trial and (out(s,grid)/'complete.json').exists():continue
        dest=t/grid;dest.mkdir()
        with gzip.open(dest/'tiles.csv.gz','wt',newline='',compresslevel=4) as file:
            w=csv.writer(file)
            w.writerow(['id',*sensor.TILE_COLUMNS])
            for i,r in enumerate(docs):
                # Read only sensor intensities. Same loaders and interpolation convention as common.read_pair.
                x=cv2.imread(r['img'],cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
                if grid=='standard':
                    x=cv2.resize(x,(512,512),interpolation=cv2.INTER_AREA if min(x.shape[:2])>=512 else cv2.INTER_CUBIC)
                rgb=cv2.cvtColor(x,cv2.COLOR_BGR2RGB)
                m,rows,elapsed=sensor.predict(net,rgb,'native' if grid=='native' else 'full')
                if grid=='standard':
                    assert len(rows)==1 and np.array_equal(m['union'],m['bicubic']|m['real'])
                    m={k:m[k] for k in ['bicubic','real','union','crackpath']}
                for row in rows:w.writerow([r['id'],*row])
                sensor.store(sensor.filedata(dest,r),m,rows,'evaluation',s,grid,elapsed)
                if i%80==0:
                    assert shutil.disk_usage(t).free>4*2**30
                    print('measured',s,grid,i,len(rows),round(time.monotonic()-start,1),round(space(11.1),1),flush=True)
    net.pool.shutdown()
    write_json(t/'completed.json',dict(thr=net.thr,seed=s,trial=trial,images=len(docs),seconds=time.monotonic()-start,
               peak_mib=torch.cuda.max_memory_allocated()/2**20))
def score(arg):
    index,r,cache,grid=arg
    b=grid=='native'
    shape=(r['height'],r['width']) if b else (512,512)
    with np.load(sensor.filedata(cache,r),allow_pickle=False) as f:
        assert str(f['id'])==r['id']
        m={k:np.unpackbits(f[k],count=shape[0]*shape[1],bitorder='little').reshape(shape) for k in METHOD_LIST[grid]}
        n=len(f['tiles']);selected=int(f['tiles'][:,4].sum())
        secs=float(f['elapsed'])
    assert selected==(n+1)//2
    a=m['bicubic']
    if b:m['binary_union']=a|m['real']
    m['closing']=cv2.morphologyEx(a,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(7,7)))
    m['rooted'],_,stats=fill(a)
    assert list(m)==METHODS[grid]
    dec=dict(id=r['id'],ds=r['ds'],group=r['group'],sample=r['sample'],tiles=n,selected50=selected,
             seconds_all_branches=secs,**{'fill_'+k:v for k,v in stats.items()})
    # No reference masks, branch coordinates or widths were consulted to make the masks.
    x,y=read_pair(r,native=b)
    table=evaluate_rows(r,x,y,m,'bicubic',meta=dec)
    routes=route_table(y,m,table[0])
    vector=vector_table(r,m,index) if b else None
    return table,routes,vector
METHOD_LIST={'native':sensor.BASE,'standard':['bicubic','real','union','crackpath']}
def run(s,trial):
    sig='trial' if trial else freeze()
    shm=Path('/dev/shm')
    assert s in SEEDS and shm.is_dir() and shutil.disk_usage(shm).free>8*2**30
    rows=samples(trial)
    if trial:
        for r in rows:
            a=cv2.imread(r['img']);r.update(height=a.shape[0],width=a.shape[1])
        write_json(TMP/'trial.json',rows)
    uid=[r['id'] for r in rows]
    base=TMP/'rehearsal' if trial else RAW
    with tempfile.TemporaryDirectory(dir=shm,prefix='CrackPath_laser_') as tmp:
        stagepath=Path(tmp)
        subprocess.run([sys.executable,'-u',__file__,'_stage',str(s),tmp,str(int(trial))],check=True)
        source=read_json(stagepath/'completed.json')
        assert source['images']==len(rows)
        for grid in GRIDS:
            t=time.perf_counter();dest=base/grid/str(s);cache=stagepath/grid
            if not trial and (dest/'complete.json').is_file():
                assert read_json(dest/'complete.json')['frozen']==sig
                continue
            z=[];status=[];vectors=[];tiles=0
            with ProcessPoolExecutor(2 if trial else 6) as pool,Output(dest) as store:
                if store.masks is None:store.masks=Writer(dest,store.stack)
                jobs=[(i,r,cache,grid) for i,r in enumerate(rows)]
                for data,(bits,passed),v in pool.map(score,jobs,chunksize=2):
                    store.write(data);z.append(bits);status.append(passed);vectors.append(v);tiles+=data[2]['tiles']
                assert store.count==len(rows) and store.nrows==store.count*len(METHODS[grid])
                shutil.copyfile(cache/'tiles.csv.gz',dest/'tiles.csv.gz')
                np.savez_compressed(dest/'links.npz',id=np.array(uid),methods=METHODS[grid],flags=np.stack(z),states=np.stack(status))
                files=['links.npz','tiles.csv.gz']
                if grid=='native':
                    save_vectors(dest/'vectors.npz',uid,METHODS[grid],vectors);files.append('vectors.npz')
                store.finish(dict(seed=s,trial=trial,frozen=sig,grid=grid,methods=METHODS[grid],inference=source,tiles=tiles,
                    summary={k:sha(dest/k) for k in files},seconds=time.perf_counter()-t))
            print('scored',s,grid,len(rows),tiles,round(time.perf_counter()-t,2),flush=True)
if __name__=='__main__':
    if sys.argv[1]=='_stage':stage(int(sys.argv[2]),Path(sys.argv[3]),bool(int(sys.argv[4])))
    elif sys.argv[1]=='seal':print('sealed',seal(True),freeze(True))
    else:run(int(sys.argv[1]),'--trial' in sys.argv)
