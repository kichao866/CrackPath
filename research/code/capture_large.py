"""Hold-out whole-frame acquisition evaluation.

The six endpoints were specified in capture_plan.json. For a like-for-like
comparison on the very same annotation raster, also project the three 512
decisions (bicubic, graph and union) by nearest neighbour before scoring.
These diagnostic projections follow sensor_scale, do not tune the policy,
and are outside the prespecified directional tests.
"""
from common import *
from capture_lock import CFG,INDEX,plan,seal
from journal_lock import MAIN
from raw import Output
from predictions import Reader,Writer
from concurrent.futures import ProcessPoolExecutor
import sensor_scale as sensor
import multiprocessing,csv,gzip,cv2,sys
cv2.setNumThreads(0)
REPORT=CFG['entire']['methods']
TARGETS=REPORT+['standard_'+v for v in ['bicubic','crackpath','union']]
assert TARGETS==sensor.METHODS['full']
def init(seed,trial):
    sensor.origin=Reader((MAIN if trial else Path('results/acquisition'))/str(seed))
def synthetic(temp):
    out=[]
    for v,(h,w) in zip(select('val',DOMAINS)[:2],[(1024,1536),(2160,3840)]):
        rgb,y=read_pair(v)
        # Stress test from previously used source-validation pixels. No test imagery.
        rgb=cv2.resize(rgb,(w,h),interpolation=cv2.INTER_CUBIC)
        y=cv2.resize(y,(w,h),interpolation=cv2.INTER_NEAREST)
        path=temp/(v['id']+'_rgb.png');label=temp/(v['id']+'_label.png')
        assert cv2.imwrite(str(path),cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR))
        assert cv2.imwrite(str(label),y*255)
        out.append(dict(v,img=str(path),mask=str(label),height=h,width=w,crack_pixels=int(y.sum())))
    return out
def run(seed,trial,workers):
    import torch
    from deployment import Pipeline
    assert seed in SEEDS and 1<=workers<=5
    torch_setup(seed,.165)
    mark=plan() if trial else seal()
    typ='full'
    run='capture_whole_trial' if trial else 'capture_full'
    dest=Path('tmp' if trial else 'results')/run/str(seed)
    files=Path('tmp/capture_tiles')/run/str(seed)
    if not trial and (dest/'complete.json').exists():
        assert read_json(dest/'complete.json')['seal']==mark
        return
    space(11)
    files.mkdir(exist_ok=True,parents=True)
    rows=synthetic(files) if trial else [r for r in read_json(INDEX) if r['ds']=='LSU']
    if not trial:
        assert len(rows)>0 and read_json(Path('results/acquisition')/str(seed)/'complete.json')['seal']==mark
    start=time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    model=Pipeline(seed,bs=sensor.BS,threads=4)
    model.infer(np.zeros((sensor.BS,128,128,3),dtype='uint8'),.5)
    restored=[]
    hook=model.model.register_forward_pre_hook(lambda mod,args:restored.append(len(args[0])))
    total=0;pending=[]
    with Output(dest) as out,ProcessPoolExecutor(workers,mp_context=multiprocessing.get_context('spawn'),initializer=init,initargs=(seed,trial)) as pool:
        if out.masks is None:out.masks=Writer(dest,out.stack)
        with gzip.open(dest/'tiles.csv.gz.part','wt',newline='',compresslevel=4) as f:
            writer=csv.writer(f,lineterminator='\n')
            writer.writerow(['id']+sensor.TILE_COLUMNS)
            for i,r in enumerate(rows):
                entry=sensor.filedata(files,r)
                if not entry.exists() or trial:
                    space(10.5)
                    x=cv2.imread(r['img'],cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
                    x=cv2.cvtColor(x,cv2.COLOR_BGR2RGB)
                    assert x.shape==(r['height'],r['width'],3)
                    restored.clear()
                    with torch.inference_mode():masks,data,duration=sensor.predict(model,x,typ)
                    assert len(data)==sum(restored) and list(masks)==REPORT
                    if trial:
                        m,stat,p,loc,selected,_=model.whole(sensor.observe(x,typ),x.shape[:2],1.)
                        np.testing.assert_array_equal(p>=model.thr,masks['bicubic'])
                        np.testing.assert_array_equal(m>=model.thr,masks['crackpath'])
                        assert len(loc)==len(selected)==len(data)
                    sensor.store(entry,masks,data,mark,seed,typ,duration)
                    del masks,x
                total+=sensor.write_tiles(writer,r,files,mark,seed,typ)
                pending.append(pool.submit(sensor.score,(r,typ,files)))
                if len(pending)>workers+2:out.write(pending.pop(0).result())
                if i%10==0 or trial:
                    print('LSU full',seed,i+1,len(rows),'tiles',total,'seconds',round(time.monotonic()-start,2),
                        'peak',round(torch.cuda.max_memory_allocated()/2**20),'GiB',round(space(10),2),flush=True)
        for job in pending:out.write(job.result())
        assert out.count==len(rows) and out.nrows==out.count*len(TARGETS)
        out.finish(dict(seed=seed,trial=trial,seal=mark,threshold=model.thr,methods=TARGETS,prespecified=REPORT,
            diagnostic_projection=TARGETS[len(REPORT):],tiles=total,sr_processed=total,shared=True,patch=128,stride=112,
            seconds=time.monotonic()-start,peak_mib=torch.cuda.max_memory_allocated()/2**20,block=sensor.LIMIT,microbatch=sensor.BS))
    hook.remove();model.close()
    assert (dest/'complete.json').is_file() and (dest/'masks.zst').stat().st_size>0
    assert files.resolve().is_relative_to(ROOT/'tmp/capture_tiles')
    for r in rows:
        for p in [sensor.filedata(files,r)]+([Path(r['img']),Path(r['mask'])] if trial else []):
            assert p.resolve().parent==files.resolve() and not p.is_symlink()
            p.unlink()
    print('LSU full done',seed,total,flush=True)
if __name__=='__main__':run(int(sys.argv[1]),'--trial' in sys.argv,3)
