"""Optical zoom and true sensor-resolution evaluation with the official UAV-CrackX inputs.
Shared work for the three quotas is performed once. There is no artificial downsampling.
Unlabelled inputs are never passed to a reference evaluator, and predictions stay local.
"""
from common import *
from deployment import Pipeline,tiles
from field import FieldMerge,raw_image
from raw import evaluate_rows,Output
from protocol import RUN_ROOT,PROTOCOL
from concurrent.futures import ProcessPoolExecutor
from zipfile import ZipFile,ZIP_STORED
import cv2,torch,csv,gzip,argparse
cv2.setNumThreads(0)
KEYS=('bicubic','crackpath50','crackpath100')
def native_reproject(shape,locations,pre,restored,chosen):
    h,w=shape
    merged=FieldMerge(h,w)
    half=np.zeros((h,w),np.float32)
    for i,(y,x) in enumerate(locations):
        merged.add(y,x,pre[i],restored[i])
        tile=restored[i] if i in chosen else pre[i]
        half[y:y+128,x:x+128]+=cv2.resize(tile,(128,128),interpolation=cv2.INTER_AREA)*merged.window
    before,after=merged.finish()
    mid=np.rint(half/merged.w).clip(0,255).astype('uint8')
    return dict(zip(KEYS,(before,mid,after)))
@torch.inference_mode()
def predict(pipe,x):
    t=time.perf_counter()
    patches,locations=tiles(x)
    p0,f0=pipe.segment(pipe.preprocess(patches))
    selected,scores=pipe.select(patches,p0,f0,(len(patches)+1)//2)
    assert np.isfinite(scores).all()
    order=np.arange(len(patches))
    p1,f1=pipe.segment(patches,True)
    merged,plan=pipe.edit(patches,p0,f0,p1,f1,order)
    chosen=set(selected.tolist())
    conf=native_reproject(x.shape[:2],locations,p0,merged,chosen)
    assert len(chosen)==(len(patches)+1)//2
    sec=time.perf_counter()-t
    per_tile=[(k,y,q,float(scores[k]),int(k in chosen),int(plan[k])) for k,(y,q) in enumerate(locations)]
    return conf,per_tile,sec
def encode(item):
    r,scores,per_tile,elapsed,thr=item
    labelled=r['split']=='external';uid=r['id']
    masks={k:(v>=thr).astype('uint8') for k,v in scores.items()}
    log=dict(id=uid,zoom=r['zoom'],reference=labelled,source_split=r['original_split'],native_h=r['height'],native_w=r['width'],
             tiles=len(per_tile),restored50=sum(t[4] for t in per_tile),joint_seconds=elapsed)
    bits=[]
    for key,m in masks.items():
        assert m.shape==(r['height'],r['width'])
        ok,b=cv2.imencode('.png',m,[cv2.IMWRITE_PNG_COMPRESSION,6]);assert ok
        path=f"{r['original_split']}/{key}/UAV-CrackX{r['zoom']}/{Path(r['img']).stem}.png"
        log[key+'_pixels']=int(m.sum())
        log[key+'_file']=path
        log[key+'_sha256']=hashlib.sha256(b).hexdigest()
        bits.append((path,b.tobytes()))
    if labelled:
        rgb,truth=read_pair(r,True)
        record=evaluate_rows(r,rgb,truth,masks,'bicubic',meta=log,probs=scores,thresholds=dict.fromkeys(scores,thr))
    else:record=None
    return record,log,bits,[(uid,)+t for t in per_tile]
def run(seed,trial=False):
    assert PROTOCOL==2 and (RUN_ROOT/'release.json').exists()
    torch_setup(seed,.25)
    outdir=Path('tmp/uav_try' if trial else 'results/uav_native')/str(seed)
    if (outdir/'complete.json').exists() and not trial:return
    outdir.mkdir(exist_ok=True,parents=True)
    labelled=select('external','UAV-CrackX')
    hidden=read_json('data/index/uav_unlabeled.json')
    assert all('mask' not in v for v in hidden)
    assert len(hidden)==300 and len(labelled)==1200
    if trial:
        labelled=[next(v for v in labelled if v['zoom']==z) for z in (4,8,16)]
        hidden=[next(v for v in hidden if v['zoom']==z) for z in (4,8,16)]
    rows=labelled+hidden
    pipe=Pipeline(seed,bs=4)
    pipe.infer(tiles(raw_image(rows[0]['img']))[0][:4],.5)
    torch.cuda.reset_peak_memory_stats()
    start=time.time();pending=[];entries=0
    with Output(outdir) as result,ProcessPoolExecutor(3) as workers:
        with ZipFile(outdir/'predictions.zip.part','w',compression=ZIP_STORED,allowZip64=True) as z,\
             gzip.open(outdir/'tiling.csv.gz.part','wt',compresslevel=3) as csvf,\
             gzip.open(outdir/'index.csv.gz.part','wt',compresslevel=3) as meta:
            tile=csv.writer(csvf);idx=None
            tile.writerow('id tile y x priority selected50 operation_bits100'.split())
            def drain():
                nonlocal entries,idx
                res,log,items,patches=pending.pop(0).result()
                if res is not None:result.write(res)
                if idx is None:idx=csv.DictWriter(meta,fieldnames=log.keys());idx.writeheader()
                idx.writerow(log)
                for file,data in items:z.writestr(file,data)
                tile.writerows(patches)
                entries+=len(items)
            for j,r in enumerate(rows):
                if j%50==0:print(seed,j,len(rows),round(time.time()-start,1),round(space(11),2),flush=True)
                assert r['ds']=='UAV-CrackX'
                x=raw_image(r['img'])
                assert hashlib.sha256(x).hexdigest()==r['rgb_sha256']
                values,per_tile,elapsed=predict(pipe,x)
                pending.append(workers.submit(encode,(r,values,per_tile,elapsed,pipe.thr)))
                if len(pending)>6:drain()
            while pending:drain()
        assert result.count==len(labelled) and entries==3*len(rows)
        with ZipFile(outdir/'predictions.zip.part') as z:assert z.testzip() is None and len(z.namelist())==entries
        (outdir/'predictions.zip.part').replace(outdir/'predictions.zip')
        result.finish(dict(seed=seed,threshold=pipe.thr,patch=128,stride=112,labelled=len(labelled),unlabelled=len(hidden),
             exported=entries,format='PNG uint8, 0 background and 1 crack',shared_pipeline=True,mechanism='native LR, no added degradation',
             wall_seconds=time.time()-start,peak_mib=torch.cuda.max_memory_allocated()/2**20,trial=trial))
    pipe.close()
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('seed',type=int,choices=SEEDS);p.add_argument('--trial',action='store_true')
    a=p.parse_args();run(a.seed,a.trial)
