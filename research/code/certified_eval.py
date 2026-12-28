"""Apply a mask-only postprocessor before reading the annotation. No learned parameters."""
from common import *
from certified_lock import AUD,ACQ,MAIN,OLD,NEW,ALL,BASE,ARMS,INDEX,seal,sha
from certified_check import Evidence,unit,protect
from coherent_raster import Raster
from raw import Output,evaluate_rows
from predictions import Reader,Writer
from metrics import reference
import cv2,sys
from concurrent.futures import ProcessPoolExecutor
cv2.setNumThreads(0)
def init(folder):
    global PRIOR
    PRIOR=Reader(folder)
def apply_one(a,proposed):
    """Single-policy inference entry point for an arbitrary mask, no file or label reads."""
    return protect(a,np.asarray(proposed,dtype=np.uint8)[None],[0])[0]
def requests(base):
    a=base['bicubic'];p=base['crackpath']
    return dict(zip(ARMS,[p,a|p,p,base['independent'],base['real'],base['union'],base['geometry'],np.ones_like(a)],strict=True))
def one(r):
    uid=r['id']
    masks={k:PRIOR.read(uid,k) for k in BASE}
    a=masks['bicubic'];proposed=requests(masks)
    t0=time.perf_counter_ns()
    accepted=apply_one(a,masks['crackpath'])
    t1=time.perf_counter_ns()
    arr=protect(a,np.stack(list(proposed.values())),[0,0,1,0,0,0,0,0])
    t2=time.perf_counter_ns()
    assert np.array_equal(arr[0],accepted)
    masks.update(zip(ARMS,arr,strict=True))
    d=dict(id=uid,ds=r['ds'],group=r['group'],cpu_one_ns=t1-t0,cpu_all_ns=t2-t1)
    evidence=Evidence(a);total=0
    for k,m in zip(ARMS,arr,strict=True):
        proposal=proposed[k]
        assert not ((m^a)&~(proposal^a)).any()
        total+=evidence.verify(m)
        for lab,v in [('request',proposal),('accept',m)]:
            d[k+'_'+lab+'_add']=int((v&(1-a)).sum())
            d[k+'_'+lab+'_remove']=int((a&(1-v)).sum())
    d['anchors_scanned']=total
    # Only here do the observations and annotation enter the computation.
    rgb,y=read_pair(r);ref=reference(y)
    raster=Raster(a.shape,ref.paths(),ref.coords())
    table={};states=[]
    for k,m in masks.items():
        z=hashlib.blake2b(m,digest_size=16).digest()
        if z not in table:table[z]=raster.evaluate(m)
        now=table[z]
        if k in ARMS:
            old=states[0]
            assert all(not (old[i]&~now[i]) for i in (0,2,3)) and old[1]==now[1] and old[4]==now[4],(uid,k,old,now)
        states.append(now)
    data=evaluate_rows(r,rgb,y,masks,'bicubic',meta=d)
    for m,b in zip(data[0],states,strict=True):
        assert (m['p11']+m['p01'],m['n11']+m['n01'])==(b[0].bit_count(),b[1].bit_count())
        if m['method'] in ARMS:assert m['p10']==m['n01']==m['n10']==0
    return data,np.asarray(states,dtype=np.uint32)
def run(seed,extra,trial,cores):
    sig='trial' if trial else seal()
    dest=(Path('tmp/certified') if trial else NEW if extra else OLD)/str(seed)
    src=(ACQ if extra and not trial else MAIN)/str(seed)
    if not trial and (dest/'complete.json').exists():
        assert read_json(dest/'complete.json')['seal']==sig
        return
    if extra and not trial:
        from capture_lock import seal as acquisition_seal
        assert read_json(src/'complete.json')['seal']==acquisition_seal()
    rows=select('val',DOMAINS)[:32] if trial else read_json(INDEX) if extra else select(['val','dev','test','external'])
    assert len(rows)==(32 if trial else 852 if extra else 6327)
    assert (src/'complete.json').exists()
    space(11.6)
    tic=time.monotonic();arr=[]
    with Output(dest) as out,ProcessPoolExecutor(cores,initializer=init,initargs=(src,)) as pool:
        assert out.masks is None
        out.masks=Writer(dest,out.stack)
        for i,(data,states) in enumerate(pool.map(one,rows,chunksize=5)):
            out.write(data);arr.append(states)
            if (i+1)%400==0:print(seed,i+1,len(rows),round(time.monotonic()-tic,2),round(space(11),2),flush=True)
        assert out.count==len(rows) and out.nrows==len(rows)*len(ALL)
        f=dest/'routes.npz'
        np.savez_compressed(f,id=np.asarray([r['id'] for r in rows]),method=np.asarray(ALL),
                    fields=np.asarray(['nearest_p','nearest_n','loose_p','common_p','any_n']),state=np.stack(arr))
        out.finish(dict(seed=seed,source=sha(src/'complete.json'),seal=sig,trial=trial,acquisition=extra,
                    routes=sha(f),methods=ALL,seconds=time.monotonic()-tic,workers=cores))
    print('done',seed,len(rows),dest,round(time.monotonic()-tic,1),flush=True)
if __name__=='__main__':
    mode=sys.argv[1];assert mode in ['main','extra','trial']
    tests=unit()
    if mode!='trial' and not (AUD/'unit.json').exists():write_json(AUD/'unit.json',tests)
    for s in ([42] if mode=='trial' else SEEDS):run(s,mode=='extra',mode=='trial',2 if mode=='trial' else 6)
