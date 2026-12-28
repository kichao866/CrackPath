"""Post hoc completion of the prediction-only geometric objective.
The first pass reached the route bound but had a branch cap. Replay the
uncapped method on all images. Retain the additional results for every
previously capped input. Never replace the bounded outputs.
"""
from rooted_lock import DIR,series,sha,bind,freeze,INDEX
from rooted_verify import source,LOC,Q
from rooted_exact import Exact,unit
from common import space,write_json,read_json,select
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
from pathlib import Path
from rooted import cv2,np
import rooted_run as run
import argparse,json,csv,gzip,time
P=DIR/'completion'
def seal(write=False):
    if write:P.mkdir(exist_ok=True)
    if not (P/'seal.json').exists():assert not list(P.glob('*.npz'))
    freeze()
    return bind(P/'seal.json',[DIR/'verified.json',DIR/'freeze.json','code/rooted_exact.py',
                'code/rooted_finish.py','code/coherent_raster.py'],
           'Uncapped optimisation after route results and 27-case speed pilot',write)
def init(root,label):
    global PREV,FIRST,PX,IND
    run.init(root)
    FIRST=list(source(Q+label+'.csv.gz'))
    with np.load(DIR/(label+'.npz')) as f:
        PX=f['added'];IND=f['begin']
def step(data):
    i,sample,ref=data
    k=sample['id'];r=FIRST[i];assert k==r['id']
    a=run.F.read(k,'bicubic')
    em=Exact(a)
    m,counts=em.run(a)
    x=np.flatnonzero(m^a)
    y=PX[IND[i]:IND[i+1]]
    same=np.array_equal(x,y)
    changed=not same
    assert (counts['gain'],len(x),tuple(x[::-1]))>=(int(r['gain']),len(y),tuple(y[::-1]))
    if int(r['exact']):
        assert same
        return counts,None
    allowed=em.close(em.allowed)
    bound=np.pad(a,4);bound.ravel()[list(allowed)]=1
    u=np.ascontiguousarray(bound[4:-4,4:-4])
    # Reuse the original raster checks and scoring on a fixed, already chosen mask.
    info={key:int(r[key]) for key in 'candidates relaxed conflicts blocks branched possible'.split()}
    info.update(counts,dominates=int(counts['gain']==counts['possible']),exact=1,covered=em.start)
    def adapter(view):
        assert np.array_equal(view,a)
        return m,u,info.copy()
    legacy=run.fill
    try:
        run.fill=adapter
        item,p,q,forward,backward=run.one((sample,ref))
    finally:run.fill=legacy
    item.update(ordinal=i,changed=int(changed))
    assert np.array_equal(p,x)
    return counts,(item,p,np.packbits(a,axis=1,bitorder='little'),forward,backward)
def compute(panel,s,root,sig,njobs):
    name=panel+'_'+str(s)
    log=P/(name+'.json')
    detail=P/(name+'.npz')
    images=P/(name+'.csv.gz')
    if log.exists():
        r=read_json(log);assert r['seal']==sig
        for f,h in r['files'].items():assert sha(f)==h
        return
    assert not detail.exists() and not images.exists()
    space(11)
    before=read_json(DIR/(name+'.json'))
    for f,h in before['files'].items():assert sha(f)==h
    original=read_json(DIR.parent/'design.json')['files']
    for k in ('masks.zst','mask_index.csv.gz','images.csv.gz'):
        assert sha(root/k)==original[str(root/k)]
    data=select(['val','dev','test','external']) if panel=='original' else read_json(INDEX)
    rows=list(source(LOC+name+'.csv.gz'));assert len(rows)==len(data)
    start=time.monotonic()
    a=[];p=[];u=[];f=[];r=[];work=[]
    with ProcessPoolExecutor(njobs,initializer=init,initargs=(root,name)) as pool:
        for j,(measure,output) in enumerate(pool.map(step,zip(range(len(data)),data,rows,strict=True),chunksize=5),1):
            work.append([measure[k] for k in ('states','splits','rejected')])
            if j%1000==0:print(name,j,round(time.monotonic()-start,1),flush=True)
            if output is None:continue
            item,x,b,forward,reverse=output
            a.append(item);p.append(x);u.append(b);f.append(forward);r.append(reverse)
    assert a and len(work)==len(data)
    def starts(groups):return np.cumsum([0]+[len(v) for v in groups],dtype='<i4')
    np.savez_compressed(detail,bases=np.stack(u),added=np.concatenate(p),begin=starts(p),
        forward=np.concatenate(f),rev=np.concatenate(r),start=starts(f),back=starts(r),work=np.asarray(work,dtype='<i4'))
    with gzip.open(images,'wt',encoding='utf8',newline='') as h:
        w=csv.DictWriter(h,list(a[0]));w.writeheader();w.writerows(a)
    result=dict(seal=sig,files={str(f):sha(f) for f in (detail,images)},rows=len(data),limited=len(a),
          changed=sum(t['changed'] for t in a),seconds=time.monotonic()-start)
    write_json(log,result)
    print('completed',name,len(data),len(a),result['changed'],round(result['seconds'],1),flush=True)
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Need assertions')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=6)
    parser.add_argument('--write',action='store_true',required=True)
    args=parser.parse_args()
    sig=seal(True)
    tests=unit()
    if not (P/'unit.json').exists():write_json(P/'unit.json',tests)
    assert read_json(P/'unit.json')==tests
    print(tests,flush=True)
    for a,b,c in series():compute(a,b,c,sig,args.workers)
