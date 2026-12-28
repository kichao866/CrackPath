"""Apply the prediction-only fill to all regular grids. Verify and score afterwards."""
import json,csv,gzip,time,sys,argparse,os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from rooted import fill,H
from rooted_lock import plan,freeze,sha,DIR,series,INDEX
from rooted_unit import unit
from negative_verify import source
from predictions import Reader
from common import np,read_json,write_json,select,read_pair,space
from metrics import reference,score
from coherent_raster import Raster
from inspection import raster
import cv2
cv2.setNumThreads(1)
def init(folder):
    global F
    F=Reader(folder)
def one(pair):
    r,record=pair
    k=r['id'];assert k==record['id']
    a=F.read(k,'bicubic')
    m,u,info=fill(a)
    info['before_grid']=info.pop('covered')
    p=np.flatnonzero(m^a).astype('<u4')
    q=np.flatnonzero(m^u).astype('<u4')
    assert (m<=u).all() and len(p)==info['added'] and len(q)+len(p)==info['relaxed']
    # Independent nearest map and coverage.
    ac,ah=raster(a);mc,mh=raster(m)
    lookup=np.zeros(mc.max()+1,'i4');lookup[mc[a.ravel()>0]]=ac[a.ravel()>0]
    assert np.array_equal(np.sort(lookup),np.arange(ac.max()+1)) and np.array_equal(lookup[mc],ac)
    assert np.all(ah<=mh) and int(mh.sum()-ah.sum())==info['gain']
    y=read_pair(r)[1];ref=reference(y)
    N=int(record['N']);P=int(record['P'])
    coords=ref.coords()
    ras=Raster(a.shape,ref.paths(),coords)
    old=ref.quick(a)[1]
    assert len(old)==N+P and len(coords)==P
    def bits(table):return sum(int(t[0])<<i for i,t in enumerate(table))
    start=int(record['near_start']);original_negative=bits(old[P:])
    assert start==bits(old[:P]) and int(record['base_area'])==int(a.sum())
    metrics,detail,states,reverse=score(ref,m,old)
    joined=bits(detail[:P])
    assert not (start&~joined) and bits(detail[P:])==original_negative
    assert metrics['p10']==metrics['n10']==metrics['n01']==0
    before,wrong,_,c0,n0=ras.evaluate(a)
    after,wrong1,_,c1,n1=ras.evaluate(m)
    assert (before,wrong,after,wrong1)==(start,original_negative,joined,original_negative)
    assert c0==int(record['common_start']) and not (n0&~n1 or c0&~c1)
    maximum=int(record['near_contact'])
    uh=cv2.dilate(u,H).ravel()
    for j,line in enumerate(coords):
        if 10*int(uh[line].sum())<7*len(line):maximum&=~(1<<j)
    assert not joined&~maximum
    assert not info['dominates'] or joined==maximum
    assert int(metrics['tp'])==int((m&y).sum()) and int(metrics['fp'])==int((m&~y).sum())
    item=dict(id=k,P=P,N=N,base=int(a.sum()),tp_before=int((a&y).sum()),fp_before=int((a&~y).sum()),
          start=start,negative=original_negative,rescued=joined^start,possible_routes=maximum^start,
          common=c0,wrong=n0,common_added=c0^c1,wrong_added=n0^n1,**info,**metrics)
    # Each path row is aligned to ref.paths(), with the two nearest decisions and APLS.
    return item,p,q,np.hstack((np.asarray(ref.paths(),dtype=float).reshape(-1,4),
            np.asarray(old,dtype=float).reshape(-1,5),detail)),reverse
def run(name,s,root,workers,sig,trial):
    label=f'{name}_{s}'
    target=DIR/label
    paths=[target.with_suffix('.'+v) for v in ['csv.gz','npz','json']]
    csvpath,npzpath,meta=paths
    detail=DIR/'raw'/(label+'.npz')
    design=read_json(DIR.parent/'design.json')['files']
    for name0 in ('images.csv.gz','mask_index.csv.gz','masks.zst','complete.json'):
        f=root/name0
        assert sha(f)==design[str(f)]
    if meta.is_file() and not trial:
        old=read_json(meta)
        assert old['freeze']==sig
        for file,h in old['files'].items():assert sha(file)==h
        print('verified',label);return
    if not trial:
        assert not any(f.exists() for f in [csvpath,npzpath,meta,detail])
        detail.parent.mkdir(exist_ok=True)
    space(11)
    sample=select(['val','dev','test','external']) if name=='original' else read_json(INDEX)
    records=list(source(str(DIR.parent.parent/(label+'.csv.gz'))))
    assert len(sample)==len(records)
    if trial:
        # Small pipeline and shape test only.
        sample=sample[::113];records=records[::113]
    data=[];on=[];relax=[];fwd=[];rev=[];start=time.monotonic()
    with ProcessPoolExecutor(workers,initializer=init,initargs=(root,)) as pool:
        for i,(row,p,q,z,v) in enumerate(pool.map(one,zip(sample,records,strict=True),chunksize=5),1):
            data.append(row);on.append(p);relax.append(q);fwd.append(z);rev.append(v)
            if i%1000==0:print(label,i,round(time.monotonic()-start,1),flush=True)
    print(label,len(data),'seconds',round(time.monotonic()-start,1),flush=True)
    if trial:return
    def sizes(x):return np.cumsum([0]+[len(v) for v in x],dtype='<i4')
    np.savez_compressed(npzpath,added=np.concatenate(on),unselected=np.concatenate(relax),
                         begin=sizes(on),loose=sizes(relax))
    np.savez_compressed(detail,forward=np.concatenate(fwd),reverse=np.concatenate(rev),
                         begin=sizes(fwd),back=sizes(rev))
    with gzip.open(csvpath,'wt',encoding='utf8',newline='',compresslevel=6) as h:
        w=csv.DictWriter(h,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    write_json(meta,dict(freeze=sig,image_runs=len(data),seconds=time.monotonic()-start,
            files={str(p):sha(p) for p in (csvpath,npzpath,detail)}))
def main():
    assert __debug__
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workers',type=int,default=5)
    p.add_argument('--trial',action='store_true')
    p.add_argument('--write',action='store_true')
    args=p.parse_args()
    if args.write==args.trial:p.error('Specify one of --trial and --write')
    sig=plan() if args.trial else freeze()
    if not args.trial:
        tests=unit()
        if not (DIR/'unit.json').is_file():write_json(DIR/'unit.json',tests)
        assert read_json(DIR/'unit.json')==tests
    for name,s,root in series():
        if not args.trial or s==42:run(name,s,root,args.workers,sig,args.trial)
if __name__=='__main__':main()
