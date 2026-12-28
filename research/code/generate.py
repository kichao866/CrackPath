"""Generate exact degraded arrays, checksum all views and optionally materialise selected observations."""
from common import *
from concurrent.futures import ProcessPoolExecutor
import cv2,csv,gzip,argparse
cv2.setNumThreads(0)
def generate(item):
    r,scales,modes,save=item
    x,y=read_pair(r);rows=[]
    for scale in scales:
        for m in modes:
            v=degrade(x,r['id'],scale,m)
            if save:
                p=Path('cache/observations')/f'x{scale}_{m}'
                p.mkdir(parents=True,exist_ok=True)
                assert cv2.imwrite(str(p/(r['id']+'.png')),cv2.cvtColor(v,cv2.COLOR_RGB2BGR))
            rows.append([r['id'],scale,m,v.shape[1],v.shape[0],hashlib.sha256(v).hexdigest(),hashlib.sha256(y).hexdigest()])
    return rows
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--scales',nargs='+',type=int,default=[2,4,8])
    p.add_argument('--modes',nargs='+',default=MODES)
    p.add_argument('--ds',nargs='+')
    p.add_argument('--save',action='store_true')
    p.add_argument('--workers',type=int,default=5)
    p.add_argument('--name',default='degradations')
    a=p.parse_args()
    target=Path('data/index')/(a.name+'.csv.gz')
    with ProcessPoolExecutor(a.workers) as pool,gzip.open(target.with_suffix('.part'),'wt',compresslevel=3) as f:
        w=csv.writer(f);w.writerow(['id','scale','degradation','width','height','sha256_rgb','sha256_binary512'])
        for i,rows in enumerate(pool.map(generate,((r,a.scales,a.modes,a.save) for r in select(ds=a.ds)),chunksize=6)):
            if i%100==0:print(i,space(12),flush=True)
            w.writerows(rows)
    target.with_suffix('.part').replace(target)
