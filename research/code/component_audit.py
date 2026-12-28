"""All-component topology census for stored 512x512 masks. Only CPU work.
Each overlap edge uses distinct pixels of one reference/prediction component pair.
Count foreground 8-components and bounded complement 4-components.
"""
from common import *
from journal_lock import PLAN,RAW,MAIN,sha,lock_program,lock_weights
from predictions import Reader
from concurrent.futures import ProcessPoolExecutor
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.ndimage import label,generate_binary_structure
import cv2,csv,gzip,argparse,itertools
cv2.setNumThreads(0)
CFG=PLAN['topology']
AUDIT=Path('results/audit')
SUPPORT=(1,3)
def decompose(m):
    assert m.dtype==np.uint8 and m.ndim==2 and m.max()<=1
    n,x=cv2.connectedComponents(m,connectivity=8)
    v=cv2.copyMakeBorder(m,1,1,1,1,cv2.BORDER_CONSTANT,value=0)
    k=cv2.connectedComponents(1-v,connectivity=4)[0]
    return n-1,k-2,x
def slow(m):
    x,n=label(m,generate_binary_structure(2,2))
    _,k=label(1-np.pad(m,1),generate_binary_structure(2,1))
    return n,k-1,x
def brute(g,h,edges):
    groups=[[] for i in range(g)]
    for a,b in edges:groups[int(a)].append(int(b))
    order=sorted(range(g),key=lambda u:len(groups[u]))
    from functools import lru_cache
    @lru_cache(None)
    def rec(i,used):
        if i==g:return 0
        best=rec(i+1,used)
        for b in groups[order[i]]:
            if not used&(1<<b):best=max(best,1+rec(i+1,used|(1<<b)))
        return best
    return rec(0,0)
def measurements(y,m,independent=False):
    g,gh,t=y
    h,hh,x=slow(m) if independent else decompose(m)
    if independent:
        from collections import Counter
        cnt=Counter((int(a)-1,int(b)-1) for a,b in zip(t.ravel(),x.ravel()) if a and b)
        keys=np.array([i*h+j for i,j in cnt],dtype=np.int64)
        sizes=np.array(list(cnt.values()),dtype=int)
    else:
        both=(x>0)&(t>0)
        keys,sizes=np.unique((t[both].astype(np.int64)-1)*h+(x[both]-1),return_counts=True)
    result=dict(gt=g,pred=h,gt_holes=gh,pred_holes=hh,tp=int(sizes.sum()),area=int((t>0).sum()),pred_area=int(m.sum()))
    prev=None
    for support in SUPPORT:
        k=keys[sizes>=support]
        if len(k):
            i,j=k//h,k%h
            both=csr_matrix((np.ones(len(i),np.int8),(i,j)),shape=(g,h))
            matched=brute(g,h,zip(i,j)) if independent else int((maximum_bipartite_matching(both,perm_type='column')>=0).sum())
            ref=np.bincount(i,minlength=g)
            pred=np.bincount(j,minlength=h)
        else:
            matched=0;ref=np.zeros(g,int);pred=np.zeros(h,int)
        assert matched<=min(g,h) and len(k)==ref.sum()==pred.sum()
        values=dict(edges=len(k),matched=matched,missed=int((ref==0).sum()),extra=int((pred==0).sum()),
                    split=int((ref>=2).sum()),merged=int((pred>=2).sum()),
                    split_excess=int((ref-1).clip(min=0).sum()),merge_excess=int((pred-1).clip(min=0).sum()))
        assert values['split_excess']==len(k)-g+values['missed']
        assert values['merge_excess']==len(k)-h+values['extra']
        if prev:
            for z in values:
                if z in ('missed','extra'):assert prev[z]<=values[z]
                else:assert prev[z]>=values[z]
        prev=values
        result.update({k+'_'+str(support):v for k,v in values.items()})
    return result
def verify():
    a=np.zeros((15,19),np.uint8)
    a[1,2:17]=a[10,2:17]=1
    p=a.copy();p[1:11,8]=1
    def compare(u,v):
        y=measurements(decompose(u),v)
        z=measurements(slow(u),v,True)
        assert y==z,(y,z)
        return y
    b=compare(a,p)
    assert b['merged_1']==b['merged_3']==1 and b['matched_1']==1 and b['missed_1']==0
    assert compare(p,a)['split_1']==1
    p[1:11,3]=1
    assert compare(p,p)['pred_holes']==1
    p[1,5]=0
    assert compare(p,p)['pred_holes']==0
    v=np.zeros_like(p)
    u=v.copy();u[2:5,1:4]=u[8:12,5:8]=1
    v[2:5,1:4]=v[6:8,12:15]=1
    b=compare(u,v)
    assert b['gt']==b['pred']==2 and b['matched_1']==1 and b['extra_3']==1 and b['missed_3']==1
    # Exhaust all pairs on 2x3 including diagonals, empty masks and full masks.
    arr=np.unpackbits(np.arange(64,dtype='uint8')[:,None],axis=1,bitorder='little')[:,:6].copy().reshape(64,2,3)
    for i,j in itertools.product(arr,repeat=2):compare(i,j)
    rng=np.random.default_rng(8302)
    for _ in range(1000):
        masks=[(rng.random((7,8))<rng.uniform(0,1)).astype('uint8') for j in range(2)]
        compare(*masks)
    return dict(enumerated=4096,random=1000,constructed=5,alternate='SciPy label and exhaustive graph matching',status='passed')
def begin(path,names,seed):
    global STORE,MODELS,SEED
    cv2.setNumThreads(0)
    STORE=Reader(path);MODELS=names;SEED=seed
def sample(row):
    uid=row['id'];_,target=read_pair(row)
    y=decompose(target)
    unique={};rows=[]
    for method in MODELS:
        key=STORE.mapping[uid,method]
        if key not in unique:unique[key]=measurements(y,STORE.read(uid,method))
        rows.append(dict(id=uid,group=row['group'],ds=row['ds'],split=row['split'],seed=SEED,method=method,**unique[key]))
    return rows
def run(arm,workers,trial):
    sig=lock_program('topology') if not trial else 'smoke'
    if arm=='joint' and not trial:lock_weights()
    assert arm in ['main','joint']
    out=Path('tmp/component_smoke') if trial else AUDIT
    out.mkdir(exist_ok=True,parents=True)
    methods=CFG['methods' if arm=='main' else 'extra_methods']
    tests=select(['test','external'])
    if trial:tests=tests[:30]
    root=MAIN if arm=='main' else RAW
    for seed in SEEDS:
        source=root/str(seed)
        name='component_'+arm+'_'+str(seed)
        report=out/(name+'.json');target=out/(name+'.csv.gz')
        if report.exists() and not trial:
            manifest=read_json(report)
            assert manifest['program']==sig and sha(target)==manifest['sha256']
            for f,h in manifest['files'].items():assert sha(f)==h
            continue
        space(10);start=time.perf_counter()
        sources={str(source/k):sha(source/k) for k in ['images.csv.gz','mask_index.csv.gz','complete.json','masks.zst']}
        n=0
        tmp=target.with_suffix('.part')
        with gzip.open(tmp,'wt',newline='',compresslevel=6) as f,ProcessPoolExecutor(workers,initializer=begin,initargs=(source,methods,seed)) as pool:
            for i,rows in enumerate(pool.map(sample,tests,chunksize=6)):
                if i==0:
                    writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
                    writer.writeheader()
                writer.writerows(rows)
                n+=len(rows)
                if i%1000==999:print(arm,seed,i+1,round(time.perf_counter()-start,2),flush=True)
        assert n==len(tests)*len(methods)
        tmp.replace(target)
        write_json(report,dict(program=sig,files=sources,seed=seed,sha256=sha(target),rows=n,methods=methods,seconds=time.perf_counter()-start))
        print('complete',arm,seed,n,round(time.perf_counter()-start,2),flush=True)
        if trial:break
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('study',choices=['main','joint','test']);p.add_argument('--trial',action='store_true')
    p.add_argument('--workers',type=int,default=4)
    a=p.parse_args();assert 1<=a.workers<=8
    if a.study=='test':
        v=verify()
        if not a.trial:v.update(program=lock_program('topology'));write_json(AUDIT/'component_check.json',v)
        print(v)
    else:run(a.study,a.workers,a.trial)
