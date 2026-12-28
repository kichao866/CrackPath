"""Independent-channel disturbance diagnostic. The deployed decision uses only the LR RGB tile."""
from common import *
import csv,cv2,gzip,sys,itertools
from concurrent.futures import ProcessPoolExecutor
cv2.setNumThreads(0)
DESIGN='code/noise_plan.json'
SEAL=Path('results/audit/noise_lock.json')
TRAIN=Path('results/audit/noise_fit.csv.gz')
WEIGHT=Path('results/audit/noise_gate.json')
SCORES=Path('results/audit/noise_grid.csv.gz')
RULE=read_json(DESIGN)
MODES_EXTRA=tuple(RULE['new_modes'])
ROOT_OUT=Path('results/noise_shift')
GRID_KEYS=[(s,k) for s in RULE['scale'] for k in MODES]
def sha(f):
    with Path(f).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def iso_utc():
    return time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())
def noise_ticks(lr):
    # Non-overlapping diagonal Haar details. Discard at most the last odd row and column.
    if lr.dtype!=np.uint8 or lr.ndim!=3 or lr.shape[2]!=3 or min(lr.shape[:2])<2:raise ValueError('Expected an RGB uint8 raster of at least 2 by 2 pixels')
    a=lr[:lr.shape[0]//2*2,:lr.shape[1]//2*2].astype(np.int16)
    t=a[::2,::2]+a[1::2,1::2]-a[::2,1::2]-a[1::2,::2]
    # All sums fit in signed int16. Twice the even-count median is an integer.
    return int(2*min(np.median(np.abs(t[:,:,i]-t[:,:,j])) for i,j in ((0,1),(1,2),(0,2))))
def approx_sd(ticks):
    return float(ticks)/(2.*math.sqrt(8.)*.6744897501960817)
def route(lr,cut):
    return 'real' if noise_ticks(lr)>=cut else 'crackpath'
def blend(lr,cut,graph,real):
    if graph.shape!=real.shape:raise ValueError('Two aligned outputs are required')
    return real if route(lr,cut)=='real' else graph
def extra(rgb,uid,k):
    assert k in MODES_EXTRA or k=='plain'
    lr=degrade(rgb,uid,4,'plain')
    if k=='plain':return lr
    x=lr.astype(np.float64)
    gen=np.random.default_rng(digest('CP_HH_challenge_1|'+uid))
    rgb_eps=gen.standard_normal(x.shape)
    grey=gen.standard_normal(x.shape[:2]+(1,))
    if k=='poisson':val=gen.poisson(x)
    elif k=='correlated10':val=x+10.*(math.sqrt(.75)*grey+.5*rgb_eps)
    elif k=='gray10':val=x+10.*grey
    elif k=='jpeg75':val=x+10.*rgb_eps
    else:val=x+int(k[3:])*rgb_eps
    out=np.clip(np.rint(val),0,255).astype('uint8')
    if k=='jpeg75':
        ok,buf=cv2.imencode('.jpg',cv2.cvtColor(out,cv2.COLOR_RGB2BGR),[cv2.IMWRITE_JPEG_QUALITY,75])
        assert ok
        out=cv2.cvtColor(cv2.imdecode(buf,cv2.IMREAD_COLOR),cv2.COLOR_BGR2RGB)
    return out
def fit(scores,limit):
    n=len(scores)
    assert n and scores.shape==(n,len(GRID_KEYS)) and scores.min()>=0 and scores.max()<=2040
    counts=np.array([np.bincount(row,minlength=2042) for row in scores.T],np.int64)
    selected=counts[:,::-1].cumsum(axis=1)[:,::-1]
    positive=np.array([d=='noise' for _,d in GRID_KEYS])
    fp=selected[~positive];fn=n-selected[positive]
    valid=(fp.max(axis=0)<=int(n*limit))
    a=fp.sum(axis=0);b=fn.sum(axis=0)
    ranks=6*b+a
    best=np.flatnonzero(valid&(ranks==min(ranks[valid])))
    best=best[a[best]==a[best].min()]
    cut=int(best[(len(best)-1)//2])
    return dict(cut_ticks=cut,sd_equivalent=approx_sd(cut),error_weighted=int(ranks[cut]),negative_budget_per_cell=int(n*limit),
        positive_missed=int(b[cut]),negative_switched=int(a[cut]),points=int(n*len(GRID_KEYS)),n_images=n,
        tied=[int(v) for v in best],by_condition=[dict(scale=s,mode=k,switched=int(t)) for (s,k),t in zip(GRID_KEYS,selected[:,cut])])
def tests():
    import statistics
    def slow(x):
        h,w,_=x.shape
        def hh(i,j,a):
            return sum(int(x[i+dy,j+dx,a])*(-1)**(dy+dx) for dy in range(2) for dx in range(2))
        return int(min(2*statistics.median([abs(hh(i,j,a)-hh(i,j,b)) for i in range(0,h-1,2) for j in range(0,w-1,2)])
                       for a,b in ((0,1),(1,2),(0,2))))
    g=np.random.default_rng(567)
    for sh in [(2,2),(3,5),(9,14),(32,24),(65,64),(128,128)]:
        x=g.integers(0,256,(*sh,3),dtype=np.uint8)
        assert noise_ticks(x)==slow(x)==noise_ticks(x[:,:,::-1])
        assert noise_ticks(x[:,:,[0,0,1]])==0
    q=np.full((512,512,3),128,np.uint8)
    assert noise_ticks(q)==0 and noise_ticks(extra(q,'unit','gray10'))==0
    assert 13<approx_sd(noise_ticks(extra(q,'unit','rgb14')))<15
    for shape in (1,51,401):
        r=g.integers(0,18,(shape,21))
        pos=np.array([m=='noise' for _,m in GRID_KEYS])
        r[:,pos]+=12
        got=fit(r,.005)
        check=[]
        for t in range(2042):
            bad=(r[:,~pos]>=t).sum(axis=0)
            if bad.max()>int(shape*.005):continue
            e=bad.sum()+6*(r[:,pos]<t).sum()
            check.append(((int(e),int(bad.sum())),t))
        key=min(check)[0];tied=[t for k,t in check if k==key]
        assert tied==got['tied'] and got['cut_ticks']==tied[(len(tied)-1)//2]
    print('Independent contrast, quantization and threshold checks passed.',flush=True)
def lock():
    records=['code/'+k for k in ['noise_plan.json','noise_gate.py','noise_shift.py','noise_stats.py','noise_live.py','common.py',
        'paired.py','eval_graph.py','grid_eval.py','grid_stats.py','policy.py','learn.py','analysis_tables.py','budgets.py','raw.py','predictions.py','operations.py']]
    records+=['data/index/manifest.json','data/index/generated_first.csv.gz','data/index/generated_second.csv.gz','runs/crackpath2/release.json',
        'results/audit/grid_plan.json','results/stats/factor_grid_sources.csv','results/stats/factor_grid_seeds.csv']
    records.extend(['weights/realesr-general-x4v3.pth','code/infer.py','code/deployment.py','code/restore.py','runs/crackpath2/search.json','runs/crackpath2/gate.json'])
    for s in SEEDS:records.extend([f'runs/segformer/{s}/best.pt',f'runs/crackpath2/{s}/full/joint.pt',f'runs/crackpath2/{s}/full/direct.pt'])
    for row in csv.DictReader(open('results/stats/factor_grid_sources.csv')):
        src=row['source']
        assert sha(src+'/complete.json')==row['input_meta']
        records.extend(src+'/'+n for n in ['complete.json','images.csv.gz','decisions.csv.gz'])
    assert len(records)==len(set(records))
    h={'hashes':{f:sha(f) for f in records},'design':RULE,'order':'After grid review, before noise calibration and distribution-shift replay.'}
    if SEAL.exists():
        q=read_json(SEAL);q.pop('created');assert q==h
    else:
        assert not WEIGHT.exists() and not list(ROOT_OUT.glob('*/*/complete.json'))
        write_json(SEAL,dict(created=iso_utc(),**h))
    print('Locked',len(records),sha(SEAL))
def check_lock():
    d=read_json(SEAL)
    for k,v in d['hashes'].items():
        if k.startswith('code/'):assert sha(k)==v,k
    assert d['design']==RULE
    return sha(SEAL)
def load_gate():
    h=check_lock();meta=read_json(WEIGHT)
    assert meta['seal']==h and meta['training']==sha(TRAIN)
    return int(meta['cut_ticks'])
def photo(row):
    x=cv2.imread(row['img'],cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
    assert x is not None,row['id']
    if x.shape[:2]!=(512,512):
        x=cv2.resize(x,(512,512),interpolation=cv2.INTER_AREA if min(x.shape[:2])>=512 else cv2.INTER_CUBIC)
    return cv2.cvtColor(x,cv2.COLOR_BGR2RGB)
def measure(row):
    rgb=photo(row);scores=[]
    for f,k in GRID_KEYS:
        z=degrade(rgb,row['id'],f,k)
        scores.append((noise_ticks(z),hashlib.sha256(z.tobytes()).hexdigest()))
    return row['id'],scores
def dataset(rows,dest):
    ids={r['id'] for r in rows}
    assert len(ids)==len(rows)
    expected={}
    for k in ('first','second'):
        with gzip.open('data/index/generated_'+k+'.csv.gz','rt') as inp:
            for v in csv.DictReader(inp):
                if v['id'] in ids:expected[v['id'],int(v['scale']),v['degradation']]=v['sha256_rgb']
    assert len(expected)==21*len(ids)
    tmp=dest.with_suffix('.part')
    result=np.empty((len(rows),len(GRID_KEYS)),np.int32)
    with ProcessPoolExecutor(4) as pool,gzip.open(tmp,'wt',newline='',compresslevel=4) as out:
        w=csv.writer(out);w.writerow(['id']+[f'x{n}_{k}' for n,k in GRID_KEYS])
        for i,(uid,view) in enumerate(pool.map(measure,rows,chunksize=4)):
            assert uid==rows[i]['id']
            for j,((scale,k),(val,h)) in enumerate(zip(GRID_KEYS,view,strict=True)):
                assert h==expected[uid,scale,k],(uid,scale,k)
                result[i,j]=val
            w.writerow([uid,*result[i]])
            if (i+1)%500==0:print(dest,i+1,len(rows),flush=True)
    tmp.replace(dest)
    return result
def run(task):
    if task=='unit':return tests()
    if task=='lock':return lock()
    if task=='fit':
        h=check_lock()
        if WEIGHT.exists():return print('Saved decision',load_gate())
        rows=select('train');assert len(rows)==2431
        val=fit(dataset(rows,TRAIN),RULE['max_negative_switch'])
        val.update(training=sha(TRAIN),seal=h,created=iso_utc())
        write_json(WEIGHT,val)
        print('Training decisions',val['cut_ticks'],val['negative_switched'],val['positive_missed'])
    elif task=='grid':
        load_gate();rows=select(['test','external'])
        assert len(rows)==5801
        if not SCORES.exists():dataset(rows,SCORES)
        print('Grid measurements',len(rows)*len(GRID_KEYS),sha(SCORES),flush=True)
    else:raise ValueError(task)
if __name__=='__main__':
    for task in sys.argv[1:]:run(task)
