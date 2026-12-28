"""Content join for the UNB marks, without loading a segmentation, reference or polygon."""
from common import *
from journal_lock import sha
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict,Counter
import re,cv2,sys,zipfile
cv2.setNumThreads(0)
D=Path('results/audit/rater')
PLAN=read_json('code/rater_plan.json')
ARC=Path('tmp/paired_unb/post.zip')
MAN=Path('data/index/manifest.json')
CAT=Path('data/index/CRACK500.json')
FOLDS=Path('results/audit/cross/splits.json')
def archive(fetch=False):
    z=PLAN['dataset']
    if fetch and not ARC.exists():
        space(12)
        ARC.parent.mkdir(parents=True,exist_ok=True)
        import requests
        dest=ARC.with_suffix('.download')
        with requests.get(z['url'],stream=True,timeout=(20,90)) as r,dest.open('wb') as f:
            r.raise_for_status()
            for data in r.iter_content(1024*1024):
                f.write(data)
                if f.tell()>z['bytes']:raise RuntimeError('Unexpected download size')
        assert dest.stat().st_size==z['bytes'] and sha(dest)==z['sha256']
        dest.replace(ARC)
    assert ARC.stat().st_size==z['bytes'] and sha(ARC)==z['sha256']
    return zipfile.ZipFile(ARC,'r')
def rectangle(h,w):
    h1,w1=round(h*640/max(h,w)),round(w*640/max(h,w))
    i,j=(640-h1)//2,(640-w1)//2
    return i,j,h1,w1
def inside(v,box):
    i,j,h,w=box
    return v[i:i+h,j:j+w]
def center(y):
    y=y.ravel().astype('float64')
    y-=y.mean()
    return y/max(np.linalg.norm(y),1.e-20)
def thumb(v):return center(cv2.resize(v,(48,48),interpolation=cv2.INTER_AREA))
def raw(r):
    v=cv2.imread(r['img'],cv2.IMREAD_GRAYSCALE|cv2.IMREAD_IGNORE_ORIENTATION)
    assert v.shape==(r['height'],r['width'])
    return v
def join():
    with archive() as z:
        banks=defaultdict(list)
        for k in sorted(z.namelist()):
            m=re.fullmatch(r'train/images/c500_c_(\d+)_jpg\.rf\.[a-f0-9]+\.jpg',k)
            if m:banks[int(m[1])].append(k)
        assert len(banks)==56 and all(len(v)==3 for v in banks.values())
        files=sum([banks[k] for k in sorted(banks)],[])
        gray=[cv2.imdecode(np.frombuffer(z.read(name),'u1'),0) for name in files]
        assert all(v.shape==(640,640) for v in gray)
    crops=read_json(CAT)
    assert len(crops)==3368 and len({r['id'] for r in crops})==3368
    primary={u['id']:u for u in read_json(MAN)}
    assigned=read_json(FOLDS)['fold']
    with ThreadPoolExecutor(4) as pool:
        x=np.stack(list(pool.map(lambda r:thumb(raw(r)),crops)))
    score=np.full((len(files),len(x)),np.nan)
    boxes=[rectangle(r['height'],r['width']) for r in crops]
    for shape in sorted(set(boxes)):
        idx=[i for i,b in enumerate(boxes) if b==shape]
        y=np.stack([thumb(inside(v,shape)) for v in gray])
        score[:,idx]=y@x[idx].T
    assert np.isfinite(score).all()
    pairs=[]
    for t,k in enumerate(sorted(banks)):
        s=score[3*t:3*t+3]
        a,b=np.unravel_index(s.argmax(),s.shape)
        v=gray[3*t+a];box=boxes[b]
        matched=crops[b]
        uid=matched['id'];h,w=matched['height'],matched['width']
        native=inside(v,box)
        border=float((v.sum(dtype='int64')-native.sum(dtype='int64'))/(v.size-native.size))
        full=float(center(cv2.resize(raw(matched),(box[3],box[2]),interpolation=cv2.INTER_AREA))@center(native))
        corr=float(s[a,b]);nextbest=float(np.delete(s,b,axis=1).max())
        assert corr>.98 and corr-nextbest>.05 and full>.94 and border<1,(uid,corr,nextbest,full,border)
        assert matched['split']=='train'
        use=uid in primary
        if use:assert primary[uid]['split']=='train' and uid in assigned
        item=dict(key=k,id=uid,unb=banks[k][a],shape=[h,w],rectangle=list(box),border=border,corr=corr,runnerup=nextbest,
            full_corr=full,eligible=use,group=primary[uid]['group'] if use else None,fold=assigned.get(uid))
        pairs.append(item)
    assert len({t['id'] for t in pairs})==len(pairs)
    return pairs
def index(save=False):
    pairs=join()
    used=[r for r in pairs if r['eligible']]
    assert not set(r['group'] for r in used)&{r['group'] for r in read_json(MAN) if r['split']!='train'}
    record=dict(pairs=pairs,searched=3368,views=168,kept=len(used),groups=len({v['group'] for v in used}),
       source={str(k):sha(k) for k in ['code/rater_plan.json','code/rater_index.py',CAT,MAN,FOLDS]})
    target=D/'index.json'
    if save and not target.exists():write_json(target,record)
    old=read_json(target)
    for a,b in zip(record['pairs'],old['pairs'],strict=True):
        for q in ('corr','full_corr','runnerup','border'):
            assert abs(a.pop(q)-b.pop(q))<1.e-9
    assert record==old
    record=read_json(target)
    print('joined',len(pairs),'eligible',record['kept'],'groups',record['groups'],Counter(q['fold'] for q in used))
    for k in ['corr','runnerup','full_corr','border']:
        print(k,round(min(q[k] for q in record['pairs']),6),round(max(q[k] for q in record['pairs']),6))
    return record
if __name__=='__main__':
    if '--fetch' in sys.argv:archive(True).close()
    index('--write' in sys.argv)
