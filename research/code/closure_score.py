"""Compute untrained morphology controls with the same finite-grid disc as the proof."""
from common import *
from closure_lock import OLD,NEW,PRIOR,SECOND,MAIN,ACQ,METHODS,AUD,INDEX,seal,sha
from certified_check import DISC,protect
from coherent_raster import Raster
from envelope import envelope
from metrics import reference
from predictions import Reader,Writer
from raw import Output,evaluate_rows
from concurrent.futures import ProcessPoolExecutor
import sys,cv2
cv2.setNumThreads(0)
def closing(mask):
    return cv2.erode(cv2.dilate(mask,DISC,borderType=cv2.BORDER_CONSTANT,borderValue=0),
                  DISC,borderType=cv2.BORDER_CONSTANT,borderValue=1)
def union_components(ids):
    # Closing is extensive and contained in its four-pixel dilation.
    # Read eight pixels of context so that a boundary outside this crop
    # cannot affect a foreground value in the inner four-pixel halo.
    result=np.zeros_like(ids,np.uint8);h,w=ids.shape
    from scipy.ndimage import find_objects
    for k,(y,x) in enumerate(find_objects(ids),1):
        section=np.s_[max(0,y.start-8):min(h,y.stop+8),max(0,x.start-8):min(w,x.stop+8)]
        result[section]|=closing((ids[section]==k).astype(np.uint8))
    return result
def build(a):
    ids,extra=envelope(a)
    m=dict(bicubic=a,closing=cv2.morphologyEx(a,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(7,7))),
           disk4=closing(a),separate4=union_components(ids),assigned4=(extra>0).astype(np.uint8),
           protect_fill=protect(a,np.ones_like(a)[None],[0])[0])
    for i,j in [('bicubic','protect_fill'),('protect_fill','assigned4'),('assigned4','separate4'),
                ('separate4','disk4'),('bicubic','closing')]:
        assert np.all(m[i]<=m[j]),(i,j)
    return m
def unit():
    rng=np.random.default_rng(3126)
    runs=0
    for shape in [(1,1),(11,18),(21,25),(38,65),(118,105)]:
        for v in (0.0,.02,.05,.1,.25,.5,.8,1.):
            for step in range(3):
                a=np.uint8(rng.uniform(size=shape)<v)
                z=build(a)
                assert np.array_equal(z['disk4'],cv2.morphologyEx(a,cv2.MORPH_CLOSE,DISC))
                k,ids=cv2.connectedComponents(a,connectivity=8)
                q=np.zeros_like(a)
                for j in range(1,k):q|=closing(np.uint8(ids==j))
                assert np.array_equal(q,z['separate4'])
                runs+=1
    return runs
def init(folder,old):
    global SRC,SAME
    SRC=Reader(folder)
    SAME=Reader(old) if old else None
def score(d):
    uid=d['id']
    a=SRC.read(uid,'bicubic')
    m=build(a)
    assert np.array_equal(m['protect_fill'],SRC.read(uid,'protect_fill'))
    if SAME is not None:assert np.array_equal(m['closing'],SAME.read(uid,'closing'))
    m.update({k:SRC.read(uid,k) for k in ('protect_cp','crackpath')})
    assert tuple(m)==METHODS
    rgb,y=read_pair(d);ref=reference(y)
    raster=Raster(a.shape,ref.paths(),ref.coords())
    rec=dict(id=uid,ds=d['ds'],group=d['group'])
    seen={}
    for k,mask in m.items():
        digest=hashlib.blake2b(mask,digest_size=16).digest()
        if digest not in seen:
            q,labels=cv2.connectedComponents(mask,connectivity=8)
            seen[digest]=(raster.evaluate(mask),q-1)
        bits,num=seen[digest]
        if k=='bicubic':base=bits
        if k not in ('crackpath','protect_cp'):
            assert all(not (base[j]&~bits[j]) for j in [2,3,4])
        if k in ('protect_cp','protect_fill'):
            assert base[1]==bits[1] and base[4]==bits[4] and not (base[0]&~bits[0] or base[3]&~bits[3])
        for tag,t in zip(('nearest_p','nearest_n','common_p','common_n','n_components'),(*bits[:2],*bits[3:],num),strict=True):
            rec[k+'_'+tag]=t
    out=evaluate_rows(d,rgb,y,m,'bicubic',meta=rec)
    for row in out[0]:
        k=row['method']
        assert row['p11']+row['p01']==rec[k+'_nearest_p'].bit_count()
        assert row['n11']+row['n01']==rec[k+'_nearest_n'].bit_count()
    return out
def run(seed,fresh,trial):
    mark='trial' if trial else seal()
    path=Path('tmp/closure') if trial else (NEW if fresh else OLD)/str(seed)
    if not trial and (path/'complete.json').exists():
        assert read_json(path/'complete.json')['seal']==mark
        return
    source=Path('tmp/certified/42') if trial else (SECOND if fresh else PRIOR)/str(seed)
    if not trial:
        assert read_json(source/'complete.json')['seal']==sha('results/audit/certified/seal.json')
    rows=select('val',DOMAINS)[:32] if trial else read_json(INDEX) if fresh else select(['val','dev','test','external'])
    assert len(rows)==(32 if trial else 852 if fresh else 6327)
    old=None if fresh else MAIN/str(seed)
    space(11)
    start=time.monotonic()
    with Output(path) as out,ProcessPoolExecutor(2 if trial else 6,initializer=init,initargs=(source,old)) as pool:
        assert out.masks is None
        out.masks=Writer(path,out.stack)
        for i,item in enumerate(pool.map(score,rows,chunksize=5),1):
            out.write(item)
            if i%800==0:print(seed,i,len(rows),round(time.monotonic()-start,1),round(space(11),2),flush=True)
        assert out.nrows==len(rows)*len(METHODS)
        out.finish(dict(seed=seed,acquisition=fresh,trial=trial,seal=mark,methods=METHODS,
                source=sha(source/'complete.json'),seconds=time.monotonic()-start))
    print('done',seed,path,len(rows),flush=True)
if __name__=='__main__':
    phase=sys.argv[1]
    assert phase in ('main','extra','trial')
    n=unit()
    assert n==120
    for s in ([42] if phase=='trial' else SEEDS):run(s,phase=='extra',phase=='trial')
