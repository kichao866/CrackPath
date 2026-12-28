"""Independent public supplements. Reading the training part of YTU for fitting is forbidden.
Preprocess only the validation partition and UK masonry images. No feedback to model selection."""
from common import *
from confirm_fetch import DEST,FILES,fingerprint
from prepare import imagehash
from group_screen import get_feature,source_rows
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
import zipfile,cv2,sys,re
cv2.setNumThreads(0)
AUDIT=Path('results/audit')
MANIFEST=AUDIT/'confirmation.json'
EVIDENCE=AUDIT/'confirmation_screen.json'
SCRATCH=Path('tmp/confirmation')
RAW=SCRATCH/'candidates.json'
SOURCE=['Masonry','YTU-CrackIS']
def materialize(t):
    ds,img,mask=t
    key=Path(img).stem
    s='val2017' if ds==SOURCE[1] else 'all'
    src=key.rsplit('_',2)[0] if ds==SOURCE[1] else key
    imgout=DEST/ds/Path(img).name
    m=imgout.with_name(key+'_mask.png')
    assert re.fullmatch('[a-zA-Z0-9_]+',key)
    im=cv2.imdecode(np.frombuffer(imgdata[img],np.uint8),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
    h,w=im.shape[:2]
    imgout.write_bytes(imgdata[img])
    if ds==SOURCE[1]:
        assert (h,w)==(640,640)
        a=imgout.with_suffix('.txt')
        a.write_bytes(mskdata[mask])
        y=np.zeros((h,w),np.uint8)
        count=0
        for line in a.read_text().splitlines():
            if not line.strip():continue
            v=np.fromstring(line,sep=' ')
            assert v[0]==0 and len(v)>=7 and len(v)%2==1 and (v[1:]>=0).all() and (v[1:]<=1).all()
            p=v[1:].reshape(-1,2)*np.array([w,h])
            # One polygon at a time to produce a union, including overlapping instances.
            cv2.fillPoly(y,[np.rint(p).clip([0,0],[w-1,h-1]).astype(np.int32)],1)
            count+=1
        assert cv2.imwrite(str(m),y*255,[cv2.IMWRITE_PNG_COMPRESSION,5])
    else:
        m.write_bytes(mskdata[mask]);a=m;count=None
        y=cv2.imread(str(m),cv2.IMREAD_GRAYSCALE|cv2.IMREAD_IGNORE_ORIENTATION)
        assert y.shape==(h,w) and np.isin(y,[0,255]).all()
        y=(y>127).astype(np.uint8)
    assert 0<y.sum()<h*w//2
    return dict(id=ds+'_'+s+'_'+key,ds=ds,split='external',original_split=s,group=ds+'_'+src,source_group=ds+'_'+src,
            group_rule='source_stem_then_SIFT',img=str(imgout),mask=str(m),annotation=str(a),height=h,width=w,
            instances=count,crack_pixels=int(y.sum()),rgb_sha256=hashlib.sha256(cv2.cvtColor(im,cv2.COLOR_BGR2RGB)).hexdigest(),
            binary_sha256=hashlib.sha256(y).hexdigest(),phash=imagehash(im)[0],flip_phash=imagehash(im[:,::-1])[0])
def extract():
    space(11)
    SCRATCH.mkdir(exist_ok=True,parents=True)
    for ds in SOURCE:(DEST/ds).mkdir(exist_ok=True,parents=True)
    for _,name,size,key in FILES:
        f=DEST/name;assert f.stat().st_size==size and fingerprint(f,'md5')==key
    global imgdata,mskdata
    imgdata={};mskdata={};lst=[]
    with zipfile.ZipFile(DEST/FILES[0][1]) as a,zipfile.ZipFile(DEST/FILES[1][1]) as b:
        for n in sorted(a.namelist()):
            if re.fullmatch(r'masonry_crack_\d\d\d\.jpg',n):
                m=n.replace('.jpg','_mask.png')
                imgdata[n]=a.read(n);mskdata[m]=b.read(m)
                lst.append((SOURCE[0],n,m))
    assert len(lst)==100
    with zipfile.ZipFile(DEST/FILES[2][1]) as z:
        for n in sorted(z.namelist()):
            if re.fullmatch('YTU-CrackIS/images/val2017/DSC[0-9_]+.JPG',n):
                m=n.replace('/images/','/labels/').replace('.JPG','.txt')
                imgdata[n]=z.read(n);mskdata[m]=z.read(m)
                lst.append((SOURCE[1],n,m))
    assert len(lst)==569
    with ThreadPoolExecutor(4) as p:rows=list(p.map(materialize,lst))
    assert sum((r['instances'] or 0) for r in rows)==608
    assert len({r['group'] for r in rows})==130
    write_json(RAW,rows)
    imgdata.clear();mskdata.clear()
    print('prepared',len(rows),flush=True)
def features():
    time0=time.perf_counter()
    rows=read_json(RAW)+source_rows()
    assert len({r['id'] for r in rows})==len(rows)
    with ThreadPoolExecutor(5) as p:feat=list(p.map(get_feature,rows))
    lengths=np.int32([len(v) for v in feat])
    np.savez(SCRATCH/'features.npz',ids=np.array([r['id'] for r in rows]),lengths=lengths,feat=np.vstack(feat))
    print('features',len(rows),int(lengths.sum()),time.perf_counter()-time0,flush=True)
def vote():
    import torch
    torch_setup(3407,.12)
    start=time.perf_counter()
    new=read_json(RAW);rows=new+source_rows()
    with np.load(SCRATCH/'features.npz') as raw:
        assert [r['id'] for r in rows]==raw['ids'].tolist()
        counts=raw['lengths']
        gallery=torch.as_tensor(raw['feat'],device='cuda')
    mapping=torch.as_tensor(np.repeat(np.arange(len(rows)),counts),device='cuda',dtype=torch.int32)
    n=int(sum(counts[:len(new)]))
    query=gallery[:n]
    def votes(x):
        result=Counter()
        for j in range(0,len(gallery),36000):
            b=min(j+36000,len(gallery))
            if b-j<2:continue
            for i in range(0,n,2048):
                a=min(i+2048,n)
                v=x[i:a]@gallery[j:b].T
                if min(a,b)>max(i,j):
                    k=torch.arange(max(i,j),min(a,b),device='cuda')
                    v[k-i,k-j]=-2.
                best,hit=v.max(1)
                v.scatter_(1,hit[:,None],-2.)
                second=v.max(1).values
                u=mapping[i:a];w=mapping[hit+j]
                keep=((1-best.float())<.56*(1-second.float()))&(best>.83)&(u!=w)
                result.update(((torch.minimum(u,w)*len(rows)+torch.maximum(u,w))[keep]).cpu().tolist())
                del v
        return result
    norm=votes(query)
    mir=votes(query.reshape(-1,4,4,8).flip(1)[:,:,:,[0,7,6,5,4,3,2,1]].reshape(-1,128).contiguous())
    cand={q for q,v in (norm+mir).items() if v>=5}
    ph={i:int(r['phash'],16) for i,r in enumerate(rows) if 'phash' in r}
    nearest=[]
    flip=set()
    for i,r in enumerate(new):
        a=ph[i];b=int(r['flip_phash'],16)
        # pHash near-neighbours supplement SIFT. Verify every pair within 12 bits
        # and the two nearest cross-collection neighbours in each orientation.
        for reflected,p in enumerate((a,b)):
            ranked=[((p^q).bit_count(),j) for j,q in ph.items() if j!=i]
            small=sorted(t for t in ranked if t[1]>=len(new))[:2]
            nearest.append([r['id'],reflected,small[0][0],rows[small[0][1]]['id']])
            for d,j in [t for t in ranked if t[0]<=12]+small:
                key=min(i,j)*len(rows)+max(i,j)
                cand.add(key)
                if reflected:flip.add(key)
    pairs=[(rows[i]['id'],rows[j]['id'],norm[k],mir[k],k in flip) for k in sorted(cand) for i,j in [divmod(k,len(rows))]]
    write_json(SCRATCH/'pairs.json',dict(pairs=pairs,nearest=nearest))
    print('screened',len(new),len(rows),len(pairs),time.perf_counter()-start,flush=True)
def confirm():
    from group_register import DATA,view,align
    rows=read_json(RAW)
    old=source_rows()
    before={r['id']:r for r in old}
    by={r['id']:r for r in rows};DATA.update(by)
    screen=read_json(SCRATCH/'pairs.json')
    def verify(t):
        a,b,n,m,refl=t
        first=align(a,b,n,m,False)
        if (m>=3 or refl) and (first is None or not first['related']):
            second=align(a,b,n,m,True)
            if second and (not first or second['related'] or second['n']>first['n']):return second
        return first
    with ThreadPoolExecutor(5) as pool:
        aligned=[d for d in pool.map(verify,screen['pairs']) if d]
    view.cache_clear()
    links=[d for d in aligned if d['related']]
    links.extend([dict(a=r['id'],b=t['id'],related=True,duplicate=True,exact=True) for i,r in enumerate(rows)
              for t in (rows[i+1:]+old) if r['rgb_sha256']==t.get('rgb_sha256')])
    mapping={r['group']:r['group'] for r in rows}
    excluded={};overlap=set()
    def root(key):
        while mapping[key]!=key:key=mapping[key]
        return key
    for d in links:
        a,b=d['a'],d['b']
        if b in before:
            overlap.add(by[a]['group'])
        else:
            x,y=sorted([root(by[t]['group']) for t in (a,b)])
            mapping[y]=x
            if d['duplicate']:excluded[max(a,b)]='duplicate_in_supplement'
    ban={root(k) for k in overlap}
    for r in rows:
        r['group']=root(r['group'])
        if r['group'] in ban:excluded[r['id']]='overlap_previous_data'
    keep=[r for r in rows if r['id'] not in excluded]
    report=dict(previous=len(old),new=len(rows),tested=len(screen['pairs']),verified=aligned,
               links=links,excluded=excluded,groups=len(set(r['group'] for r in keep)),screen=screen,
               source_counts=dict(Counter(r['ds'] for r in keep)),kept=len(keep),
               old_index=fingerprint('data/index/manifest.json'),archives=fingerprint(AUDIT/'confirmation_archives.json'))
    for p,obj in [(MANIFEST,keep),(EVIDENCE,report)]:
        if p.exists():assert read_json(p)==obj,p
        else:write_json(p,obj)
    print('registered',len(links),'kept',len(keep),'groups',report['groups'],'exclusions',len(excluded),flush=True)
    (SCRATCH/'features.npz').unlink(missing_ok=True)
if __name__=='__main__':
    for a in sys.argv[1:]:
        {'extract':extract,'features':features,'vote':vote,'confirm':confirm}[a]()
