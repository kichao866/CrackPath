"""Validate both public acquisitions, screen overlaps without labels, retain official split identity."""
from common import *
from capture_lock import CFG,AUD,INDEX,DEST,TEMP,LOCK,plan
from capture_fetch import download,HANOI,safe_copy,JOBS
from journal_lock import sha
from prepare import imagehash
from dam_screen import previous
import group_register as reg
import confirm_data as screening
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import cv2,zipfile,sys
cv2.setNumThreads(0)
CAND=TEMP/'candidates.json'
REPORT=AUD/'capture_download.json'
def consistent(p,content):
    if p.exists():assert read_json(p)==content,p
    else:write_json(p,content)
def hanoi():
    dst=DEST/'Concrete400'
    dst.mkdir(exist_ok=True,parents=True)
    record=dst/'source.json'
    if not record.is_file():
        archive,d=download(*HANOI)
        pairs={}
        with zipfile.ZipFile(archive) as z:
            for i in range(1,380):
                key=f'image_{i:03}'
                pairs[key]={}
                for directory,out in [('Image','image'),('Masks','annotation')]:
                    source=f'Segmentation/{directory}/{key}.jpg'
                    info=safe_copy(z,source,dst/(key+'_'+out+'.jpg'))
                    pairs[key][out]=dict(**info,crc32=f'{z.getinfo(source).CRC:08x}')
        write_json(record,dict(**d,items=pairs))
    d=read_json(record)
    assert d['md5']==HANOI[-1] and len(d['items'])==379
    local=TEMP/'Concrete400.zip'
    for pair in d['items'].values():
        for item in pair.values():assert sha(item['file'])==item['sha256']
    if local.exists():
        assert local.parent.resolve()==TEMP.resolve() and sha(local)==d['sha256']
        local.unlink()
    return d
def new_frame(args):
    ds,key,orig,s,g,im,ms,detail=args
    image=Path(im['file']);annotation=Path(ms['file'])
    assert sha(image)==im['sha256'] and sha(annotation)==ms['sha256']
    x=cv2.imread(str(image),cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    raw=cv2.imread(str(annotation),cv2.IMREAD_GRAYSCALE | cv2.IMREAD_IGNORE_ORIENTATION)
    assert x is not None and raw is not None and x.shape[:2]==raw.shape
    height,width=raw.shape
    y=(raw>127).astype(np.uint8)
    if ds=='Concrete400':
        assert (height,width)==(512,512) and orig in ('train','validation')
        mask=annotation.with_suffix('.png')
        if not mask.is_file():assert cv2.imwrite(str(mask),y*255,[cv2.IMWRITE_PNG_COMPRESSION,5])
        assert np.array_equal(cv2.imread(str(mask),0),y*255)
    elif ds=='LSU':
        assert (height,width)==(int(detail['image_height']),int(detail['image_width']))
        assert int(detail['total_pixels'])==height*width
        assert int(detail['crack_pixels'])==int(y.sum()),(key,detail['crack_pixels'],y.sum())
        assert np.array_equal(raw,y*255)
        assert (height%4,width%4)==(0,0) and min(height,width)>=512
        mask=annotation
    else:raise ValueError(ds)
    return dict(id=s,ds=ds,original_id=key,split='external',original_split=orig,group=g,source_group=g,
        group_rule='acquisition block plus verified scene registration' if ds=='LSU' else 'source image plus verified scene registration',
        img=str(image),mask=str(mask),annotation=str(annotation),width=width,height=height,crack_pixels=int(y.sum()),
        rgb_sha256=hashlib.sha256(cv2.cvtColor(x,cv2.COLOR_BGR2RGB)).hexdigest(),binary_sha256=hashlib.sha256(y).hexdigest(),
        phash=imagehash(x)[0],flip_phash=imagehash(x[:,::-1])[0],acquisition=detail)
def lsu_args(d):
    files={key:entry for receipt in d['receipts'][1:] for key,entry in receipt['pairs'].items()}
    keys=set()
    for r in d['rows']:
        key=r['image_id']
        assert key not in keys
        keys.add(key);assert r['split']=='test'
        yield 'LSU',key,'test','LSU_'+key,'LSU_'+r['group'],files[key]['jpg'],files[key]['png'],r
    assert keys==set(files)
def hanoi_args(v):
    for i in range(1,380):
        key=f'image_{i:03}';pair=v['items'][key]
        label='validation' if i>303 else 'train'
        # Existing duplicate routine keeps the lexicographically smaller id.
        tag='A' if label=='validation' else 'B'
        yield 'Concrete400',key,label,'Concrete400_'+tag+'_'+key,'Concrete400_'+key,pair['image'],pair['annotation'],{}
def inspect(rows):
    counts=Counter((t['ds'],t['original_split']) for t in rows)
    print('candidates',len(rows),counts,flush=True)
    for k in ['Concrete400','LSU']:
        frac=np.array([100.*r['crack_pixels']/(r['height']*r['width']) for r in rows if r['ds']==k])
        if not len(frac):continue
        print(k,'positive pixel percent mean, median, min, max',frac.mean(),np.median(frac),frac.min(),frac.max(),flush=True)
        if k=='Concrete400':
            assert len(frac)==379
            np.testing.assert_allclose([np.mean(frac),np.median(frac),np.min(frac),np.max(frac)],[3.07,2.51,.40,15.01],atol=.025)
def load_inputs(partial=None):
    space(11.)
    tasks=[]
    if partial!='lsu':
        v=hanoi()
        tasks.extend(hanoi_args(v))
    if partial!='hanoi':
        if partial=='lsu':
            from capture_fetch import meta
            receipt=read_json(DEST/'LSU'/'selection_0.json')
            doc=dict(receipts=[None,receipt],rows=[r for r in meta()[0] if r['image_id'] in receipt['pairs']])
        else:
            doc=read_json(DEST/'LSU'/'source.json')
            assert len(doc['rows'])==496 and len(doc['receipts'])==7
            for r,entry in zip(doc['receipts'][1:],JOBS,strict=True):
                assert (r['file'],r['bytes'],r['publisher_md5'],r['publisher_sha256'])==entry
        tasks.extend(lsu_args(doc))
    with ThreadPoolExecutor(4) as pool:rows=list(pool.map(new_frame,tasks))
    inspect(rows)
    if partial:return
    assert len({r['id'] for r in rows})==len(rows)==875
    consistent(CAND,rows)
    consistent(REPORT,dict(design=sha(LOCK),Hanoi=v,LSU=doc,screen_input=sha(CAND),
        published='CC BY 4.0',hanoi_threshold=127,lsu_pixels_rechecked=496,
        assignments='Concrete400 author-recommended validation principal and training extra, LSU test only'))
def run(tasks):
    plan()
    TEMP.mkdir(exist_ok=True,parents=True)
    if 'unpack' in tasks:load_inputs()
    if 'lsu' in tasks:load_inputs('lsu')
    if 'hanoi' in tasks:load_inputs('hanoi')
    if not any(t in tasks for t in ['features','vote','confirm']):return
    space(11.5)
    raw=read_json(CAND);assert sha(CAND)==read_json(REPORT)['screen_input']
    gallery=previous()+read_json(AUD/'dam_manifest.json')
    assert len({r['id'] for r in gallery})==len(gallery)==14078
    reg.DATA.update({r['id']:r for r in gallery})
    screening.RAW=CAND;screening.SCRATCH=TEMP;screening.MANIFEST=INDEX
    screening.EVIDENCE=TEMP/'aligned.json'
    screening.source_rows=lambda:gallery
    if 'features' in tasks:screening.features()
    if 'vote' in tasks:screening.vote()
    if 'confirm' in tasks:
        screening.confirm()
        data=read_json(screening.EVIDENCE)
        kept=read_json(INDEX)
        assert len(kept)>0 and len(kept)+len(data['excluded'])==len(raw)==875
        assert len({r['rgb_sha256'] for r in kept})==len(kept)
        assert not {r['rgb_sha256'] for r in kept}&{r['rgb_sha256'] for r in gallery}
        data['earlier_archives']=data.pop('archives')
        data.update(design=sha(LOCK),archives=sha(REPORT),index=sha(INDEX),original_splits=dict(Counter(r['ds']+'_'+r['original_split'] for r in kept)),
            previous_counts=dict(Counter(r['ds'] for r in gallery)))
        consistent(AUD/'capture_screen.json',data)
        print('after screening',data['original_splits'],'distinct groups',data['groups'],flush=True)
        # Remove only source descriptor arrays created by this run after the final manifest was committed.
        target=TEMP/'features.npz'
        assert target.resolve().parent==TEMP.resolve() and not target.is_symlink()
        target.unlink(missing_ok=True)
if __name__=='__main__':run(sys.argv[1:] or ['unpack','features','vote','confirm'])
