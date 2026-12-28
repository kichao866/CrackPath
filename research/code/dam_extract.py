"""Materialize the crack-only GT from the authors' refined instance polygons.

Mapping evidence: Gharehbaghi, Li et al. (SHM 2025), Upriver Dam, text accompanying Fig. 4,
https://www.dpi-proceedings.com/index.php/shm2025/article/download/37366/35940#page=4
Their Roboflow annotation for this dam uses class 0 for cracks, 1 for spalling.
We also compare the original/refined classes, VOC instance tags and raster masks. Use the
published class IDs rather than inferring classes from connected-component shape.
No model imports, outputs, predicted masks or model choices enter label preparation.
"""
from common import *
from dam_fetch import ITEM
from dam_lock import HOME,lock
from confirm_fetch import DEST,fingerprint
from prepare import imagehash
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from xml.etree.ElementTree import fromstring
import cv2,zipfile,re,csv,argparse
ROOT_IN='Damage Segmentaion/'
DATASET='DamCrack'
RAW=DEST/DATASET
WORK=Path('tmp/dam')
REF='Refined Labels/'
BASE='Labels/'
VOC='Pascal Voc/'
CRACK=0
SPALL=1
FIELDS=['jpg','origxml','original','refxml','refined','mask']
def decode(b,colour):
    img=cv2.imdecode(np.frombuffer(b,np.uint8),colour)
    assert img is not None and img.shape[:2]==(640,640) and img.dtype==np.uint8
    return img
def xml_names(b,name):
    assert b'<!' not in b
    r=fromstring(b)
    assert r.findtext('size/width')==r.findtext('size/height')=='640'
    tags=[int(o.text) for o in r.findall('object/name')]
    assert set(tags)<={0,1},(name,set(tags))
    return Counter(tags)
def polygons(content,name,fill):
    raw=content.decode('utf-8-sig').splitlines()
    out=np.zeros((2,640,640),np.uint8) if fill else None
    stats=Counter();counts=Counter()
    for line in raw:
        if not line.strip():continue
        parts=line.split()
        c=int(parts[0])
        assert c in (CRACK,SPALL) and len(parts)%2==1 and len(parts)>=3,(name,line[:110])
        stats[c]+=1
        if not fill:continue
        p=np.array(parts[1:],np.float64).reshape(-1,2)
        assert np.isfinite(p).all() and p.min()>=-.01 and p.max()<=1.01,(name,p.min(),p.max())
        counts['out_of_bounds']+=int(((p<0)|(p>1)).any(axis=1).sum())
        pix=np.rint(640*p).clip(0,639).astype(np.int32)
        # Keep the union of every annotated instance. Fill separately so nesting never cancels.
        if len(pix)<3:counts['under_three_vertices']+=1
        cv2.fillPoly(out[c],[pix],1)
    return stats,out,counts
def materialize(item):
    name,jpg,origxml,orig,refxml,ref,raster=item
    base_a=xml_names(origxml,name)
    base_b,_,_=polygons(orig,name,False)
    ref_a=xml_names(refxml,name)
    ref_b,y,counts=polygons(ref,name,True)
    im=decode(jpg,cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
    mask=decode(raster,cv2.IMREAD_COLOR)
    # Preserve the colour evidence in RGB order. No hue or component-size threshold is applied.
    assert ((mask==0)|(mask==255)).all(),name
    codes=(mask[...,2]>>5&4)|(mask[...,1]>>6&2)|(mask[...,0]>>7)
    hits=y[0]+2*y[1]
    tab=np.bincount((hits*8+codes).ravel(),minlength=32).reshape(4,8)
    truth=y[CRACK]
    k=DATASET+'_'+name
    out=RAW/(name+'.jpg')
    ann=RAW/(name+'.txt')
    msk=RAW/(name+'_mask.png')
    out.write_bytes(jpg)
    ann.write_bytes(ref)
    assert cv2.imwrite(str(msk),truth*255,[cv2.IMWRITE_PNG_COMPRESSION,4])
    assert np.array_equal(cv2.imread(str(msk),0),truth*255)
    n=int(truth.sum())
    row=dict(id=k,ds=DATASET,split='external',original_split='all',group=k,source_group=k,
             group_rule='patch_ID_then_SIFT',img=str(out),annotation=str(ann),mask=str(msk),height=640,width=640,
             instances=ref_b[CRACK],crack_pixels=n,rgb_sha256=hashlib.sha256(cv2.cvtColor(im,cv2.COLOR_BGR2RGB)).hexdigest(),
             binary_sha256=hashlib.sha256(truth).hexdigest(),phash=imagehash(im)[0],flip_phash=imagehash(im[:,::-1])[0])
    audit=dict(id=k,crack_pixels=n,spall_pixels=int(y[SPALL].sum()),overlap=int(tab[3].sum()),
               mask_foreground=int(tab[:,1:].sum()),any_polygon=int(tab[1:].sum()),
               mask_agreement=int(tab[1:,1:].sum()),out_of_bounds=counts['out_of_bounds'],
               under_three_vertices=counts['under_three_vertices'],
               ref_class_change=int(set(base_b)!=set(ref_b)),ref_count_change=int(base_b!=ref_b),
               voc_difference=int(base_a!=base_b or ref_a!=ref_b),ref_sha256=hashlib.sha256(ref).hexdigest())
    for tag,num in [('original',base_b),('refined',ref_b),('voc_original',base_a),('voc_refined',ref_a)]:
        for i in [0,1]:audit[tag+'_'+str(i)]=num[i]
    return row,audit,tab
def read_inputs(z):
    ordered=sorted('A'+str(i) for i in range(1,4001))
    suffixes=['Images/{}.jpg',BASE+VOC+'{}.xml',BASE+'Yolo/{}.txt',REF+VOC+'{}.xml',REF+'Yolo/{}.txt',REF+'Mask/{}.png']
    all_files={ROOT_IN+pat.format(k) for k in ordered for pat in suffixes+[BASE+'Mask/{}.png']}
    paths=[f.filename for f in z.infolist() if not f.is_dir()]
    assert len(paths)==len(all_files) and set(paths)==all_files
    for k in ordered:
        yield (k,*(z.read(ROOT_IN+s.format(k)) for s in suffixes))
def extract(probe=False):
    tag=lock()
    space(11)
    _,name,n,md=ITEM
    archive=DEST/name
    receipt=read_json(HOME/'dam_archive.json')
    assert archive.stat().st_size==n and fingerprint(archive,'md5')==md and fingerprint(archive)==receipt['sha256']
    for d in [RAW,WORK]:d.mkdir(exist_ok=True,parents=True)
    with zipfile.ZipFile(archive) as z:
        assert sum(t.file_size for t in z.infolist())==477821269
        records=list(read_inputs(z))
        assert len(records)==4000
    if probe:
        report(records)
        return
    cv2.setNumThreads(0)
    with ThreadPoolExecutor(4) as pool:vals=list(pool.map(materialize,records))
    del records
    rows,audit,tables=zip(*vals)
    tab=sum(tables)
    assert int(tab.sum())==len(rows)*640*640
    info=summarize(audit,tab)
    info.update(target='crack',class_ids={'crack':CRACK,'spalling':SPALL},
                annotation='Damage Segmentaion/Refined Labels/Yolo/*.txt',source=receipt,plan=tag,
                reference='https://www.dpi-proceedings.com/index.php/shm2025/article/download/37366/35940#page=4',
                rule='Union of class 0 polygons. Coordinates multiplied by 640, rounded to the nearest integer and clipped to [0,639]. One fillPoly call per polygon. Spall-only images retained as negatives.',
                folders=['Images','Labels','Refined Labels'],split='no split supplied, use all annotated pairs',raw_omitted=[])
    print(json.dumps(info,indent=2),flush=True)
    csvfile=HOME/'dam_label_counts.csv'
    tmp=WORK/csvfile.name
    with tmp.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(audit[0]))
        writer.writeheader();writer.writerows(audit)
    if csvfile.is_file():assert fingerprint(csvfile)==fingerprint(tmp);tmp.unlink()
    else:tmp.replace(csvfile)
    info['counts_sha256']=fingerprint(csvfile)
    for p,x in [(WORK/'candidates.json',list(rows)),(HOME/'dam_annotation.json',info)]:
        if p.exists():assert read_json(p)==x
        else:write_json(p,x)
    print('indexed',len(rows),'target',info['target'],'receipt',fingerprint(HOME/'dam_annotation.json'),flush=True)
def summarize(audit,tab):
    def tally(k):return sum(int(t[k]) for t in audit)
    layers=['original','refined','voc_original','voc_refined']
    labels={s:[tally(s+'_'+str(i)) for i in [0,1]] for s in layers}
    pos=sum(r['crack_pixels']>0 for r in audit)
    active=sum(r['spall_pixels']>0 for r in audit)
    joint=sum(r['crack_pixels']>0 and r['spall_pixels']>0 for r in audit)
    rgb=[','.join(str(255*int(bool(i & j))) for j in [4,2,1]) for i in range(8)]
    evidence={k:{rgb[j]:int(v) for j,v in enumerate(a) if v} for k,a in zip(['neither','class0_only','class1_only','both'],tab)}
    nums={k:tally(k) for k in ['crack_pixels','spall_pixels','overlap','mask_foreground','any_polygon','mask_agreement',
                              'out_of_bounds','under_three_vertices','ref_class_change','ref_count_change','voc_difference']}
    union=nums['mask_foreground']+nums['any_polygon']-nums['mask_agreement']
    return dict(pairs=len(audit),positive=pos,blank=len(audit)-pos,spall_only=active-joint,crack_only=pos-joint,
                both=joint,neither=len(audit)-pos-active+joint,instances_class0_class1=labels,pixel_cross_tab=evidence,
                raster_any_lesion_iou=nums['mask_agreement']/union,**nums)
def report(records):
    # Data-format audit, prior to any materialization. Summarize exceptions instead of silently repairing them.
    palette=Counter(); classes=Counter();mismatch=Counter()
    xy=[1.,0.];min_points=10**6;odd=[];short=[];example=[];not640=[]
    for name,jpg,origxml,orig,refxml,ref,raster in records:
        colour=decode(raster,cv2.IMREAD_COLOR)
        palette.update(np.unique(colour).tolist())
        for layer,voc,yolo in [('base',origxml,orig),('ref',refxml,ref)]:
            r=fromstring(voc)
            if (r.findtext('size/width'),r.findtext('size/height'))!=('640','640'):not640.append((name,layer))
            ids=Counter(o.text for o in r.findall('object/name'))
            nums=Counter()
            for s in yolo.decode('utf-8-sig').splitlines():
                if not s.strip():continue
                raw=s.split()
                nums[raw[0]]+=1
                classes[layer,raw[0]]+=1
                pts=np.asarray(raw[1:],float)
                if len(pts)%2:odd.append((name,layer,len(pts)))
                if len(pts)<6:short.append((name,layer,len(pts)))
                min_points=min(min_points,len(pts)//2)
                if len(pts):xy[0]=min(xy[0],float(pts.min()));xy[1]=max(xy[1],float(pts.max()))
            if ids!=nums:mismatch[layer]+=1
            if nums==Counter({'0':31,'1':1}):example.append((name,layer))
    print('values',palette.most_common(25),'number',len(palette))
    print('classes',dict(classes),'xml_not_equal',mismatch,'not640',len(not640),'example',example[:12])
    print('range',xy,'min_points',min_points,'odd',len(odd),odd[:3],'short',len(short),short[:3])
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--probe',action='store_true')
    extract(p.parse_args().probe)
