"""Normalise binary annotations losslessly, record original assignments, quarantine duplicates."""
from common import *
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
import zipfile, re, argparse, cv2, scipy.io, csv, itertools
cv2.setNumThreads(0)
raw=Path('data/raw')
index=Path('data/index')
def unpack(zp,d):
    d=Path(d); d.mkdir(exist_ok=True,parents=True)
    if zp.exists():
        with zipfile.ZipFile(zp) as z:
            for n in z.namelist():
                if not (d/n).resolve().is_relative_to(d.resolve()):raise ValueError(n)
            z.extractall(d)
def sources(ds):
    d=raw/ds
    if ds=='DeepCrack':
        if not d.exists():unpack(Path('vendor/DeepCrack/dataset/DeepCrack.zip'),d)
        for split in ['train','test']:
            for x in sorted((d/(split+'_img')).glob('*.jpg')):
                yield x,d/(split+'_lab')/(x.stem+'.png'),split,x.stem.split('-')[0],'stem_before_dash'
    if ds=='CRACK500':
        if not (d/'test.txt').exists():unpack(raw/'CRACK500.zip',d)
        for split in ['train','val','test']:
            if not (d/(split+'crop')).exists():unpack(d/(split+'crop.zip'),d)
            for line in (d/(split+'.txt')).read_text().splitlines():
                a,b=line.strip().split()
                x=d/a
                yield x,d/b,split,x.stem.rsplit('_',2)[0],'crop_coordinates_removed'
    if ds=='S2DS':
        if not (d/'README.md').exists():unpack(raw/'s2ds.zip',d)
        for split in ['train','val','test']:
            for x in sorted((d/split).glob('*.png')):
                if x.stem.endswith('_lab'):continue
                yield x,x.with_name(x.stem+'_lab.png'),split,x.stem,'published_patch_id'
    if ds=='CFD':
        d=Path('vendor/CrackForest-dataset')
        for y in sorted((d/'groundTruth').glob('*.mat')):
            yield d/'image'/(y.stem+'.jpg'),y,'dev',y.stem,'published_image_id'
    if ds=='SZCrack':
        d=Path('vendor/SZCrack')
        for x in sorted((d/'SZCrack_images').glob('*.jpg')):
            yield x,d/'SZCrack_lables'/(x.stem+'_mask.png'),'external',x.stem,'published_patch_id'
    if ds=='PaveCrack1300':
        for f in ('images','masks'):
            if not (d/f).exists():unpack(d/(f+'.zip'),d)
        with open(d/'sample_metadata.csv',encoding='utf-8-sig') as f:
            for row in csv.DictReader(f):
                yield d/'images'/row['image_file'],d/'masks'/row['mask_file'],'external',row['sample_id'],'published_patch_id'
    if ds=='UAV-CrackX':
        d=Path('vendor/UAV-CrackX-Datasets/UAV-CrackX')
        held=[]
        for split in ('train','val'):
            files=sorted((d/'leftImg8bit'/split).glob('UAV-CrackX*/*.jpg'))
            assert len(files)==(1200 if split=='train' else 300)
            for x in files:
                group=x.stem.split('.JPG_')[0]
                zoom=int(x.parent.name.split('CrackX')[1])
                y=d/'gtFine'/split/x.parent.name/(x.stem+'.png')
                if split=='train':
                    assert y.exists()
                    yield x,y,'external',group,'UAV_source_frame'
                else:
                    assert not y.exists()
                    im=cv2.imread(str(x),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
                    held.append(dict(id=ds+'_unlabeled_'+x.stem,group=ds+'_'+group,ds=ds,original_split='val',split='unlabeled',img=str(x),zoom=zoom,
                         height=im.shape[0],width=im.shape[1],rgb_sha256=hashlib.sha256(im[:,:,::-1].copy()).hexdigest()))
        write_json(index/'uav_unlabeled.json',held)
    if ds=='SegCODEBRIM':
        if not d.exists():unpack(raw/'SegCODEBRIM.zip',d)
        from segcode import pairs
        yield from pairs(d)
def label(ds,path):
    if ds=='CFD':
        seg=scipy.io.loadmat(path,simplify_cells=True)['groundTruth']['Segmentation']
        # Verified against all 118 binary masks shipped with CRACK500.
        assert set(np.unique(seg)).issubset({1,2,3,4})
        return seg==2
    if ds=='S2DS':
        m=cv2.imread(str(path),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
        return (m>=200).all(2)
    m=cv2.imread(str(path),cv2.IMREAD_GRAYSCALE|cv2.IMREAD_IGNORE_ORIENTATION)
    assert m is not None,path
    return m> (0 if int(m.max())<=1 else 127)
def imagehash(x):
    low=cv2.cvtColor(cv2.resize(x,(32,32),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2GRAY)
    z=cv2.dct(low.astype('float32'))[:8,:8].flatten()
    return np.packbits(z>np.median(z[1:])).tobytes().hex(),low
def prepare(ds):
    space(10)
    out=Path('data/ready')/ds;out.mkdir(exist_ok=True,parents=True)
    def single(v):
        x,y,s,g,rule=v
        im=cv2.imread(str(x),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
        assert im is not None and y.is_file(),(x,y)
        m=np.ascontiguousarray(label(ds,y))
        assert m.shape==im.shape[:2],(x,y,im.shape,m.shape)
        uid=ds+'_'+s+'_'+re.sub('[^a-zA-Z0-9_.-]+','-',x.stem)
        path=out/(uid+'.png')
        assert cv2.imwrite(str(path),m.astype(np.uint8)*255,[cv2.IMWRITE_PNG_COMPRESSION,5])
        ph,small=imagehash(im)
        return dict(id=uid,ds=ds,original_split=s,split=s,group=ds+'_'+g,group_rule=rule,img=str(x),annotation=str(y),mask=str(path),
                    height=m.shape[0],width=m.shape[1],crack_pixels=int(m.sum()),rgb_sha256=hashlib.sha256(im[:,:,::-1].copy()).hexdigest(),
                    binary_sha256=hashlib.sha256(m).hexdigest(),phash=ph),small
    src=list(sources(ds))
    with ThreadPoolExecutor(6) as pool:rows,sm=zip(*pool.map(single,src))
    assert len(set(r['id'] for r in rows))==len(rows),ds
    if ds=='UAV-CrackX':
        for r in rows:
            r['original_split']='train'
            r['zoom']=int(Path(r['img']).parent.name.split('CrackX')[1])
        assert Counter(r['zoom'] for r in rows)=={4:400,8:400,16:400}
    np.save(index/(ds+'_small.npy'),np.stack(sm))
    write_json(index/(ds+'.json'),rows)
    print(ds,len(rows),Counter(r['split'] for r in rows),Counter(r['split'] for r in rows if r['crack_pixels']),sum(r['crack_pixels'] for r in rows),flush=True)
    return rows
def merge(datasets,before_registration=False):
    rows=[];small=[]
    for ds in datasets:
        rows.extend(read_json(index/(ds+'.json')))
        small.append(np.load(index/(ds+'_small.npy')))
    small=np.concatenate(small)
    # Detect candidates within 4 bits by pigeonhole hashing (5 bands). Compare thumbnails to confirm.
    bands=defaultdict(list); hashes=[int(r['phash'],16) for r in rows]
    near=[];duplicates=[];seen={};banned=set()
    priority={'external':0,'test':1,'dev':2,'val':3,'train':4}
    group_first={};order=sorted(range(len(rows)),key=lambda i:(priority[rows[i]['split']],rows[i]['id']))
    for i in order:
        r=rows[i];g=r['group']
        if g in group_first and group_first[g]['split']!=r['split']:
            duplicates.append(dict(id=r['id'],keep=group_first[g]['id'],why='shared_parent'));banned.add(i);continue
        group_first.setdefault(g,r)
        if r['rgb_sha256'] in seen:
            duplicates.append(dict(id=r['id'],keep=seen[r['rgb_sha256']],why='decoded_rgb'));banned.add(i);continue
        seen[r['rgb_sha256']]=r['id']
        val=hashes[i];cand=set()
        for shift in (0,13,26,39,52):
            key=(shift,(val>>shift)&8191)
            cand.update(bands[key])
        for j in sorted(cand):
            dist=(val^hashes[j]).bit_count()
            if dist>4:continue
            mae=float(np.abs(small[i].astype('int16')-small[j]).mean())
            if mae>=8:continue
            ref=rows[j]
            a=cv2.resize(cv2.imread(r['img'],129),(128,128),interpolation=cv2.INTER_AREA)
            b=cv2.resize(cv2.imread(ref['img'],129),(128,128),interpolation=cv2.INTER_AREA)
            err=float(np.abs(a.astype('int16')-b).mean())
            near.append(dict(id=r['id'],ref=ref['id'],hamming=dist,mae=mae,mae_rgb128=err))
            if dist<=3 and err<1.75:
                duplicates.append(dict(id=r['id'],keep=ref['id'],why='near_identical'));banned.add(i);break
        if i not in banned:
            for shift in (0,13,26,39,52):bands[(shift,(val>>shift)&8191)].append(i)
    # Second pass after the independent normalized-image and orientation audit.
    # Keep the official val/test member. Within train retain the earlier identifier.
    initial=[r for i,r in enumerate(rows) if i not in banned]
    write_json(index/'before_orientation_audit.json',initial)
    groups=read_json('code/quarantine.json')
    representatives={}
    for r in initial:representatives.setdefault(r['group'],r['id'])
    final=[]
    for r in initial:
        if r['group'] in groups:
            assert r['split']=='train'
            keep=groups[r['group']]
            assert keep in representatives
            duplicates.append(dict(id=r['id'],keep=representatives[keep],keep_group=keep,why='photometric_parent'))
        else:final.append(r)
    write_json(index/'before_registration.json',final)
    if before_registration:
        print('before registration',len(final),Counter(v['ds'] for v in final),len(duplicates))
        return final
    from group_union import apply_scene
    final=apply_scene(final,duplicates)
    assert len(set(r['id'] for r in final))==len(final)
    assert len(set(r['rgb_sha256'] for r in final))==len(final)
    assert len(set((r['group'],r['split']) for r in final))==len(set(r['group'] for r in final))
    write_json(index/'manifest.json',final);write_json(index/'exclusions.json',duplicates);write_json(index/'near_candidates.json',near)
    counts={ds:{s:dict(images=len(a),groups=len(set(x['group'] for x in a)),positive=sum(x['crack_pixels']>0 for x in a)) for s in ('train','val','dev','test','external') if (a:=[r for r in final if r['ds']==ds and r['split']==s])} for ds in datasets}
    print(counts,len(duplicates),'excluded',len(near),'near');write_json(index/'counts.json',counts)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--make',nargs='+',default=[])
    ap.add_argument('--merge',nargs='+',default=[])
    args=ap.parse_args()
    for ds in args.make:prepare(ds)
    if args.merge:merge(args.merge)
