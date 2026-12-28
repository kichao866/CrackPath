"""Load only Test/test. Keep paired sensors together and screen solely from image evidence."""
from laser_lock import *
from collections import Counter,defaultdict
from prepare import imagehash
from dam_screen import previous
from laser_fetch import REV
import confirm_data as screening
import group_register as reg
import cv2,re,zipfile,sys
cv2.setNumThreads(0)
def stable(path,x):
    if not path.exists():write_json(path,x)
    assert read_json(path)==x,path
def unpack(z,member,target):
    assert target.resolve().is_relative_to(DATA.resolve())
    assert z.getinfo(member).file_size<32*2**20
    bits=z.read(member)
    if not target.exists():
        target.parent.mkdir(exist_ok=True,parents=True)
        tmp=target.with_suffix('.tmp')
        tmp.write_bytes(bits);tmp.replace(target)
    assert target.read_bytes()==bits
    return dict(source=member,name=str(target),bytes=len(bits),sha256=sha(target))
def record(source,key,kind,photo,label,orig,lines=None):
    x=cv2.imread(photo['name'],cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
    a=cv2.imread(label['name'],cv2.IMREAD_GRAYSCALE|cv2.IMREAD_IGNORE_ORIENTATION)
    cfg=PLAN['sources'][source]
    assert x.dtype==a.dtype==np.uint8 and x.shape[:2]==a.shape==(cfg['height'],cfg['width'])
    levels=np.unique(a).tolist()
    assert set(levels)<={0,1,255}
    y=np.uint8(a>0)
    lab=label['name']
    if 1 in levels:
        assert 255 not in levels
        mask=DATA/source/(key+'_binary.png')
        if not mask.exists():assert cv2.imwrite(str(mask),y*255)
        assert np.array_equal(cv2.imread(str(mask),0),y*255)
        lab=str(mask)
    if source=='3DCrack':assert (lines is not None)==bool(y.any())
    group=source+'_'+key
    return dict(id=kind+'_'+key,ds=kind,source=source,sample=key,group=group,source_group=group,split='external',
        original_split=orig,img=photo['name'],mask=lab,annotation=label['name'],cvm=lines['name'] if lines else None,
        levels=levels,width=x.shape[1],height=x.shape[0],crack_pixels=int(y.sum()),
        rgb_sha256=hashlib.sha256(cv2.cvtColor(x,cv2.COLOR_BGR2RGB)).hexdigest(),binary_sha256=hashlib.sha256(y).hexdigest(),
        phash=imagehash(x)[0],flip_phash=imagehash(x[:,::-1])[0])
def read3d():
    p=TMP/'3DCrack_v1.zip'
    assert sha(p)==PLAN['sources']['3DCrack']['sha256']
    out=[];files=[]
    with zipfile.ZipFile(p) as z:
        entries=sorted(f for f in z.namelist() if re.fullmatch('3DCrack_v1/Test/img/sample_[0-9]{6}[.]png',f))
        assert len(entries)==len(set(entries))==250
        for f in entries:
            k=Path(f).stem
            def load(s,ext):
                a=unpack(z,'3DCrack_v1/Test/'+s+'/'+k+ext,DATA/'3DCrack'/(k+'_'+s+ext))
                files.append(a)
                return a
            g=load('CVM','.geojson') if '3DCrack_v1/Test/CVM/'+k+'.geojson' in z.namelist() else None
            out.append(record('3DCrack',k,'3DCrack',load('img','.png'),load('anno','.png'),'Test',g))
    assert len(files)==697 and sum(bool(v['cvm']) for v in out)==197
    return out,dict(files=files,zip_sha256=sha(p),bytes=p.stat().st_size)
def read_ir():
    p=TMP/'IRCrack_test.zip';out=[];files=[]
    with zipfile.ZipFile(p) as z:
        entries=sorted(f for f in z.namelist() if re.fullmatch('test/images/img_[0-9]{6}_gray[.]jpg',f))
        assert len(entries)==len(set(entries))==103 and len(z.infolist())==309
        for f in entries:
            k=Path(f).stem[:-5]
            def load(s,suffix):
                a=unpack(z,'test/'+s+'/'+k+suffix,DATA/'IRCrack'/(k+suffix))
                files.append(a);return a
            label=load('labels','_mask.png')
            for kind,folder,ext in [('IR-intensity','images','_gray.jpg'),('IR-range','range_images','_def.jpg')]:
                out.append(record('IRCrack',k,kind,load(folder,ext),label,'test'))
    return out,dict(files=files,revision=REV,zip_sha256=sha(p),bytes=p.stat().st_size)
def unpack_all():
    a,m=read3d();b,n=read_ir()
    q=a+b
    assert len(q)==len({r['id'] for r in q})==456
    stable(TMP/'candidates.json',q)
    stable(AUD/'source.json',dict(Georgia=m,paired=n,screen=sha(AUD/'screen.json'),candidates=sha(TMP/'candidates.json')))
    print('candidates',Counter(r['ds'] for r in q),'binary levels',Counter(tuple(r['levels']) for r in q))
def screen_all(steps):
    raw=read_json(TMP/'candidates.json')
    assert sha(TMP/'candidates.json')==read_json(AUD/'source.json')['candidates']
    gallery=previous()+read_json('results/audit/dam_manifest.json')+read_json('results/audit/capture_index.json')
    assert len({r['id'] for r in gallery})==len(gallery)==14930
    reg.DATA.update({r['id']:r for r in gallery})
    screening.RAW=TMP/'candidates.json'
    screening.SCRATCH=TMP
    screening.MANIFEST=TMP/'retained.json'
    screening.EVIDENCE=TMP/'aligned.json'
    screening.source_rows=lambda:gallery
    if 'features' in steps:screening.features()
    if 'vote' in steps:screening.vote()
    if 'confirm' not in steps:return
    screening.confirm()
    info=read_json(screening.EVIDENCE)
    by={t['id']:t for t in raw}
    assert info['kept']+len(info['excluded'])==len(raw)
    veto={by[k]['source_group'] for k in info['excluded']}
    unpaired=[v for v in read_json(screening.MANIFEST) if v['source_group'] in veto]
    keep=[v for v in read_json(screening.MANIFEST) if v['source_group'] not in veto]
    assert len({v['rgb_sha256'] for v in keep})==len(keep)
    assert not {v['rgb_sha256'] for v in keep}&{v['rgb_sha256'] for v in gallery}
    assert not {v['id'] for v in gallery}&{v['id'] for v in keep}
    sensors={k:[(r['sample'],r['group'],r['binary_sha256']) for r in keep if r['ds']==k] for k in SENSORS}
    assert sensors[SENSORS[1]]==sensors[SENSORS[2]] and all(sensors.values())
    info['earlier_archives']=info.pop('archives')
    stable(INDEX,keep)
    info.update(atomic_exclusions=[v['id'] for v in unpaired],subset_sha256=sha(INDEX),source=sha(AUD/'source.json'),
        dataset_counts=dict(Counter(r['ds'] for r in keep)),per_sensor_groups={k:len(set(q[1] for q in v)) for k,v in sensors.items()},
        retained=len(keep),distinct=len({v['source_group'] for v in keep}),registered_groups=len({r['group'] for r in keep}))
    stable(AUD/'registration.json',info)
    print('screened',info['dataset_counts'],info['registered_groups'],'groups',len(info['links']),'links',flush=True)
def clean():
    assert sha(INDEX)==read_json(AUD/'registration.json')['subset_sha256']
    report=read_json(AUD/'source.json')
    for k,p in [('Georgia',TMP/'3DCrack_v1.zip'),('paired',TMP/'IRCrack_test.zip')]:
        for file in report[k]['files']:assert sha(file['name'])==file['sha256']
        if p.exists():
            assert p.resolve().parent==TMP.resolve() and not p.is_symlink() and sha(p)==report[k]['zip_sha256']
            p.unlink()
            print('removed verified project staging copy',p,flush=True)
if __name__=='__main__':
    steps=sys.argv[1:] or ['unpack','features','vote','confirm']
    screen()
    space(11.5)
    if 'unpack' in steps:unpack_all()
    if set(steps)&{'features','vote','confirm'}:screen_all(steps)
    if 'clean' in steps:clean()
