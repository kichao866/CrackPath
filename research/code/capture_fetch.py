"""Obtain the authors' release archives, one at a time. Retain only required files.
The official segmentation images are not included in the study package.
"""
from common import *
from capture_lock import plan,AUD,DEST,TEMP
from journal_lock import sha
import requests,re,zipfile,csv,io,sys,hashlib
HANOI=(21193945,'Concrete400.zip',331793026,'39c0943e512c47c58ba0c27d2fe8d023')
SPLIT=(22697998,'splits.zip',110766,'54601abb847092a0f1e8ecb58cab9609')
JOBS=[
 ('01_ground_gopro.zip',2103023240,'74e3240bd22a6d41587109b20d7dea39','2a2f01d5a746f1e7cfb6a3da9b0ccba5594c5bcdf489eed3c7d682b4aa16124d'),
 ('02_ground_iphone.zip',1637391230,'464cf5c22ce894665c670cc64f1b8347','99cb2fd7b22603cec14ec78843883cf911dc26fd230c5c6bd5c6114fbac77688'),
 ('03_uav_low_3_10m.zip',2307063695,'57a88a77bd9f9e4baf11fbf4fd77e0de','33b7b31acb6dcd5ea474ee55b77fec55d267816b3039ea71127c6a27f9b3fad7'),
 ('04_uav_mid_15_30m.zip',3445893965,'5f71e6727ce631e88b551f14f9b1c5f3','269d423bed34aa81c11f31ad66fc1028e4f1a4bd58c6de175c445ae522ef81b6'),
 ('05_uav_high_35_100m.zip',4357800972,'cde5d800e8038c005423fdf694e1e6be','b438623402c156bd12fafa226a9b6b36221025731e0d9110ea8c143cd1b3832c'),
 ('06_uav_other.zip',1906268391,'3d3620dc644ff2bebc0dc281de8b55e2','a60c0741132dbf1947ad234e5144f088d0b0c357a45dd0cd74ac838a9dde1ec1')]
def md5(f):
    with f.open('rb') as data:return hashlib.file_digest(data,'md5').hexdigest()
def url(r,k):return f'https://zenodo.org/records/{r}/files/{k}'
def download(record,name,n,key,expected=None):
    assert Path(name).name==name
    dest=TEMP/name
    part=dest.with_suffix('.received')
    if not dest.is_file():
        with requests.Session() as session:
            block=32*2**20
            attempt=0
            while True:
                a=part.stat().st_size if part.exists() else 0
                assert 0<=a<=n
                if a==n:break
                b=min(a+block,n)
                if space(11.)<(n-a)/2**30+11.:raise OSError('Reserve 11 GiB before transferring this file')
                alt=f'https://zenodo.org/api/records/{record}/files/{name}/content'
                addresses=[url(record,name),alt,url(record,name)+'?download=1']
                try:
                    with session.get(addresses[attempt%len(addresses)],headers={'Range':f'bytes={a}-{b-1}','Accept-Encoding':'identity'},timeout=(20,95),stream=True) as r:
                        r.raise_for_status()
                        if r.status_code==200 and a==0:
                            b=n
                        else:
                            assert r.status_code==206 and r.headers['Content-Range']==f'bytes {a}-{b-1}/{n}',r.status_code
                        with open(part,'ab') as f:
                            for data in r.iter_content(1<<20):
                                assert f.tell()+len(data)<=b
                                if f.tell()%(32*2**20)==0:space(11)
                                f.write(data)
                        assert part.stat().st_size==b
                    print(name,'bytes',b,'of',n,flush=True);attempt=0
                except (requests.RequestException,AssertionError,KeyError) as e:
                    print(name,'retry',attempt,repr(e)[:105],flush=True)
                    attempt+=1
                    if attempt>=12:raise
                    time.sleep(min(1.7**attempt,45))
        assert md5(part)==key
        part.replace(dest)
    assert dest.stat().st_size==n and md5(dest)==key
    v=sha(dest)
    if expected:assert v.lower()==expected.lower(),(name,v)
    return dest,dict(doi='10.5281/zenodo.'+str(record),url=url(record,name),file=name,bytes=n,md5=key,sha256=v)
def meta():
    file,details=download(*SPLIT)
    with zipfile.ZipFile(file) as z:raw=z.read('splits/final_split_all_groups.csv')
    assert hashlib.sha256(raw).hexdigest()=='7ab53471f4cc7a496e8b8d8fb593df6c96adb0dbb25f9cddda98d0f3b002b079'
    items=list(csv.DictReader(io.StringIO(raw.decode('utf-8-sig'))))
    assert len(items)==3564
    records=[{k:v for k,v in row.items() if not k.endswith('_path')} for row in items if row['split']=='test']
    assert len(records)==len({r['image_id'] for r in records})==496
    assert all(re.fullmatch(r'[A-Za-z0-9_.-]+',r['image_id']) for r in records)
    return records,details
def expected_group(v):
    for k,f in enumerate(['gopro','iphone']):
        if v['source_family']==f:return k
    if v['source_family'] in ('osmo','uav_mixed'):return 5
    return ['uav_low_altitude','uav_mid_altitude','uav_high_altitude'].index(v['analysis_category'])+2
def safe_copy(z,part,target):
    assert target.resolve().is_relative_to(DEST.resolve()) and not target.is_symlink()
    content=z.read(part)
    fs=hashlib.sha256(content).hexdigest()
    if target.is_file():assert sha(target)==fs
    else:
        space(11.5)
        temp=target.with_suffix('.part')
        temp.write_bytes(content)
        temp.replace(target)
    return dict(file=str(target),source=part,bytes=len(content),sha256=fs)
def collect_lsu(no,subset):
    home=DEST/'LSU'
    home.mkdir(exist_ok=True,parents=True)
    check=home/f'archive_{no}.json'
    args=JOBS[no]
    if not check.exists():
        source,receipt=download(22697998,*args)
        out={}
        with zipfile.ZipFile(source) as z:
            lut={}
            for name in z.namelist():
                if name.endswith('/') or name.startswith('__MACOSX/'):continue
                key=name.replace('\\','/').split('/')[-1].lower()
                if key.endswith(('.jpg','.png','.jpeg')):lut.setdefault(key,[]).append(name)
            for row in subset:
                stem=row['image_id']
                out[stem]={}
                for ext in ['.jpg','.png']:
                    paths=lut.get(stem.lower()+ext,[])
                    assert len(paths)==1,(stem,ext,paths[:3],list(lut)[:3])
                    out[stem][ext[1:]]=safe_copy(z,paths[0],home/(stem+ext))
        write_json(check,dict(**receipt,pairs=out))
    x=read_json(check)
    assert set(x['pairs'])=={r['image_id'] for r in subset}
    assert x['file']==args[0] and x['bytes']==args[1] and x['md5']==args[2] and x['sha256']==args[3]
    for item in x['pairs'].values():
        for v in item.values():assert sha(v['file'])==v['sha256']
    archive=TEMP/args[0]
    if archive.exists():
        assert archive.parent.resolve()==TEMP.resolve() and sha(archive)==args[3]
        archive.unlink()
    print(args[0],len(subset),'verified test pairs',round(space(),2),'GiB free',flush=True)
    return x
def main():
    plan()
    TEMP.mkdir(exist_ok=True,parents=True)
    entries,record=meta()
    receipts=[record]
    for i in range(6):
        subset=[r for r in entries if expected_group(r)==i]
        print('reading',JOBS[i][0],len(subset),'pairs',flush=True)
        receipts.append(collect_lsu(i,subset))
    write_json(DEST/'LSU'/'source.json',dict(rows=entries,receipts=receipts))
    print('complete LSU',len(entries),flush=True)
if __name__=='__main__':main()
