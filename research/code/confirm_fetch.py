"""Public stress-test inputs. Resume verified byte ranges. Authors' MD5 plus SHA-256 receipt."""
from common import *
import requests,concurrent.futures,zipfile,sys
DEST=Path('data/confirmation')
FILES=[(18458458,'masonry_crack_images.zip',262056968,'434dd20461bc9ea5332beca8750e538e'),
       (18458458,'masonry_crack_masks.zip',1052176,'55e28405cd2d716f79da0b5bf1dcea7c'),
       (19051849,'YTU-CrackIS.zip',291380060,'486c470440562065aa6d80b9189668fc')]
def fingerprint(p,alg='sha256'):
    with open(p,'rb') as f:return hashlib.file_digest(f,alg).hexdigest()
def get(item):
    record,name,size,key=item
    url=f'https://zenodo.org/records/{record}/files/{name}'
    p=DEST/name
    partial=p.with_suffix('.received')
    space(12)
    if not p.exists():
        with requests.Session() as session:
            start=partial.stat().st_size if partial.exists() else 0
            assert 0<=start<=size
            while start<size:
                space(11.)
                stop=min(size,start+8*1024**2)
                for i in range(6):
                    try:
                        with session.get(url,headers={'Range':f'bytes={start}-{stop-1}'},timeout=(15,70),stream=True) as r:
                            r.raise_for_status()
                            if r.status_code==200 and start==0:
                                assert int(r.headers.get('Content-Length','0'))==size
                                stop=size
                            else:assert r.status_code==206 and r.headers['Content-Range']==f'bytes {start}-{stop-1}/{size}'
                            b=r.content
                            assert len(b)==stop-start
                        with partial.open('ab') as h:h.write(b)
                        start=stop
                        print(name,start,size,flush=True)
                        break
                    except (requests.RequestException,AssertionError,KeyError) as e:
                        print(name,'retry',i,repr(e)[:132],flush=True)
                        if i==5:raise
                        time.sleep(min(2**(i+1),30))
            assert fingerprint(partial,'md5')==key
            partial.replace(p)
    assert p.stat().st_size==size and fingerprint(p,'md5')==key
    with zipfile.ZipFile(p) as z:assert z.testzip() is None
    return dict(record=record,name=name,url=url,bytes=size,md5=key,sha256=fingerprint(p))
def main():
    DEST.mkdir(exist_ok=True,parents=True)
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        records=list(pool.map(get,FILES))
    write_json('results/audit/confirmation_archives.json',records)
    print('archives verified',flush=True)
if __name__=='__main__':main()
