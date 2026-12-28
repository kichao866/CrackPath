"""Selective ZIP reader for public Zenodo test members. Every response must have
the requested Content-Range and length. zipfile checks each original CRC after
inflation. This is not verification of the publisher's whole-archive hashes.
"""
from capture_fetch import *
from concurrent.futures import ThreadPoolExecutor,as_completed
from collections import defaultdict
import bisect,threading,zlib
BLOCK=6*2**20
TAIL=2**19
local=threading.local()
def get_block(spec,start,stop,dest):
    k,n,*_=spec
    assert 0<=start<stop<=n
    if dest.exists():
        assert dest.stat().st_size==stop-start
        return
    if not hasattr(local,'session'):local.session=requests.Session()
    session=local.session
    addresses=[url(22697998,k),f'https://zenodo.org/api/records/22697998/files/{k}/content',url(22697998,k)+'?download=1']
    for i in range(10):
        space(11.5)
        try:
            with session.get(addresses[i%len(addresses)],headers={'Range':f'bytes={start}-{stop-1}','Accept-Encoding':'identity'},stream=True,timeout=(20,85)) as r:
                r.raise_for_status()
                assert r.status_code==206 and r.headers.get('Content-Range')==f'bytes {start}-{stop-1}/{n}'
                data=r.content
                assert len(data)==stop-start
                tmp=dest.with_suffix('.partial')
                tmp.write_bytes(data)
                tmp.replace(dest)
            return
        except (requests.RequestException,AssertionError) as e:
            print('retry',k,start,i,str(e)[:80],flush=True)
            if i==9:raise
            time.sleep(min(45,3*2**i))
class Window(io.RawIOBase):
    def __init__(self,n,blocks):
        self.n=n;self.at=0;self.blocks=sorted(blocks);self.keys=[v[0] for v in self.blocks]
    def readable(self):return True
    def seekable(self):return True
    def tell(self):return self.at
    def seek(self,offset,whence=0):
        self.at=[0,self.at,self.n][whence]+offset
        if self.at<0:raise OSError('negative position')
        return self.at
    def read(self,size=-1):
        end=min(self.n,self.at+size) if size>=0 else self.n
        data=bytearray()
        while self.at<end:
            j=bisect.bisect_right(self.keys,self.at)-1
            a,b,f=self.blocks[j]
            if not a<=self.at<b:raise OSError(('unrequested archive range',self.at,a,b))
            e=min(b,end)
            with open(f,'rb') as src:
                src.seek(self.at-a);t=src.read(e-self.at)
                if len(t)!=e-self.at:raise OSError('short read')
            data.extend(t);self.at=e
        return bytes(data)
def work(no,records,workers,preview=False):
    spec=JOBS[no];name,n,md,sha_full=spec
    home=DEST/'LSU'
    home.mkdir(exist_ok=True,parents=True)
    target=home/f'selection_{no}.json'
    tail=TEMP/(name+'.end');box=TEMP/('select_'+str(no))
    box.mkdir(exist_ok=True,parents=True)
    if not target.is_file():
        get_block(spec,n-TAIL,n,tail)
        blocks=[(n-TAIL,n,tail)]
        members={}
        intervals=[]
        with zipfile.ZipFile(Window(n,blocks)) as z:
            items={v.filename.split('/')[-1].lower():v for v in z.infolist() if not v.is_dir()}
            assert len(items)==sum(not v.is_dir() for v in z.infolist())
            for row in records:
                uid=row['image_id']
                members[uid]={}
                for ext in ['jpg','png']:
                    v=items[uid.lower()+'.'+ext]
                    assert v.file_size<100*2**20 and v.header_offset>=0
                    members[uid][ext]=v
                    start=v.header_offset;stop=min(n-TAIL,start+v.compress_size+len(v.filename.encode())+384)
                    if start<stop:intervals.append((start,stop))
        ranges=[]
        for a,b in sorted(intervals):
            if ranges and a<=ranges[-1][1]+512:
                ranges[-1][1]=max(b,ranges[-1][1])
            else:ranges.append([a,b])
        for a,b in ranges:
            for i in range(a,b,BLOCK):
                j=min(i+BLOCK,b)
                blocks.append((i,j,box/(str(i)+'_'+str(j)+'.bytes')))
        length=sum(b-a for a,b,_ in blocks)
        print(name,'pairs',len(records),'ranges',len(blocks),'MiB',round(length/2**20,2),flush=True)
        if preview:return
        t=time.monotonic()
        with ThreadPoolExecutor(workers) as pool:
            pending=[pool.submit(get_block,spec,a,b,path) for a,b,path in blocks[1:]]
            for j,p in enumerate(as_completed(pending),1):
                p.result()
                if j%5==0:print(name,j,len(pending),'elapsed',round(time.monotonic()-t,1),flush=True)
        pairs={}
        with zipfile.ZipFile(Window(n,blocks)) as z:
            for uid,files in members.items():
                pairs[uid]={}
                for ext,entry in files.items():
                    r=safe_copy(z,entry.filename,home/(uid+'.'+ext))
                    v=z.getinfo(entry.filename)
                    pairs[uid][ext]=dict(**r,archive_offset=v.header_offset,compressed_bytes=v.compress_size,
                        crc32=f'{v.CRC:08x}')
        out=dict(file=name,url=url(22697998,name),bytes=n,doi='10.5281/zenodo.22697998',publisher_md5=md,
            publisher_sha256=sha_full,full_download=False,selected_bytes=length,directory_tail_sha256=sha(tail),
            member_validation='published ZIP member CRC32 under HTTPS, plus local SHA-256',pairs=pairs)
        write_json(target,out)
    assert target.exists()
    x=read_json(target)
    assert set(x['pairs'])=={r['image_id'] for r in records} and x['publisher_sha256']==sha_full
    for m in x['pairs'].values():
        for v in m.values():
            f=Path(v['file'])
            assert f.stat().st_size==v['bytes'] and sha(f)==v['sha256'] and f'{zlib.crc32(f.read_bytes()):08x}'==v['crc32']
    assert box.resolve().parent==TEMP.resolve() and not box.is_symlink()
    for f in box.glob('*.bytes'):
        assert re.fullmatch(r'[0-9]+_[0-9]+\.bytes',f.name)
        f.unlink()
    tail.unlink(missing_ok=True)
    print(name,len(x['pairs']),'verified',round(space(),2),'GiB free',flush=True)
    return x
def run(preview=False,workers=4):
    assert 1<=workers<=5
    plan();TEMP.mkdir(exist_ok=True,parents=True)
    entries,record=meta()
    receipts=[record]
    for i in range(len(JOBS)):receipts.append(work(i,[r for r in entries if expected_group(r)==i],workers,preview))
    if not preview:
        write_json(DEST/'LSU'/'source.json',dict(rows=entries,receipts=receipts))
        print('complete LSU',len(entries),flush=True)
if __name__=='__main__':run('--preview' in sys.argv)
