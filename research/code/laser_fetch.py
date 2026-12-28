"""Download public camera-independent data for an out-of-sample transfer experiment.
Give a staging directory as the first argument. No extraction or execution of downloaded code.
"""
from pathlib import Path,PurePosixPath
from concurrent.futures import ThreadPoolExecutor
from urllib.request import Request,urlopen
import sys,time,json,hashlib,zipfile,re,shutil
REV='ae6a182a1cd5c168c095d43e2fbdb33734fcb064'
HF='https://huggingface.co/datasets/hf-gx/IRCrack/resolve/'+REV+'/'
API='https://huggingface.co/api/datasets/hf-gx/IRCrack/revision/'+REV
ZURL='https://zenodo.org/api/records/23681508/files/3DCrack_v1.zip/content'
ZALT='https://zenodo.org/records/23681508/files/3DCrack_v1.zip?download=1'
SIZE=238011522
MD5='62188344ebdb4a4fef2618de9471df50'
def sha(p,alg='sha256'):
    with p.open('rb') as f:return hashlib.file_digest(f,alg).hexdigest()
def fetch(urls,file,limit,kind):
    if file.is_file() and valid(file,kind):return
    file.parent.mkdir(exist_ok=True,parents=True)
    tmp=file.with_suffix(file.suffix+'.part')
    for j in range(5):
        try:
            req=Request(urls[j%len(urls)],headers={'User-Agent':'CrackPath/1.0 (research dataset replication)'})
            with urlopen(req,timeout=75) as r,tmp.open('wb') as f:
                if r.status!=200:raise ValueError(r.status)
                while b:=r.read(1024**2):
                    if f.tell()+len(b)>limit:raise ValueError('file size')
                    f.write(b)
            if not valid(tmp,kind):raise ValueError('unexpected bytes')
            tmp.replace(file)
            return
        except Exception as err:
            if j==4:raise
            print('retry',file.name,type(err).__name__,j+1,flush=True)
            time.sleep(1.5*(j+1))
        finally:tmp.unlink(missing_ok=True)
def valid(p,kind):
    if kind=='zip':return p.stat().st_size==SIZE and sha(p,'md5')==MD5
    if kind=='api':return json.loads(p.read_bytes())['sha']==REV
    head=p.read_bytes()[:12]
    return head.startswith(b'\xff\xd8\xff' if kind=='jpg' else b'\x89PNG\r\n\x1a\n')
def laser(base):
    p=base/'3DCrack_v1.zip'
    fetch([ZURL,ZALT],p,SIZE,'zip')
    with zipfile.ZipFile(p) as z:
        test=[q for q in z.infolist() if '/Test/' in q.filename and 'sample_' in q.filename]
    print('3DCrack',len(test),sum(q.file_size for q in test),sha(p),flush=True)
def ir(base):
    m=base/'ir.json'
    fetch([API,'https://huggingface.co/api/datasets/hf-gx/IRCrack'],m,2000000,'api')
    files=[p['rfilename'] for p in json.loads(m.read_bytes())['siblings']]
    items=sorted(p for p in files if re.fullmatch(r'test/(?:images/img_[0-9]{6}_gray.jpg|labels/img_[0-9]{6}_mask.png|range_images/img_[0-9]{6}_def.jpg)',p))
    assert len(items)==len(set(items))==309
    def grab(i):
        assert '..' not in i and not i.startswith('/')
        p=base/'IRCrack'/i
        fetch([HF+i,HF+i+'?download=true'],p,4*2**20,i[-3:])
        return p
    with ThreadPoolExecutor(4) as t:
        for j,_ in enumerate(t.map(grab,items),1):
            if j%30==0:print('paired files',j,len(items),flush=True)
    p=base/'IRCrack_test.zip'
    with zipfile.ZipFile(p.with_suffix('.part'),'w',compression=zipfile.ZIP_STORED) as z:
        for i in items:z.writestr(zipfile.ZipInfo(i,date_time=(2026,1,1,0,0,0)),(base/'IRCrack'/i).read_bytes())
    p.with_suffix('.part').replace(p)
    print('IRCrack',len(items),p.stat().st_size,sha(p),flush=True)
if __name__=='__main__':
    base=Path(sys.argv[1]).resolve()
    base.mkdir(parents=True,exist_ok=True)
    if shutil.disk_usage(base).free<2*2**30:raise OSError('staging area')
    if len(sys.argv)<3 or 'laser' in sys.argv:laser(base)
    if len(sys.argv)<3 or 'ir' in sys.argv:ir(base)
