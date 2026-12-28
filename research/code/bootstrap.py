"""Obtain immutable public inputs or check an existing copy. No system installations.
Use from a fresh project directory with sufficient free space. Public source terms apply.
"""
from common import *
from zipfile import ZipFile
import requests, argparse, sys
from prepare import unpack, prepare, merge, index
sources=read_json('code/sources.json')
DATASETS=['DeepCrack','CRACK500','S2DS','CFD','SZCrack','PaveCrack1300','SegCODEBRIM','UAV-CrackX']
MODEL_REPOS=[n for n in list(sources['repos'])[4:] if n!='UAV-CrackX-Datasets']
def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def download(p,url,expected=None):
    p=Path(p);p.parent.mkdir(exist_ok=True,parents=True)
    if p.exists():
        if expected and sha(p)!=expected:raise RuntimeError('different file exists at '+str(p))
        return False
    temp=p.with_name(p.name+'.download')
    space(12)
    with requests.get(url,stream=True,timeout=(30,180)) as r:
        r.raise_for_status()
        with open(temp,'wb') as f:
            for j,block in enumerate(r.iter_content(1<<20)):
                if j%32==0:space(10)
                f.write(block)
    if expected and sha(temp)!=expected:raise ValueError('SHA256 mismatch or download prompt at '+url)
    temp.replace(p)
    return True
def repo(name,check=False):
    owner,commit=sources['repos'][name]
    dest=Path('vendor')/name
    marker=dest/'REVISION.txt'
    if marker.exists():assert marker.read_text().strip()==commit,name
    required={'DeepCrack':'dataset/DeepCrack.zip','CrackForest-dataset':'groundTruth','SZCrack':'SZCrack_lables',
              's2ds-HEAD':'README.md','FACS':'facs/model.py','CrackGeoFM':'crackgeofm/model.py',
              'Real-ESRGAN':'realesrgan/archs/srvgg_arch.py','SwinIR':'models/network_swinir.py',
              'SCNP-SameClassNeighborPenalization':'SCNP/scnp_example.py',
              'clDice':'cldice_loss/pytorch/cldice.py','dinov2-HEAD':'hubconf.py',
              'UAV-CrackX-Datasets':'UAV-CrackX/gtFine/train/UAV-CrackX16'}
    if marker.exists() and (dest/required[name]).exists():return
    if check:raise FileNotFoundError(str(dest/required[name]))
    archive=Path('tmp')/(name+'-'+commit+'.zip')
    transient=download(archive,'https://codeload.github.com/'+owner+'/zip/'+commit)
    with ZipFile(archive) as z:
        if z.comment and z.comment.decode().strip()!=commit:raise RuntimeError(name+' has unexpected revision')
        for f in z.infolist():
            rel=Path(*Path(f.filename).parts[1:])
            path=dest/rel
            assert path.resolve().is_relative_to(dest.resolve())
            if f.is_dir():path.mkdir(exist_ok=True,parents=True);continue
            if path.exists():
                if hashlib.sha256(z.read(f)).hexdigest()!=sha(path):raise RuntimeError('Conflicting vendor file '+str(path))
                continue
            path.parent.mkdir(exist_ok=True,parents=True)
            with z.open(f) as a,path.open('wb') as b:shutil.copyfileobj(a,b)
    marker.write_text(commit+'\n')
    if transient:archive.unlink()
def prepare_road(zp,retain):
    raw=Path('data/raw')
    d=raw/'CRACK500';d.mkdir(exist_ok=True,parents=True)
    with ZipFile(zp) as z:
        for item in z.infolist():
            name=Path(item.filename).name
            if '/CRACK500/' not in item.filename:continue
            if name not in ('train.txt','test.txt','val.txt','traincrop.zip','valcrop.zip','testcrop.zip','testdata.zip'):continue
            path=d/name
            new=not path.exists()
            if new:
                space(11)
                with z.open(item) as src,path.open('wb') as output:shutil.copyfileobj(src,output)
            if name.endswith('.zip'):
                unpack(path,raw if name=='testdata.zip' else d)
                if new and not retain:path.unlink()
def whole_index(check=False):
    import cv2
    rows=[]
    for x in sorted(Path('data/raw/testdata').glob('*'),key=lambda p:p.stem.lower()):
        if x.suffix.lower()!='.jpg':continue
        m=x.with_name(x.stem+'_mask.png')
        y=cv2.imread(str(m),cv2.IMREAD_GRAYSCALE|cv2.IMREAD_IGNORE_ORIENTATION)
        bgr=cv2.imread(str(x),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
        assert y is not None and bgr.shape[:2]==y.shape and set(np.unique(y)).issubset({0,255})
        rows.append(dict(img=str(x),mask=str(m),id='Full_'+x.stem,group='CRACK500_'+x.stem,height=y.shape[0],width=y.shape[1],
                         pixels=int((y>127).sum()),sha256=hashlib.sha256(bgr).hexdigest()))
    assert len(rows)==200
    if check:
        old=read_json(index/'whole.json')
        assert sorted(old,key=lambda x:x['id'])==sorted(rows,key=lambda x:x['id'])
    else:write_json(index/'whole.json',rows)
def datasets(keep):
    for n in ['DeepCrack','CrackForest-dataset','SZCrack','s2ds-HEAD','UAV-CrackX-Datasets']:repo(n)
    for name,(url,expected) in sources['data'].items():
        p=Path(name)
        if p.name=='roads.zip' and Path('data/raw/CRACK500/test.txt').exists() and Path('data/raw/testdata').exists():continue
        if p.name=='s2ds.zip' and Path('data/raw/S2DS/README.md').exists():continue
        if p.name=='SegCODEBRIM.zip' and Path('data/raw/SegCODEBRIM/gts').exists():continue
        if p.name in ['images.zip','masks.zip'] and (p.parent/p.stem).exists():continue
        new=download(p,url,expected)
        if p.name=='roads.zip':prepare_road(p,keep)
        elif p.name=='s2ds.zip':unpack(p,p.parent/'S2DS')
        elif p.name=='SegCODEBRIM.zip':unpack(p,p.parent/'SegCODEBRIM')
        elif p.suffix=='.zip':unpack(p,p.parent)
        if new and p.suffix=='.zip' and not keep:p.unlink()
    index.mkdir(exist_ok=True,parents=True)
    reference=read_json(index/'manifest.json') if (index/'manifest.json').exists() else None
    for ds in DATASETS:prepare(ds)
    merge(DATASETS);whole_index()
    if reference is not None:assert reference==select(),'index differs from packaged release'
    print('data ready',len(select()))
def main():
    p=argparse.ArgumentParser()
    p.add_argument('tasks',nargs='+',choices=['models','weights','data','check','whole'])
    p.add_argument('--keep',action='store_true',help='keep newly downloaded compressed datasets')
    args=p.parse_args()
    for d in ['vendor','data/index','data/raw','weights','cache','logs','tmp','results','runs']:
        Path(d).mkdir(exist_ok=True,parents=True)
    for task in args.tasks:
        if task=='data':datasets(args.keep)
        if task=='models':
            for n in MODEL_REPOS:repo(n)
        if task=='weights':
            for path,(url,h) in sources['weights'].items():download(path,url,h)
        if task=='whole':whole_index(check=True)
        if task=='check':
            for n in MODEL_REPOS:repo(n,check=True)
            for p,(_,h) in sources['weights'].items():assert sha(Path(p))==h,p
        print('verified',task)
if __name__=='__main__':main()
