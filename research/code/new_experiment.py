"""Create an independent new experiment directory without checkpoints or test results.
Only the released code, audit decisions, initial weights and fixed data manifests are copied.
--use-local-data requires a complete local source dataset tree and uses hard links for inputs.
"""
from common import *
from export_manifest import final,static
import argparse
def copyfile(src,dest,hardlink=False):
    assert src.is_file() and not src.is_symlink(),src
    dest.parent.mkdir(parents=True,exist_ok=True)
    assert not dest.exists(),dest
    if hardlink:
        os.link(src,dest)
    else:shutil.copyfile(src,dest)
def init(root,raw=False,links=False):
    root=Path(root).resolve()
    if root.exists():raise FileExistsError(root)
    assert root!=ROOT
    root.mkdir(parents=True)
    files={f for f in final() if f.parts[0]=='code' or f.parts[:2]==('vendor','CSBSR')}
    files.update(f for f in static() if f.parts[0] in ['vendor','weights'] or f.parts[:2] in [('data','index'),('cache','torch')])
    # Required for independently rechecking the locked parent graph without redoing retrieval.
    files.add(Path('results/audit/scene_components.json'))
    for f in sorted(files):
        copyfile(f,root/f,links and f.suffix in ('.pt','.bin','.pth'))
    # The nearest-owner case proof is tied to the actual published predictions.
    # Keep the prior provenance of later designs separate from new outcomes.
    precedent=Path('results/audit/negative/nearest/rooted/completion/certificate.json')
    ref=Path('config/prior_certificate_digest.json')
    import hashlib
    def digest(f):return hashlib.sha256(f.read_bytes()).hexdigest()
    patch={}
    if not precedent.is_file():raise FileNotFoundError('Initialize from the complete published experiment including '+str(precedent))
    for name in ('cross_lock.py','laser_lock.py'):
        dest=root/'code'/name
        old=dest.read_bytes()
        assert old.count(precedent.as_posix().encode())==1
        dest.write_bytes(old.replace(precedent.as_posix().encode(),ref.as_posix().encode()))
        patch[name]={'original':digest(Path('code')/name),'repeat':digest(dest)}
    write_json(root/ref,dict(scope='Historical design reference only. No prior model or measurements copied.',
              original=precedent.as_posix(),sha256=digest(precedent),changes=patch))
    if raw:
        for name in ['data/raw','vendor/DeepCrack','vendor/SZCrack','vendor/UAV-CrackX-Datasets','vendor/CrackForest-dataset']:
            assert Path(name).is_dir()
            for f in Path(name).rglob('*'):
                if f.is_file() and f not in files and '__pycache__' not in f.parts:copyfile(f,root/f,True)
    print('new study',root,'with source files' if raw else 'without source files',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('folder')
    p.add_argument('--use-local-data',action='store_true')
    p.add_argument('--link-initial-weights',action='store_true')
    a=p.parse_args();init(a.folder,a.use_local_data,a.link_initial_weights)
