"""Test an isolated unpacking built strictly from the export filters.
No source training images, environment folders, cached segmentations or compiled extensions
are imported into the test copy. The source files and model weights are treated read-only.
"""
from common import *
from export_manifest import final,static,weights
import tempfile,sys,cv2
def test(seed=42):
    space(11)
    truth=read_json('runs/crackpath2/release.json')
    available=set(final())|set(weights())|set(static())
    required=[Path(f) for f in truth['hashes']]
    missing=[str(f) for f in required if f not in available]
    assert not missing,missing
    # Make a fresh directory on the same file system, with only files selected for release.
    include=[f for f in available if f.parts[0] in ['code','data','weights','vendor','runs','cache'] or f==Path('logs/release.json')]
    result=dict(seed=seed,staged_files=len(include),frozen_files=len(required),commands=[])
    with tempfile.TemporaryDirectory(dir='tmp',prefix='release_test_') as tmp:
        stage=ROOT/tmp/'CrackPath';stage.mkdir()
        for f in include:
            assert not f.is_symlink() and f.resolve().is_relative_to(ROOT)
            file=stage/f;file.parent.mkdir(parents=True,exist_ok=True)
            if f.suffix in ('.pt','.pth','.npz','.bin'):os.link(f,file)
            else:shutil.copyfile(f,file)
        assert not (stage/'data/raw').exists() and not (stage/'cache/sr').exists()
        assert not list((stage/'code').glob('*.so'))
        r=select('val','CRACK500')[23]
        img=degrade(read_pair(r)[0],r['id'])
        # Four windows, with overlap. Only a degraded input (no labels) is staged.
        x=cv2.resize(img,(225,227),interpolation=cv2.INTER_CUBIC)
        assert cv2.imwrite(str(stage/'observation.png'),x[...,::-1])
        commands=['python code/bootstrap.py check','python code/verify_release.py','bash code/build_native.sh','python code/metrics.py',
             f'python code/deployment.py observation.png prediction.png --seed {seed} --quota 0.5']
        for cmd in commands:
            print('testing',cmd,flush=True)
            proc=subprocess.run(['bash','-c','set -eu; source code/activate.sh; '+cmd],cwd=stage,
                env=dict(os.environ,HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTHONNOUSERSITE='1',PYTHONPATH=''),
                text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
            if proc.returncode:print(proc.stdout[-3000:]);raise RuntimeError(cmd)
            result['commands'].append(dict(command=cmd,exit=proc.returncode))
            if 'deployment.py' in cmd:
                stats=json.loads(proc.stdout.strip().splitlines()[-1])
                assert stats['tiles']==4 and stats['restored_tiles']==2
                result.update(stats)
        y=cv2.imread(str(stage/'prediction.png'),-1)
        assert y.dtype==np.uint8 and y.shape==(227*4,225*4)
        assert set(np.unique(y)).issubset({0,255})
        result.update(observation_id=r['id'],output_pixels=int(y.size),foreground=int((y==255).sum()),sha256=hashlib.sha256(y).hexdigest())
        print('OK',result['sha256'],result['foreground'])
    write_json('results/audit/release_test.json',result)
if __name__=='__main__':test()
