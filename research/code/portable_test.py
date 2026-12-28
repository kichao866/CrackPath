"""Offline CPU self-check for the three photo commands. Run from a full release.
python code/portable_test.py
No dataset or GPU is required. Uses a synthetic software test input, never a benchmark sample.
--isolated stages only code, vendor sources, model files and inference settings, then compiles fresh.
"""
import argparse,csv,hashlib,json,os,shutil,subprocess,sys,tempfile
from pathlib import Path
import cv2,numpy as np
if not __debug__:raise RuntimeError('Run without -O.')
ROOT=Path(__file__).resolve().parents[1]
def sha(p):
    with p.open('rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()
def raster():
    # Odd dimensions test the final window on both axes.
    y,x=np.indices((227,225))
    level=159+(3*x+y)%7+(y//18)%4-(np.abs(4*y-x-342-(x//8%5)*2)<5)*103
    a=np.repeat(level[:,:,None],3,axis=2)
    a[:,112:]+=np.random.Generator(np.random.PCG64(957604)).integers(-21,22,a[:,112:].shape,dtype=np.int32)
    return a.clip(0,255).astype('uint8')
def run(stage,work,isolated):
    env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',CP_PROTOCOL='2',
             CUDA_VISIBLE_DEVICES='',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTHONDONTWRITEBYTECODE='1',
             PYTHONPATH=str(stage/'code'),TORCH_HOME=str(stage/'cache/torch'),HF_HOME=str(stage/'cache/hf'),
             XDG_CACHE_HOME=str(stage/'cache'),TMPDIR=str(work))
    if isolated:
        assert not (stage/'data').exists() and not (stage/'cache/sr').exists()
        assert not list((stage/'code').glob('*.so'))
        subprocess.run(['bash','code/build_native.sh'],check=True,cwd=stage,env=env)
    src=work/'input.png'
    rgb=raster()
    ok,b=cv2.imencode('.png',rgb[...,::-1]);assert ok
    b.tofile(src)
    results=dict(software_check_only=True,seed=42,isolated=isolated,shape=list(rgb.shape[:2]),
        program=sha(stage/'code/portable_test.py'),input_rgb=hashlib.sha256(rgb).hexdigest(),runs={})
    def command(kind,out,*args):
        dest=work/out
        argv=[sys.executable,'-B','code/'+kind+'.py',str(src),str(dest),'--device','cpu','--batch','4','--seed','42',*args]
        print('testing',kind,*[v if not v.startswith(str(work)) else '<test output>' for v in args],flush=True)
        subprocess.run(argv,cwd=stage,env=env,check=True,stdout=subprocess.DEVNULL)
        meta=json.loads((dest/'summary.json').read_text(encoding='utf-8'))
        assert meta['device']=='cpu' and meta['seed']==42 and meta['shape']==results['shape']
        if kind=='noise_live':
            assert meta['input_rgb_sha256']==results['input_rgb']
            dig=meta['output_sha256']
        else:
            assert meta['input_hash']==sha(src)
            dig=meta['output_hashes']
        assert set(dig)=={a.name for a in dest.iterdir()}-{'summary.json'}
        for name,h in dig.items():assert sha(dest/name)==h
        for name,h in meta['models'].items():
            assert (stage/name).resolve().is_relative_to(stage),name
            assert sha(stage/name)==h
        def image(name):
            a=cv2.imdecode(np.fromfile(dest/(name+'.png'),np.uint8),-1)
            assert a.dtype==np.uint8 and list(a.shape)==results['shape']
            return a
        def rows(name):
            with (dest/(name+'.csv')).open(encoding='utf-8') as f:return list(csv.DictReader(f))
        t=meta['threshold']
        mask=image('mask')
        assert np.array_equal(mask,(image('score')>=t)*255)
        assert int((mask>0).sum())==meta['foreground']
        tiles=rows('tiles')
        assert len(tiles)==meta['tiles']
        item=dict(tiles=len(tiles),restored=meta['restored_tiles'],threshold=t,mask=hashlib.sha256(mask).hexdigest(),
            score=hashlib.sha256(image('score')).hexdigest(),program=sha(stage/'code'/(kind+'.py')),models=meta['models'])
        results['runs'][kind]=item
        if kind=='direct512':
            assert meta['restored_tiles']==meta['observed_sr_calls']==0 and len(tiles)==1
            return mask,image('difference')
        assert len(tiles)==4
        assert meta['restored_tiles']==sum(int(r['selected']) for r in tiles)==meta['observed_sr_images']
        assert meta['restored_tiles']==(4 if kind=='noise_live' else 2)
        base=image('base_mask')
        assert np.array_equal(base,(image('base_score')>=t)*255)
        assert np.array_equal(image('edits'),(mask>base)*255+(mask<base)*127)
        if kind=='noise_live':
            assert meta['sources_used']=={'real':2,'crackpath':2}
            for tile,r in zip(tiles,rows('routes'),strict=True):
                assert tile['tile']==r['tile'] and r['selected']=='1'
                assert int(r['threshold'])==meta['noise_cut_ticks']
                assert r['source']==('real' if int(r['noise_ticks'])>=int(r['threshold']) else 'crackpath')
            item.update(meta['sources_used'])
        return mask,image('base_score')
    main,base=command('infer','primary','--budget','50')
    active,other=command('noise_live','switch','--budget','100')
    assert np.array_equal(base,other)
    direct,diff=command('direct512','direct','--compare',str(work/'primary'))
    assert np.array_equal(diff,(direct>0)*85+(main>0)*170)
    results['compared_pixels']=int(diff.size)
    results['equal_base_scores']=True
    if isolated:assert not list((stage/'data').rglob('*.jpg'))
    return results
def stage_release(stage):
    from export_manifest import static,weights,final
    files={p for p in [*static(),*weights(),*final()] if p.parts[0] in ('code','weights','vendor','runs') and p.suffix not in ('.npz','.gz','.jsonl')}
    files.update(Path('results/audit/noise_'+n+'.json') for n in ('lock','gate'))
    for p in sorted(files):
        assert not p.is_absolute() and (ROOT/p).resolve().is_relative_to(ROOT)
        assert (ROOT/p).is_file() and not (ROOT/p).is_symlink()
        src,dest=ROOT/p,stage/p
        dest.parent.mkdir(exist_ok=True,parents=True)
        if p.suffix in ('.pth','.pt','.bin'):os.link(src,dest)
        else:shutil.copyfile(src,dest)
    return len(files)
def main():
    os.chdir(ROOT)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--isolated',action='store_true',help='Test fresh Linux compilation in a temporary subdirectory on the same filesystem')
    p.add_argument('--record',action='store_true',help='Record test certificate once during assembly')
    a=p.parse_args()
    if a.record and not a.isolated:p.error('The archived test requires --isolated.')
    dest=ROOT/'results/audit/portable_test.json'
    if a.record and dest.exists():raise FileExistsError('Existing certificate, omit --record')
    (ROOT/'tmp').mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ROOT/'tmp',prefix='offline_cpu_') as name:
        tmp=Path(name);stage=ROOT
        if a.isolated:
            stage=tmp/'CrackPath'
            count=stage_release(stage)
        data=run(stage,tmp,a.isolated)
        if a.isolated:data['stage_files']=count
    if a.record:
        dest.parent.mkdir(parents=True,exist_ok=True)
        with dest.open('x',encoding='utf-8') as out:json.dump(data,out,indent=2)
    if dest.is_file():
        ref=json.loads(dest.read_text(encoding='utf-8'))
        assert ref['input_rgb']==data['input_rgb'] and ref['shape']==data['shape']
        print('Same CPU prediction hashes as stored, by command. Other devices and libraries can round differently.')
        for k,v in data['runs'].items():print(k,v['mask']==ref['runs'][k]['mask'],v['score']==ref['runs'][k]['score'])
    print('Offline CPU command checks passed.',data['compared_pixels'],'pixels, synthetic input only.')
if __name__=='__main__':main()
