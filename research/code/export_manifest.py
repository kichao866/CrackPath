"""Inventory immutable inputs or finished results for a private, verified archive.
No credentials, environment directories, private logs or original photographs are exported.
"""
from common import *
import sys,re
from functools import partial
VENDORS={'CrackGeoFM':['crackgeofm/**/*.py'],'FACS':['facs/**/*.py','configs/cv12_ct_v2.json'],
    'Real-ESRGAN':['realesrgan/archs/srvgg_arch.py'],
    'SCNP-SameClassNeighborPenalization':['SCNP/scnp_example.py'],
    'SwinIR':['models/network_swinir.py'],'clDice':['cldice_loss/pytorch/**/*.py'],
    'dinov2-HEAD':['dinov2/**/*.py','hubconf.py']}
def static():
    for file in ['weights/mit-b0/config.json','weights/mit-b0/pytorch_model.bin','weights/SwinIR-S_x4.pth','weights/realesr-general-x4v3.pth',
                 'cache/torch/hub/checkpoints/dinov2_vitl14_pretrain.pth','cache/torch/hub/checkpoints/resnet50-11ad3fa6.pth','cache/torch/hub/checkpoints/resnet34-b627a593.pth']:
        yield Path(file)
    for name,patterns in VENDORS.items():
        r=Path('vendor')/name
        for pattern in patterns+['LICENSE','NOTICE','REVISION.txt']:
            yield from r.glob(pattern)
    for folder in Path('vendor').glob('*'):
        if folder.name=='CSBSR':continue
        yield from folder.glob('REVISION.txt')
    for name in ['manifest.json','before_orientation_audit.json','before_registration.json','whole.json','counts.json','exclusions.json','near_candidates.json','generated_first.csv.gz','generated_second.csv.gz']:
        yield Path('data/index')/name
    for file in ['generated_uav.csv.gz','uav_unlabeled.json']:yield Path('data/index')/file
    for dataset in DOMAINS+EXTERNAL+('CFD',):yield Path('data/index')/(dataset+'.json')
    for name in ['verify.json','paired.jsonl','sr_cache.jsonl']:
        if name=='paired.jsonl':continue
        yield Path('logs')/name
    for r in Path('runs/graph_data').glob('*'):
        if not (r/'dev.npz').exists():continue
        for f in r.glob('*'):
            if f.name!='partial.npz':yield f
        yield Path('cache/pairs')/('segformer_'+r.name+'_x4_plain_real')/'cost_ms.json'
def weights():
    for folder in Path('runs').glob('*'):
        if folder.name=='graph_data':continue
        if folder.name=='journal':yield from folder.glob('*.json')
        if folder.name=='observed':
            for item in ('plan.json','seal.json','*/*.json'):yield from folder.glob(item)
            for f in folder.glob('*/*/completed.json'):
                yield f
                yield f.parent/'epochs.json'
                yield f.parent/'final.pt'
        if folder.name=='complement':
            for pattern in ['*.json','*.csv','graphs/*/*/*_paths.csv.gz']:
                yield from folder.glob(pattern)
        if folder.name=='multiscale':
            for item in ('*.json','graphs/*/*/*_paths.csv.gz'):yield from folder.glob(item)
        if folder.name=='guard':yield from folder.glob('*.json')
        if folder.name=='support':
            for item in ('plan.json','seal.json','sensitivity.json','selected.json','grid.csv','details.csv'):yield from folder.glob(item)
        if folder.name=='branchstudy':
            for item in ('plan.json','seal.json','*/pairs/*_paths.csv.gz'):yield from folder.glob(item)
        if folder.name=='extension':yield from folder.glob('decision.json')
        if folder.name=='context':
            for item in ('plan.json','selected.json'):yield from folder.glob(item)
        for done in folder.rglob('done.json'):
            for f in done.parent.glob('*'):
                if f.suffix in ('.pt','.json','.jsonl','.npz') and f.name!='resume.pt':yield f
        if folder.name.startswith('crackpath'):
            for pattern in ['*/calibration.json','*/cal*.npz','search.json','grid.json','policy_grid.json','gate.json','release.json','*/selection.json','replay_choice.json','risk_plan.json']:
                yield from folder.glob(pattern)
def raw():
    for f in Path('results').rglob('complete.json'):
        for p in f.parent.glob('*'):
            if p.suffix in ('.gz','.json','.npz','.png','.csv','.zip','.zst'):yield p
    for name in ('diagnostics','diagnostics2','efficiency','development_report','audit','field_summary'):
        for f in (Path('results')/name).rglob('*'):
            if f.suffix in ('.json','.csv','.gz','.npz','.png'):yield f
def final():
    if (peer:=Path('vendor/CSBSR')).is_dir():
        for f in peer.rglob('*'):
            if f.is_file() and (f.suffix in ('.py','.txt','.yaml','.pth') or f.name=='LICENSE'):yield f
    for d in ['results/stats','results/plots','results/cases','reports','config']:
        for f in Path(d).rglob('*'):
            if f.suffix in ('.md','.csv','.pdf','.png','.json','.txt','.svg','.gz','.yaml','.npz','.toml','.html','.js','.css'):yield f
    for name in ['paired.jsonl','lane0.jsonl','lane1.jsonl','verification.json','audit.json','checks.json','correctness.json','release.json','schedule.jsonl','measured_info.json','bench_pad.log','bench_facs.log','bench_cache.log','bench_kernel.log']:
        f=Path('logs')/name
        if f.exists():yield f
    for file in Path('code').glob('*'):
        if file.suffix in ('.sh','.py','.cpp','.json','.txt','.html') and file.name not in {'first.py','finish_data.py','sources.sh','pave.py'}:yield file
def build(name):
    fn={'static':static,'weights':weights,'raw':raw,'final':final}[name]
    rows=[]
    for f in sorted(set(fn())):
        assert f.is_file() and not f.is_symlink() and f.resolve().is_relative_to(ROOT),f
        stat=f.stat()
        with f.open('rb') as stream:digest=hashlib.file_digest(stream,'sha256').hexdigest()
        assert stat.st_mtime_ns==f.stat().st_mtime_ns
        rows.append((str(f),stat.st_size,digest))
    write_json('logs/export_'+name+'.json',rows)
    print(name,len(rows),round(sum(x[1] for x in rows)/2**20,1),'MiB',flush=True)
if __name__=='__main__':
    for n in sys.argv[1:]:build(n)
