"""Exercise the clean-training entry point in a temporary Linux workspace.
Run from the full release in the documented environment. No GPU or networking required.
--local-data needs the eight original decoded source trees. It rebuilds the indices,
segmentation masks, group assignments from archived decisions, and low-resolution views.
No previous network fit or model prediction is copied into the test workspace.
"""
import argparse,hashlib,json,os,shlex,shutil,subprocess,sys,tempfile
from pathlib import Path
from collections import Counter

ROOT=Path(__file__).resolve().parents[1]
REC=ROOT/'results/audit/fresh_check.json'
MODS='allowance certified coherent exchange frontier inspection integral negative'.split()
NATIVE='native subset anchor guard'.split()
def sha(f):
    with Path(f).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def steps(work):
    """Run the commands listed for the user with only the new copy on the Python path."""
    def run(*argv,capture=False):
        if shutil.disk_usage(work).free<11*2**30:raise OSError('Insufficient free space for offline checks')
        q=subprocess.run(['bash','-c','source code/activate.sh || exit 1\nexec "$@"','check',*map(str,argv)],
           cwd=work,env={**os.environ,'CUDA_VISIBLE_DEVICES':'','HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1',
                          'PYTHONNOUSERSITE':'1','PYTHONDONTWRITEBYTECODE':'1'},
           stdout=subprocess.PIPE if capture else None,check=True,text=True)
        return q.stdout
    return run

def probe(work,data):
    run=steps(work)
    assert not (work/'runs').exists() and not list((work/'code').glob('*.so'))
    assert not list((work/'results').rglob('complete.json'))
    assert sorted(p.name for p in (work/'results').rglob('*.json'))==['scene_components.json']
    if not data:assert not (work/'data/raw').exists()
    proc=read(work/'config/prior_certificate_digest.json')
    assert sha(ROOT/proc['original'])==proc['sha256']
    for key,r in proc['changes'].items():
        assert sha(work/'code'/key)==r['repeat'] and sha(ROOT/'code'/key)==r['original']
    out=dict(local_data=data,commands={},modules=[],checks={})
    # The printed plan is parsed, never evaluated as shell code.
    for gpu in ['0','1']:
        plan=run(sys.executable,'-B','code/reproduce.py','all','--gpu',gpu,'--plan',capture=True)
        counts=Counter()
        for line in plan.splitlines():
            if line.startswith('### '):
                phase=line[4:];assert phase not in counts
                counts[phase]=0
                continue
            argv=shlex.split(line)
            path=next(k for k in argv if k.startswith('code/') and k.endswith(('.py','.sh')))
            assert (work/path).is_file() and (work/path).resolve().is_relative_to(work/'code'),line
            counts[phase]+=1
        assert len(counts)>=30 and min(counts.values())>0
        out['commands'][gpu]=dict(counts)
        print('Inspected plan',gpu,len(counts),'stages',sum(counts.values()),'commands',flush=True)
    assert out['commands']['0']==out['commands']['1']
    def cmd(name,*args):return run(sys.executable,'-B','-u','code/'+name+'.py',*args)
    def compare(name,ignore=()):
        path=Path('results/audit')/(name+'.json')
        v=read(work/path);target=read(ROOT/path)
        for field in ignore:
            v.pop(field);target.pop(field)
        assert v==target,name
        out['checks'][name]=sha(ROOT/path)
        print('Matched',name,flush=True)
    cmd('bootstrap','check')
    for name in NATIVE:
        run('bash','code/build_'+name+'.sh')
        print('Built',name,flush=True)
    for name in MODS:cmd(name+'_build')
    modules=sorted(f.name.split('.')[0] for f in (work/'code').glob('*.so'))
    assert modules==sorted('_'+k for k in MODS+['anchor_links','guard','paths','subset_paths'])
    run(sys.executable,'-B','-c','import '+','.join(modules))
    out['modules']=modules
    cmd('metrics')
    for test,key in [('guard_check','guard_check'),('subset_check','subset_check'),('anchor_check','anchor_links')]:
        cmd(test)
        compare(key,['time_s'] if test=='guard_check' else [])
    cmd('group_union','verify')
    compare('scene_checks')
    if data:
        # Fail immediately on missing input. This path never recovers via a download.
        run(sys.executable,'-B','-u','-c','''import bootstrap
def missing(*args,**kwargs):raise RuntimeError("Missing offline input")
bootstrap.requests.get=missing
bootstrap.datasets(False)
bootstrap.whole_index(check=True)''')
        index=Path('data/index')
        out['index']={}
        for key in ('manifest','whole','exclusions','counts','before_orientation_audit','before_registration','near_candidates'):
            path=index/(key+'.json')
            if key=='whole':
                def records(p):return sorted(read(p),key=lambda x:x['id'])
                assert records(work/path)==records(ROOT/path)
            else:assert read(work/path)==read(ROOT/path),path
            out['index'][key]=sha(ROOT/path)
        cmd('group_union','verify')
        compare('scene_checks')
        cmd('audit_data')
        compare('data')
        raw=read(work/'results/audit/data.json')
        out['rechecked']={k:raw[k] for k in ['images','replayed_views','masks_rechecked','whole_images','unique_canonical_images']}
    return out

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--local-data',action='store_true')
    p.add_argument('--record',action='store_true',help='Record a successful check during assembly')
    args=p.parse_args()
    if not __debug__:raise RuntimeError('Enable assertions')
    if args.record and not args.local_data:raise RuntimeError('Record only the full check')
    if shutil.disk_usage(ROOT).free<12*2**30:raise OSError('Keep at least 12 GiB free')
    tmp=ROOT/'tmp'
    tmp.mkdir(exist_ok=True)
    assert tmp.resolve()==tmp
    with tempfile.TemporaryDirectory(prefix='fresh_',dir=tmp) as name:
        work=Path(name)/'repeat'
        options=['--link-initial-weights']+(['--use-local-data'] if args.local_data else [])
        env=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1')
        subprocess.run([sys.executable,'-B','code/new_experiment.py',work,*options],cwd=ROOT,env=env,check=True)
        result=probe(work,args.local_data)
    assert not Path(name).exists()
    files=['fresh_check.py','new_experiment.py','activate.sh','bootstrap.py','audit_data.py','group_union.py','prepare.py','reproduce.py','extension_steps.py']
    result['entry_points']={n:sha(ROOT/'code'/n) for n in files}
    if REC.exists():
        ref=read(REC)
        for k in ('commands','modules','entry_points'):
            assert result[k]==ref[k],k
        if args.local_data:assert result==ref
    elif args.record:
        with REC.open('x',encoding='utf-8') as f:json.dump(result,f,indent=2,sort_keys=True)
    print('Passed clean directory check',len(result['modules']),result.get('rechecked',{}))
if __name__=='__main__':main()
