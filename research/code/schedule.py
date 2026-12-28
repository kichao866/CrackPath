"""Finite dependency-aware batch runner. Commands are serial per runner and resumable.
Only the selected parts of the frozen matrix can run. Failed tasks remain visible and can
be reissued explicitly after diagnosing the cause. No external process control is used.
"""
from common import *
import sys,fcntl,dataclasses,argparse
from protocol import PROTOCOL,RUN_ROOT
from budgets import MAIN
from itertools import product
@dataclasses.dataclass
class Job:
    label:str
    outputs:list
    requires:list
    args:list
    memory:int=7800
    def done(self):return all(Path(f).exists() for f in self.outputs)
    def ready(self):return all(Path(f).exists() for f in self.requires)
def matrix(parts,seeds):
    lock=RUN_ROOT/'release.json'
    release=read_json(lock)
    for seed in seeds:
        segdone=Path(f'runs/segformer/{seed}/done.json')
        graphdone=RUN_ROOT/str(seed)/'full/done.json'
        allheads=[RUN_ROOT/str(seed)/v/'done.json' for v in ['full','no_state','no_I','matched','plain','no_graph']]
        main=Path(f'results/main/{MAIN}/{seed}/complete.json')
        if 'main' in parts:
            yield Job('main_'+str(seed),[main],[segdone,*allheads,Path(f'runs/fusion/{seed}/done.json')],
                      ['eval_graph.py',seed,'--mode','main','--workers',9])
        if 'whole' in parts:
            yield Job('whole_'+str(seed),[f'results/whole/{seed}/complete.json'],[graphdone],['whole.py',seed],8500)
        if 'native' in parts:
            yield Job('native_'+str(seed),[f'results/uav_native/{seed}/complete.json'],[graphdone],['uav_native.py',seed],8000)
        if 'field' in parts:
            yield Job('field_'+str(seed),[f'results/field/{seed}/{n}/complete.json' for n in (1,2,3)],[graphdone],['field.py',seed],8500)
        if 'seg' in parts:
            for kind in release['segmentation']:
                req=[f'runs/{kind}/{seed}/done.json']
                if kind=='segformer':req.append(main)
                need=12600 if kind in ('facs','geo') else 8200
                yield Job(f'seg_{kind}_{seed}',[f'results/segmentation/{kind}/{seed}/complete.json'],req,
                          ['baseline_eval.py',kind,seed],need)
    if 'transfer' in parts:
        for cond,seed in product(release['transfers'],seeds):
            sr='swin' if cond=='swin' else 'real'
            mode=cond if cond in MODES else 'plain'
            scale=int(cond[1:]) if cond in ['x1','x2','x8'] else 4
            model=cond if cond in ('unet','unetpp','fpn','deeplab') else 'segformer'
            name=f'{model}_x{scale}_{mode}_{sr}'
            assert name!=MAIN
            dest=f'results/transfer/{name}/{seed}/complete.json'
            yield Job(f'transfer_{name}_{seed}',[dest],[f'runs/{model}/{seed}/done.json',RUN_ROOT/str(seed)/'full/done.json'],
                      ['eval_graph.py',seed,'--mode','transfer','--sr',sr,'--scale',scale,'--degradation',mode,
                       '--backbone',model,'--clean','--workers',9],8200)
    if 'timings' in parts:
        for seed in seeds:
            yield Job('timing_'+str(seed),[f'results/efficiency/{seed}/measured_budgets.csv'],[RUN_ROOT/str(seed)/'full/done.json'],
                      ['whole.py',seed,'--efficiency'],8500)
    if 'profile' in parts:
        for seed in seeds:
            methods=['segformer','unet','unetpp','fpn','deeplab','facs','geo','scnp','cldice','real','swin',
                     'direct_lr','learned_fusion','graph','matched','policy','direct_gain']
            files=[Path('results/efficiency')/str(seed)/(m+'.json') for m in methods]
            needed=[Path('runs')/m/str(seed)/'done.json' for m in methods[:9]]+[RUN_ROOT/str(seed)/'matched/done.json']
            yield Job('profile_'+str(seed),files,needed,['profile_models.py',seed,*methods],12500)
def avail(gpu):
    line=subprocess.check_output(['nvidia-smi',f'--id={gpu}','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True)
    return int(line)
def launch(job,gpu):
    claim=Path('tmp')/(job.label+'.lock')
    with claim.open('w') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return False
        if job.done():return False
        logfile=Path('logs')/(job.label+'.log')
        cmd=[sys.executable,'-u','code/'+job.args[0]]+list(map(str,job.args[1:]))
        record('logs/schedule.jsonl',job=job.label,action='start',gpu=gpu,free=space(11),command=cmd)
        t=time.time()
        with logfile.open('a') as out:
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),CP_PROTOCOL='2')
            ret=subprocess.run(cmd,stdout=out,stderr=subprocess.STDOUT,env=env)
        record('logs/schedule.jsonl',job=job.label,action='exit',gpu=gpu,returncode=ret.returncode,done=job.done(),elapsed=time.time()-t,free=space(9.))
        if ret.returncode or not job.done():raise RuntimeError(f'failed {job.label}, inspect {logfile}')
        return True
PARTS=['main','seg','transfer','field','whole','timings','profile','native']
def run():
    p=argparse.ArgumentParser()
    p.add_argument('gpu',type=int);p.add_argument('parts',nargs='+',choices=PARTS)
    p.add_argument('--seeds',type=int,nargs='+',default=[3407,42,2026],choices=SEEDS)
    p.add_argument('--ready-only',action='store_true');p.add_argument('--check',action='store_true')
    a=p.parse_args()
    assert PROTOCOL==2,'set CP_PROTOCOL=2'
    while not (RUN_ROOT/'release.json').exists():
        if a.ready_only or a.check:raise RuntimeError('not frozen')
        time.sleep(15)
    chosen=list(matrix(a.parts,a.seeds))
    assert len({j.label for j in chosen})==len(chosen)
    if a.check:
        print(len(chosen),'total',sum(j.done() for j in chosen),'done')
        print('outstanding',[j.label for j in chosen if not j.done()])
        return
    while True:
        jobs=[j for j in chosen if not j.done()]
        if not jobs:break
        free=avail(a.gpu);started=False
        if shutil.disk_usage(ROOT).free>12*2**30 and not Path('tmp/pause_evaluation').exists():
            for job in jobs:
                if not job.ready() or free<job.memory:continue
                if launch(job,a.gpu):
                    started=True;break
        if not started:
            if a.ready_only:break
            time.sleep(35)
    print('queue finished',a.parts,flush=True)
if __name__=='__main__':run()
