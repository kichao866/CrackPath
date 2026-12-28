"""Run the hardware measurements in the foreground of one lane.
Log only aggregate device counters. No process identifiers or unrelated commands are recorded.
"""
from common import *
import argparse,csv,sys
BASE=Path('results/efficiency')
STAGES=['timings','profile','methods','variants']
def counters(gpu):
    fields='name,memory.total,memory.used,memory.free,utilization.gpu,power.draw,temperature.gpu,clocks.sm'
    values=subprocess.check_output(['nvidia-smi','--id='+str(gpu),'--query-gpu='+fields,'--format=csv,noheader,nounits'],text=True).strip().split(',')
    name,*data=values
    total,used,free,util,power,temp,sm=[float(t) for t in data]
    return dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),gpu=gpu,model=name.strip(),total_mib=total,used_mib=used,
                free_mib=free,utilization_pct=util,power_w=power,temperature_c=temp,sm_mhz=sm)
def timed(gpu,label,argv,req):
    t0=time.monotonic()
    log=BASE/'hardware.csv';env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),CP_PROTOCOL='2')
    env.pop('CP_LIMIT',None)
    while True:
        if counters(gpu)['free_mib']>=req and shutil.disk_usage(ROOT).free>11*2**30:break
        time.sleep(30)
    print('starting',label,'device',gpu,'elapsed',round(time.monotonic()-t0,2),flush=True)
    t0=time.monotonic()
    with log.open('a',newline='') as f:
        writer=None
        def sample(phase):
            nonlocal writer
            v=counters(gpu)
            v.update(block=label,phase=phase,elapsed_s=round(time.monotonic()-t0,3))
            if writer is None:
                writer=csv.DictWriter(f,fieldnames=list(v))
                if f.tell()==0:writer.writeheader()
            writer.writerow(v);f.flush()
        sample('start')
        p=subprocess.Popen([sys.executable,'-u',*map(str,argv)],env=env)
        while True:
            try:
                status=p.wait(timeout=8)
                break
            except subprocess.TimeoutExpired:sample('running')
        sample('done' if status==0 else 'error')
        if status:raise RuntimeError(f'Check {label}: exit status {status}')
    print('done',label,'elapsed',round(time.monotonic()-t0,1),flush=True)
def run(gpu,stages):
    BASE.mkdir(exist_ok=True,parents=True)
    for st in stages:
        if st in ['timings','profile']:
            if st=='profile':
                trial=BASE/'3407'
                if (trial/'graph.json').exists() and not (trial/'segformer.json').exists():
                    timed(gpu,'refresh_graph_3407',['code/profile_models.py',3407,'graph','policy','direct_gain','--repeat'],8500)
            timed(gpu,st,['code/schedule.py',gpu,st],12500 if st=='profile' else 8500)
        if st in ['methods','variants']:
            for s in SEEDS:
                if st=='methods':timed(gpu,'algorithms_'+str(s),['code/benchmark.py',s],13400)
                else:timed(gpu,'variants_'+str(s),['code/variant_benchmark.py',s],8300)
    print('hardware tests completed',stages,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('gpu',type=int);p.add_argument('parts',nargs='*')
    p.add_argument('--check',action='store_true')
    a=p.parse_args()
    assert all(k in STAGES for k in a.parts)
    if a.check:print(counters(a.gpu))
    else:run(a.gpu,a.parts or STAGES)
