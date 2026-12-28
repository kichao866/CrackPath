"""Finite staged training and evaluation. A single lane, a disk reserve and no changes to other processes."""
from common import *
import sys
def launch(gpu,script,*options,cuda=False):
    if cuda:
        while True:
            m=int(subprocess.check_output(['nvidia-smi','--id='+str(gpu),'--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True))
            if m>=7800 and shutil.disk_usage(ROOT).free>12*2**30:break
            time.sleep(24)
    print(time.strftime('%FT%TZ',time.gmtime()),gpu,script,*options,round(space(10.7),2),flush=True)
    env=dict(os.environ,CP_PROTOCOL='2',CP_LIMIT='.175',CUDA_VISIBLE_DEVICES=str(gpu) if cuda else '')
    subprocess.run([sys.executable,'-u','code/'+script+'.py',*map(str,options)],env=env,check=True)
def run(gpu,parts):
    def job(*args,**k):launch(gpu,*args,**k)
    seeds=read_json('code/complement_plan.json')['seeds']
    if 'train' in parts:
        job('complement_train','unit')
        job('complement_train','lock')
        job('complement_train','queue',gpu)
    if 'screen' in parts:
        job('complement_pairs','lock')
        for s in seeds:
            if Path(f'results/complement_screen/{s}/complete.json').exists():continue
            job('complement_pairs','screen',s,cuda=True)
            job('complement_eval','screen',s)
        job('complement_pick')
    if 'refit' in parts:
        arm=read_json('runs/complement/choice.json')['choice']
        for s in seeds:
            f=Path('runs/complement/graphs')/arm/str(s)
            if (f/'done.json').exists():continue
            job('complement_pairs','fit',s,cuda=True)
            job('complement_pairs','labels',s)
            job('complement_pairs','train',s,cuda=True)
        job('complement_pairs','seal')
    for mode in ['dev','test','confirm']:
        if mode not in parts:continue
        job('complement_pairs','seal')
        for s in seeds:
            if Path(f'results/complement_{mode}/{s}/complete.json').exists():continue
            if mode!='dev':job('complement_pairs',mode,s,cuda=True)
            job('complement_eval',mode,s)
        job('complement_stats',mode)
    print('complement complete',parts,flush=True)
if __name__=='__main__':
    gpu=int(sys.argv[1])
    modes=['train','screen','refit','dev','test','confirm']
    chosen=sys.argv[2:] or modes
    assert all(k in modes for k in chosen)
    run(gpu,chosen)
