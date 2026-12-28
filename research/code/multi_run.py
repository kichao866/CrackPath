"""Finite queue for the scale study. Check shared-GPU headroom before each independent fit."""
from common import *
import sys,argparse
def wait(gpu,minimum,disk=12):
    while True:
        ram=int(subprocess.check_output(['nvidia-smi','--id='+str(gpu),'--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())
        if ram>=minimum and shutil.disk_usage('.').free>disk*2**30:return
        time.sleep(20)
def run(gpu,script,options,minimum=6200,limit=.15):
    wait(gpu,minimum)
    v=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),CP_LIMIT=str(limit),CP_PROTOCOL='2')
    print('launch',time.strftime('%FT%TZ',time.gmtime()),gpu,script,*options,flush=True)
    subprocess.run([sys.executable,'-u','code/'+script+'.py',*options],env=v,check=True)
def train(gpu):
    run(gpu,'multi_train',['freeze','bank'])
    for seed in read_json('code/multi_plan.json')['seeds']:
        for arm in read_json('code/multi_plan.json')['arm_order']:
            if (Path('runs/multiscale')/arm/str(seed)/'done.json').is_file():continue
            run(gpu,'multi_train',[str(seed)+'/'+arm],minimum=6800,limit=.16)
    print('all scale training complete',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('gpu',type=int)
    a=p.parse_args();train(a.gpu)
