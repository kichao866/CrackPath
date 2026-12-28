"""Replay preserved validation outputs before committing to an external evaluation."""
from common import *
import argparse,sys
def run(gpu,trial):
    def launch(name,*args,accelerate=False):
        if accelerate:
            while True:
                free=int(subprocess.check_output(['nvidia-smi','-i',str(gpu),'--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True))
                if free>=7500 and shutil.disk_usage(ROOT).free>12*2**30:break
                time.sleep(25)
        print(time.strftime('%FT%TZ',time.gmtime()),name,*args,round(space(10.5),2),flush=True)
        env=dict(os.environ,CP_PROTOCOL='2',CUDA_VISIBLE_DEVICES=str(gpu) if accelerate else '',CP_LIMIT='.19')
        subprocess.run([sys.executable,'-u',f'code/{name}.py',*map(str,args)],env=env,check=True)
    launch('dam_eval','pairs',3407,'--trial',accelerate=True)
    launch('dam_eval','eval',3407,'--trial')
    launch('dam_stats','--trial')
    if trial:return
    launch('dam_eval','seal')
    for seed in read_json('code/dam_plan.json')['seeds']:
        launch('dam_eval','pairs',seed,accelerate=True)
        launch('dam_eval','eval',seed)
    launch('dam_stats')
    print('dam complete',flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--gpu',type=int,default=0)
    a.add_argument('--trial',action='store_true')
    args=a.parse_args()
    run(args.gpu,args.trial)
