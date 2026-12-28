"""Six finite engineering checks. Run only after the source protocol has been frozen."""
from common import *
from schedule import launch,Job,avail
from budgets import main_folder
import argparse
def run():
    p=argparse.ArgumentParser()
    p.add_argument('gpu',type=int)
    p.add_argument('--batch',type=int,nargs='+',choices=[4,8],default=[4,8])
    p.add_argument('--seeds',type=int,nargs='+',choices=SEEDS,default=[3407,42,2026])
    p.add_argument('--after-main',action='store_true')
    a=p.parse_args()
    assert (Path('runs/crackpath2/release.json')).exists()
    for bs in a.batch:
        for s in a.seeds:
            dest=Path(f'results/online/{bs}/{s}/complete.json')
            job=Job(f'online_bs{bs}_{s}',[dest],[],['online_eval.py',s,bs],7600)
            while not job.done():
                if a.after_main and not (main_folder(s)/'complete.json').exists():time.sleep(30);continue
                if avail(a.gpu)>job.memory and shutil.disk_usage('.').free>13*2**30 and not Path('tmp/pause_online').exists():
                    if launch(job,a.gpu):break
                time.sleep(20)
    print('online complete',a.batch,a.seeds,flush=True)
if __name__=='__main__':run()
