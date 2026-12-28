"""Finite launch of the matched extension. GPU batches alternate arm order by seed."""
from refit_lock import *
from journal_queue import exercise
from concurrent.futures import ThreadPoolExecutor
import argparse
def run(gpu,steps,seeds,arms,modes):
    work=[(s,a) for s in seeds for a in (arms[::-1] if s==3407 else arms)]
    limits=dict(refit_cache=6250,refit_fit=3200)
    for step in steps:
        if step=='pairs':
            exercise(gpu,'refit_cache','init')
            labels()
            with ThreadPoolExecutor(max_workers=1) as cpu:
                tasks=[]
                for s,a in work:
                    if (data(s,a)/'done.json').is_file():continue
                    exercise(gpu,'refit_cache','prepare',s,a,'train',mib=limits['refit_cache'])
                    tasks.append(cpu.submit(exercise,gpu,'refit_labels',s,a))
                    for job in tasks:
                        if job.done():job.result()
                for job in tasks:job.result()
        elif step=='fit':
            fit()
            for i,(s,a) in enumerate(work):
                for k in (modes[::-1] if i%2==1 else modes):
                    if (net(s,a,k)/'done.json').is_file():continue
                    exercise(gpu,'refit_fit',s,a,k,mib=limits['refit_fit'])
        elif step=='forest':
            completion()
            for s,a in work:
                if (ready(s,a)/'done.json').is_file():continue
                exercise(gpu,'refit_forest',s,a)
        elif step=='eval':
            seal()
            with ThreadPoolExecutor(max_workers=1) as cpu:
                tasks=[]
                for s,a in work:
                    if all((indexed(s,a,f)/'complete.json').exists() for f in [False,True]):continue
                    # Cap the number of resident extra caches even if CPU replay is slower.
                    if len(tasks)>=2:tasks[-2].result()
                    for phase in ['main','extra']:
                        exercise(gpu,'refit_cache','prepare',s,a,phase,mib=limits['refit_cache'])
                    def predict(ss,aa):
                        exercise(gpu,'refit_eval',ss,aa)
                        for later in ['main','extra']:exercise(gpu,'refit_cache','remove',ss,aa,later)
                    tasks.append(cpu.submit(predict,s,a))
                for job in tasks:job.result()
        elif step=='tables':
            exercise(gpu,'refit_stats')
            exercise(gpu,'refit_verify')
        else:raise ValueError(step)
        print('refit',step,'completed',work,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('gpu',type=int,choices=[0,1]);p.add_argument('steps',nargs='+',choices=['pairs','fit','forest','eval','tables'])
    p.add_argument('--seeds',type=int,nargs='+',choices=SEEDS,default=SEEDS)
    p.add_argument('--arms',nargs='+',choices=ARMS,default=ARMS)
    p.add_argument('--modes',nargs='+',choices=MODES_REF,default=MODES_REF)
    o=p.parse_args();run(o.gpu,o.steps,o.seeds,o.arms,o.modes)
