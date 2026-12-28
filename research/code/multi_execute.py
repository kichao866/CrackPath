"""Finite data-dependent execution for the scale comparison. Commands are idempotent."""
from common import *
from multi_run import run
import argparse,sys
def waitfile(path):
    while not path.is_file():time.sleep(30)
def graphs(gpu):
    plan=read_json('code/multi_plan.json')
    for s in plan['seeds']:
        for ex,pre in [('native','native_bi'),('multi','multi_sr')]:
            root=Path('runs/multiscale/graphs')/ex/str(s)
            if (root/'done.json').is_file():continue
            waitfile(Path('runs/multiscale')/pre/str(s)/'done.json')
            if ex=='multi':waitfile(Path('runs/multiscale/multi_bi')/str(s)/'done.json')
            if not (root/'dev.npz').is_file():
                run(gpu,'multi_graph',['fit',ex,str(s)],7400,.15)
                subprocess.run([sys.executable,'-u','code/multi_graph.py','labels',ex,str(s)],check=True)
            run(gpu,'multi_graph',['train',ex,str(s)],6500,.14)
    print('all scale graphs complete',flush=True)
def evaluate(gpu,part):
    plan=read_json('code/multi_plan.json')
    if part in ('test','confirm'):
        subprocess.run([sys.executable,'-u','code/multi_eval.py','seal'],check=True)
    for s in plan['seeds']:
        for ex in ['native','multi']:
            end=Path('results/multiscale_'+part)/ex/str(s)/'complete.json'
            if end.is_file():continue
            if part!='dev':run(gpu,'multi_graph',[part,ex,str(s)],6800,.16)
            subprocess.run([sys.executable,'-u','code/multi_eval.py',part,ex,str(s)],check=True)
    subprocess.run([sys.executable,'-u','code/multi_stats.py',part],check=True)
    print('scale evaluation complete',part,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('gpu',type=int)
    p.add_argument('work',nargs='+',choices=['train','dev','test','confirm'])
    a=p.parse_args()
    for task in a.work:
        if task=='train':graphs(a.gpu)
        else:evaluate(a.gpu,task)
