"""Two independent serial lanes. Reserve memory for unrelated jobs. Re-check disk and GPU before each training."""
from common import *
import argparse,sys
def limits(gpu,kind,seed,measured=False):
    conservative={'facs':(14500,.56),'geo':(13500,.5),'unetpp':(9200,.35)}
    fallback=conservative.get(kind,(7200,.30))
    if not measured or kind not in ('geo','facs') or int(seed)!=2026:return fallback
    # This optional admission check is local to the measured RTX 3090 runs.
    # Numbers are free MiB, allocator fraction and maximum observed decimal MB.
    req,ceiling,peak={'geo':(11500,.38,5784),'facs':(13400,.48,10927)}[kind]
    card=subprocess.check_output(['nvidia-smi','--id='+str(gpu),'--query-gpu=name,memory.total','--format=csv,noheader,nounits'],text=True)
    if [t.strip() for t in card.split(',')]!=['NVIDIA GeForce RTX 3090','24576']:return fallback
    for s in (42,3407):
        root=Path('runs')/kind/str(s)
        if not (root/'done.json').is_file():return fallback
        cfg=read_json(root/'config.json')
        wanted={'device':'NVIDIA GeForce RTX 3090','torch_version':'2.8.0+cu128','batch_size':4,'input':512,'epochs':16,'smoke':False}
        if not all(cfg.get(k)==v for k,v in wanted.items()):return fallback
        rows=[json.loads(t) for t in (root/'epochs.jsonl').read_text().splitlines()]
        if [r['epoch'] for r in rows]!=list(range(1,17)) or not all(0<r['peakMB']<=peak for r in rows):return fallback
    return req,ceiling
def run_job(gpu,kind,seed,epochs,extra=(),*,measured=False):
    path=Path('runs')/(extra[extra.index('--tag')+1] if '--tag' in extra else kind)/str(seed)
    if (path/'done.json').is_file():return 0
    paths=Path('logs')/('lane'+str(gpu)+'.jsonl')
    req,limit=limits(gpu,kind,seed,measured)
    while True:
        if Path('tmp/hold'+str(gpu)).exists():return -1
        a=subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).splitlines()
        if int(a[gpu])>=req and shutil.disk_usage('.').free>11*2**30:break
        time.sleep(30)
    args=[sys.executable,'-u','code/train.py',kind,str(seed),'--epochs',str(epochs),*extra]
    record(paths,action='start',command=args,gpu=gpu,free=space(),need_mib=req,free_mib=int(a[gpu]),allocator_fraction=limit)
    log=Path('logs')/(path.parent.name+'_'+str(seed)+'.log')
    with open(log,'a') as f:
        e=os.environ.copy();e.update(CUDA_VISIBLE_DEVICES=str(gpu),CP_LIMIT=str(limit))
        result=subprocess.run(args,env=e,stdout=f,stderr=subprocess.STDOUT)
    record(paths,action='exit',code=result.returncode,log=str(log),done=(path/'done.json').is_file())
    if (path/'pause').exists():return -1
    return result.returncode
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('gpu',type=int)
    p.add_argument('queue',help='JSON file, list of [architecture,seed,epochs,extra_args?].')
    p.add_argument('--measured-limits',action='store_true',help='Use the per-kind RTX 3090 memory profile for the third seed if 32 comparable epochs are present.')
    a=p.parse_args()
    index=0
    while index<len(q:=read_json(a.queue)):
        if run_job(a.gpu,*q[index],measured=a.measured_limits)==-1:break
        index+=1
