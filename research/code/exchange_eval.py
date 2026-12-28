"""Apply the independent label-free policy to fixed pairs. Tests never tune a score."""
from common import *
from exchange import evaluate,deploy
from exchange_test import components,preservation
from exchange_lock import seal,later,ORIGINAL,EXTRA,MAIN,NAMES,sha,design
from capture_lock import INDEX
from operations import apply
from paired import directory,cachekey,unpack
from learn import load_heads
from protocol import PROTOCOL
from raw import Output,evaluate_rows
from predictions import Writer,Reader
import tempfile,sys,torch,cv2,gzip,csv
from concurrent.futures import ProcessPoolExecutor,ThreadPoolExecutor
cv2.setNumThreads(0)
def prepare(seed,path,trial):
    import capture_eval as camera
    torch_setup(seed,.16)
    entries=camera.rows(trial)
    with ThreadPoolExecutor(4) as pool:
        trio=[np.stack(a) for a in zip(*pool.map(camera.source,entries))]
    _,cut=camera.base(path,seed,trio)
    assert cut['bicubic']==read_json(directory('segformer',seed)/'meta.json')['thr']
    write_json(path/'prepared.json',dict(seed=seed,ids=[r['id'] for r in entries]))
def init(seed,folder,external,trial):
    global S,FOLDER,EXTERNAL_RUN,TEST,CUT,NET,OPTIONS,REFERENCE
    torch.set_num_threads(1);cv2.setNumThreads(0)
    S=seed;FOLDER=folder;EXTERNAL_RUN=external;TEST=trial
    CUT=read_json(directory('segformer',seed)/'meta.json')['thr']
    NET=load_heads(seed,replay=False)[0]
    OPTIONS=read_json('runs/crackpath2/release.json')['search']
    REFERENCE=Reader((Path('results/acquisition') if external and not trial else MAIN)/str(seed))
def one(item):
    i,row=item
    x,y=read_pair(row)
    path=FOLDER/(str(i)+'.zst' if EXTERNAL_RUN else cachekey(row))
    args=(*unpack(path),degrade(x,row['id']),CUT)
    masks,detail,regions=evaluate(NET,OPTIONS,*args)
    assert list(masks)==NAMES
    if TEST or i%125==0:
        actual,rec=deploy(NET,*args)
        assert rec['bits']==detail['bits_exchange'] and np.array_equal(actual,masks['exchange'])
        detail['replay']=1
    else:detail['replay']=0
    a=masks['bicubic'];original=components(a)
    for m in ['bicubic','real','union','crackpath']:
        assert np.array_equal(masks[m],REFERENCE.read(row['id'],m)),(m,row['id'])
    # Raster check is independent of the contracted graph. It does not alter selection.
    seen={0:True}
    for m in NAMES[3:]:
        key=detail['bits_'+m]
        if key not in seen:seen[key]=preservation(original,components(masks[m]))
        assert int(seen[key])==detail[m+'_relation']
        if m not in ('no_partition','crackpath'):assert seen[key]
        assert int(masks[m].sum())-int(a.sum())==detail[m+'_D']//1000
    detail['relation_checks']=len(seen)
    rec=dict(id=row['id'],ds=row['ds'],group=row['group'],**detail)
    return evaluate_rows(row,x,y,masks,'bicubic',meta=rec)
def run(seed,external,trial,workers):
    assert seed in SEEDS and PROTOCOL==2
    stamp='trial' if trial else (later() if external else seal())
    rows=select('val',DOMAINS)[:8] if trial else read_json(INDEX) if external else select(['val','dev','test','external'])
    dest=(Path('tmp/exchange')/str(int(external)) if trial else (EXTRA if external else ORIGINAL))/str(seed)
    if not trial and (dest/'complete.json').exists():
        assert read_json(dest/'complete.json')['seal']==stamp
        return
    space(11)
    ref=(Path('results/acquisition') if external and not trial else MAIN)/str(seed)
    assert (ref/'complete.json').exists(),ref
    root=Path('/dev/shm')
    if not root.is_dir() or shutil.disk_usage(root).free<8*2**30:root=Path('tmp')
    with tempfile.TemporaryDirectory(prefix='CrackPath_exchange_',dir=root) as scratch:
        start=time.monotonic()
        if external:
            folder=Path(scratch)
            subprocess.run([sys.executable,'-u',__file__,'prepare',str(seed),scratch,str(int(trial))],check=True)
            check=read_json(folder/'prepared.json')
            assert check['seed']==seed and check['ids']==[r['id'] for r in rows]
        else:folder=directory('segformer',seed)
        os.environ['CUDA_VISIBLE_DEVICES']=''
        with Output(dest) as out,ProcessPoolExecutor(workers,initializer=init,initargs=(seed,folder,external,trial)) as pool:
            if out.masks is None:out.masks=Writer(dest,out.stack)
            for j,v in enumerate(pool.map(one,enumerate(rows),chunksize=3)):
                out.write(v)
                if j%500==499:print('exchange',seed,j+1,len(rows),round(time.monotonic()-start,2),round(space(10.5),2),flush=True)
            assert out.count==len(rows) and out.nrows==len(rows)*len(NAMES)
            out.finish(dict(seed=seed,seal=stamp,source=sha(ref/'complete.json'),methods=NAMES,trial=trial,extra=external,seconds=time.monotonic()-start))
    print('done',seed,'additional acquisition' if external else 'original data',len(rows),flush=True)
if __name__=='__main__':
    if sys.argv[1]=='prepare':prepare(int(sys.argv[2]),Path(sys.argv[3]),bool(int(sys.argv[4])))
    else:
        mode=sys.argv[1];assert mode in ['main','extra']
        trial='--trial' in sys.argv
        for seed in ([42] if trial else SEEDS):run(seed,mode=='extra',trial,2 if trial else 5)
