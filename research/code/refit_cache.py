"""Temporary, bounded post-feature replay. The two supervised arrays are train and validation only."""
from common import *
from refit_lock import ARMS,AUD,INDEX,labels,folder,sha
from paired import directory,cachekey,unpack,pack,encode
from journal_fit import model,forward
from branch_data import transfer_lut
from networks import checkpoint
from raw import histogram
from capture_eval import source
from concurrent.futures import ThreadPoolExecutor
import torch,cv2,sys,tempfile
cv2.setNumThreads(0)
SENTINEL=Path('tmp/CrackPath_refit_store.json')
def storage(make=False):
    if not SENTINEL.exists():
        assert make
        space(12)
        shm=Path('/dev/shm')
        base=shm if shm.is_dir() and shutil.disk_usage(shm).free>16*2**30 else (ROOT/'tmp')
        p=Path(tempfile.mkdtemp(prefix='CrackPath_refit_',dir=base))
        write_json(p/'marker.json',dict(root=str(ROOT.resolve())))
        write_json(SENTINEL,dict(path=str(p),root=str(ROOT.resolve())))
    m=read_json(SENTINEL)
    p=Path(m['path']).resolve()
    assert p.is_dir() and p.name.startswith('CrackPath_refit_') and p.parent in (Path('/dev/shm'),ROOT/'tmp')
    assert m['root']==str(ROOT.resolve())==read_json(p/'marker.json')['root']
    return p
def location(s,arm,phase):return storage()/str(s)/arm/phase
def records(phase):
    if phase=='try':return [select('train')[i] for i in (0,1,2,13,100,1800,2257,2430)]+select('val')[:8]
    if phase=='train':return select('train')+select('val')
    if phase=='extra':return read_json(INDEX)
    if phase=='main':return select(['val','dev','test','external'])
    raise ValueError(phase)
def remove(s,arm,phase):
    base=storage()
    p=location(s,arm,phase)
    ok={cachekey(r) for r in records(phase)}|{'ready.json'}
    assert p.is_relative_to(base) and p.resolve()==p and set(f.name for f in p.iterdir())<=ok
    for f in p.iterdir():assert f.is_file() and not f.is_symlink()
    for f in p.iterdir():f.unlink()
    p.rmdir()
    print('Cleared temporary pairs',s,arm,phase)
def close():
    base=storage()
    for f in sorted(base.rglob('*'),key=lambda k:-len(k.parts)):
        if f.is_dir():f.rmdir()
    assert list(base.iterdir())==[base/'marker.json']
    (base/'marker.json').unlink();base.rmdir();SENTINEL.unlink()
def load_image(r):
    rgb,y=read_pair(r)
    return degrade(rgb,r['id']),y
def write(cache,r,old,q,h,lut,pre,post):
    p,f=old
    u=lut[q]
    assert np.array_equal(u>=pre,q>=post)
    pack(cache/cachekey(r),p,u,f,h)
@torch.inference_mode()
def generate(s,arm,phase):
    assert s in SEEDS and arm in ARMS
    mark='trial' if phase=='try' else labels()
    torch_setup(s,.21);torch.set_num_threads(1)
    prior=directory('segformer',s)
    pre=read_json(prior/'meta.json')['thr']
    cache=location(s,arm,phase)
    cache.mkdir(parents=True,exist_ok=True)
    info=cache/'ready.json';items=records(phase)
    if info.exists():
        blob=read_json(info)
        assert blob['lock']==mark and len(blob['ms'])==len(items)
        assert all((cache/cachekey(r)).exists() for r in items)
        return
    seg,sr,b=model(arm,s,trained=True)
    seg.eval();sr.eval()
    if phase=='extra':
        oldnet,before=checkpoint('segformer',s)
        oldnet.eval();assert before['thr']==pre
    shift=transfer_lut(pre,b['thr'])
    start=time.perf_counter()
    costs={};hist=np.zeros((2,256),dtype='int64')
    parts=[[r for r in items if r['split']=='val'],[r for r in items if r['split']!='val']]
    seen=False;pending=[]
    with ThreadPoolExecutor(4) as loads, ThreadPoolExecutor(3) as writes:
        for block in parts:
            for begin in range(0,len(block),128):
                space(11.2)
                if cache.resolve().is_relative_to(Path('/dev/shm')):assert shutil.disk_usage(cache).free>=8*2**30
                subset=block[begin:begin+128]
                read=loads.map(load_image,subset)
                for i in range(0,len(subset),8):
                    cur=subset[i:i+8]
                    lr,y=zip(*(next(read) for _ in cur))
                    if phase=='extra':
                        rgb=np.stack([up(t) for t in lr])
                        p,f=encode(oldnet,torch.as_tensor(rgb,device='cuda'))
                        old=list(zip(p.cpu().numpy(),f.cpu().numpy(),strict=True))
                    else:
                        old=[]
                        for r in cur:
                            p,_,f,_=unpack(prior/cachekey(r));old.append((p,f))
                    for j in range(0,len(cur),4):
                        ids=cur[j:j+4]
                        x=torch.as_tensor(np.stack(lr[j:j+4]),device='cuda')
                        if not seen:
                            forward(seg,sr,x,features=True)
                            torch.cuda.synchronize()
                            seen=True
                        tick=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
                        tick.record()
                        (z,h),_,_=forward(seg,sr,x,features=True)
                        q=(z[:,0].sigmoid()*255).round().byte()
                        end.record();end.synchronize()
                        ms=tick.elapsed_time(end)/len(ids);assert ms>0
                        for k,(r,prob,features) in enumerate(zip(ids,q.cpu().numpy(),h.cpu().numpy(),strict=True)):
                            assert r['id'] not in costs
                            costs[r['id']]=ms
                            if r['split']=='val':hist+=histogram(prob,y[j+k])
                            pending.append(writes.submit(write,cache,r,old[j+k],prob,features,shift,pre,b['thr']))
                            if len(pending)>24:pending.pop(0).result()
                if begin%1024==0:print('pairs',s,arm,phase,len(costs),round(time.perf_counter()-start,1),flush=True)
        for job in pending:job.result()
    if phase in ['train','main']:
        assert np.array_equal(np.load(folder(arm,s)/'hist.npz')['hist'],hist)
    meta=dict(seed=s,arm=arm,phase=phase,lock=mark,thr=pre,post=b['thr'],scale=4,mode='plain',ms=costs,
              seconds=time.perf_counter()-start,images=len(items),peak_mib=torch.cuda.max_memory_allocated()/2**20)
    assert len(costs)==len(items)
    write_json(info,meta)
    print('paired',s,arm,phase,len(costs),round(np.mean(list(costs.values())),3),'ms',flush=True)
if __name__=='__main__':
    if sys.argv[1]=='init':print(storage(True))
    elif sys.argv[1]=='finish':close()
    else:
        task,s,arm,phase=sys.argv[1:];assert task in ['prepare','remove']
        (generate if task=='prepare' else remove)(int(s),arm,phase)
