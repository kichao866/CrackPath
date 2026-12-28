"""Compute independent 512 to 128 to 512 pairs only with locked weights."""
from common import *
from confirm_data import MANIFEST,fingerprint
from paired import checkpoint,model_hash,cachekey,encode,restore_model,batch_restore,pack,directory
from concurrent.futures import ThreadPoolExecutor
import torch,sys
def target(seed):return Path('cache/confirmation')/str(seed)
def input_row(r):
    x,_=read_pair(r)
    lr=degrade(x,r['id'])
    return up(lr),lr
@torch.inference_mode()
def build(seed):
    from support_apply import seal
    stamp=seal()
    torch_setup(seed,.21)
    root=target(seed)
    root.mkdir(parents=True,exist_ok=True)
    rows=read_json(MANIFEST)
    meta=read_json(directory('segformer',seed)/'meta.json')
    assert meta['checkpoint']==model_hash('segformer',seed)
    meta.update(confirmation=fingerprint(MANIFEST),seal=stamp)
    if (root/'meta.json').is_file():assert read_json(root/'meta.json')==meta
    write_json(root/'meta.json',meta)
    if all((root/cachekey(r)).is_file() for r in rows):return
    net,blob=checkpoint('segformer',seed)
    assert blob['thr']==meta['thr']
    sr=restore_model('real')
    t=time.monotonic()
    with ThreadPoolExecutor(3) as readers,ThreadPoolExecutor(2) as writers:
        pending=[]
        for i in range(0,len(rows),128):
            chunk=rows[i:i+128];space(10.5)
            jobs=iter(readers.map(input_row,chunk))
            for k in range(0,len(chunk),8):
                group=chunk[k:k+8]
                inp,lr=zip(*(next(jobs) for r in group))
                if all((root/cachekey(r)).is_file() for r in group):continue
                bi=torch.as_tensor(np.stack(inp),device='cuda')
                restored=batch_restore(sr,'real',torch.as_tensor(np.stack(lr),device='cuda'))
                a,f=encode(net,bi);b,g=encode(net,restored)
                a,b,f,g=[v.cpu().numpy() for v in (a,b,f,g)]
                for j,r in enumerate(group):
                    pending.append(writers.submit(pack,root/cachekey(r),a[j],b[j],f[j],g[j]))
                    if len(pending)>16:pending.pop(0).result()
            print('pairs',seed,i+len(chunk),len(rows),round(time.monotonic()-t,2),flush=True)
        for task in pending:task.result()
    assert all((root/cachekey(r)).is_file() for r in rows)
if __name__=='__main__':
    for s in sys.argv[1:]:build(int(s))
