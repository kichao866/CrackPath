"""Choose the native 128x128 direct inference operating point from source validation only."""
from common import *
from paired import checkpoint,model_hash
import torch,sys
from concurrent.futures import ThreadPoolExecutor
def read(row):
    x,y=read_pair(row);return degrade(x,row['id']),y
@torch.inference_mode()
def one(seed):
    torch_setup(seed,.20)
    net,blob=checkpoint('segformer',seed)
    rows=select('val')
    hist=np.zeros((2,256),dtype=np.int64)
    from raw import histogram
    with ThreadPoolExecutor(4) as pool:
        it=pool.map(read,rows)
        for i in range(0,len(rows),8):
            x,gt=zip(*(next(it) for _ in rows[i:i+8]))
            with torch.autocast('cuda',dtype=torch.bfloat16):
                z=net(input_tensor(torch.as_tensor(np.stack(x),device='cuda')))
                z=torch.nn.functional.interpolate(z,(512,512),mode='bilinear',align_corners=False)
            p=(z[:,0].sigmoid()*255).round().byte().cpu().numpy()
            for a,b in zip(p,gt):hist+=histogram(a,b)
    fp,tp=hist[:,::-1].cumsum(1)[:,::-1]
    iou=tp/(hist[1].sum()+fp)
    t=int(iou[13:244].argmax()+13)
    out=Path('runs/direct_lr')/str(seed)
    meta=dict(seed=seed,checkpoint=model_hash('segformer',seed),val_images=len(rows),old_thr=blob['thr'],thr=t,
              val_iou=float(iou[t]),old_iou=float(iou[blob['thr']]),mode='source_val_128_bilinear_logits')
    print(meta,flush=True);write_json(out/'calibration.json',meta);write_json(out/'done.json',dict(ok=True))
if __name__=='__main__':
    for s in SEEDS:one(s)
