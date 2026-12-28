"""Create per-seed Δ masks only after weights and thresholds are frozen. Per-tile cost uses real CUDA events."""
from common import *
from paired import *
import subprocess
def record_cost(net,rows,seed,folder):
    sr=restore_model('real')
    random.Random(seed).shuffle(rows)
    times={}
    with torch.inference_mode(),ThreadPoolExecutor(4) as pool:
        def one(row):
            rgb,_=read_pair(row)
            return row['id'],degrade(rgb,row['id'])
        def operation(lr):
            x=restore_rgb(sr,'real',lr)
            return encode(net,x)
        start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
        for i,(ident,x) in enumerate(pool.map(one,rows)):
            t=torch.as_tensor(x[None],device='cuda')
            if not i:
                for _ in range(12):operation(t)
                torch.cuda.synchronize()
            start.record()
            operation(t)
            end.record()
            end.synchronize()
            times[ident]=start.elapsed_time(end)
        write_json(folder/'cost_ms.json',times)
        print('cost ms',np.quantile(list(times.values()),[.1,.5,.9]),flush=True)
def main(seed):
    torch_setup(seed,.22)
    net,blob=checkpoint('segformer',seed)
    rows=select(['train','val','dev'])
    folder=build('segformer',seed,rows,net=net,blob=blob)
    if not (folder/'cost_ms.json').exists():record_cost(net,rows.copy(),seed,folder)
    print('paired ready',folder,flush=True)
if __name__=='__main__':main(int(sys.argv[1]))
