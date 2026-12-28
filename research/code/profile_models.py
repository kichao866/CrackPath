"""Cost accounting for one 512x512 output. GPU scopes exclude file I/O and annotation processing."""
from common import *
from protocol import search_file
import torch,cv2,sys,gc,argparse
from networks import MODELS,Segment,checkpoint
from restore import restore_model,restore_rgb
from torch.utils.flop_counter import FlopCounterMode
from operations import MAX_N,MAX_E,MAX_SETS
from policy import choose,to_inputs
from learn import create,load_heads,BudgetNet
import fusion
def summary(times):
    a=np.array(times)
    return dict(mean_ms=float(a.mean()),median_ms=float(np.median(a)),p90_ms=float(np.quantile(a,.9)),p95_ms=float(np.quantile(a,.95)),fps=float(1000/a.mean()))
def parameters(m):
    return dict(parameters=sum(v.numel() for v in m.parameters()),trainable=sum(v.numel() for v in m.parameters() if v.requires_grad))
@torch.inference_mode()
def profile(name,seed,rows,reps=60,warmup=12):
    if name in MODELS or name=='direct_lr':
        kind='segformer' if name=='direct_lr' else name
        net,blob=checkpoint(kind,seed)
        if kind!='geo':net.to(memory_format=torch.channels_last)
        x=torch.as_tensor(np.stack([degrade(read_pair(r)[0],r['id']) for r in rows]),device='cuda')
        if name!='direct_lr':
            x=torch.as_tensor(np.stack([up(xr) for xr in x.cpu().numpy()]),device='cuda')
        x=input_tensor(x)
        def call(i):
            with torch.autocast('cuda',dtype=torch.bfloat16):
                z=net(x[i:i+1])
                if name=='direct_lr':z=torch.nn.functional.interpolate(z,size=(512,512),mode='bilinear',align_corners=False)
                return z.sigmoid()
    elif name in ['real','swin']:
        net=restore_model(name);x=torch.as_tensor(np.stack([degrade(read_pair(r)[0],r['id']) for r in rows]),device='cuda')
        def call(i):return restore_rgb(net,name,x[i:i+1])
    elif name=='learned_fusion':
        net,thr=fusion.load(seed,'cuda')
        x=torch.randint(0,256,(len(rows),2,512,512),dtype=torch.uint8,device='cuda')
        def call(i):
            with torch.autocast('cuda',dtype=torch.bfloat16):return net(x[i:i+1])
    elif name in ('graph','policy','matched','direct_gain'):
        from learn import load_data,load_direct
        d=load_data(seed,'val','cpu')
        ix=(d['n']==MAX_N).nonzero().flatten()
        assert len(ix)>=len(rows)
        d={k:v[ix[:len(rows)]].cuda() for k,v in d.items()}
        h,b=load_heads(seed,'matched' if name=='matched' else 'full',device='cuda')
        if name in ('graph','matched'):
            net=h;params=read_json(search_file())
            def call(i):return choose(net,{k:v[i:i+1] for k,v in d.items()},params)
        else:
            net=b if name=='policy' else load_direct(seed,device='cuda')
            def call(i):return net(d['pre'][i:i+1],d['raw'][i:i+1])
    else:raise ValueError(name)
    with FlopCounterMode(display=False) as fc:call(0)
    flops=int(fc.get_total_flops())
    breakdown={str(k):int(v) for k,v in fc.get_flop_counts()['Global'].items()}
    for i in range(warmup):call(i%len(rows))
    torch.cuda.synchronize()
    initial=torch.cuda.memory_allocated();torch.cuda.reset_peak_memory_stats()
    host=[];gpu=[]
    s=torch.cuda.Event(enable_timing=True);e=torch.cuda.Event(enable_timing=True)
    for i in range(reps):
        t=time.perf_counter();s.record();call(i%len(rows));e.record();e.synchronize()
        host.append((time.perf_counter()-t)*1000);gpu.append(s.elapsed_time(e))
    peak=torch.cuda.max_memory_allocated()
    model_bytes=sum(v.numel()*v.element_size() for v in list(net.parameters())+list(net.buffers()))
    return dict(name=name,seed=seed,flops=flops,breakdown=breakdown,batch=1,warmup=warmup,**parameters(net),
                model_mib=model_bytes/2**20,active_estimate_mib=(model_bytes+peak-initial)/2**20,
                peak_allocated_mib=peak/2**20,working_mib=(peak-initial)/2**20,
                **summary(host),timings_ms=host,cuda_ms=gpu)
def run(a):
    torch_setup(a.seed,.52)
    samples=select('val')[::12][:24]
    out=Path('results/efficiency')/str(a.seed);out.mkdir(exist_ok=True,parents=True)
    for m in a.methods:
        f=out/(m+'.json')
        if f.exists() and not a.repeat:continue
        stats=profile(m,a.seed,samples)
        write_json(f,stats)
        print(m,stats['flops'],stats['median_ms'],stats['peak_allocated_mib'],flush=True)
        gc.collect();torch.cuda.empty_cache()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('seed',type=int)
    p.add_argument('methods',nargs='+');p.add_argument('--repeat',action='store_true')
    run(p.parse_args())
