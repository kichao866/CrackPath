"""Exact SRVGGNetCompact / SwinIR-S weights and deterministic 4x observations."""
from common import *
from concurrent.futures import ThreadPoolExecutor
import cv2, torch, argparse, importlib.util, ast
cv2.setNumThreads(0)
def class_from_official(path,cls):
    # Load only the standalone class; skip optional framework decorators and examples.
    tree=ast.parse(Path(path).read_text().split('#### vvvvv Example')[0])
    node=next(x for x in tree.body if isinstance(x,ast.ClassDef) and x.name==cls)
    node.decorator_list=[]
    env={'torch':torch,'nn':torch.nn,'F':torch.nn.functional}
    exec(compile(ast.Module([node],type_ignores=[]),str(path),'exec'),env)
    return env[cls]
def restore_model(kind,device='cuda'):
    if kind=='real':
        cls=class_from_official('vendor/Real-ESRGAN/realesrgan/archs/srvgg_arch.py','SRVGGNetCompact')
        net=cls(num_in_ch=3,num_out_ch=3,num_feat=64,num_conv=32,upscale=4,act_type='prelu')
        w='weights/realesr-general-x4v3.pth'
    elif kind=='swin':
        spec=importlib.util.spec_from_file_location('swin_network','vendor/SwinIR/models/network_swinir.py')
        mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
        net=mod.SwinIR(upscale=4,in_chans=3,img_size=64,window_size=8,img_range=1.,depths=[6]*4,embed_dim=60,num_heads=[6]*4,mlp_ratio=2,upsampler='pixelshuffledirect',resi_connection='1conv')
        w='weights/SwinIR-S_x4.pth'
    else:raise ValueError(kind)
    weights=torch.load(w,weights_only=True,map_location='cpu')
    net.load_state_dict(weights['params_ema'] if 'params_ema' in weights else weights['params'],strict=True)
    net.eval().to(device)
    if kind=='real':net.to(memory_format=torch.channels_last)
    return net
@torch.inference_mode()
def restore_rgb(model,kind,x):
    """NHWC uint8. The 4x models operate at native LR, followed by scaling for the resolution sweeps."""
    x=x.permute(0,3,1,2).float()/255.
    h,w=x.shape[-2:]
    if kind=='swin':
        hpad,wpad=(h//8+1)*8-h,(w//8+1)*8-w
        x=torch.cat([x,x.flip(2)],2)[:,:,:h+hpad]
        x=torch.cat([x,x.flip(3)],3)[:,:,:,:w+wpad].contiguous()
    with torch.autocast('cuda',enabled=x.is_cuda,dtype=torch.float16):
        y=model(x)[:,:,:h*4,:w*4]
    return y.float().clamp_(0,1).mul_(255).round_().byte().permute(0,2,3,1).contiguous()
def prepared(row):
    rgb,_=read_pair(row)
    return row['id'],degrade(rgb,row['id'])
def cache(rows,kind,batch=4):
    dest=Path('cache/sr')/kind;dest.mkdir(exist_ok=True,parents=True)
    rows=[r for r in rows if not (dest/(r['id']+'.png')).exists()]
    if not rows:return
    model=restore_model(kind)
    start=time.perf_counter()
    def write(k,y):
        file=dest/(k+'.png');temp=dest/(k+'.part.png')
        assert cv2.imwrite(str(temp),cv2.cvtColor(y,cv2.COLOR_RGB2BGR),[cv2.IMWRITE_PNG_COMPRESSION,2])
        temp.replace(file)
    with ThreadPoolExecutor(4) as reads, ThreadPoolExecutor(4) as writes:
        pending=[]
        for i in range(0,len(rows),128):
            free=space(11)
            inputs=list(reads.map(prepared,rows[i:i+128]))
            for j in range(0,len(inputs),batch):
                ids,x=zip(*inputs[j:j+batch])
                x=torch.as_tensor(np.stack(x),device='cuda')
                pred=restore_rgb(model,kind,x).cpu().numpy()
                for k,y in zip(ids,pred):
                    pending.append(writes.submit(write,k,y))
                    if len(pending)>24:pending.pop(0).result()
            print(kind,i+len(inputs),len(rows),round(time.perf_counter()-start,2),round(free,2),flush=True)
        for f in pending:f.result()
    record('logs/sr_cache.jsonl',method=kind,images=len(rows),seconds=time.perf_counter()-start,peakMB=int(torch.cuda.max_memory_allocated()/1e6))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('method',choices=['real','swin'])
    p.add_argument('--split',nargs='+')
    p.add_argument('--ds',nargs='+')
    p.add_argument('--batch',type=int,default=4)
    a=p.parse_args()
    torch_setup(42)
    cache(select(a.split,a.ds),a.method,a.batch)
