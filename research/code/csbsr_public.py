"""Public CSBSR/CrackFormer transfer. Strict stock weights. No training.
Release commit, paired files, SHA-256 and model selection caveats: csbsr_plan.json.
Only the five class definitions on the published inference path are needed.
"""
from common import *
from journal_lock import sha,bind
from capture_lock import plan,INDEX,seal
import ast,sys,importlib.util
from types import SimpleNamespace
from unittest.mock import patch
from concurrent.futures import ThreadPoolExecutor,ProcessPoolExecutor

import torch, torchvision, cv2
from torch import nn
from raw import Output,evaluate_rows,histogram
from predictions import Writer
cv2.setNumThreads(0)
UP=Path('vendor/CSBSR')
PLAN=read_json('code/csbsr_plan.json')
AUD=Path('results/audit/csbsr')
RAW=Path('results/acquisition/csbsr/0')
METHODS=PLAN['methods']
def files():
    for k,value in PLAN['files'].items():
        assert sha(UP/k)==value,k
    return [UP/k for k in PLAN['files']]
def lock(create=False):
    inputs=files()+[INDEX,'code/csbsr_plan.json','code/csbsr_public.py','code/csbsr_stats.py',
        'code/csbsr_verify.py','code/common.py','code/metrics.py','code/paths.cpp','code/raw.py','code/predictions.py',
        'data/index/manifest.json','results/audit/capture_design.json',AUD/'source.json']
    return bind(AUD/'seal.json',inputs,'Public CSBSR transfer and input domain sensitivity',create)
def module(rel):
    name=Path(rel).stem
    spec=importlib.util.spec_from_file_location('peer_'+name,UP/rel)
    m=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m
def network():
    files()
    cfg=module('model/config/defaults.py')._C.clone()
    cfg.merge_from_file(str(UP/'weights/config.yaml'))
    assert (cfg.MODEL.SR,cfg.MODEL.DETECTOR_TYPE,cfg.MODEL.NUM_STAGES,cfg.MODEL.SCALE_FACTOR)==('KBPN','CrackFormer',4,4)
    assert cfg.INPUT.IMAGE_SIZE==[224,224] and cfg.SOLVER.NORM_SR_OUTPUT=='instance'
    assert (cfg.BLUR.KERNEL_SIZE,cfg.BLUR.KERNEL_SIZE_OUTPUT,cfg.SOLVER.TASK_LOSS_WEIGHT)==(7,21,0.9)
    # JointModel would import every alternative and its training extensions.
    # Isolate just the original, unmodified definitions and their direct dependencies.
    cfg.MODEL.SR_SCRATCH=True
    kb=module('model/modeling/kbpn.py')
    cf=module('model/modeling/crackformer.py')
    path=UP/'model/modeling/build_model.py'
    mod=ast.parse(path.read_text(),filename=str(path))
    wanted=['MetaSRModel','MetaSSModel','JointModel']
    mod.body=[x for x in mod.body if isinstance(x,ast.ClassDef) and x.name in wanted]
    assert [x.name for x in mod.body]==wanted
    env=dict(__name__='csbsr_release',nn=nn,torch=torch,KBPN=kb.KBPN,CrackFormer=cf.CrackFormer)
    exec(compile(mod,str(path),'exec'),env)
    # The official constructor asks for ImageNet VGG-16 even though the entire
    # stem is overwritten. Build precisely its feature layers without any network access.
    def features(pretrained):
        assert pretrained is True
        from torchvision.models.vgg import make_layers,cfgs
        return SimpleNamespace(features=make_layers(cfgs['D']))
    with patch.object(torchvision.models,'vgg16',features):
        net=env['JointModel'](cfg)
    a=torch.load(UP/'weights/latest.pth',weights_only=True,map_location='cpu')
    weights={k.removeprefix('module.'):v for k,v in a.items()}
    before=net.state_dict()
    assert len(weights)==len(a) and set(weights)==set(before),(list(set(before)-set(weights))[:3],list(set(weights)-set(before))[:3])
    assert all(before[k].shape==v.shape and before[k].dtype==v.dtype and torch.isfinite(v).all() for k,v in weights.items())
    net.load_state_dict(weights,strict=True)
    assert all(torch.equal(v,weights[k]) for k,v in net.state_dict().items())
    counts=dict(tensors=len(weights),parameters=sum(p.numel() for p in net.parameters()),
        kbpn=sum(p.numel() for p in net.sr_model.parameters()),head=sum(p.numel() for p in net.segmentation_model.parameters()))
    assert counts['parameters']==counts['kbpn']+counts['head']
    print('verified',counts,flush=True)
    return net.eval().requires_grad_(False),counts
def tensor(x):
    return torch.as_tensor(x,device='cuda').permute(0,3,1,2).contiguous().float()/255.
def transposed():
    # Use the native PyTorch CUDA implementation for transposed convolutions.
    # On a shared 3090 some cuDNN transpose kernels use atomic accumulation.
    # No parameter, stride, nonlinearity, input or padding value is changed.
    stock=nn.ConvTranspose2d.forward
    def native(this,*args,**kw):
        with torch.backends.cudnn.flags(enabled=False,benchmark=False,deterministic=True,allow_tf32=False):
            return stock(this,*args,**kw)
    return patch.object(nn.ConvTranspose2d,'forward',native)
def score(net,x,check=False):
    rgb,seg,kernel=net(x,None)
    assert seg.shape==(len(x),1,x.size(-2)*4,x.size(-1)*4)
    assert kernel.shape==(len(x),1,21,21)
    if check:
        y,q=net.sr_model(x,-1,None)
        y=y.clamp(0.,1.)
        p=net.segmentation_model(nn.functional.instance_norm(y))[0]
        torch.testing.assert_close(rgb,y,atol=0,rtol=0)
        torch.testing.assert_close(seg,p,atol=0,rtol=0)
    return seg[:,0]
def both(net,x,patches,check=False):
    # Preserve the 128-pixel crop. A separate sensitivity mimics the 56-pixel
    # inference support implied by the released 224-pixel training config.
    assert x.shape==(1,3,128,128)
    v=score(net,x,check)
    u=nn.functional.pad(x,(0,40,0,40),mode='reflect')[0]
    crops,shape=patches.SplitPatch(1,3,56,56)(u)
    assert tuple(crops.shape)==(9,3,56,56)
    z=torch.cat([score(net,a,check) for a in crops.split(3)],0)
    shape[[5,6]]*=4
    shape[4]=1
    assembled=patches.JointPatch()(z.unsqueeze(1),shape)
    if check:
        torch.testing.assert_close(assembled[0,0],z.view(3,3,224,224).permute(0,2,1,3).reshape(672,672),atol=0,rtol=0)
    return torch.cat([v,assembled[:,0,:512,:512]],0)
def observation(r):
    # Exactly the acquisition protocol, computed without consulting the mask.
    b=cv2.imread(r['img'],cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
    if b.shape[:2]!=(512,512):
        b=cv2.resize(b,(512,512),interpolation=cv2.INTER_AREA if min(b.shape[:2])>=512 else cv2.INTER_CUBIC)
    return degrade(cv2.cvtColor(b,cv2.COLOR_BGR2RGB),r['id'])
def evaluate(task):
    r,q,half,thresholds=task
    x,y=read_pair(r)
    assert np.array_equal(degrade(x,r['id']),observation(r))
    d={};probs={};cuts={}
    for j,name in enumerate(METHODS):
        if j%2:
            d[name]=(q[j//2]>=thresholds[j//2]).astype('uint8')
            probs[name]=q[j//2];cuts[name]=thresholds[j//2]
        else:d[name]=half[j//2].astype('uint8')
    return evaluate_rows(r,x,y,d,METHODS[0],probs=probs,thresholds=cuts)
def choose(hist):
    neg,pos=hist
    tp=pos[::-1].cumsum()[::-1];fp=neg[::-1].cumsum()[::-1]
    score=tp/np.maximum(1,pos.sum()+fp)
    t=int(np.argmax(score[13:244]))+13
    return dict(threshold=t,tp=int(tp[t]),fp=int(fp[t]),fn=int(pos.sum()-tp[t]),val_micro=float(score[t]))
@torch.inference_mode()
def run(which):
    trial=which=='trial'
    cal=which=='source'
    assert which in ['trial','source','test']
    if not trial:plan()
    if which=='test':
        seal();stamp=lock()
        if (RAW/'complete.json').exists():
            assert read_json(RAW/'complete.json')['seal']==stamp
            return
    else:stamp='trial' if trial else 'source'
    folder=Path('tmp/peer_native') if trial else AUD if cal else RAW
    if cal:assert not (folder/'seal.json').exists()
    rows=select('val',DOMAINS) if which!='test' else read_json(INDEX)
    if trial:rows=rows[:6]
    assert len(rows)==(6 if trial else 408 if cal else 852)
    folder.mkdir(exist_ok=True,parents=True)
    torch_setup(42,.25)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.deterministic=False  # native deconvolution below, unchanged FP32 forward kernels
    torch.backends.cuda.matmul.allow_tf32=False
    net,counts=network();net=net.cuda()
    patches=module('model/data/samplers/patch_sampler.py')
    hist=np.zeros((2,2,256),np.int64)
    seen=hashlib.sha256()
    ticker=time.monotonic()
    timings=[]
    direct_ties=np.zeros(2,np.int64)
    cuts=[128,128] if trial or cal else [r['threshold'] for r in read_json(AUD/'source.json')['fitted']]
    from contextlib import ExitStack
    with ExitStack() as stack:
        stack.enter_context(transposed())
        probe=hashlib.sha256()
        if which=='test':
            replay=hashlib.sha256()
            for earlier in select('val',DOMAINS)[:6]:
                a=both(net,tensor(observation(earlier)[None]),patches).cpu().numpy()
                replay.update(a.tobytes())
            assert replay.hexdigest()==read_json(AUD/'source.json')['probe']
        reads=stack.enter_context(ThreadPoolExecutor(3))
        if not cal:
            out=stack.enter_context(Output(folder))
            out.masks=Writer(folder,out.stack)
            pool=stack.enter_context(ProcessPoolExecutor(4))
        pending=[]
        for i,(r,lr) in enumerate(zip(rows,reads.map(observation,rows),strict=True)):
            if i%64==0:print(which,i,len(rows),'elapsed',round(time.monotonic()-ticker,2),'GiB',round(space(10.5),2),flush=True)
            seen.update(r['id'].encode()+b'\0'+lr.tobytes())
            t=time.monotonic()
            prob=both(net,tensor(lr[None]),patches,check=trial or (cal and i==0)).cpu().numpy()
            if i<6:
                probe.update(prob.tobytes())
                if trial:np.testing.assert_array_equal(prob,both(net,tensor(lr[None]),patches).cpu().numpy())
            timings.append(time.monotonic()-t)
            assert prob.shape==(2,512,512) and np.isfinite(prob).all() and prob.min()>=0 and prob.max()<=1
            quant=np.rint(prob*255).astype('uint8')
            direct_ties+=(prob==.5).sum((1,2))
            if cal:
                x,y=read_pair(r)
                assert np.array_equal(lr,degrade(x,r['id']))
                for j in range(2):hist[j]+=histogram(quant[j],y)
            else:
                pending.append(pool.submit(evaluate,(r,quant,prob>.5,cuts)))
                if len(pending)>14:out.write(pending.pop(0).result())
            if i==0:print('trial image peak',round(torch.cuda.max_memory_allocated()/2**20,1),flush=True)
        info=dict(**counts,seal=stamp,rgb_sha256=seen.hexdigest(),exact_probability_ties=direct_ties.tolist(),
            probe=probe.hexdigest() if which!='test' else replay.hexdigest(),runner=sha(__file__),
            arithmetic='FP32, TF32 off, PyTorch native CUDA for transposed convolution',
            inputs=len(rows),model='CSBSR_CrackFormer_beta09',source_cut=cuts if not cal else None,
            estimated_input_seconds_both_views=float(np.mean(timings[2:])),gpu_peak=int(torch.cuda.max_memory_allocated()),
            torch=str(torch.__version__),device=torch.cuda.get_device_name(),trial=trial)
        if cal:
            trial_info=read_json('tmp/peer_native/complete.json')
            assert trial_info['probe']==info['probe'] and trial_info['runner']==info['runner']
            info.update(fitted=[choose(h) for h in hist],histograms=hist.tolist(),
                repeated={'observations':6,'composed_direct_and_repeated_exact':True,'threshold_pixels':6*2*512**2})
            print(info['fitted'],flush=True)
            write_json(folder/'source.json',info)
        else:
            for h in pending:out.write(h.result())
            assert out.count==len(rows) and out.nrows==4*len(rows)
            out.finish(dict(**info,methods=METHODS,transition_reference=METHODS[0]))
    print('done',which,len(rows),'MiB',round(info['gpu_peak']/2**20,1),'both_s',info['estimated_input_seconds_both_views'],flush=True)
if __name__=='__main__':
    if sys.argv[1]=='check':network()
    elif sys.argv[1]=='lock':print(lock(True))
    else:run(sys.argv[1])
