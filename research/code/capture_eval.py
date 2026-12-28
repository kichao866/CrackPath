"""Sixteen released controls/decisions and the matched SR extension at 512x512.
Trial runs use earlier source validation only. Predictors never receive reference masks.
"""
from common import *
from capture_lock import CFG,INDEX,plan,seal
from journal_lock import MAIN
from journal_fit import model as srmodel,forward
from journal_eval import pack as pack_post,unpack_post
from branch_data import transfer_lut
from networks import checkpoint
from paired import pack,unpack,encode
from raw import Output,evaluate_rows
from predictions import Writer,Reader
from learn import load_heads
from policy import choose,to_inputs
from operations import geometric,apply
from examples import inputs_from_arrays
from restore import restore_model,restore_rgb
from protocol import PROTOCOL
from concurrent.futures import ThreadPoolExecutor,ProcessPoolExecutor
import torch,cv2,tempfile,sys,fusion
cv2.setNumThreads(0)
METHODS=CFG['standard']['methods']
EXTRA=['unet','unetpp','fpn','deeplab','facs','geo','cldice','scnp','upper_hr','finetune']
def rows(trial):return select('val',DOMAINS)[:8] if trial else read_json(INDEX)
def source(r):
    # Only the RGB image is used in generating the standard inputs.
    b=cv2.imread(r['img'],cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
    if b.shape[:2]!=(512,512):
        b=cv2.resize(b,(512,512),interpolation=cv2.INTER_AREA if min(b.shape[:2])>=512 else cv2.INTER_CUBIC)
    x=cv2.cvtColor(b,cv2.COLOR_BGR2RGB)
    lr=degrade(x,r['id'])
    return x,lr,up(lr)
def minibatches(order,size):
    for a in range(0,len(order),size):yield order[a:a+size]
def tensor(x,ids):return torch.as_tensor(x[ids],device='cuda')
@torch.inference_mode()
def base(temp,s,trio):
    hr,lr,bi=trio
    seg,meta=checkpoint('segformer',s)
    sr=restore_model('real')
    fuse,thr=fusion.load(s,'cuda')
    order=list(range(len(hr)))
    rgb=np.empty_like(hr)
    fusion_masks=[]
    for ids in minibatches(order,8):
        p,f=encode(seg,tensor(bi,ids))
        restored=restore_rgb(sr,'real',tensor(lr,ids))
        rgb[ids]=restored.cpu().numpy()
        q,h=encode(seg,restored)
        with torch.autocast('cuda',dtype=torch.bfloat16):z=fuse(torch.stack((p,q),dim=1))
        fusion_masks.extend(((z[:,0].sigmoid()*255).round()>=thr).byte().cpu().numpy())
        for idx,u,v,a,b in zip(ids,p.cpu().numpy(),q.cpu().numpy(),f.cpu().numpy(),h.cpu().numpy(),strict=True):
            pack(temp/(str(idx)+'.zst'),u,v,a,b)
    np.save(temp/'learned_fusion.npy',np.packbits(np.stack(fusion_masks),axis=-1,bitorder='little'))
    return rgb,dict(bicubic=meta['thr'],learned_fusion=thr)
@torch.inference_mode()
def adaptation(temp,s,lr,arm,trial):
    seg,sr,meta=srmodel(arm,s,trained=not trial)
    for ids in minibatches(list(range(len(lr))),4):
        (z,h),_,_=forward(seg,sr,tensor(lr,ids),features=True)
        q=(z[:,0].sigmoid()*255).round().byte()
        for j,p,f in zip(ids,q.cpu().numpy(),h.cpu().numpy(),strict=True):
            pack_post(temp/(str(j)+arm+'.zst'),p,f)
    return meta['thr']
@torch.inference_mode()
def single(temp,s,x,kind):
    name='segformer' if kind in ('finetune','upper_hr') else kind
    net,b=checkpoint(name,s,run=Path('runs')/kind/str(s))
    if kind!='geo':net.to(memory_format=torch.channels_last)
    bs=2 if kind in ('facs','geo') else 8
    size=len(x)
    masks=np.empty((size,512,64),dtype='uint8')
    for ids in minibatches(list(range(size)),bs):
        with torch.autocast('cuda',dtype=torch.bfloat16):z=net(input_tensor(tensor(x,ids)))
        m=((z[:,0].sigmoid()*255).round()>=b['thr']).byte().cpu().numpy()
        masks[ids]=np.packbits(m,axis=-1,bitorder='little')
    np.save(temp/(kind+'.npy'),masks)
    return b['thr']
def stage(temp,s,trial):
    torch_setup(s,.455)
    order=rows(trial)
    t=time.monotonic()
    with ThreadPoolExecutor(4) as p:
        trio=[np.stack(a) for a in zip(*p.map(source,order))]
    hr,lr,bi=trio
    rgb,cuts=base(temp,s,trio)
    print('base and restoration',s,len(order),round(time.monotonic()-t,2),flush=True)
    for k in EXTRA:
        torch.cuda.empty_cache()
        cuts[k]=single(temp,s,hr if k=='upper_hr' else rgb if k=='finetune' else bi,k)
        print(k,s,round(time.monotonic()-t,2),'MiB',round(torch.cuda.max_memory_allocated()/2**20),flush=True)
    for a in ['fixed','joint']:
        torch.cuda.empty_cache()
        cuts[a]=adaptation(temp,s,lr,a,trial)
    write_json(temp/'cuts.json',dict(cuts=cuts,seed=s,ids=[v['id'] for v in order],seconds=time.monotonic()-t,
        peak_mib=torch.cuda.max_memory_allocated()/2**20))
def start(temp,s,trial):
    global HEAD,CUTS,FILES,SEARCH,ALIGN,DIRECTORY,ORIGINAL
    cv2.setNumThreads(0);torch.set_num_threads(1)
    HEAD=load_heads(s,replay=False)[0]
    SEARCH=read_json('runs/crackpath2/release.json')['search']
    DIRECTORY=temp
    CUTS=read_json(temp/'cuts.json')['cuts']
    ALIGN={a:transfer_lut(CUTS['bicubic'],CUTS[a]) for a in ['fixed','joint']}
    FILES={k:np.load(temp/(k+'.npy'),mmap_mode='r') for k in ['learned_fusion']+EXTRA}
    ORIGINAL=Reader(MAIN/str(s)) if trial else None
@torch.inference_mode()
def predict(i,x):
    p,q,f,h=unpack(DIRECTORY/(str(i)+'.zst'))
    thr=CUTS['bicubic']
    decisions={}
    def select_set(post,feat,names):
        graph,ops,a,b=inputs_from_arrays(p,post,f,feat,x,thr)
        batch=to_inputs([graph])
        z=HEAD.encode(**{k:batch[k] for k in ('x','edge','pair','n','e')})
        outputs={}
        for name,style in names:
            flag,estimate=choose(HEAD,batch,SEARCH,z,style)
            bits=int(flag.item())
            assert 0<=bits<(1<<len(graph['nodes']))
            outputs[name]=apply(a,ops,bits)
            decisions[name+'_bits']=bits
            decisions[name+'_nodes']=len(graph['nodes'])
            decisions[name+'_score']=float(estimate.item())
        return a,b,outputs
    a,b,plans=select_set(q,h,[('independent','independent'),('pair','pair'),('crackpath','multi')])
    masks=dict(bicubic=a,real=b,union=a|b,geometry=geometric(a,b),**plans)
    for name,data in FILES.items():masks[name]=np.unpackbits(data[i],axis=-1,bitorder='little')
    for arm in ['fixed','joint']:
        u,w=unpack_post(DIRECTORY/(str(i)+arm+'.zst'))
        old,post,out=select_set(ALIGN[arm][u],w,[('transfer_'+arm,'multi')])
        assert np.array_equal(a,old) and np.array_equal(post,u>=CUTS[arm])
        masks['sr_'+arm]=post;masks['union_'+arm]=a|post;masks.update(out)
    assert set(masks)==set(METHODS)
    return {k:masks[k] for k in METHODS},decisions
def score(item):
    i,r=item
    x,y=read_pair(r)
    masks,rec=predict(i,degrade(x,r['id']))
    if ORIGINAL is not None:
        assert np.array_equal(source(r)[0],x)
        for k in ['bicubic','real','crackpath','union','pair','independent','geometry','learned_fusion']:
            assert np.array_equal(ORIGINAL.read(r['id'],k),masks[k]),(r['id'],k)
    info=dict(id=r['id'],ds=r['ds'],group=r['group'],original_split=r['original_split'],**rec)
    return evaluate_rows(r,x,y,masks,'bicubic',meta=info)
def evaluate(temp,s,trial):
    fixed='trial' if trial else seal()
    order=rows(trial)
    t=time.monotonic()
    meta=read_json(temp/'cuts.json')
    assert meta['seed']==s and meta.pop('ids')==[r['id'] for r in order]
    outdir=Path('tmp' if trial else 'results')/('acquisition_try' if trial else 'acquisition')/str(s)
    with Output(outdir) as out,ProcessPoolExecutor(2 if trial else 5,initializer=start,initargs=(temp,s,trial)) as workers:
        if out.masks is None:out.masks=Writer(outdir,out.stack)
        for i,data in enumerate(workers.map(score,enumerate(order),chunksize=3)):
            out.write(data)
            if i%100==99:print('evaluation',s,i+1,round(time.monotonic()-t,2),round(space(10.5),2),flush=True)
        assert out.count==len(order) and out.nrows==len(order)*len(METHODS)
        out.finish(dict(seed=s,trial=trial,seal=fixed,methods=METHODS,stage=meta,seconds=time.monotonic()-t))
    print('standard acquisition completed',s,len(order),flush=True)
def run(s,trial):
    assert s in SEEDS and PROTOCOL==2
    fixed=plan() if trial else seal()
    if not trial and (dest:=Path('results/acquisition')/str(s)/'complete.json').is_file():
        assert read_json(dest)['seal']==fixed
        return
    space(11)
    root=Path('/dev/shm')
    if not root.is_dir() or shutil.disk_usage(root).free<8*2**30:root=Path('tmp')
    with tempfile.TemporaryDirectory(prefix='CrackPath_capture_',dir=root) as folder_temp:
        path=Path(folder_temp).resolve()
        for step in ['_stage','_evaluate']:
            env=dict(os.environ)
            if step=='_evaluate':env['CUDA_VISIBLE_DEVICES']=''
            subprocess.run([sys.executable,'-u',__file__,step,str(path),str(s),str(int(trial))],env=env,check=True)
if __name__=='__main__':
    if sys.argv[1] in ['_stage','_evaluate']:
        (stage if sys.argv[1]=='_stage' else evaluate)(Path(sys.argv[2]),int(sys.argv[3]),bool(int(sys.argv[4])))
    else:run(int(sys.argv[1]),'--trial' in sys.argv)
