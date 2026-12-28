"""Evaluate five matched restoration arms, retaining the full threshold trajectory of every route.
A child's CUDA namespace is hidden for scoring. Label scans happen after predictions are fixed.
"""
from integral_lock import *
from integral_loss import routes,levels,reference
from journal_fit import model,forward,calibration
from journal_eval import pack,unpack_post
from networks import checkpoint
from paired import encode,directory,unpack
from branch_data import transfer_lut
from capture_eval import source
from examples import inputs_from_arrays
from operations import apply
from policy import choose,to_inputs
from learn import load_heads
from protocol import PROTOCOL
from predictions import Reader,Writer
from raw import Output,evaluate_rows,histogram
from concurrent.futures import ProcessPoolExecutor,ThreadPoolExecutor
import argparse,torch,cv2,tempfile
cv2.setNumThreads(0)
INPUTS=['bicubic']+['sr_'+arm for arm in ARMS]
def rows(extra,trial):
    data=read_json(INDEX) if extra else select(['val','dev','test','external'])
    return ([r for r in data if extra or r['split']=='val'][:8] if trial else data)
def pair(seed,arm,trial=False,device='cuda'):
    assert arm in ARMS
    if arm=='pixel':return model('joint',seed,device=device,trained=True)
    d=Path('tmp/integral_trial')/arm/str(seed) if trial else trained(seed,arm)
    b=torch.load(d/'best.pt',map_location='cpu',weights_only=True)
    assert b['seed']==seed and b['arm']==arm
    seg,sr,_=model('joint',seed,device=device,trained=False)
    w=b.pop('model')
    for prefix,net in [('seg.',seg),('sr.',sr)]:
        net.load_state_dict({k[len(prefix):]:v for k,v in w.items() if k.startswith(prefix)},strict=True)
        net.requires_grad_(False)
    return seg.eval(),sr.eval(),b
def sample(row):
    a,y=read_pair(row)
    return degrade(a,row['id']),y
@torch.inference_mode()
def make(tmp,records,s,arm,extra,trial):
    tick=time.perf_counter()
    if arm=='bicubic':net,b=checkpoint('segformer',s)
    else:
        net,sr,b=pair(s,arm,trial)
        net.eval();sr.eval()
    size=8 if arm=='bicubic' else 4
    dest=tmp/arm;dest.mkdir()
    hist=np.zeros((2,256),np.int64)
    parts=[records] if extra else [[r for r in records if r['split']=='val'],[r for r in records if r['split']!='val']]
    with ThreadPoolExecutor(4) as reads,ThreadPoolExecutor(3) as writes:
        pending=[]
        for sequence in parts:
            for j in range(0,len(sequence),128):
                if shutil.disk_usage(tmp).free<5*2**30:raise OSError('limit on temporary staging area')
                part=sequence[j:j+128]
                arr=reads.map(sample,part)
                for i in range(0,len(part),size):
                    group=part[i:i+size]
                    xs,y=zip(*(next(arr) for _ in group))
                    if arm=='bicubic':
                        q,h=encode(net,torch.as_tensor(np.stack([up(x) for x in xs]),device='cuda'))
                    else:
                        (z,h),_,_=forward(net,sr,torch.as_tensor(np.stack(xs),device='cuda'),features=True)
                        q=(z[:,0].sigmoid()*255).round().byte()
                    for r,u,p,f in zip(group,y,q.cpu().numpy(),h.cpu().numpy(),strict=True):
                        if not extra and r['split']=='val':hist+=histogram(p,u)
                        pending.append(writes.submit(pack,dest/(r['id']+'.zst'),p,f))
                        if len(pending)>48:pending.pop(0).result()
                if (j+128)%2048==0:print('post',s,arm,j+len(part),flush=True)
        for worker in pending:worker.result()
    if arm!='bicubic' and not trial and not extra:
        assert np.array_equal(hist,np.load(trained(s,arm)/'hist.npz')['hist'])
        assert all(b[k]==v for k,v in calibration(hist,b['fp_goal']).items())
    info=dict(thr=b['thr'],fp=b.get('fp_cut',b['thr']),epoch=b['epoch'],val_hist=not extra and not trial and arm!='bicubic',
              seconds=time.perf_counter()-tick)
    print('profile',s,arm,len(records),round(info['seconds'],1),flush=True)
    return info
def setup(temp,s,extra):
    global TEMP,BASE,REF,CUTS,GRAPH,SEARCH,ALIGN,PRE,EXTRA
    torch.set_num_threads(1);cv2.setNumThreads(0)
    TEMP=temp;EXTRA=extra
    PRE=directory('segformer',s)
    CUTS=read_json(temp/'state.json')['branches']
    BASE=CUTS['bicubic']['thr']
    assert BASE==read_json(PRE/'meta.json')['thr']
    REF=Reader(prior(s,extra))
    GRAPH=load_heads(s,replay=False)[0]
    SEARCH=read_json('runs/crackpath2/release.json')['search']
    ALIGN={k:transfer_lut(BASE,CUTS[k]['thr']) for k in ARMS}
@torch.inference_mode()
def predict(uid,lr):
    if EXTRA:p,f=unpack_post(TEMP/'bicubic'/(uid+'.zst'))
    else:p,_,f,_=unpack(PRE/(uid+'.zst'))
    a=np.uint8(p>=BASE)
    masks={'bicubic':a};probs={'bicubic':p};cuts={'bicubic':BASE};rec={}
    for k in ARMS:
        q,h=unpack_post(TEMP/k/(uid+'.zst'))
        fixed=CUTS[k]['fp'];cal=CUTS[k]['thr']
        aligned=ALIGN[k][q]
        g,ops,u,b=inputs_from_arrays(p,aligned,f,h,lr,BASE)
        assert np.array_equal(u,a) and np.array_equal(b,q>=cal)
        flag,v=choose(GRAPH,to_inputs([g]),SEARCH)
        value=int(flag.item());assert 0<=value<1<<len(g['nodes'])
        m=apply(a,ops,value)
        for name,mask,prob,cut in [('sr',b,q,cal),('fp',np.uint8(q>=fixed),q,fixed),
                ('union',a|b,np.maximum(p,aligned),BASE),('transfer',m,np.where(m!=a,aligned,p),BASE)]:
            full=name+'_'+k
            masks[full]=mask;probs[full]=prob;cuts[full]=cut
        rec.update({k+'_'+t:x for t,x in dict(nodes=len(g['nodes']),edges=len(g['edges']),bits=value,
            score=float(v.item()),restored_diff=int(np.sum(a^b)),output_diff=int(np.sum(a^m))).items()})
    assert list(masks)==NAMES
    return masks,probs,cuts,rec
def trajectory(y,probs,cuts,images,scan):
    ref=reference(y);seq,cut=routes(ref)
    n=len(seq)
    assert cut<=24 and n-cut<=12
    states=np.zeros((len(INPUTS),36,32),'u1')
    metrics={v['method']:v for v in images}
    for j,key in enumerate(INPUTS):
        p=probs[key]
        z=levels(p,seq,cut)
        zs=np.packbits(z,axis=1,bitorder='little')
        states[j,:cut]=zs[:cut];states[j,24:24+n-cut]=zs[cut:]
        names=[key] if j==0 else [key,'fp_'+ARMS[j-1]]
        thresholds=set(cuts[k] for k in names)
        for k in names:
            one=metrics[k];s=cuts[k]
            assert int(z[:cut,s].sum())==one['p01']+one['p11'] and int(z[cut:,s].sum())==one['n01']+one['n11']
        for s in (range(256) if scan else thresholds|{128}):
            actual=[int(q[0]) for q in ref.quick(np.uint8(p>=s))[1]]
            assert z[:,s].tolist()==actual
    return states
def check(pair):
    r,scan=pair
    uid=r['id'];lr=source(r)[1]
    masks,probs,cuts,rec=predict(uid,lr)
    # Match all earlier controls available on each source before scoring any new arm.
    for k in ['bicubic','sr_pixel','union_pixel','transfer_pixel']+([] if EXTRA else ['fp_pixel']):
        old=REF.read(uid,k.replace('_pixel','_joint'))
        assert np.array_equal(old,masks[k]),(uid,k,int((old^masks[k]).sum()))
    rgb,y=read_pair(r)
    meta=dict(id=uid,group=r['group'],ds=r['ds'],split=r['split'],every_threshold=int(scan),**rec)
    v=evaluate_rows(r,rgb,y,masks,'bicubic',meta=meta,probs=probs,thresholds=cuts)
    z=trajectory(y,probs,cuts,v[0],scan)
    return v,z
def cpu(temp,s,extra,trial):
    config=read_json(temp/'state.json')
    if not trial:assert config['seal']==seal()
    base=Path('tmp/integral_eval')/('extra' if extra else 'main') if trial else target(s,extra)
    items=rows(extra,trial)
    assert len(items)==(8 if trial else 852 if extra else 6327)
    seen=set();work=[]
    for r in items:
        label=(r['ds'],r['original_split'] if extra else r['split'])
        work.append((r,label not in seen));seen.add(label)
    start=time.monotonic();states=[]
    with ProcessPoolExecutor(2 if trial else 7,initializer=setup,initargs=(temp,s,extra)) as pool,Output(base) as out:
        if out.masks is None:out.masks=Writer(base,out.stack)
        for i,(data,z) in enumerate(pool.map(check,work,chunksize=3),1):
            out.write(data);states.append(z)
            if i%600==0:print('curve',s,extra,i,round(time.monotonic()-start,1),round(space(10.7),2),flush=True)
        assert len(items)==out.count and out.nrows==out.count*len(NAMES)
        record=base/'levels.npz'
        np.savez_compressed(record,id=np.asarray([r['id'] for r in items]),method=INPUTS,state=np.stack(states))
        out.finish(dict(seed=s,extra=extra,methods=NAMES,**config,whole_scans=len(seen),trajectories=sha(record),
                seconds=time.monotonic()-start))
    print('integrated',s,extra,len(items),round(time.monotonic()-start,1),flush=True)
def run(s,trial):
    mark='trial' if trial else seal()
    assert PROTOCOL==2
    torch_setup(s,.21)
    for extra in (False,True):
        d=target(s,extra)
        if not trial and (d/'complete.json').exists():
            assert read_json(d/'complete.json')['seal']==mark
            continue
        space(11.2)
        shm=Path('/dev/shm')
        if not shm.is_dir() or shutil.disk_usage(shm).free<12*2**30:raise OSError('Requires 12 GiB free staging space')
        with tempfile.TemporaryDirectory(dir=shm,prefix='CrackPath_integral_') as loc:
            temp=Path(loc).resolve()
            records=rows(extra,trial)
            branches={}
            if extra:branches['bicubic']=make(temp,records,s,'bicubic',extra,trial)
            else:branches['bicubic']=dict(thr=read_json(directory('segformer',s)/'meta.json')['thr'])
            for k in ARMS:branches[k]=make(temp,records,s,k,extra,trial)
            torch.cuda.empty_cache()
            write_json(temp/'state.json',dict(seal=mark,branches=branches,trial=trial))
            subprocess.run([sys.executable,'-u',__file__,'_cpu',str(s),loc,str(int(extra)),str(int(trial))],
                env={**os.environ,'CUDA_VISIBLE_DEVICES':''},check=True)
if __name__=='__main__':
    if sys.argv[1]=='_cpu':cpu(Path(sys.argv[3]),int(sys.argv[2]),bool(int(sys.argv[4])),bool(int(sys.argv[5])))
    else:run(int(sys.argv[1]),'--trial' in sys.argv)
