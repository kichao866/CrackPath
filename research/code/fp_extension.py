"""Diagnostic ROC operating points for all additional baseline models and full deployment masks.
The original per-image prediction and each test histogram must be reproduced exactly.
No new weights. No test-ROC thresholds are used for deployment or training."""
from common import *
import sys,cv2,pandas as pd,torch,gzip
from iso_topology import rates,bracketing,source_cut,check_rows
from paired import checkpoint,encode,directory,cachekey,unpack
from budgets import main_folder
from raw import Output,evaluate_rows,histogram
from predictions import Reader,Writer
from concurrent.futures import ThreadPoolExecutor,ProcessPoolExecutor
from baseline_eval import view
from confirm_fetch import fingerprint
from protocol import PROTOCOL
DEST=Path('results/controlled')
SUPPORT=['expanded','expanded_no_graph','add_unlisted']
OTHER=['no_state','no_I','matched','no_graph','plain','separate']
ISO=['low','high','source']
REST='segformer_x4_plain_swin'
def bank(seed):
    f=read_json('runs/crackpath2/release.json')['segmentation']
    return ['extras','swinir']+[k for k in f if k!='segformer']
def source(kind,s):
    if kind=='extras':return main_folder(s)
    if kind=='swinir':return Path('results/transfer')/REST/str(s)
    return Path('results/segmentation')/kind/str(s)
def target(kind,s):return DEST/kind/str(s)
def names(kind):return OTHER+SUPPORT if kind=='extras' else [kind]
def source_hist(src,items):
    with np.load(src/'hist.npz') as obj:
        return {(str(d),str(part),str(k)):v for (d,part,k),v in zip(obj['keys'],obj['counts']) if k in items}
def calibration(h,methods,s,thr):
    ref=source_hist(main_folder(s),['bicubic'])
    source_sum=sum(arr for (d,g,k),arr in ref.items() if g=='val')
    source_goal=int(rates(source_sum)[thr,0])
    rows=[]
    for name in methods:
        val=sum(arr for (d,g,k),arr in h.items() if g=='val' and k==name)
        assert np.array_equal(val.sum(1),source_sum.sum(1))
        selected=source_cut(val,source_goal,thr)
        for ds in DOMAINS+EXTERNAL:
            phase='test' if ds in DOMAINS else 'external'
            r=ref[ds,phase,'bicubic'];t=h[ds,phase,name]
            assert np.array_equal(t.sum(1),r.sum(1))
            goal=int(rates(r)[thr,0])
            lo,hi,mix,exp=bracketing(t,goal)
            item=dict(seed=s,method=name,ds=ds,split=phase,reference_cut=thr,source_target=source_goal,
                target=goal,source=selected,low=lo,high=hi,mix=mix,expected_tp=exp)
            for q in ISO:
                f,p=rates(t)[item[q]]
                item[q+'_fp']=int(f);item[q+'_tp']=int(p)
            rows.append(item)
    return pd.DataFrame(rows)
def extra_init(s,cut,frame,hist):
    global BASE,READ,PLUS,THR,CAL,SAVE
    cv2.setNumThreads(0)
    BASE=directory('segformer',s)
    READ=Reader(main_folder(s));THR=cut
    PLUS=[Reader(Path('results')/k/str(s)) for k in ['support_dev','support']]
    CAL=frame;SAVE=hist
def common_arrays(r):
    uid=r['id'];rgb,y=read_pair(r)
    p,q,*_=unpack(BASE/cachekey(r))
    a=(p>=THR).astype(np.uint8)
    if not np.array_equal(a,READ.read(uid,'bicubic')):raise ValueError(uid)
    use=PLUS[int(r['split'] in ['test','external'])]
    added={}
    for m in SUPPORT+([] if SAVE else OTHER):
        prediction=(use if m in SUPPORT else READ).read(uid,m)
        z=np.where(a!=prediction,q,p)
        assert np.array_equal(z>=THR,prediction>0)
        added[m]=z
    if SAVE:return r['ds'],r['split'],{m:histogram(z,y) for m,z in added.items()}
    return measures(r,rgb,y,a,added)
def measures(r,rgb,y,base,fields):
    out=dict(bicubic=base)
    for m,values in fields.items():
        for key in ISO:out[m+'_'+key]=(values>=CAL[r['ds'],m][key]).astype(np.uint8)
    return evaluate_rows(r,rgb,y,out,'bicubic')
def extra_hist(s,cut,dest):
    path=dest/'support_hist.npz'
    if path.is_file():
        with np.load(path) as z:return {tuple(k):v for k,v in zip(z['keys'],z['counts'])}
    rows=select(['val','test','external'])
    hist={};start=time.monotonic()
    with ProcessPoolExecutor(5,initializer=extra_init,initargs=(s,cut,None,True)) as pool:
        for i,(d,g,bins) in enumerate(pool.map(common_arrays,rows,chunksize=4)):
            for name,values in bins.items():
                hist.setdefault((d,g,name),np.zeros_like(values));hist[d,g,name]+=values
            if i%1000==999:print('extra hist',s,i+1,len(rows),round(time.monotonic()-start,2),flush=True)
    for split,folder in [('val','support_dev'),('test','support'),('external','support')]:
        x=pd.read_csv(Path('results')/folder/str(s)/'images.csv.gz')
        for (d,m),v in x[(x.split==split)&x.method.isin(SUPPORT)].groupby(['ds','method']):
            f,p=rates(hist[d,split,m])[cut]
            assert f==v.fp.sum() and p==v.tp.sum()
    np.savez_compressed(dest/'support_hist.part.npz',keys=np.array(list(hist)),counts=np.stack(list(hist.values())))
    (dest/'support_hist.part.npz').replace(path)
    return hist
def init(s,kind,cuts,operating):
    global BASE,READ,CAL,KIND,THR
    cv2.setNumThreads(0)
    BASE=Reader(main_folder(s));READ=Reader(source(kind,s))
    CAL=cuts;KIND=kind;THR=operating
def single(item):
    r,prob=item
    rgb,y=read_pair(r)
    base=BASE.read(r['id'],'bicubic')
    expected=READ.read(r['id'],KIND)
    assert np.array_equal(prob>=THR,expected>0),(r['id'],KIND)
    return measures(r,rgb,y,base,{KIND:prob}),histogram(prob,y)
def picture(r,k):
    if k=='swinir':
        return cv2.cvtColor(cv2.imread('cache/sr/swin/'+r['id']+'.png'),cv2.COLOR_BGR2RGB)
    return view(r,k)
@torch.inference_mode()
def from_model(k,s,frame,expected,trial=False):
    v=read_json(source(k,s)/'complete.json');cut=v['threshold']
    n=v.get('batch',8)
    assert n==(2 if k in ['geo','facs'] else 8)
    model='segformer' if k in ['finetune','swinir','upper_hr'] else k
    folder=Path('runs')/('segformer' if k=='swinir' else k)/str(s)
    net,blob=checkpoint(model,s,run=folder)
    if k not in ['swinir','geo']:net.to(memory_format=torch.channels_last)
    assert blob['thr']==cut
    old=select(['val','test','external']) if k=='swinir' else select(['val','dev','test','external'])
    rows=select(['test','external'])
    # Reproduce the original minibatch lengths and order, retaining only held-out results.
    if trial:old=old[:128]+old[(len(old)//128-1)*128:]
    measured={};buffer=[]
    def consume(t):
        r,result=t
        values,bins=result.result()
        key=(r['ds'],r['split'],k)
        measured.setdefault(key,np.zeros_like(bins));measured[key]+=bins
        return values
    with ProcessPoolExecutor(4,initializer=init,initargs=(s,k,frame,cut)) as cpu,ThreadPoolExecutor(4) as prep:
        for i in range(0,len(old),128):
            subset=old[i:i+128]
            if not any(r['split'] in ('test','external') for r in subset):continue
            it=prep.map(lambda r:picture(r,k),subset)
            for j in range(0,len(subset),n):
                part=subset[j:j+n]
                inputs=torch.as_tensor(np.stack([next(it) for _ in part]),device='cuda')
                if k=='swinir':p=encode(net,inputs)[0].cpu().numpy()
                else:
                    with torch.autocast('cuda',dtype=torch.bfloat16):z=net(input_tensor(inputs))
                    p=(z[:,0].sigmoid()*255).round().byte().cpu().numpy()
                for ix,r in enumerate(part):
                    if r['split'] in ['test','external']:
                        buffer.append((r,cpu.submit(single,(r,p[ix]))))
                while len(buffer)>40:yield consume(buffer.pop(0))
        for t in buffer:yield consume(t)
    if trial:return
    assert len(measured)==len(DOMAINS+EXTERNAL)
    for key,h in measured.items():np.testing.assert_array_equal(h,expected[key],err_msg=str(key))
def run(k,s,trial=False):
    assert PROTOCOL==2 and k in bank(s) and s in SEEDS
    dest=target(k,s) if not trial else Path('tmp/fp_extension')/k/str(s)
    dest.mkdir(exist_ok=True,parents=True)
    if (dest/'complete.json').exists() and not trial:return
    assert (source(k,s)/'complete.json').is_file()
    space(11)
    threshold=int(read_json(main_folder(s)/'complete.json')['threshold'])
    methods=names(k)
    h=source_hist(source(k,s),methods)
    if k=='extras':h.update(extra_hist(s,threshold,dest))
    else:torch_setup(s,.33 if k in ('facs','geo') else .16)
    cuts=calibration(h,methods,s,threshold)
    cuts.to_csv(dest/'calibration.csv',index=False)
    config={(r.ds,r.method):r._asdict() for r in cuts.itertuples(index=False)}
    rows=select(['test','external'])
    t=time.monotonic();totals=[]
    with Output(dest) as out:
        if out.masks is None:out.masks=Writer(dest,out.stack)
        if k=='extras':
            pool=out.stack.enter_context(ProcessPoolExecutor(5,initializer=extra_init,initargs=(s,threshold,config,False)))
            stream=pool.map(common_arrays,rows[:36] if trial else rows,chunksize=4)
        else:stream=from_model(k,s,config,h,trial)
        for i,values in enumerate(stream):
            out.write(values)
            totals.extend(dict(ds=r['ds'],method=r['method'],fp=r['fp'],tp=r['tp']) for r in values[0])
            if i%500==499:print('matched',k,s,i+1,len(rows),round(time.monotonic()-t,2),round(space(9.7),1),flush=True)
        if not trial:
            assert len(rows)==out.count
            check_rows(pd.DataFrame(totals),cuts)
        out.finish(dict(seed=s,kind=k,scored_methods=methods,matched='primary bicubic FP per domain',trial=trial,
                   histogram=fingerprint(source(k,s)/'hist.npz'),seconds=time.monotonic()-t,verified_test_histograms=(k!='extras' and not trial)))
    print('completed',k,s,flush=True)
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]),'--trial' in sys.argv)
