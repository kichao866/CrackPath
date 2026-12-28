"""Same deployment entry point, BS=4 and identical 16-image groups for all optional repair heads.
Runtime scope starts at decoded LR RGB and ends at the binary masks. No I/O, no weight loading.
"""
from common import *
from infer import Engine,REGIONAL,VARIANTS,digest_file
from torch.utils.flop_counter import FlopCounterMode
from paired import encode
from restore import restore_rgb
from learn import load_data
from operations import MAX_N
from policy import choose
from protocol import PROTOCOL
import pandas as pd,torch,cv2,gc,sys
def params(model):return sum(t.numel() for t in model.parameters()) if model is not None else 0
def hardware():
    idx=os.environ.get('CUDA_VISIBLE_DEVICES','0').split(',')[0]
    a=subprocess.check_output(['nvidia-smi','-i',idx,'--query-gpu=name,memory.used,memory.free,utilization.gpu,power.draw','--format=csv,noheader,nounits'],text=True).strip().split(',')
    return dict(utc=time.strftime('%FT%TZ',time.gmtime()),gpu=a[0].strip(),used=int(a[1]),free=int(a[2]),compute_pct=int(a[3]),watts=float(a[4]))
def evaluation_graph(s):
    data=load_data(s,'val','cpu')
    i=int(torch.nonzero(data['n']==MAX_N).flatten()[0])
    return {key:a[i:i+1] for key,a in data.items()}
@torch.inference_mode()
def ops(fn):
    with FlopCounterMode(display=False) as mode:fn()
    n=int(mode.get_total_flops())
    assert n>0
    return n
@torch.inference_mode()
def count(engine,obs,example):
    v=engine.variant
    uses_graph=not(v.endswith('_union') or v in ['guard_base','fixed_base','multi_rule'])
    style=v if v in ['independent','pair'] else 'multi'
    lr=torch.as_tensor(obs[:1],device='cuda')
    sr=restore_rgb(engine.model,'real',lr)
    cnt={}
    for k,a in [('segmenter',engine.net),('restorer',engine.model),('second',engine.post),
                ('graph',engine.graph),('policy',engine.budget),('direct',engine.direct)]:cnt[k]=params(a)
    work=dict(segmenter=ops(lambda:encode(engine.net,sr)),
              restorer=ops(lambda:restore_rgb(engine.model,'real',lr)),
              second=ops(lambda:encode(engine.post,sr)) if engine.post is not None else 0,
              graph=ops(lambda:choose(engine.graph,example,engine.params,style=style)) if uses_graph else 0,
              policy=ops(lambda:engine.budget(example['pre'],example['raw'])))
    if engine.post is not None:assert cnt['second']==cnt['segmenter'] and work['second']==work['segmenter']
    stages=['segmenter','restorer','second']+(['graph'] if uses_graph else [])
    result=dict(has_graph=uses_graph,style=style if uses_graph else None,parameters=cnt,flops=work)
    for q in [50,100]:
        names=stages+(['policy'] if q==50 else [])
        flops=work['segmenter']+(work['policy'] if q==50 else 0)+(q/100)*(work['restorer']+(work['second'] or work['segmenter'])+work['graph'])
        result[str(q)]=dict(used_parameters=int(sum(cnt[w] for w in names)),resident_parameters=int(sum(cnt.values())),
                            counted_flops=int(round(flops)))
    return result
def measure(v,s,groups,example,root,trial):
    dst=root/v
    end=dst/'benchmark.json'
    if end.is_file() and not trial:
        assert read_json(end)['sha256']==digest_file(dst/'times.csv')
        return
    dst.mkdir(parents=True,exist_ok=True)
    eng=Engine(s,4,v,'cuda')
    meta=count(eng,groups[0],example)
    before=hardware()
    ns=[];selections=[]
    try:
        for n in (8,16):eng.cohort(groups[0],n,'budget',0)
        for i,g in enumerate(groups):
            order=[50,100];random.Random(digest(f'cost|{s}|{v}|{i}')).shuffle(order)
            for pos,q in enumerate(order):
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                t0=time.perf_counter()
                initial,final,flags,st=eng.cohort(g,16*q//100,'budget',i)
                binary=final>=eng.thr
                torch.cuda.synchronize()
                ms=(time.perf_counter()-t0)*1000
                peak=torch.cuda.max_memory_allocated()/2**20
                assert binary.shape==(16,512,512) and st['observed_sr_images']==st['restored_tiles']==len(flags)==16*q//100
                assert st['observed_sr_calls']==len(flags)//4 and all(int(k) in range(16) for k in flags)
                if q==100:assert len(flags)==16 and st['decision_ms']>=0
                row=dict(method=v,seed=s,group=i,order=pos,budget=q,bs=4,images=16,wall_ms=ms,peak_mib=peak,
                       threshold=eng.thr,predicted=int(binary.sum()),before_pixels=int((initial>=eng.thr).sum()),
                       mask_sha256=hashlib.sha256(np.packbits(binary,bitorder='little')).hexdigest(),**st)
                ns.append(row)
                selections.append(dict(group=i,budget=q,flags={str(k):int(m) for k,m in flags.items()}))
        after=hardware()
        pd.DataFrame(ns).to_csv(dst/'times.csv',index=False)
        doc=dict(method=v,seed=s,batch=4,trial=trial,groups=len(groups),before=before,after=after,resource=meta,
            sha256=digest_file(dst/'times.csv'),decisions=selections,
            weights={f:digest_file(f) for f in eng.sources})
        write_json(end,doc)
        print('measured',v,s,len(groups),round(sum(c['wall_ms'] for c in ns)/len(ns)/16,2),
              round(max(c['peak_mib'] for c in ns)),flush=True)
    finally:eng.close()
def run(s,trial=False):
    assert PROTOCOL==2 and s in SEEDS
    torch_setup(s,.21)
    catalog=select('val')
    rnd=random.Random(s);rnd.shuffle(catalog)
    chosen=catalog[:16 if trial else 128]
    ids=[r['id'] for r in chosen]
    root=Path('tmp/variant_cost' if trial else 'results/efficiency')/str(s)/'variants'
    root.mkdir(exist_ok=True,parents=True)
    if not trial:
        assert (cp:=root.parent/'e2e_ids.json').exists() and read_json(cp)==ids
    values=[degrade(read_pair(r)[0],r['id']) for r in chosen]
    groups=[np.stack(values[i:i+16]) for i in range(0,len(values),16)]
    methods=VARIANTS.copy() if not trial else ['primary','independent','pair','multi_pair','multi_union','no_graph','guard_expand','matched']
    rnd.shuffle(methods)
    spec=dict(seed=s,ids=ids,methods=methods,trial=trial)
    file=root/'order.json'
    if file.is_file() and not trial:assert read_json(file)==spec
    else:write_json(file,spec)
    example=evaluation_graph(s)
    for v in methods:
        measure(v,s,groups,example,root,trial)
        gc.collect();torch.cuda.empty_cache()
if __name__=='__main__':run(int(sys.argv[1]),'--trial' in sys.argv)
