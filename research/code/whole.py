"""Native-size held-out engineering experiment. Time begins at decoded LR and ends at a stitched mask."""
from common import *
from deployment import *
from raw import evaluate_rows,Output
import argparse,gzip,csv
from concurrent.futures import ProcessPoolExecutor
def observation(row):
    x,y=read_pair(row,True)
    lr=degrade(x,row['id'],4,'plain')
    return x,y,lr
def evaluate(args):
    row,p0,p50,p100,cut,decision=args
    rgb,y=read_pair(row,native=True)
    scores=dict(bicubic=p0,crackpath50=p50,crackpath100=p100)
    masks={k:(v>=cut).astype('uint8') for k,v in scores.items()}
    return evaluate_rows(row,rgb,y,masks,'bicubic',meta=decision,probs=scores,thresholds=dict.fromkeys(scores,cut))
def execute(seed,trial=False):
    torch_setup(seed,.33)
    folder=Path('tmp/whole_try' if trial else 'results/whole')/str(seed)
    if (folder/'complete.json').exists() and not trial:return
    from group_union import whole_rows
    rows=whole_rows()
    if trial:rows=[rows[0],rows[-1]]
    pipe=Pipeline(seed)
    t=time.monotonic()
    with Output(folder) as out,ProcessPoolExecutor(4) as pool,gzip.open(folder/'tiles.csv.gz','wt') as f:
        writer=csv.writer(f);writer.writerow('id tile y_lr x_lr restored50 bits50 bits100'.split())
        _,_,low=observation(rows[0]);patches,_=tiles(low)
        pipe.infer(patches[:4],.5)
        torch.cuda.reset_peak_memory_stats();pending=[]
        for i,r in enumerate(rows):
            if i%10==0:
                print(i,len(rows),round(time.monotonic()-t),round(space(),2),flush=True)
            row=dict(r,ds='CRACK500_full',split='test')
            x,y,lr=observation(row)
            # Alternate order to balance transient warm-cache effects.
            runs={}
            for q in ((.5,1.) if i%2==0 else (1.,.5)):
                runs[q]=pipe.whole(lr,y.shape,q)
            p50,s50,p0,loc,idx50,bits50=runs[.5]
            p100,s100,other,_,idx100,bits100=runs[1.]
            decision=dict(id=r['id'],h=y.shape[0],w=y.shape[1],tiles=len(loc),base_disagreement=int(np.count_nonzero(p0!=other)))
            for pct,ss in [(50,s50),(100,s100)]:
                decision.update({str(pct)+'_'+k:v for k,v in ss.items()})
            ix=dict(zip(idx50,bits50))
            for k,(yy,xx) in enumerate(loc):
                writer.writerow([r['id'],k,yy,xx,int(k in ix),ix.get(k,0),int(bits100[k])])
            pending.append(pool.submit(evaluate,(row,p0,p50,p100,pipe.thr,decision)))
            if len(pending)>5:out.write(pending.pop(0).result())
        for g in pending:out.write(g.result())
        assert out.count==len(rows)
        out.finish(dict(seed=seed,seconds=time.monotonic()-t,threshold=pipe.thr,patch=128,stride=112,
                        peak_mib=torch.cuda.max_memory_allocated()/2**20))
    pipe.close()
def efficiency(seed):
    torch_setup(seed,.33)
    dest=Path('results/efficiency')/str(seed);dest.mkdir(parents=True,exist_ok=True)
    samples=select('val')
    rnd=random.Random(seed)
    values=[degrade(read_pair(r)[0],r['id']) for r in samples]
    benchmark=[]
    for bs in (1,4):
        model=Pipeline(seed,bs=bs)
        model.infer(np.stack(values[:8]),.5)
        # Disjoint, identical 16-image cohorts at each budget.
        sets=list(range(0,16*min(20,len(values)//16),16))
        values=[degrade(read_pair(r)[0],r['id']) for r in samples]
        ids=[r['id'] for r in samples]
        random.Random(seed).shuffle(values);random.Random(seed).shuffle(ids)
        write_json(dest/'timing_cohorts.json',[ids[k:k+16] for k in sets])
        torch.cuda.reset_peak_memory_stats()
        for i in sets:
            x=np.stack(values[i:i+16]);configs=[('budget',b/100.) for b in (0,25,50,75,100)]
            if bs==4:configs.extend((s,b/100.) for s in ('random','global_entropy','local_entropy','low_confidence','direct_gain') for b in (25,50,75))
            rnd.shuffle(configs)
            for method,frac in configs:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                t=time.perf_counter()
                predicted,stats,_,_,_=model.infer(x,frac,selector=method)
                mask=predicted>=model.thr
                stats['confidence_ms']=stats['total_ms']
                stats['total_ms']=(time.perf_counter()-t)*1000.
                stats['fps']=1000*len(x)/stats['total_ms']
                stats['foreground']=int(mask.sum())
                benchmark.append(dict(seed=seed,bs=bs,batch_group=i//16,peak_mib=torch.cuda.max_memory_allocated()/2**20,**stats))
        model.close();del model;torch.cuda.empty_cache()
    with open(dest/'measured_budgets.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=list(benchmark[0]));w.writeheader();w.writerows(benchmark)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('seed',type=int);p.add_argument('--trial',action='store_true');p.add_argument('--efficiency',action='store_true')
    a=p.parse_args()
    if a.efficiency:efficiency(a.seed)
    else:execute(a.seed,a.trial)
