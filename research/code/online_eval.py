"""Post-freeze engineering replication. Execute the real restoration model at every selected budget.
This test of numerical transport does not change the prespecified primary analysis or reuse its logits.
"""
from common import *
from deployment import Pipeline
from predictions import Writer
from raw import Output,evaluate_rows
from concurrent.futures import ThreadPoolExecutor
import torch,cv2,pandas as pd,sys,random
from functools import partial
from budgets import QUOTAS
DOM=DOMAINS+PRIMARY_EXTERNAL
def name(q):return f'live{q}'
class BlockPipeline(Pipeline):
    """Limit host memory during large-cohort evaluation. Graphs never connect across images."""
    @torch.inference_mode()
    def edit(self,lr,p0,f0,p1,f1,idx):
        merged=p0.copy();flags=[]
        for start in range(0,len(idx),48):
            sub=slice(start,start+48)
            ids=idx[sub]
            t,b=super().edit(lr[ids],p0[ids],f0[ids],p1[sub],f1[sub],np.arange(len(ids)))
            merged[ids]=t;flags.append(b)
        return merged,np.concatenate(flags)
def source(r):
    return degrade(read_pair(r)[0],r['id'])
def score_one(z):
    row,tests,decision=z
    rgb,y=read_pair(row)
    return evaluate_rows(row,rgb,y,tests,name(0),meta=decision)
@torch.inference_mode()
def measure(ds,rows,pipe,seed,trial,events):
    with ThreadPoolExecutor(4) as pool:
        lr=np.stack(list(pool.map(source,rows)))
    assert lr.shape==(len(rows),128,128,3)
    reference=None;decisions={};masks={};times=[]
    quotas=list(QUOTAS);random.Random(seed+digest(ds)).shuffle(quotas)
    for q in quotas:
        events.clear()
        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
        start=time.perf_counter()
        prob,t,base,idx,bits=pipe.infer(lr,q/100,return_base=True)
        masks[q]=(prob>=pipe.thr).astype('uint8')
        elapsed=1000*(time.perf_counter()-start)
        n=(q*len(rows)+50)//100
        assert sum(events)==n==len(set(idx))==t['restored_tiles']
        assert len(events)==(n+pipe.bs-1)//pipe.bs
        if reference is None:reference=base
        else:assert np.array_equal(base,reference)
        present=np.zeros(len(rows),bool);present[idx]=True
        assert np.array_equal(prob[~present],base[~present])
        decisions[q]=dict(zip(map(int,idx),map(int,bits)))
        times.append(dict(ds=ds,seed=seed,batch=pipe.bs,budget=q,observed_sr_images=sum(events),
                          observed_calls=len(events),tail_batch=events[-1] if events else 0,wall_ms=elapsed,
                          peak_mib=torch.cuda.max_memory_allocated()/2**20,**t))
        del prob,base
        print('live',ds,seed,pipe.bs,q,n,round(elapsed/len(rows),2),'ms/image',round(space(),1),'GiB',flush=True)
    for i,j in zip(QUOTAS,QUOTAS[1:]):assert set(decisions[i])<=set(decisions[j])
    def examples():
        for i,r in enumerate(rows):
            d=dict(id=r['id'],ds=ds,seed=seed,batch=pipe.bs)
            for q in QUOTAS:
                d['restored'+str(q)]=int(i in decisions[q])
                d['flags'+str(q)]=decisions[q].get(i,0)
            yield r,{name(q):masks[q][i] for q in QUOTAS},d
    return times,list(examples())
def run(seed,bs,trial=False):
    assert bs in (4,8) and seed in SEEDS
    assert Path('runs/crackpath2/release.json').exists()
    dest=Path('tmp/live_try' if trial else 'results/online')/str(bs)/str(seed)
    if not trial and (dest/'complete.json').exists():return
    torch_setup(seed,.21);net=BlockPipeline(seed,bs)
    rows=select('val','CRACK500')[:33] if trial else select(['test','external'],DOM)
    if not trial:assert len(rows)==4502
    events=[]
    hook=net.model.register_forward_hook(lambda _m,inputs,outputs:events.append(len(inputs[0])))
    net.infer(np.stack([source(x) for x in rows[:bs]]),1.)
    times=[];total=0
    with Output(dest) as out,ThreadPoolExecutor(5) as pool:
        if out.masks is None:out.masks=Writer(dest,out.stack)
        for ds in dict.fromkeys(x['ds'] for x in rows):
            space(11)
            group=[x for x in rows if x['ds']==ds]
            frame,items=measure(ds,group,net,seed,trial,events)
            times.extend(frame)
            for res in pool.map(score_one,items):out.write(res)
            del items
            total+=len(group)
        assert total==out.count==len(rows)
        pd.DataFrame(times).to_csv(dest/'cohorts.csv',index=False)
        out.finish(dict(seed=seed,batch=bs,threshold=net.thr,trial=trial,primary=False,order='manifest within dataset',quotas=QUOTAS))
    hook.remove();net.close()
if __name__=='__main__':
    run(int(sys.argv[1]),int(sys.argv[2]),'--trial' in sys.argv)
