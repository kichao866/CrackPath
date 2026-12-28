"""Apply exact, finite, area-constrained switching. Records are separate from the main matrix."""
from allowance_lock import *
from allowance import compute,lower,edit,feasible,bits,unite
from inspection import inspect
from raw import Output,evaluate_rows,rounded
from predictions import Reader,Writer
from concurrent.futures import ProcessPoolExecutor
import cv2,sys
cv2.setNumThreads(0)
TRIAL=Path('tmp/allowance_trial')
FIELDS=PLAN['metrics'][:6]+['tp','p01','p10','n01','n10']
def init(source):
    global P
    P=Reader(source)
def decide(a,m):
    tick=time.perf_counter_ns()
    change,weights,req,sky,covers,report=compute(a,m)
    time_ns=time.perf_counter_ns()-tick
    greedy,naive=lower(weights,covers)
    masks=[];retained=[];scheduled=[];pattern=[0]*len(weights);ran={}
    for j,k in enumerate(CAPS):
        val,mask,blocks=sky[k]
        assert feasible(mask,blocks,req) and blocks.bit_count()<=k and val>=max(greedy[k],naive[k])
        for t in bits(mask):pattern[t]|=1<<j
        if mask not in ran:
            b=edit(a,change,mask)
            assert int((b^a).sum())==val and ((b^a)<=(m^a)).all()
            assignment=inspect(a,b,native=True)[0]['selected']
            assert assignment==blocks,(k,assignment,blocks)
            ran[mask]=b
        masks.append(ran[mask]);retained.append((val,greedy[k],naive[k]));scheduled.append(blocks)
    assert np.array_equal(masks[-1],m)
    details=[(w,y,int(f),e) for w,y,(f,e) in zip(weights,pattern,req,strict=True)]
    return masks,(details,scheduled,retained,[time_ns,report['shared'],report['states'],report['options']])
def one(r):
    uid=r['id']
    a=P.read(uid,'bicubic')
    pred={'bicubic':a};evidence=[]
    meta=dict(id=uid,ds=r['ds'],group=r['group'])
    for key in MODELS:
        m=P.read(uid,key)
        y,data=decide(a,m)
        evidence.append(data)
        pred.update({key+'_'+str(k):z for k,z in zip(CAPS,y,strict=True)})
        meta[key+'_zones']=len(data[0]);meta[key+'_pixels']=data[2][-1][0];meta[key+'_ns']=data[3][0]
    assert list(pred)==NAMES
    # The choices, certificates and masks above do not read the reference.
    x,y=read_pair(r)
    output=evaluate_rows(r,x,y,pred,'bicubic',meta=meta)
    vals=np.array([[float(rounded(row[k],9)) if row[k] is not None else np.nan for k in FIELDS] for row in output[0]],float)
    return output,vals,evidence
def sample(area,trial):
    items=read_records(area)
    if not trial:return items
    # Subset from previously examined data, for format and algorithm checks only.
    subset=[];limit={}
    for r in items:
        k=(r['ds'],r.get('original_split',r['split']))
        count=limit.get(k,0)
        if count<5:subset.append(r);limit[k]=count+1
    return subset
def run(area,s,src,mark,trial,workers):
    dest=(TRIAL if trial else RAW)/area/str(s)
    info=dest/'complete.json'
    if info.exists() and not trial:
        cfg=read_json(info);assert cfg['seal']==mark and cfg['facts']==sha(dest/'facts.npz');return
    space(11.25)
    rows=sample(area,trial);ids=[r['id'] for r in rows]
    with np.load(PRIOR/(area+'_'+str(s)+'.npz')) as q:
        lookup={str(v):k for k,v in enumerate(q['id'])}
        ids0=[lookup[u] for u in ids]
        cuts=q['values'][ids0][:,[q['methods'].tolist().index(t) for t in MODELS],0]
    perf=[];summary=[];metrics=[];marks=[];size=[];chosen=[];loop=[];edge=[];index=[0]
    t0=time.monotonic()
    with ProcessPoolExecutor(workers,initializer=init,initargs=(src,)) as pool,Output(dest) as store:
        store.masks=Writer(dest,store.stack)
        for n,(out,array,records) in enumerate(pool.map(one,rows,chunksize=4),1):
            store.write(out);metrics.append(array);masks=[];values=[];time_cost=[]
            for zone_entries,w,q,d in records:
                for pixels,flags,f,e in zone_entries:
                    edge.extend((len(size),u,v) for u,v in e)
                    size.append(pixels);chosen.append(flags);loop.append(f)
                index.append(len(size))
                masks.append(w);values.append(q);time_cost.append(d)
            marks.append(masks);summary.append(values);perf.append(time_cost)
            if n%800==0:print('allowance',area,s,n,len(size),round(time.monotonic()-t0,1),round(space(11),2),flush=True)
        assert len(index)==len(rows)*len(MODELS)+1 and store.nrows==len(rows)*len(NAMES)
        marks=np.asarray(marks,'<u8')
        assert np.array_equal(marks[:,:,-1],cuts)
        args={k:np.array([v.get(k,v['split']) for v in rows]) for k in ['id','ds','group','split','original_split']}
        file=dest/'facts.npz'
        np.savez_compressed(file,**args,names=NAMES,models=MODELS,caps=CAPS,columns=FIELDS,measures=np.stack(metrics),
            index=np.int32(index),changed=np.int32(size),selected=np.uint8(chosen),forced=np.array(loop,'<u8'),
            edge=np.array(edge,'<i4').reshape(-1,3),blocks=marks,benefit=np.int32(summary),
            benefit_fields=['retained','greedy','additive'],work=np.array(perf,'<i8'),work_fields=['ns','shared','states','options'])
        store.finish(dict(trial=trial,seal=mark,area=area,seed=s,source=str(src),images_solved=len(rows)*len(MODELS),
            zones=len(size),edges=len(edge),methods=NAMES,facts=sha(file),seconds=time.monotonic()-t0,workers=workers))
    print('solved',area,s,len(rows),round(time.monotonic()-t0,2),flush=True)
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--trial',action='store_true')
    p.add_argument('--workers',type=int,default=5)
    p.add_argument('--seeds',type=int,nargs='+',choices=SEEDS,default=SEEDS)
    a=p.parse_args();sig='trial' if a.trial else seal()
    for ext,s,source in sources():
        if s in a.seeds:run(ext,s,source,sig,a.trial,a.workers)
