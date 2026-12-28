"""Exploratory exact constraints on earlier masks. No training or adjustment of the frozen deployment."""
from common import *
from frontier_lock import AUD,EXH,OPS,RAW,seal,sha
from frontier_read import METHODS,ORACLES,solve,measures,additive
from metrics import reference
from predictions import Reader
from operation_review import labels,edited
from exhaustive_review import load,recover
from _frontier import utility,solve as solve_cpp
from concurrent.futures import ProcessPoolExecutor
from itertools import permutations
import pandas as pd,cv2,zlib,argparse
cv2.setNumThreads(0)
def compress(pos,neg):
    x=np.stack([pos,pos>>8,pos>>16,neg,neg>>8]).astype(np.uint8)
    return zlib.compress(x.tobytes(),4)
def native_check(base,op,ref,cc,bits,xx):
    z=edited(base,op,int(bits))
    raw,routes=ref.quick(z)
    expected=np.array(raw)[[0,1,2,3,4,5,7,8]]
    assert np.max(np.abs(expected-xx[bits,:8]))<1.e-13
    p=int(ref.details()[5])
    plus=sum(int(v[0])<<i for i,v in enumerate(routes[:p]))
    minus=sum(int(v[0])<<i for i,v in enumerate(routes[p:]))
    assert (plus,minus)==tuple(cc[bits,:2])
    return len(routes)
def check_order(xx,area):
    """For small sets only, enumerate all permutations of each subset instead of using a recurrence."""
    n=len(xx).bit_length()-1
    assert 0<=n<=6
    flags=[]
    for row in xx:
        flags.append(measures(area,row,xx[0]))
    ok=[v['joint_ok'] for v in flags]
    picks=[[] for _ in ORACLES]
    for k,v in enumerate(flags):
        bits=[1<<j for j in range(n) if (k>>j)&1]
        sequence=[]
        for order in permutations(bits):
            state=0;passed=True
            for b in order:
                state+=b
                if not ok[state]:passed=False;break
            sequence.append(passed)
        checks=[1,v['net_ok'],v['route_ok'],v['pixel_ok'],ok[k],ok[k] and all(ok[b] for b in bits),any(sequence),all(sequence),ok[k]]
        for i,x in enumerate(checks):
            if x:picks[i].append(k)
    def key(k,repair):
        v=flags[k]
        z=(v['iou'],v['repairs'],v['removed'],-v['broken'],-v['added'],-int(k).bit_count(),-k)
        return (z[1],z[0])+z[2:] if repair else z
    return np.array([[max(v,key=lambda k:key(k,i==8)),len(v)] for i,v in enumerate(picks)])
def unit():
    rng=np.random.default_rng(20263407)
    fixtures=0;sets=0;dimensions={}
    for n in range(7):
        for i in range(50):
            count=1<<n;area=0 if i%8==0 else int(rng.integers(1,100))
            vals=np.empty((count,4),dtype=np.int32)
            vals[:,0]=rng.integers(0,8,count)
            vals[:,1]=rng.integers(0,4,count)
            vals[:,2]=rng.integers(0,4,count)
            vals[:,3]=rng.integers(0,area+1,count)
            if i%7==0:vals[:,:2]=0
            table=np.zeros((count,10))
            table[:,[8,9,6,7]]=vals
            best=solve_cpp(table,area)
            assert np.array_equal(best,check_order(vals,area))
            assert np.array_equal(best,solve(area,n,*vals.T.copy()))
            fixtures+=1;sets+=count
    # Compare every expanded outcome and each route on independent random rasters.
    from operations import skeleton_fields,choose_ops
    ncases=0;nsets=0;routes=0
    for it in range(96):
        shape=(int(rng.integers(13,64)),int(rng.integers(15,64)))
        def draw():
            m=np.zeros(shape,np.uint8)
            for p,q in rng.integers([0,0],shape[::-1],size=(int(rng.integers(0,7)),2,2)):
                cv2.line(m,p,q,1,int(rng.integers(1,4)))
            return m
        y,a,b=draw(),draw(),draw()
        ref=reference(y)
        mask,_=choose_ops(a,b,skeleton_fields(a),skeleton_fields(b));mask[mask>7]=0
        n=int(mask.max())
        exact=utility(a,mask,y,ref.paths(),ref.coords(),n)
        c=exact[:,[8,9,6,7]].astype(np.int32)
        assert np.array_equal(solve_cpp(exact,int(y.sum())),solve(int(y.sum()),n,*c.T))
        for i in range(1<<n):routes+=native_check(a,mask,ref,c,i,exact)
        ncases+=1;nsets+=1<<n
    return dict(explicit_permutation_tables=fixtures,explicit_subsets=sets,random_masks=ncases,random_subsets=nsets,random_paths=routes)
def run_seed(job):
    seed,trial,locked=job
    folder=Path('tmp/frontier') if trial else AUD
    folder.mkdir(exist_ok=True,parents=True)
    result=folder/(str(seed)+'.csv.gz');stream=folder/(str(seed)+'.npz')
    record=folder/(str(seed)+'.json')
    if record.is_file() and not trial:
        x=read_json(record)
        assert x['sha']==sha(result) and x['obs']==sha(stream) and x['seal']==locked
        return x
    raw=EXH/str(seed)
    ops=OPS/str(seed)
    rows,offset=load(raw)
    with np.load(ops/'candidates.npz') as z:
        q={k:z[k] for k in ('id','n','offset')}
    lookup={k:j for j,k in enumerate(q['id'].tolist())}
    source={r['id']:r for r in select(['test','external'])}
    if trial:rows=pd.concat([rows.groupby('ds').head(trial),rows.nsmallest(4,'n')]).drop_duplicates('id')
    mem=bytearray();ptr=[0];inc=np.zeros((len(rows),2,15),dtype=np.int32)
    chosen=[];total=0;expanded=0;pathchecks=0;start=time.monotonic()
    with Reader(RAW/str(seed)) as reader,(ops/'regions.zst').open('rb') as regions,(raw/'utility.zst').open('rb') as v:
        for k,r in enumerate(rows.itertuples()):
            uid=r.id;j=lookup[uid];n=int(r.n)
            assert n==int(q['n'][j])
            x=source[uid];_,y=read_pair(x);ref=reference(y)
            a=reader.read(uid,'bicubic')
            op=labels(regions,q['offset'],j)
            results=utility(a,op,y,ref.paths(),ref.coords(),n)
            assert np.array_equal(results[:,0].astype('float32'),recover(v,offset,r.Index,n))
            assert results[:,1].max()-1.e-12<=r.best_iou<=results[:,1].max()+1.e-12
            area=int(y.sum());P,N=map(int,ref.details()[5:7])
            cc=results[:,[8,9,6,7]].astype(np.int32)
            pos,neg,fp,fn=cc.T
            assert pos.max()<1<<P and neg.max()<1<<N
            mem.extend(compress(pos,neg));ptr.append(len(mem))
            inc[k,:,0]=fp[0],fn[0]
            for h,column in enumerate((fp,fn)):
                inc[k,h,1:n+1]=column[1<<np.arange(n)]-column[0]
                assert np.array_equal(additive(inc[k,h,:n+1]),column)
            winners=solve_cpp(results,area)
            if trial:assert np.array_equal(winners,solve(area,n,pos,neg,fp,fn))
            picks={m:tuple(map(int,w)) for m,w in zip(ORACLES,winners,strict=True)}
            for m in ('bicubic','independent','pair','crackpath'):picks[m]=int(getattr(r,'bits_'+m)),1
            plan=picks['crackpath'][0]
            picks['veto']=(plan if measures(area,cc[plan],cc[0])['joint_ok'] else 0),1
            assert tuple(picks)==METHODS
            assert r.group==x['group'] and x['ds']==r.ds
            checked=set()
            for m,(bits,count) in picks.items():
                if bits not in checked:
                    pathchecks+=native_check(a,op,ref,cc,bits,results)
                    expanded+=1;checked.add(bits)
                z=measures(area,cc[bits],cc[0])
                assert z['iou']==results[bits,1]
                chosen.append(dict(id=uid,group=r.group,seed=seed,ds=r.ds,split=x['split'],n=n,area=area,P=P,N=N,method=m,
                            bits=bits,edits=int(bits).bit_count(),eligible=count,**z))
            total+=len(results)
            if k%500==499:
                space(10.75)
                print(seed,k+1,total,expanded,len(mem),round(time.monotonic()-start,2),flush=True)
    if not trial:
        assert len(rows)==5801 and total==read_json('results/audit/exhaustive.json')[str(seed)]['enumerated']
    data=pd.DataFrame(chosen)
    other=pd.read_csv(raw/'images.csv.gz',usecols=['method','id','tp','fp','fn','p01','n10','p10','n01'])
    for output in ('bicubic','independent','pair','crackpath'):
        table=other[other.method==output].set_index('id')
        mine=data[data.method==output].set_index('id')
        assert np.array_equal(mine[['tp','fp','fn','repairs','removed','broken','added']],
                table.loc[mine.index,['tp','fp','fn','p01','n10','p10','n01']])
    data.to_csv(result,index=False,float_format='%.16g',compression={'method':'gzip','compresslevel':5,'mtime':0})
    np.savez_compressed(stream,id=np.asarray(rows.id.tolist()),inc=inc,offset=np.array(ptr,dtype=np.int64),blob=np.frombuffer(mem,dtype=np.uint8))
    x=dict(seed=seed,images=len(rows),subsets=total,selected_rows=len(data),native_masks=expanded,route_decisions=pathchecks,seal=locked,
        sha=sha(result),obs=sha(stream))
    write_json(record,x);print(x,flush=True)
    return x
def run(trial,workers):
    locked=seal() if not trial else 'trial'
    check=unit()
    print('unit',check,flush=True)
    seeds=[3407] if trial else list(SEEDS)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        summaries=list(pool.map(run_seed,[(s,trial,locked) for s in seeds]))
    if not trial:
        assert sum(x['subsets'] for x in summaries)==232288281
        write_json(AUD/'unit.json',check)
    print('finished',len(summaries),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--trial',type=int,default=0)
    p.add_argument('--workers',type=int,default=3)
    a=p.parse_args();run(a.trial,a.workers)
