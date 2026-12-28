"""Freeze the main masks. Evaluate two more definitions and exact bounds under the stricter one."""
from common import *
from coherent_lock import AUD,MAIN,ORIGINAL,OPS,METHODS as FIXED,seal,sha
from coherent_raster import Raster,test
from frontier_read import METHODS,ORACLES,measures,load_case,solve
from frontier_eval import compress
from operation_review import edited,labels
from predictions import Reader
from metrics import reference
from _coherent import links
from _frontier import solve as solve_cpp
from concurrent.futures import ProcessPoolExecutor
import argparse,cv2,pandas as pd
cv2.setNumThreads(0)
def subset(a,b):
    return not (a&~b)
def run(job):
    seed,trial,lock=job
    dest=Path('tmp/coherent') if trial else AUD
    dest.mkdir(parents=True,exist_ok=True)
    files=[dest/(str(seed)+k) for k in ('.npz','.csv.gz','_fixed.csv.gz')]
    done=dest/(str(seed)+'.json')
    if not trial and done.exists():
        d=read_json(done)
        assert d['seal']==lock and d['files']=={str(f):sha(f) for f in files}
        return d
    with np.load(ORIGINAL/f'{seed}.npz') as z:old=dict(z)
    ops=OPS/str(seed)
    with np.load(ops/'candidates.npz') as f:d={k:f[k] for k in ('id','n','offset','plan')}
    ids={str(uid):k for k,uid in enumerate(d['id'])}
    raw=MAIN/str(seed)
    src={v['id']:v for v in select(['test','external'])}
    chosen=[];fixed=[];mem=bytearray();ptr=[0]
    retained=[];start=time.monotonic()
    count=edges=checks=route_checks=0
    meta=pd.read_csv(raw/'images.csv.gz',usecols=['id','method','p11','p10','p01','n11','n10','n01'])
    meta=meta[meta.method.isin(FIXED)].set_index(['id','method'])
    assert meta.index.is_unique
    freq={}
    with Reader(raw) as reader,(ops/'regions.zst').open('rb') as stream:
        for i,uid in enumerate(old['id'].tolist()):
            r=src[uid];name=r['ds'];freq[name]=freq.get(name,0)+1
            if trial and freq[name]>trial:continue
            retained.append(i)
            j=ids[uid];n=int(d['n'][j])
            a=reader.read(uid,'bicubic');op=labels(stream,d['offset'],j)
            y=read_pair(r)[1];ref=reference(y)
            direct=Raster(y.shape,ref.paths(),ref.coords())
            area=int(y.sum())
            prior_pos,prior_neg,fp,fn=load_case(old,i,n)
            result=links(a,op,y,ref.paths(),ref.coords(),n)
            pos,neg=result.T
            assert len(pos)==1<<n and max(pos)<(1<<direct.p) and max(neg)<(1<<direct.n)
            assert not (prior_neg & ~neg).any()
            inc=old['inc'][i,:,:n+1]
            assert list(inc[:,0])==[int((a&(1-y)).sum()),int(((1-a)&y).sum())]
            direction=0
            if n:
                add=(np.bincount(op.ravel(),weights=a.ravel(),minlength=n+1)[1:]==0)
                sign=np.where(add,1,-1)
                delta=np.stack([sign*np.bincount(op.ravel(),weights=m.ravel(),minlength=n+1)[1:]
                                for m in (1-y,y)])*np.array([[1],[-1]])
                assert np.array_equal(delta,inc[:,1:])
                direction=int((~add)@(1<<np.arange(n)))
            buf=np.zeros((1<<n,10))
            buf[:,6:8]=np.stack([fp,fn],axis=1);buf[:,8:]=result
            winners=solve_cpp(buf,area)
            if trial:assert np.array_equal(winners,solve(area,n,pos,neg,fp,fn))
            picks={m:(int(k),int(t)) for m,(k,t) in zip(ORACLES,winners,strict=True)}
            pick=dict(bicubic=0,**dict(zip(('crackpath','pair','independent'),map(int,d['plan'][j]),strict=True)))
            for m in ('bicubic','independent','pair','crackpath'):picks[m]=(pick[m],1)
            def outcome(k):return measures(area,buf[k,[8,9,6,7]],buf[0,[8,9,6,7]])
            k=pick['crackpath']
            picks['veto']=(k if outcome(k)['joint_ok'] else 0,1)
            assert tuple(picks)==METHODS
            visited={}
            desc=dict(id=uid,group=r['group'],seed=seed,ds=name,split=r['split'],n=n,area=area,P=direct.p,N=direct.n)
            for m,(k,eligible) in picks.items():
                if k not in visited:
                    mask=edited(a,op,k);out=direct.evaluate(mask)
                    assert out[3:]==tuple(result[k]),(uid,m,k,out,tuple(result[k]))
                    assert out[:2]==(prior_pos[k],prior_neg[k]),(uid,m,k,'nearest')
                    assert int((mask&(1-y)).sum())==fp[k] and int(((1-mask)&y).sum())==fn[k]
                    visited[k]=(mask,out)
                chosen.append(dict(**desc,method=m,bits=k,edits=k.bit_count(),eligible=eligible,**outcome(k)))
            checks+=len(visited);route_checks+=len(visited)*(direct.p+direct.n)
            for m in FIXED:
                mask=reader.read(uid,m)
                if m in pick:
                    prev,out=visited[pick[m]]
                    assert np.array_equal(mask,prev)
                else:
                    out=direct.evaluate(mask);checks+=1;route_checks+=direct.p+direct.n
                if m=='bicubic':base=out
                if m=='union':
                    assert np.array_equal(a|reader.read(uid,'real'),mask)
                    assert all(subset(base[k],out[k]) for k in (2,3,4))
                prev=meta.loc[(uid,m)]
                for col,k in [('p',0),('n',1)]:
                    assert [int(prev[col+t]) for t in ('11','10','01')]==[(base[k]&out[k]).bit_count(),
                        (base[k]&~out[k]).bit_count(),(out[k]&~base[k]).bit_count()],(uid,m,col)
                fixed.append(dict(**desc,method=m,far=direct.far,delete_bits=direction,nearest_p=out[0],
                                  nearest_n=out[1],loose_p=out[2],common_p=out[3],any_n=out[4]))
            count+=1<<n;edges+=n*(1<<n)//2
            mem.extend(compress(pos,neg));ptr.append(len(mem))
            if len(retained)%400==0:
                space(11)
                print(seed,len(retained),count,checks,round(time.monotonic()-start,1),flush=True)
    if not trial:assert len(retained)==5801 and count==read_json(ORIGINAL/f'{seed}.json')['subsets']
    np.savez_compressed(files[0],id=old['id'][retained],inc=old['inc'][retained],
             offset=np.asarray(ptr,np.int64),blob=np.frombuffer(mem,dtype=np.uint8))
    for f,v in zip(files[1:],(chosen,fixed)):
        pd.DataFrame(v).to_csv(f,index=False,float_format='%.16g',compression={'method':'gzip','compresslevel':5,'mtime':0})
    r=dict(seed=seed,seal=lock,images=len(retained),subsets=count,covers=edges,explicit=checks,route_checks=route_checks,
           files={str(f):sha(f) for f in files})
    print(r,flush=True);write_json(done,r)
    return r
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--trial',type=int,default=0)
    p.add_argument('--workers',type=int,default=3)
    args=p.parse_args()
    slot='trial' if args.trial else seal()
    audit=test()
    seeds=[3407] if args.trial else list(SEEDS)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        summary=list(pool.map(run,[(s,args.trial,slot) for s in seeds]))
    if not args.trial:
        assert sum(r['subsets'] for r in summary)==232288281
        write_json(AUD/'unit.json',audit)
    print('coherent done',audit)
