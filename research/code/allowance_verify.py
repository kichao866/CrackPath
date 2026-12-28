"""Portable verification of zone choices, full-cap parity and all 3,120 paired contrasts.
Uses NumPy and the standard library. --compact omits heavy raw predictions. --signs repeats all swaps.
"""
from journal_verify import read,rows,ROOT,sha,SEEDS
from integral_verify import partition
from allowance import solve,lower,bits,feasible
from background_verify import same
from collections import Counter
import numpy as np
import sys,math,json,hashlib
D='results/audit/allowance/'
S='results/stats/allowance_'
PROTOCOL=read('code/allowance_plan.json')
MODELS=PROTOCOL['proposals'];CAPS=PROTOCOL['caps'];MET=PROTOCOL['metrics']
M=MODELS+['veto_'+k for k in MODELS];PAIR=PROTOCOL['comparisons']
T=4.302652729696142
def lookup(s,key):
    u=list(rows(S+s+'.csv'))
    v={tuple(r[k] for k in key.split()):r for r in u}
    assert len(v)==len(u)
    return v
def validate_files(obj,compact):
    for file,h in obj.items():
        if not (ROOT/file).is_file() and compact:
            assert file.endswith(('masks.zst','paths.csv.gz','images.csv.gz','decisions.csv.gz','mask_index.csv.gz')),file
        else:assert sha(file)==h,file
def load(folder):
    with np.load(ROOT/folder,allow_pickle=False) as z:return {k:z[k] for k in z.files}
def decode(folder,area,s,compact,trial):
    z=load(folder+'facts.npz')
    cfg=read(folder+'complete.json')
    assert cfg['facts']==sha(folder+'facts.npz') and cfg['trial']==trial
    models=z['models'].tolist();ids=z['id'].tolist();names=z['names'].tolist();cap=z['caps'].tolist()
    cols=z['columns'].tolist();a=z['measures'];e=z['edge']
    assert models==MODELS and cap==CAPS and names==['bicubic']+[m+'_'+str(k) for m in models for k in cap]
    assert cols[:6]==MET[:6] and a.shape==(len(ids),22,11) and cfg['seed']==s
    assert len(set(ids))==len(ids)==cfg['images']
    old=load('results/audit/inspection/'+area+'_'+str(s)+'.npz')
    index={u:i for i,u in enumerate(old['id'])}
    sub=[index[u] for u in ids]
    for k in ('id','group','ds','split','original_split'):assert np.array_equal(old[k][sub],z[k])
    assert np.array_equal(old['values'][sub][:,[old['methods'].tolist().index(k) for k in models],0],z['blocks'][:,:,-1])
    if not compact:
        count=0
        for r in rows(folder+'images.csv.gz'):
            i,j=divmod(count,len(names))
            assert (r['id'],r['method'])==(ids[i],names[j])
            for col,value in zip(cols,a[i,j],strict=True):same(r[col],value)
            count+=1
        assert count==cfg['image_method_rows']
    idx=z['index'].tolist();weights=z['changed'].tolist();forces=z['forced'].tolist();flags=z['selected'].tolist()
    assert idx[-1]==len(weights)==len(forces)==len(flags)==cfg['zones']
    assert idx[0]==0 and len(idx)==len(ids)*3+1 and np.all(np.diff(idx)>=0)
    link=[[] for f in forces]
    for h,i,k in e.tolist():
        assert 0<=h<len(link) and 0<=i<k<64
        link[h].append((i,k))
    pairs=list(zip(forces,link,strict=True))
    assert len(e)==cfg['edges']
    out=np.zeros((len(ids),len(cap),len(M),10+len(cols)),float)
    labels=cols+['blocks','retained','greedy','additive','zones','proposal','referred','partial','nonempty','shared']
    for i in range(len(ids)):
        for j,key in enumerate(models):
            l,h=idx[i*3+j:i*3+j+2];w=weights[l:h];req=pairs[l:h]
            ans,covers,info=solve(w,req)
            greedy,add=lower(w,covers)
            assert z['work'][i,j,1:].tolist()==[info[q] for q in ('shared','states','options')]
            assert z['work'][i,j,0]>0
            total=sum(w)
            for t,k in enumerate(cap):
                take=sum(1<<(b-l) for b in range(l,h) if flags[b]>>t&1)
                cert=int(z['blocks'][i,j,t]);cost=cert.bit_count();val=sum(w[q] for q in bits(take))
                assert cost<=k and feasible(take,cert,req)
                assert ans[k]==(val,take,cert) and val>=max(greedy[k],add[k])
                assert z['benefit'][i,j,t].tolist()==[val,greedy[k],add[k]]
                out[i,t,j]=[*a[i,names.index(key+'_'+str(k))],cost,val,greedy[k],add[k],len(w),total,cost>0,0<val<total,val>0,info['shared']]
                allcost=ans[-1][-1].bit_count()
                feasible_full=allcost<=k
                out[i,t,j+3]=[*a[i,names.index(key+'_64') if feasible_full else 0],allcost if feasible_full else 0,total if feasible_full else 0,
                           np.nan,np.nan,len(w),total,feasible_full and allcost>0,0,feasible_full and total>0,info['shared']]
                if feasible_full or val==0:
                    assert np.allclose(out[i,t,j,:len(cols)],a[i,names.index(key+'_64') if feasible_full else 0],equal_nan=True)
    return z,out,labels
def average(v):
    t=v[np.isfinite(v)]
    return t.mean() if len(t) else np.nan
def intervals(v):
    m=average(v);d=v.std(ddof=1)
    return [m,d,m-T*d/math.sqrt(3),m+T*d/math.sqrt(3)]
def reversals(z,results,check):
    k,m=z.shape;assert m==240
    valid=np.any(np.isfinite(z),axis=0)
    exact=k<=16;n=2**k if exact else 19999
    extreme=np.array([int(r['extreme']) for r in results])
    assert all(int(r['exact'])==int(exact) and int(r['swaps'])==n for r in results)
    assert np.all((extreme>=0)&(extreme<=n))
    if check:
        rng=np.random.default_rng(261117);digest=hashlib.sha256()
        value=np.nan_to_num(z)
        reference=np.abs(value.sum(0))-1.e-11*np.maximum(1.,np.abs(value).sum(0))
        actual=np.zeros(m,np.int64)
        for lo in range(0,n,1024):
            num=min(1024,n-lo)
            if exact:b=((np.arange(lo,lo+num)[:,None]&(1<<np.arange(k)))>0).astype(np.int8)
            else:b=rng.integers(0,2,size=(num,k),dtype=np.int8)
            digest.update(np.packbits(b,bitorder='little').tobytes())
            samples=2.*(b.astype('float64')@value)-value.sum(0)
            actual+=(np.abs(samples)>=reference).sum(axis=0)
        assert all(r['bitstream']==digest.hexdigest() for r in results)
        assert np.array_equal(actual,extreme),(np.where(actual!=extreme),k)
    p=(extreme+int(not exact))/(n+int(not exact))
    p[~valid]=1.
    peak=0.
    for j,i in enumerate(np.argsort(p)):
        peak=max(peak,min(1.,(m-j)*p[i]))
        same(p[i] if valid[i] else None,results[i]['p_two_sided'])
        same(peak if valid[i] else None,results[i]['p_holm'])

def verify_scope(scope,groups,dat,keys,tables,draw):
    val,mean,contr=tables
    for j,key in enumerate(M):
        for i,c in enumerate(CAPS):
            part=dat[:,:,i,j]
            rows_by_seed=[]
            for h,s in enumerate(SEEDS):
                raw=val.pop((scope,str(c),key,str(s)));rows_by_seed.append(raw)
                same(raw['n_images'],len(groups));same(raw['groups'],len(set(groups)))
                for k,vec in zip(keys,part[:,h].T,strict=True):
                    same(raw[k],average(vec))
                    if k+'_total' in raw:same(raw[k+'_total'],vec.sum())
                y=part[:,h,keys.index('proposal')].sum()
                same(raw['pixel_share'],part[:,h,keys.index('retained')].sum()/y if y else np.nan)
                same(raw['max_blocks'],part[:,h,keys.index('blocks')].max())
                assert float(raw['max_blocks'])<=c
            summary=mean.pop((scope,str(c),key))
            for k in keys+['pixel_share','micro_iou','time_ms']:
                v=np.array([float(r[k] or 'nan') for r in rows_by_seed])
                if np.isfinite(v).sum() not in (0,3):continue
                for name,x in zip(['mean','sd','lo95','hi95'],intervals(v),strict=True):same(summary[k+'_'+name],x)
    _,code=np.unique(groups,return_inverse=True)
    test=[];rows0=[]
    for i,k in enumerate(CAPS[:-1]):
        for u,b in PAIR:
            d=dat[:,:,i,M.index(u)]-dat[:,:,i,M.index(b)]
            for metric in MET:
                v=d[:,:,keys.index(metric)]
                r=contr.pop((scope,str(k),u,b,metric));rows0.append(r)
                valid=np.isfinite(v).all(1)
                n=np.bincount(code,weights=valid)
                sums=np.bincount(code,weights=np.where(valid,v.mean(1),0.))
                z=np.divide(sums,n,out=np.full_like(n,np.nan),where=n>0)
                same(r['images'],valid.sum());same(r['groups'],(n>0).sum());same(r['drawn'],len(z))
                test.append(z)
                if not valid.any():assert not r['delta'];continue
                seeds=v[valid].mean(0)
                for s,x in zip(SEEDS,seeds,strict=True):same(r['seed_'+str(s)],x)
                for f,x in zip(['delta','sd','lo95','hi95'],intervals(seeds),strict=True):same(r[f],x)
                same(r['scene_delta'],average(z))
    reversals(np.array(test).T,rows0,draw)
def run(trial,compact,draw,write):
    global S
    path='tmp/allowance_trial/' if trial else 'results/allowance/'
    if trial:S=path+'tables/allowance_'
    if not trial:
        for k in ['design','seal']:validate_files(read(D+k+'.json')['files'],compact)
        replay=read(D+'replay.json');extra=read(D+'checked.json');analysis=read(D+'analysis.json')
        assert analysis['seal']==extra['seal']==replay['seal']==sha(D+'seal.json')
        for k in ('files','tables'):validate_files(analysis[k],compact)
        for key,d in replay['details'].items():
            assert d['replay']==sha(D+'recomputed/'+key+'.json') and d['proof']==sha(D+'integrity/'+key+'.json')
            attest=read(D+'integrity/'+key+'.json')
            validate_files({d['folder']+'/'+k:h for k,h in attest['sha256'].items()},compact)
    raw=lookup('seeds','scope cap method seed')
    summary=lookup('summary','scope cap method')
    effects=lookup('effects','scope cap method control metric')
    assert (len(raw),len(summary),len(effects))==(1638,546,3120)
    for r in rows(S+'directions.csv'):
        base=r['control'];assert r['scope']=='ALL' and r['cap']=='2'
        d={k:float(effects['ALL','2','crackpath',base,k]['delta'] or 'nan') for k in MET}
        for k in d:same(r[k],d[k])
        ok=d['iou']>0 and d['utility']>0 and d['connected']>=0 and d['false_link']<=0 and (base!='veto_crackpath' or d['retained']>0)
        same(r['passes'],int(ok))
    cnt=Counter()
    for area in ['original','acquisition']:
        grids=[];details=[]
        for s in SEEDS:
            folder=path+area+'/'+str(s)+'/'
            z,arr,labels=decode(folder,area,s,compact,trial)
            if grids:assert all(np.array_equal(z[k],grids[0][k]) for k in ['id','ds','group','original_split'])
            grids.append(z);details.append(arr)
            a=z['measures'][:,1:]
            cnt.update(images=len(arr),zones=len(z['changed']),checked=len(arr)*21,
                       broken=int(a[:,:,8].sum()),false=int(a[:,:,9].sum()),removed=int(a[:,:,10].sum()))
        cube=np.stack(details,axis=1)
        for label,ix in partition(area=='acquisition',grids[0]).items():
            if label in ('source_val','CFD'):continue
            verify_scope(label,grids[0]['group'][ix],cube[ix],labels,(raw,summary,effects),draw)
    assert not raw and not summary and not effects
    record=dict(**cnt,tests=3120,seed_cells=1638)
    if not trial:
        for k in ['images','checked','broken','false','removed']:assert cnt[k]==extra[k]
        assert replay['images']==cnt['images']==21537 and cnt['checked']==452277
        assert replay['rows']==473814
        record.update(rows=replay['rows'],paths=replay['paths'],integer_programs=extra['integer_programs'],
                 **{k:sha(D+k+'.json') for k in ['analysis','checked','replay','seal']})
        if write:
            assert not compact and draw
            p=ROOT/D/'verified.json';tmp=p.with_suffix('.part')
            tmp.write_text(json.dumps(record,indent=2));tmp.replace(p)
        else:assert record==read(D+'verified.json')
    print('allowance verified',record,flush=True)
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Requires assertions')
    run('--trial' in sys.argv,'--compact' in sys.argv,'--signs' in sys.argv,'--write' in sys.argv)
