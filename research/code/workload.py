"""Post hoc spatial workload comparisons. No retraining, new masks or execution-time estimates.
Use --write to construct the archived products once. For an unpacked release run without arguments,
or use --compact to verify the stored compact matrices and tables without the bulky prediction logs.
"""
from journal_verify import ROOT,rows,read,sha,SEEDS
from review_quota import admission,choose,unit
from collections import defaultdict
import json,sys,math,csv,io
import numpy as np
D='results/audit/inspection/'
PLAN=read('code/workload_plan.json')
M=PLAN['proposals']
C=PLAN['controls']
ALL=['bicubic']+M+C[1:]
FIELDS=PLAN['metrics']
RULES=['blocks_uniform','frames_uniform','blocks_light']
ID=['DeepCrack','CRACK500','S2DS']
EXT=['SZCrack','SegCODEBRIM','UAV-CrackX']
P=['source_val','CFD']+ID+EXT+['PaveCrack1300','Concrete400_train','Concrete400_validation','LSU_test']
COHORTS={k:[k] for k in P}
COHORTS.update(ID=ID,OOD=EXT,ALL=ID+EXT)
def label(ds,part,original):
    if ds in ('Concrete400','LSU'):return ds+'_'+original
    if part in ('dev','val'):return 'CFD' if part=='dev' else 'source_val'
    assert part in ('test','external')
    return ds
def workload_files(phase,s):
    prefix=D+phase+'_'+str(s)
    archive=prefix+'.npz'
    meta=read(prefix+'.json')
    assert meta['archive']==sha(archive)
    with np.load(ROOT/archive) as data:
        assert data['methods'].tolist()==M+['protect_cp']
        assert data['names'][0]=='selected'
        ids=data['id'].tolist()
        tags=list(map(label,*[data[h].tolist() for h in ('ds','split','original_split')]))
        k=np.asarray([[int(v).bit_count() for v in line] for line in data['values'][:,:,0]],dtype='u1')
        bits=data['state'];assert not k[:,5].any()
    dest='results/'+('acquisition/' if phase=='acquisition' else '')+f'certified/{s}/images.csv.gz'
    return ids,tags,k[:,:5],bits,dest
def matrix(s,compact,write):
    parts=[workload_files(t,s) for t in ['original','acquisition']]
    ids=sum([p[0] for p in parts],[]);where=sum([p[1] for p in parts],[])
    costs=np.concatenate([p[2] for p in parts])
    assert len(ids)==len(set(ids))==7179 and set(where)==set(P)
    d=D+'workload_'+str(s)+'.npz'
    if not compact:
        seen=set();payload=np.empty((len(ids),len(ALL),len(FIELDS)),'f8')
        index={v:i for i,v in enumerate(ids)}
        for _,_,_,_,source in parts:
            for r in rows(source):
                m=r['method']
                if m not in ALL:continue
                i=index[r['id']];j=ALL.index(m)
                assert (i,j) not in seen
                seen.add((i,j))
                payload[i,j]=[float(r[c] or 'nan') for c in FIELDS]
        assert len(seen)==len(ids)*len(ALL)
        if write and not (ROOT/d).exists():
            np.savez_compressed(ROOT/d,z=payload,id=ids,method=ALL,fields=FIELDS)
    with np.load(ROOT/d) as t:
        assert t['id'].tolist()==ids and t['method'].tolist()==ALL and t['fields'].tolist()==FIELDS
        z=t['z']
        if not compact:np.testing.assert_array_equal(z,payload)
    assert z.shape==(7179,8,10) and np.all(np.isfinite(z[:,:,[0,1,4,5,6,7,8,9]]))
    assert np.all(np.isnan(z)==np.isnan(z[:,0:1]))
    assert not z[:,0,6:].any() and not z[:,-2:,7:].any()
    # Independent packed-bit counts from the inspection archive, by item and proposal.
    state=np.concatenate([p[3] for p in parts])
    def pop(x):
        b=np.ascontiguousarray(x).view('u1').reshape(*x.shape,-1)
        return np.unpackbits(b,axis=-1).sum(-1,dtype=int)
    for a,b in [(0,6),(1,8)]:
        prior=state[:,0:1,a];current=state[:,:,a]
        for ix,delta in [(b,current&~prior),(b+1,prior&~current)]:
            np.testing.assert_array_equal(z[:,:7,ix],pop(delta))
    return np.array(where),costs,z,[p[4] for p in parts]+[d]
def expected(k,cost,rule):
    n=len(k)
    prob=np.asarray(admission(k.tolist(),rule,int(cost)),float)
    assert np.all((prob>=0)&(prob<=1)) and np.all(prob[k==0]==1)
    hist=np.bincount(k,minlength=65)
    units=(np.arange(65)>0).astype(int) if rule=='frames_uniform' else np.arange(65)
    totals=hist*units
    if rule=='blocks_light':
        used=np.cumsum(totals)-totals
        by_k=np.clip((cost-used)/np.maximum(1,totals),0.,1.)
        by_k[0]=1
    else:
        by_k=np.ones(65)
        if totals.sum():by_k[1:]=cost/totals.sum()
    assert np.allclose(prob,by_k[k],rtol=0,atol=1.e-14)
    paid=float(prob@units[k])
    assert abs(paid-cost)<1.e-8
    return prob
def collect(where,k,z):
    buckets={h:np.flatnonzero(where==h) for h in P}
    masks={h:np.concatenate([buckets[i] for i in keys]) for h,keys in COHORTS.items()}
    assert len(masks['ALL'])==4502 and len(masks['ID'])==1454 and len(masks['OOD'])==3048
    caps=[];fixed=[];paired=[];per={}
    def pack(cost,prob,x):
        valid=np.isfinite(x)
        summed=np.nansum(x,axis=0)
        d=valid.sum(0)
        return np.concatenate(([len(x),prob.sum(),prob@cost,prob@(cost>0)],
                np.divide(summed[:6],np.maximum(d[:6],1),out=np.full(6,np.nan),where=d[:6]>0),summed[6:]))
    def assess(label,k0,prob,a,h):
        return pack(k0,prob,a+prob[:,None]*(h-a))
    def fmt(q):
        return dict(zip(['images','accepted','blocks','frames']+FIELDS,q,strict=True))
    for tag,sel in masks.items():
        n=len(sel)
        base=z[sel,0]
        for method in C:
            fixed.append(dict(scope=tag,method=method,**fmt(pack(np.zeros(n),np.ones(n),z[sel,ALL.index(method)]))))
        for j,method in enumerate(M):
            a=k[sel,j].astype('i8');y=z[sel,1+j]
            # Accumulate cost histograms and changes on the native metric scale.
            valid=np.isfinite(base).sum(0)
            denom=np.r_[np.maximum(1,valid[:6]),np.ones(4)]
            diff=np.nan_to_num((y-base)/denom)
            gain=np.zeros((65,len(FIELDS)));np.add.at(gain,a,diff)
            gain=np.cumsum(gain,axis=0)
            hist=np.bincount(a,minlength=65)
            totals=np.column_stack([np.full(65,n),np.cumsum(hist),np.cumsum(hist*np.arange(65)),np.cumsum(hist)-hist[0]])
            original=np.nansum(base,axis=0)/denom
            raw=np.column_stack([totals,gain+original])
            raw[:,4+np.flatnonzero(valid==0)]=np.nan
            for b,q in enumerate(raw):
                if b in [0,1,4,16,64]:
                    alt=assess(tag,a,(a<=b).astype(float),base,y)
                    np.testing.assert_allclose(q,alt,equal_nan=True,rtol=1.e-10,atol=1.e-8)
                caps.append(dict(scope=tag,method=method,cap=b,**fmt(q)))
    cp=M.index('crackpath')
    for index,other in enumerate(M[:-1]):
        for rule in RULES:
            accounts={}
            for j in [cp,index]:
                prob=np.zeros(len(where))
                for tag,sel in buckets.items():
                    units=k[sel][:,[cp,index]].astype(int)
                    if rule=='frames_uniform':units=units>0
                    credit=units.sum(0).min()
                    prob[sel]=expected(k[sel,j].astype('i8'),credit,rule)
                for tag,sel in masks.items():
                    q=assess(tag,k[sel,j].astype(float),prob[sel],z[sel,0],z[sel,1+j])
                    record=dict(scope=tag,competitor=other,rule=rule,method=M[j],**fmt(q))
                    paired.append(record)
                    at='frames' if rule=='frames_uniform' else 'blocks'
                    if tag in accounts:assert abs(record[at]-accounts[tag])<1.e-7
                    accounts[tag]=record[at]
                    per[tag,other,rule,M[j]]=q[4:]
    return caps,fixed,paired,per
def contrasts(series):
    records=[]
    for tag in COHORTS:
        for other in M[:-1]:
            for rule in RULES:
                d=np.array([g[tag,other,rule,'crackpath']-g[tag,other,rule,other] for g in series])
                assert d.shape==(3,len(FIELDS))
                for j,metric in enumerate(FIELDS):
                    a=d[:,j]
                    assert np.isfinite(a).all() or np.isnan(a).all()
                    mu=a.mean();sd=a.std(ddof=1);half=4.302652729696142*sd/math.sqrt(3.)
                    records.append(dict(scope=tag,competitor=other,rule=rule,metric=metric,delta=mu,
                        sd=sd,lo95=mu-half,hi95=mu+half,**{'seed_'+str(s):v for s,v in zip(SEEDS,a,strict=True)}))
    return records
def table(name,data,write):
    q='results/stats/workload_'+name+'.csv'
    if write and not (ROOT/q).exists():
        with (ROOT/q).open('x',encoding='utf8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(data[0]),lineterminator='\n')
            w.writeheader()
            for row in data:
                w.writerow({k:(('%.14g'%v) if np.isfinite(v) else '') if isinstance(v,(float,np.floating)) else v for k,v in row.items()})
    for a,b in zip(data,rows(q),strict=True):
        assert set(a)==set(b)
        for k,v in a.items():
            if isinstance(v,str):assert v==b[k]
            elif not np.isfinite(v):assert b[k]==''
            else:assert math.isclose(float(b[k]),v,rel_tol=1.e-9,abs_tol=1.e-8),(k,v,b[k])
    return q
def run(compact=False,write=False):
    if not __debug__ or compact and write:raise ValueError('Full data and enabled assertions required to build')
    archive=D+'workload_plan.json'
    lock=read(archive)
    for path,h in lock['files'].items():
        if compact and path.endswith('images.csv.gz') and not (ROOT/path).is_file():continue
        assert h==sha(path)
    controls={};projection={};tables={};series=[]
    bundle={'caps':[],'controls':[],'matched':[]}
    for s in SEEDS:
        where,k,z,files=matrix(s,compact,write)
        assert all(f in lock['files'] for f in files[:-1])
        projection[files[-1]]=sha(files[-1])
        a,b,c,g=collect(where,k,z)
        for name,body in zip(bundle,(a,b,c),strict=True):
            bundle[name].extend(dict(seed=s,**r) for r in body)
        series.append(g)
    bundle['effects']=contrasts(series)
    out=dict(verified_seed_images=3*7179,policies=len(RULES),integer_fixtures=unit(),
             rows={t:len(d) for t,d in bundle.items()})
    assert out['rows']==dict(caps=14625,controls=135,matched=1080,effects=1800)
    for n,v in bundle.items():
        q=table(n,v,write)
        tables[q]=sha(q)
    note=dict(plan=sha(archive),results=out,compact=projection,tables=tables,code={s:sha(s) for s in ('code/review_quota.py','code/workload.py')})
    file=D+'workload.json'
    if write and not (ROOT/file).exists():(ROOT/file).write_text(json.dumps(note,indent=2)+'\n',encoding='utf8')
    assert read(file)==note
    return out
if __name__=='__main__':print(run('--compact' in sys.argv,'--write' in sys.argv))
