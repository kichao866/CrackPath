"""Review a label-based benchmark. Compact mode needs only the standard library.
The full verifier uses NumPy. It does not read input photography, C++ extensions or GPU files.
"""
from pathlib import Path
import argparse,csv,gzip,math,hashlib,json,zlib
from functools import lru_cache
from collections import defaultdict,Counter
ROOT=Path(__file__).resolve().parent.parent
BASE=ROOT/'results/audit/frontier'
PLAN=json.loads((ROOT/'code/frontier_plan.json').read_text(encoding='utf-8'))
ORACLES=tuple(PLAN['constraints'])
METHODS=ORACLES+tuple(PLAN['comparison'])
SEEDS=(42,3407,2026)
LABELS=('unrestricted','net','route','pixel','joint','singleton','sequence','all_orders','repairs')
assert LABELS==ORACLES and __debug__
def sha(file):
    with file.open('rb') as f:
        h=hashlib.sha256()
        while part:=f.read(8<<20):h.update(part)
    return h.hexdigest()
@lru_cache(16)
def lattice(n):
    import numpy as np
    q=np.arange(1<<n,dtype=np.int32)
    degrees=np.array([i.bit_count() for i in range(len(q))],np.uint8)
    powers=1<<np.arange(n,dtype=np.int32)
    prev=[]
    for k in range(1,n+1):
        layer=q[degrees==k]
        active=np.nonzero(layer[:,None]&powers)[1].reshape(len(layer),k)
        prev.append((layer,layer[:,None]^powers[active]))
    return q,degrees,powers,prev
def ones(a):
    import numpy as np
    if hasattr(np,'bitwise_count'):return np.bitwise_count(a)
    return np.unpackbits(a.view(np.uint8).reshape(len(a),-1),axis=1).sum(1)
def additive(values):
    import numpy as np
    v=np.empty(1<<(len(values)-1),dtype=np.int32)
    v[0]=values[0]
    for j,a in enumerate(values[1:]):
        k=1<<j
        v[k:k*2]=v[:k]+a
    return v
def load_case(source,i,n):
    import numpy as np
    start,end=map(int,source['offset'][i:i+2])
    raw=zlib.decompress(source['blob'][start:end])
    assert len(raw)==5*(1<<n)
    a=np.frombuffer(raw,dtype=np.uint8).reshape(5,-1).astype(np.int32)
    pos=a[0]+256*a[1]+65536*a[2]
    neg=a[3]+256*a[4]
    fp,fn=[additive(x) for x in source['inc'][i,:,:n+1]]
    return pos,neg,fp,fn
def solve(area,n,pos,neg,fp,fn):
    """Independent array DP in Hamming layers, versus ascending integer DP in C++."""
    import numpy as np
    idx,size,singles,layers=lattice(n)
    r,b,d,f=ones(pos&~pos[0]),ones(pos[0]&~pos),ones(neg[0]&~neg),ones(neg&~neg[0])
    net=(r>=b)&(d>=f)
    route=(b==0)&(f==0)
    pixel=(fp<=fp[0])&(fn<=fn[0])
    joint=route&pixel
    single=joint&((idx&int(singles[~joint[singles]].sum()))==0)
    seq=joint.copy();all_orders=joint.copy()
    for level,pre in layers:
        seq[level]&=seq[pre].any(1)
        all_orders[level]&=all_orders[pre].all(1)
    assert not (all_orders&(~seq|~single)).any()
    assert fp.min()>=0 and fn.min()>=0 and fn.max()<=area and fp.max()<=512**2-area
    # Distinct fractions in this grid differ by at least 1 / (512^2)^2.
    denom=area+fp
    iou=np.divide(area-fn,denom,out=np.ones(len(idx)),where=denom>0)
    def choose(mask,repair=False):
        keys=[(iou,1),(r,1),(d,1),(b,0),(f,0),(size,0)]
        if repair:keys[:2]=keys[1::-1]
        rem=idx[mask]
        for key,hi in keys:
            if len(rem)==1:break
            a=key[rem];best=a.max() if hi else a.min()
            rem=rem[a==best]
        return int(rem[0])
    flags=(idx>=0,net,route,pixel,joint,single,seq,all_orders,joint)
    return np.array([(choose(flag,k==8),int(flag.sum())) for k,flag in enumerate(flags)],dtype=np.int32)
def measures(area,post,base):
    pos,neg,fp,fn=map(int,post);p0,n0,fp0,fn0=map(int,base)
    tp=int(area)-fn
    assert tp>=0 and fp>=0 and fn>=0
    iou=tp/(area+fp) if area+fp else 1.
    repairs=(pos&~p0).bit_count();removed=(n0&~neg).bit_count()
    broken=(p0&~pos).bit_count();added=(neg&~n0).bit_count()
    route=not (broken or added)
    pixel=fp<=fp0 and fn<=fn0
    return dict(iou=iou,tp=tp,fp=fp,fn=fn,positive=int(pos),negative=int(neg),repairs=repairs,removed=removed,broken=broken,added=added,
        net_ok=int(repairs>=broken and removed>=added),route_ok=int(route),pixel_ok=int(pixel),joint_ok=int(route and pixel))
def records(seed,base=BASE):
    with gzip.open(base/(str(seed)+'.csv.gz'),'rt',encoding='utf-8-sig') as f:
        rd=csv.DictReader(f)
        for row in rd:
            data=[row]+[next(rd) for _ in METHODS[1:]]
            assert tuple(r['method'] for r in data)==METHODS
            fields=('id','group','ds','seed','split','n','area','P','N')
            assert all(all(r[k]==row[k] for k in fields) and int(r['seed'])==seed for r in data)
            yield {r['method']:r for r in data}
def verify_seed(seed,full,base=BASE):
    if full:
        import numpy as np
        with np.load(base/(str(seed)+'.npz')) as r:source=dict(r)
        assert source['offset'][0]==0 and source['offset'][-1]==len(source['blob'])
    total=0;seen=set();sums=defaultdict(Counter)
    def values(r):return tuple(int(r[k]) for k in ['positive','negative','fp','fn'])
    for i,rows in enumerate(records(seed,base)):
        ref=rows['bicubic'];uid=ref['id']
        assert uid not in seen and int(ref['bits'])==0
        seen.add(uid);n=int(ref['n']);area=int(ref['area'])
        total+=1<<n
        base_m=values(ref)
        if full:
            assert source['id'][i]==uid
            observed=load_case(source,i,n)
            best=solve(area,n,*observed)
            assert np.array_equal(best,np.array([[int(rows[m]['bits']),int(rows[m]['eligible'])] for m in ORACLES])),uid
        for m,r in rows.items():
            k=int(r['bits'])
            assert 0<=k<1<<n and 0<=int(r['positive'])<1<<int(ref['P']) and 0<=int(r['negative'])<1<<int(ref['N'])
            if full:assert values(r)==tuple(int(t[k]) for t in observed)
            v=measures(area,values(r),base_m)
            for name,a in v.items():
                assert abs(float(r[name])-a)<2.e-12,(uid,m,name)
            if m in ORACLES:
                assert 1<=int(r['eligible'])<=1<<n
            if m in ORACLES[4:] or m=='veto':assert v['joint_ok']
            ds=ref['ds']
            for label in ([ds,'ALL','ID' if ref['split']=='test' else 'OOD'] if ds!='PaveCrack1300' else [ds]):
                for pop in ['all']+(['positive'] if area else [])+(['both'] if int(r['P']) and int(r['N']) else []):
                    sums[label,pop,m].update({a:v[a] for a in ('tp','fp','fn','iou','repairs','removed','broken','added','joint_ok')})
                    sums[label,pop,m]['images']+=1
        expected=rows['crackpath'] if int(rows['crackpath']['joint_ok']) else ref
        assert expected['bits']==rows['veto']['bits']
        for a,b in [('unrestricted','net'),('net','route'),('route','joint'),('pixel','joint'),('joint','sequence'),
                    ('joint','singleton'),('singleton','all_orders'),('sequence','all_orders'),('joint','repairs'),('joint','veto'),('veto','bicubic')]:
            assert float(rows[a]['iou'])>=float(rows[b]['iou']) and int(rows[a]['eligible'])>=int(rows[b]['eligible']),(uid,a,b)
        assert int(rows['repairs']['repairs'])>=int(rows['joint']['repairs'])
    assert len(seen)==5801
    if full:assert len(source['id'])==len(seen)
    with (ROOT/'results/stats/frontier_seeds.csv').open(encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            if int(r['seed'])!=seed:continue
            a=sums.pop((r['scope'],r['population'],r['method']))
            assert a['images'] and a['images']==int(r['images'])
            for k in ('tp','fn','fp','repairs','removed','added','broken','joint_ok'):assert a[k]==int(r[k]),k
            assert abs(a['iou']/a['images']-float(r['iou']))<2.e-10
    assert not sums
    print('checked',seed,len(seen),total,'full lattice' if full else 'selected summaries',flush=True)
    return len(seen),total
def verify(compact=False):
    checks=json.loads((BASE/'checks.json').read_text(encoding='utf-8'))
    for name in ('plan.json','seal.json','checks.json'):
        record=json.loads((BASE/name).read_text(encoding='utf-8'))
        for k,v in record['files'].items():
            if compact and not (ROOT/k).is_file():
                assert Path(k).suffix in {'.npz','.zst','.gz'}
                continue
            assert sha(ROOT/k)==v,k
    rows=cases=0
    for seed in SEEDS:
        n,total=verify_seed(seed,not compact)
        rows+=n;cases+=total
    assert rows==checks['images']==17403 and cases==checks['subsets']==232288281
    return dict(images=rows,subsets=cases,full=not compact,selected_rows=len(METHODS)*rows,artifact=sha(BASE/'checks.json'))
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--compact',action='store_true')
    parser.add_argument('--id')
    parser.add_argument('--seed',type=int,default=42,choices=SEEDS)
    parser.add_argument('--bits',type=int)
    args=parser.parse_args()
    if args.id:
        for i,rows in enumerate(records(args.seed)):
            if rows['bicubic']['id']!=args.id:continue
            if args.bits is None:
                for m,row in rows.items():print(m,{k:row[k] for k in ['bits','eligible','iou','joint_ok','repairs','broken','removed','added','fp','fn']})
            else:
                import numpy as np
                r=rows['bicubic'];n=int(r['n']);k=args.bits
                if not 0<=k<1<<n:raise ValueError('not a valid subset')
                with np.load(BASE/(str(args.seed)+'.npz')) as file:obs=load_case(dict(file),i,n)
                print(measures(int(r['area']),[x[k] for x in obs],[x[0] for x in obs]))
            return
        raise KeyError(args.id)
    print(verify(args.compact))
if __name__=='__main__':main()
