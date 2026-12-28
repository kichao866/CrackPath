"""Standard-library checks for the exploratory input switch.
python code/noise_verify.py --compact   # no weights or branch mask streams required
python code/noise_verify.py             # additionally reconstruct outcomes from raw rows
"""
from pathlib import Path
from collections import Counter,defaultdict
from functools import lru_cache
import math,json,gzip,csv,hashlib,argparse
if not __debug__:raise RuntimeError('Run without -O')
ROOT=Path(__file__).resolve().parents[1]
AP='results/audit/'
TP='results/stats/'
def load(p):
    return json.loads((ROOT/p).read_text(encoding='utf-8'))
@lru_cache(None)
def sha(p):
    f=(ROOT/p).resolve()
    assert f.is_file() and f.is_relative_to(ROOT)
    with f.open('rb') as h:
        d=hashlib.sha256()
        for part in iter(lambda:h.read(1024*1024),b''):d.update(part)
        return d.hexdigest()
def read(file):
    path=ROOT/file
    with (gzip.open if path.suffix=='.gz' else open)(path,'rt',encoding='utf-8-sig',newline='') as f:
        yield from csv.DictReader(f)
PLAN=load('code/noise_plan.json')
SEEDS=PLAN['seeds']
COLS=[f'x{i}_{m}' for i in [2,4,8] for m in ['plain','blur','noise','jpeg','dark','motion','compound']]
SHIFT=['shift_'+m for m in PLAN['new_modes']]
FIELDS=['iou','connected','false_link','utility']
RANKS=PLAN['rankings']
def fit(train,gate):
    assert len(train)==2431 and gate['n_images']==2431
    hist={k:Counter(int(x[k]) for x in train.values()) for k in COLS}
    assert all(0<=min(h)<=max(h)<=2040 for h in hist.values())
    valid=[];regions=max(map(max,hist.values()))
    # Independently enumerate every integral boundary, including the all-negative rule.
    for cut in range(2042):
        yes=[sum(n for j,n in h.items() if j>=cut) for k,h in hist.items() if k.endswith('_noise')]
        no=[sum(n for j,n in h.items() if j>=cut) for k,h in hist.items() if not k.endswith('_noise')]
        if any(200*n>len(train) for n in no):continue
        valid.append(((6*(3*len(train)-sum(yes))+sum(no),sum(no)),cut))
    best=min(v[0] for v in valid)
    ties=[v[1] for v in valid if v[0]==best]
    assert ties==gate['tied'] and (gate['error_weighted'],gate['negative_switched'])==best
    assert gate['cut_ticks']==ties[(len(ties)-1)//2]
    return gate['cut_ticks']
def memberships(row,dev):
    if dev:return (row['split'],)
    if row['ds']=='PaveCrack1300':return (row['ds'],)
    return (row['ds'],'ALL','ID' if row['split']=='test' else 'OOD')
def outcomes(aliases,source,dev,expected,by_id):
    idx=defaultdict(dict)
    for r in read(source+'/images.csv.gz'):
        if r['id'] not in aliases or r['method'] not in ['bicubic','crackpath','real']:continue
        t=r['method'];u=r['id']
        assert aliases[u][t+'_path']==r['path_key'] and t not in idx[u]
        idx[u][t]=tuple(float(r[m]) if r[m] else None for m in FIELDS)
    assert set(idx)==set(aliases)
    for uid,item in idx.items():
        assert len(item)==3
        item['route']=item['real' if int(aliases[uid]['switch']) else 'crackpath']
    checked=0
    for budget in [0,25,50,75,100]:
        for rank in ([''] if budget in [0,100] else RANKS):
            for m in (['bicubic'] if budget==0 else ['crackpath','route','real']):
                method=rank+'_'+m if rank else m
                obs=defaultdict(lambda:[[] for k in FIELDS])
                for u,v in aliases.items():
                    on=not rank or int(v['rank_'+rank])<=(int(v['domain_n'])*budget+50)//100
                    row=idx[u][m if on else 'bicubic']
                    # Construct per-source raw outcomes; macro ID/OOD and ALL use the same rows.
                    for scope in memberships(by_id[u],dev):
                        g=obs[scope]
                        for i,value in enumerate(row):
                            if value is not None:g[i].append(value)
                for scope,sets in obs.items():
                    ref=expected.pop((scope,method,budget))
                    for field,values in zip(FIELDS,sets):
                        if values:assert math.isclose(math.fsum(values)/len(values),float(ref[field]),abs_tol=1.e-9,rel_tol=1.e-9)
                        else:assert not ref[field]
                        checked+=1
    assert not expected
    return checked
def verify(compact=False,record_requested=False):
    locked=load(AP+'noise_lock.json')
    assert locked['design']==PLAN
    for f,h in locked['hashes'].items():
        if not compact or f.startswith('code/'):assert sha(f)==h,f
    trial=load(AP+'noise_trial.json')
    assert trial['compared_masks']==96 and trial['changed_pixels']==0
    assert sha('code/noise_shift.py')==trial['trial_program'] and trial['inputs']==sha('code/noise_gate.py')
    gate=load(AP+'noise_gate.json')
    assert gate['seal']==sha(AP+'noise_lock.json') and gate['training']==sha(AP+'noise_fit.csv.gz')
    fix=load(AP+'noise_grid_index.json')
    assert fix['weight']==sha(AP+'noise_gate.json') and fix['original']==sha('code/noise_gate.py')
    assert fix['addition']==sha('code/noise_grid_inputs.py') and sum(fix['counts'].values())==121821
    if not compact:
        for k,v in fix['digests'].items():assert sha(k)==v
    index={v['id']:v for v in load('data/index/manifest.json')}
    train={v['id']:v for v in read(AP+'noise_fit.csv.gz')}
    grid={v['id']:v for v in read(AP+'noise_grid.csv.gz')}
    assert set(train)=={k for k,v in index.items() if v['split']=='train'}
    test={k for k,v in index.items() if v['split'] in ['test','external']}
    dev={k for k,v in index.items() if v['split'] in ['val','dev']}
    assert test==set(grid) and not test.intersection(train) and len(test)==5801 and len(dev)==526
    cut=fit(train,gate)
    ids={(k,s) for k in COLS+SHIFT for s in SEEDS}
    data=defaultdict(dict)
    for z in read(TP+'noise_route_seeds.csv'):
        key=z['experiment'],int(z['seed'])
        sub=z['scope'],z['method'],int(z['budget'])
        assert sub not in data[key]
        data[key][sub]=z
    assert set(data)==ids
    switches={(z['experiment'],int(z['seed']),z['scope']):z for z in read(TP+'noise_route_switches.csv')}
    assert len(switches)==672
    seen={};details=Counter();outcome_count=0
    support={};low,high=min(gate['tied']),max(gate['tied'])
    for r in read(TP+'noise_route_sources.csv'):
        k,s=r['experiment'],int(r['seed'])
        ids.remove((k,s))
        src=r['folder'];new=k in SHIFT
        assert sha(r['aliases'])==r['sha256']
        if not compact:
            assert sha(src+'/complete.json')==r['meta_sha256'] and sha(src+'/images.csv.gz')==r['images_sha256']
            assert sha(src+'/decisions.csv.gz')==r['decisions_sha256']
            d={a['id']:a for a in read(src+'/decisions.csv.gz') if a['id'] in (dev if new else test)}
        x={z['id']:z for z in read(r['aliases'])}
        assert set(x)==(dev if new else test) and len(x)==int(r['n_images'])
        bins=defaultdict(list);count=Counter();on=Counter();frequencies=defaultdict(Counter)
        for uid,t in x.items():
            entry=index[uid];v=int(t['noise_ticks']);switch=int(t['switch'])
            assert 0<=v<=2040 and switch==int(v>=cut)
            assert t['route_path']==t['real_path' if switch else 'crackpath_path']
            if not new:assert v==int(grid[uid][k])
            elif not compact:
                assert v==int(d[uid]['noise_ticks'])
                dp=uid,k
                assert seen.setdefault(dp,d[uid]['lr_sha256'])==d[uid]['lr_sha256']
            bins[entry['ds']].append(uid)
            for scope in memberships(entry,new):
                count[scope]+=1;on[scope]+=switch;frequencies[scope][v]+=1
        assert sum(int(t['switch']) for t in x.values())==int(r['switched'])
        for scope,n in count.items():
            roll=switches.pop((k,s,scope))
            assert n==int(roll['images']) and on[scope]==int(roll['affected'])
            # Post-hoc identification check. No test scores enter this calculation.
            nums=frequencies[scope]
            counts=[sum(f for j,f in nums.items() if j>=v) for v in gate['tied']]
            floor,ceil=counts[-1],counts[0]
            assert floor<=on[scope]<=ceil and low<=cut<=high
            row=dict(experiment=k,scope=scope,n=n,min_ticks=min(nums),max_ticks=max(nums),fixed_threshold=cut,
                     fixed_on=on[scope],smallest_tie=low,largest_tie=high,always_on=floor,always_off=n-ceil,
                     ambiguous=ceil-floor,distinct_allocations=len(set(counts)),
                     histogram='|'.join(str(v)+'='+str(nums[v]) for v in sorted(nums)))
            assert support.setdefault((k,scope),row)==row
        for label,subset in bins.items():
            assert all(int(x[u]['domain_n'])==len(subset) for u in subset)
            for rank in RANKS:
                order=sorted(subset,key=lambda u:int(x[u]['rank_'+rank]))
                assert [int(x[u]['rank_'+rank]) for u in order]==list(range(1,len(subset)+1))
                if not compact:
                    a=[float(d[u][rank]) for u in order]
                    assert all(math.isfinite(t) for t in a) and all(q>=z-1.e-10*max(1.,abs(q),abs(z)) for q,z in zip(a,a[1:]))
        if not compact:outcome_count+=outcomes(x,src,new,data[k,s],index)
        details['aliases']+=len(x);details['sources']+=1
        if details['sources']%12==0:print('verified noise cells',details['sources'],flush=True)
    assert not ids and not switches and len(support)==224
    # Sorted and written with an explicit newline so Windows and Linux agree byte for byte.
    import io
    text=io.StringIO(newline='')
    w=csv.DictWriter(text,fieldnames=list(next(iter(support.values()))),lineterminator='\n')
    w.writeheader()
    for key in sorted(support):w.writerow(support[key])
    checks=text.getvalue().encode('utf-8')
    saved=ROOT/TP/'noise_cut_support.csv'
    if not compact and record_requested and not saved.is_file():
        with saved.open('xb') as f:f.write(checks)
    assert saved.read_bytes()==checks
    details['cells']=len(support);details['cut_support']=sha(TP+'noise_cut_support.csv')
    if not compact:assert outcome_count==14784*4 and len(seen)==7*526
    for s in SEEDS:
        live=load(AP+'noise_live_'+str(s)+'.json')
        for name,h in live['programs'].items():assert sha(name)==h
        expected={(m,b,sel) for m in ['plain','noise','compound']+PLAN['new_modes'] for b,sel in [(0,'direct_gain'),(50,'budget'),(50,'direct_gain'),(100,'budget')]}
        totals=Counter()
        for v in live['measured']:
            expected.remove((v['mode'],v['quota'],v['selector']))
            n=v['images']
            assert n==len(set(v['ids']))==32
            assert v['base_pixels_changed']==v['final_pixels_changed']==0
            assert len(set(v['chosen']))==len(v['chosen'])==(n*v['quota']+50)//100
            assert n-v['counts'].get('bicubic',0)==len(v['chosen'])
            totals.update(v['counts']);details['replay_images']+=n
        assert not expected and totals==live['totals'] and all(totals[k]>0 for k in ['real','crackpath','bicubic'])
    return dict(**dict(details),cut=cut,n_grid=121821,n_fit=51051,full_raw_metrics=outcome_count,all_inputs=sha(AP+'noise_grid.csv.gz'),
                training=sha(AP+'noise_fit.csv.gz'),proof=sha('code/noise_verify.py'),input_sources=sha(TP+'noise_route_sources.csv'),
                statistics=sha(TP+'noise_route_seeds.csv'),settings=sha(AP+'noise_gate.json'))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--record',action='store_true');p.add_argument('--compact',action='store_true')
    a=p.parse_args();assert not (a.record and a.compact)
    q=verify(a.compact,a.record)
    dest=ROOT/AP/'noise_verification.json'
    if dest.exists():
        z=load(dest)
        if a.compact:assert z.pop('full_raw_metrics')==59136 and q.pop('full_raw_metrics')==0
        assert q==z
    elif a.record:dest.write_text(json.dumps(q,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    else:raise RuntimeError('Missing recorded checks')
    print(q)
