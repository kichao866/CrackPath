"""Post-hoc corollary. A long nearest-owner relation is forced by short ones.

Assume no new nearest links at ANY eligible pair 3..96 grid pixels apart.
Suppose a and b, distance >96, are assigned the same nonzero output label.
List a, its closest match, a foreground walk to b's match, and b. Every
point has this output label. Every step is at most 4. A step u-v shorter
than 3 can be replaced by u-w-v. Follow the list toward the farther of
its two endpoints (over 48 from u) until the first w at distance at least
6 from u. Its distance to u lies in [6,10) and to v lies in (3,13).
Every link in the modified walk is eligible, hence had the same nonzero
nearest owner at both ends in the initial image. Transitivity propagates
this to a and b. This does NOT apply to intersecting sets of owners.

The comparison with the first ceiling of 66 on the six datasets motivated
this proof. The stored definition and all experimental methods are unchanged.
Use --write-main for an initial run on the six datasets. Use --write to add
the external collections. With no arguments, re-read all source paths.
The compact version uses the saved endpoints.
"""
from pathlib import Path
import csv,gzip,math,hashlib,json,argparse,random
from collections import defaultdict,Counter
from negative_verify import scopes,ROOT,LOC,get,source,sha
OUT='results/stats/relay_seeds.csv'
def eligible(u,v):
    d=math.dist(u,v)
    return 3<=d<=96
def witness(seq):
    assert math.dist(seq[0],seq[-1])>96
    chain=[seq[0]]
    for i,(u,v) in enumerate(zip(seq[:-1],seq[1:])):
        assert math.dist(u,v)<=4
        if math.dist(u,v)<3:
            path=seq[i+1:] if math.dist(u,seq[-1])>48 else seq[:i][::-1]
            w=next(q for q in path if math.dist(u,q)>=6)
            assert eligible(u,w) and eligible(w,v)
            chain.append(w)
        chain.append(v)
    assert all(eligible(u,v) for u,v in zip(chain[:-1],chain[1:]))
    return len(chain)-1
def unit():
    rng=random.Random(225901);total=0
    for k in range(500):
        target=rng.randint(113,344)
        step=[(i,rng.randrange(-1,2)) for i in range(target)]
        for j in range(3):
            a=rng.randrange(20,len(step)-20)
            v=step[a-14:a]
            step[a:a]=v[::-1]+v
        total+=witness([(-rng.randint(0,4),step[0][1])]+step+[(step[-1][0]+rng.randint(0,4),step[-1][1])])
    # A and C need not intersect merely because each intersects B.
    a,b,c={1},{1,2},{2}
    assert a&b and b&c and not a&c
    return total
def edges(path):
    out=defaultdict(list)
    with gzip.open(ROOT/path,'rt',encoding='utf8',newline='') as f:
        head=next(f)
        assert head.startswith('id,key,direction,route,start_flat,end_flat,gt_or_source_length,negative,')
        for ln in f:
            if ',bicubic,gt,' not in ln:continue
            uid,key,d,j,a,b,_,neg,rest=ln.split(',',8)
            if key!='bicubic' or d!='gt' or int(neg):continue
            a,b=int(a),int(b)
            assert int(j)==len(out[uid]) and 0<=a<512**2 and 0<=b<512**2 and a!=b
            out[uid].append((a,b))
    return dict(out)
def pack(data,p):
    with gzip.open(ROOT/p,'wt',encoding='utf8',newline='') as f:
        w=csv.writer(f,lineterminator='\n');w.writerow(['id','route','start','end'])
        for uid,seq in data.items():
            for j,(a,b) in enumerate(seq):w.writerow([uid,j,a,b])
def reveal(path):
    a=defaultdict(list)
    for z in source(path):
        assert int(z['route'])==len(a[z['id']])
        a[z['id']].append((int(z['start']),int(z['end'])))
    return dict(a)
def verify(compact=False,write=False,main=False):
    assert __debug__ and not (compact and write)
    trial=unit()
    results={};files={};raw={};n=0
    for prefix in (['original'] if main else ['original','extra']):
        more=prefix=='extra'
        docs=[r for r in get('results/audit/capture_index.json' if more else 'data/index/manifest.json') if r['split']!='train']
        location='results/acquisition/certified/' if more else 'results/certified/'
        compact_file=LOC+'relay_'+prefix+'.csv.gz'
        if write and not (ROOT/compact_file).is_file():pack(edges(location+'42/paths.csv.gz'),compact_file)
        sample=reveal(compact_file)
        files[compact_file]=sha(compact_file)
        assert set(sample)<={r['id'] for r in docs}
        meta={}
        for doc in docs:
            pairs=sample.get(doc['id'],[]);short=middle=far=0
            for j,(a,b) in enumerate(pairs):
                y,x=divmod(a,512);u,v=divmod(b,512)
                d2=(u-y)**2+(v-x)**2
                if d2<9:short|=1<<j
                elif d2<=96*96:middle|=1<<j
                else:far|=1<<j
            assert short+middle+far==(1<<len(pairs))-1
            meta[doc['id']]=len(pairs),short,middle,far
        for seed in ('42','3407','2026'):
            path=location+seed+'/paths.csv.gz'
            if not compact:
                assert sample==edges(path)
                raw[path]=sha(path)
            f=LOC+prefix+'_'+seed+'.csv.gz'
            files[f]=sha(f)
            for doc,row in zip(docs,source(f),strict=True):
                assert doc['id']==row['id']
                p,short,middle,far=meta[doc['id']]
                assert p==int(row['P']) and middle==int(row['gate'])
                start=int(row['near_start']);upper=int(row['near_ceiling']);prior=int(row['near_contact'])
                q=int(row['loose'])
                assert upper==q&(short|far|prior)
                tightened=q&(short|prior)
                deployed=int(row['near_union_certified'])
                assert not (start&~deployed or deployed&~tightened or tightened&~upper)
                removed=upper&~tightened
                assert removed==(q&far&~prior)
                count=dict(images=1,routes=p,missed=p-start.bit_count(),short=short.bit_count(),middle=middle.bit_count(),
                     far=far.bit_count(),relaxed=(upper^start).bit_count(),ruled_out=removed.bit_count(),
                     ceiling=(tightened^start).bit_count(),certified=(deployed^start).bit_count(),
                     common_missed=p-int(row['common_start']).bit_count(),
                     common_ceiling=(int(row['common_ceiling'])^int(row['common_start'])).bit_count(),
                     common_certified=(int(row['common_union_certified'])^int(row['common_start'])).bit_count())
                n+=p
                for group in scopes(doc):results.setdefault((seed,group),Counter()).update(count)
    assert len(results)==(36 if main else 45)
    if write or main:
        print('primary',dict(sum((v for (s,g),v in results.items() if g=='ALL'),Counter())))
        for (seed,k),r in results.items():
            if k in ('LSU_test','Concrete400_validation'):print(k,seed,dict(r))
    if main:return
    if write and not (ROOT/OUT).exists():
        with (ROOT/OUT).open('w',encoding='utf8',newline='') as f:
            w=csv.DictWriter(f,['seed','scope',*next(iter(results.values()))],lineterminator='\n')
            w.writeheader()
            for (seed,k),r in results.items():w.writerow(dict(seed=seed,scope=k,**r))
    left=dict(results)
    for r in source(OUT):
        k=(r.pop('seed'),r.pop('scope'))
        assert dict(left.pop(k))=={key:int(v) for key,v in r.items()}
    assert not left
    files[OUT]=sha(OUT)
    results=dict(rows=len(results),positive_routes=n,chain_links_tested=trial)
    audit=dict(files=files,raw=raw,counts=results,program=sha('code/relay.py'))
    path=LOC+'relay.json'
    if write and not (ROOT/path).is_file():(ROOT/path).write_text(json.dumps(audit,indent=2)+'\n',encoding='utf-8')
    saved=get(path)
    if compact:saved['raw']={}
    assert audit==saved
    return results
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    g=p.add_mutually_exclusive_group()
    for arg in ['--compact','--write','--write-main']:g.add_argument(arg,action='store_true')
    a=p.parse_args()
    print(verify(a.compact,a.write or a.write_main,a.write_main))
