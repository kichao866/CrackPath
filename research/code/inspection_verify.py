"""Independent, GPU-free reconstruction of minimum inspection regions from block conflicts.
The original masks are needed for the raster replay only, which was run during collection.
This checker uses a maximum-clique algorithm on the complement, independently of inspection.py.
"""
from journal_verify import read,rows,ROOT,sha,SEEDS
from collections import Counter,defaultdict
from functools import lru_cache
import sys,math,hashlib,json
import numpy as np
DIR='results/audit/inspection/'
HEAD='results/stats/inspection_'
METHODS=read('code/inspection_plan.json')['comparators']
FULL=(1<<64)-1
T=4.302652729696142
def positions(mask):
    while mask:
        j=mask.bit_length()-1
        mask^=1<<j
        yield j
def mismatch(x,y):assert math.isclose(float(x),float(y),rel_tol=1.e-8,abs_tol=1.e-8),(x,y)
@lru_cache(4096)
def complement(g,forced):
    # Maximise the independent set bit mask after maximising cardinality.
    # Vertex colouring of the complement supplies a clique-size upper bound.
    todo=FULL^forced
    isolated=0
    for i in positions(todo):
        if g[i]>>i&1:todo&=~(1<<i)
    for i in positions(todo):
        if not(g[i]&todo):isolated|=1<<i
    todo^=isolated
    if not todo:return FULL^isolated
    adj={i:todo&~(g[i]|(1<<i)) for i in positions(todo)}
    largest=0
    def branch(chosen,pool):
        nonlocal largest
        if (chosen.bit_count(),chosen)>(largest.bit_count(),largest):largest=chosen
        if chosen.bit_count()+pool.bit_count()<largest.bit_count():return
        rest=pool;order=[];colour=0
        while rest:
            free=rest;colour+=1
            while free:
                b=free&-free;v=b.bit_length()-1
                free&=~(b|adj[v])
                rest^=b
                order.append((v,colour))
        for v,c in reversed(order):
            bound=chosen.bit_count()+c
            if bound<largest.bit_count() or (bound==largest.bit_count() and (pool|chosen)<=largest):return
            branch(chosen|(1<<v),pool&adj[v])
            pool^=1<<v
    branch(0,todo)
    return FULL^(isolated|largest)
def verify_maps(plus,minus,row):
    selected,links,forced,loss,changed,margin,n0,n4=row
    g=tuple(i|j for i,j in zip(plus,minus))
    must=loss
    incident=loss
    for i,t in enumerate(g):
        if t>>i&1:must|=1<<i
        incident|=t
    assert must==forced and not (changed&~margin)
    assert selected==complement(g,loss) and links==complement(tuple(plus),0)
    assert not (forced&~selected) and not (selected&~incident)
    for m,e in [(changed,n0),(margin,n4),(selected,0)]:
        assert bool(loss&~m or any(g[i]&~m for i in positions(FULL^m)))==bool(e)
    return incident
def events(src,sites,B,S,padded,edits,L):
    rows={}
    for i,(name,m) in enumerate([('break',int(B[0])&~int(S[0])),('false',int(S[1])&~int(B[1])),('sever',int(B[1])&~int(S[1]))]):
        rows[name+'_total']=m.bit_count()
        hits=[sites[j+(24 if i else 0)] for j in positions(m)]
        assert all(h and h&src for h in hits)
        if name=='false':
            assert all(h&L for h in hits)
            rows['false_links_miss']=0
        rows[name+'_selected_miss']=0
        rows[name+'_margin_miss']=sum(not h&padded for h in hits)
        rows[name+'_changed_miss']=sum(not h&edits for h in hits)
    return rows
def arrays(ext,seed,verify):
    name=DIR+ext+'_'+str(seed)
    proof=read(name+'.json')
    assert sha(name+'.npz')==proof['archive'] and sha(DIR+'seal.json')==proof['seal']
    with np.load(ROOT/(name+'.npz')) as f:
        assert f['methods'].tolist()==METHODS
        meta=[tuple(r) for r in zip(*(f[k].tolist() for k in ['id','group','ds','split','original_split']))]
        graphs=f['graph'];data=f['values'];time=f['ns']
        sites=f['sites'].tolist();flags=f['state'].tolist()
    n=len(meta)
    assert n==proof['rows']==(6327 if ext=='original' else 852) and proof['identical']==6*n
    assert len(set(x[0] for x in meta))==n
    assert np.all(time>0) and graphs.shape==(n,6,2,64)
    if verify:
        for batch in range(0,n,96):
            a=graphs[batch:batch+96,:,0:2].copy().view(np.uint8)
            b=np.unpackbits(a,bitorder='little',axis=-1).reshape(*a.shape[:-1],64,64)
            assert np.array_equal(b,b.swapaxes(-1,-2))
    result=defaultdict(list)
    for i in range(n):
        for j in range(6):
            p,q=graphs[i,j].tolist()
            row=data[i,j].tolist()
            if verify:incident=verify_maps(p,q,row)
            else:incident=int(np.bitwise_or.reduce(graphs[i,j].ravel()))|row[3]
            x,L,F,D,C,M,e,w=row
            if j==5:assert not x
            v=dict(blocks=x.bit_count(),link_only=L.bit_count(),forced=F.bit_count(),loss=D.bit_count(),
                   changes=C.bit_count(),padded=M.bit_count(),entire=64*bool(C),referred=bool(x),extra=x!=F,
                   naive_fails=e,margin_fails=w,native_ms=time[i,j,0]/1.e6,portable_ms=time[i,j,1]/1.e6,
                   incident=incident.bit_count())
            v.update(events(x,sites[i],flags[i][0],flags[i][j+1],M,C,L))
            for k,val in v.items():result[k].append(val)
    return meta,{k:np.array(v,float).reshape(n,6) for k,v in result.items()}
def check_signs(block,g,ncols):
    k=len(g)
    rng=np.random.default_rng(736282)
    n=1<<k if k<=16 else 19999
    extreme=np.zeros(ncols,int)
    h=hashlib.sha256()
    q=np.abs(g.sum(0))-1.e-11*np.maximum(1.,np.abs(g).sum(0))
    for start in range(0,n,1024):
        count=min(1024,n-start)
        if k<=16:
            t=np.arange(start,start+count)[:,None]
            a=np.uint8((t>>np.arange(k))&1).astype(np.int8)
        else:a=rng.integers(0,2,(count,k),dtype=np.int8)
        h.update(np.packbits(a,bitorder='little').tobytes())
        extreme+=(np.abs((a*2-1).astype(float)@g)>=q).sum(0)
    assert h.hexdigest()==read(DIR+'analysis.json')['signs'][block]
    return extreme
def check_agg(verify,signcheck):
    seeds={(r['scope'],r['method'],int(r['seed'])):r for r in rows(HEAD+'seeds.csv')}
    effects=defaultdict(list)
    for r in rows(HEAD+'effects.csv'):
        assert r['A']=='crackpath'
        effects[r['scope']].append(r)
    full={(r['scope'],r['method'],r['metric']):r for r in rows(HEAD+'summary.csv')}
    lengths=(len(seeds),len(effects),len(full))
    assert lengths[0:2]==(234,13)
    for ext in ['original','acquisition']:
        base=[]
        for s in SEEDS:
            meta,raw=arrays(ext,s,verify)
            if base:assert meta==ref
            else:ref=meta
            base.append(raw)
        z={k:np.stack([r[k] for r in base],axis=0) for k in base[0]}
        indexes=defaultdict(list)
        for i,(uid,group,ds,split,orig) in enumerate(meta):
            if ext=='acquisition':indexes[ds+'_'+orig].append(i)
            elif split in ('test','external'):
                indexes[ds].append(i)
                if ds!='PaveCrack1300':
                    indexes['ALL'].append(i)
                    indexes['ID' if split=='test' else 'OOD'].append(i)
        for name,ix in indexes.items():
            groups=[meta[i][1] for i in ix]
            labels=sorted(set(groups))
            g=np.searchsorted(labels,groups)
            count=np.bincount(g)
            for j,method in enumerate(METHODS):
                entries=[seeds.pop((name,method,s)) for s in SEEDS]
                for key,allv in z.items():
                    v=allv[:,ix,j].sum(1)
                    if not key.endswith(('_total','_miss')):v/=len(ix)
                    for sample,x in zip(entries,v,strict=True):mismatch(sample[key],x)
                    record=full.pop((name,method,key))
                    assert int(record['images'])==len(ix) and int(record['groups'])==len(count)
                    mu=v.mean();sd=v.std(ddof=1);d=T*sd/math.sqrt(3)
                    for k,t in zip(['mean','sd','lo95','hi95'],[mu,sd,mu-d,mu+d]):mismatch(record[k],t)
            cols=[];family=effects.pop(name)
            assert len(family)==20 and len({(r['B'],r['metric']) for r in family})==20
            for r in family:
                assert len(count)==int(r['groups'])
                t=z[r['metric']][:,ix]
                v=t[:,:,4]-t[:,:,METHODS.index(r['B'])]
                u=v.mean(1);sd=u.std(ddof=1);d=T*sd/math.sqrt(3)
                means=np.bincount(g,weights=v.mean(0))/count
                for k,val in zip(['delta','sd','lo95','hi95','group_delta'],[u.mean(),sd,u.mean()-d,u.mean()+d,means.mean()]):
                    mismatch(r[k],val)
                cols.append(means)
            n=(1<<len(count)) if len(count)<=16 else 19999
            if signcheck or n!=19999:
                exact=check_signs(name,np.column_stack(cols),20)
                assert [int(r['extreme']) for r in family]==exact.tolist()
            cum=0.;plus=int(n==19999)
            for j,r in enumerate(sorted(family,key=lambda a:int(a['extreme']))):
                p=(int(r['extreme'])+plus)/(n+plus)
                assert 0<=p<=1 and n==int(r['signs'])
                cum=min(1.,max(cum,(20-j)*p))
                mismatch(r['p_two'],p);mismatch(r['holm'],cum)
    assert not (seeds or full or effects)
    return dict(seed_cells=lengths[0],summaries=lengths[2],contrasts=lengths[1]*20)
def run(compact=False,signcheck=False,write=False):
    marker=read(DIR+'analysis.json')
    assert marker['tests']==sha(DIR+'tests.json') and marker['seal']==sha(DIR+'seal.json')
    assert read(DIR+'tests.json')['all_mask_pairs']==5120
    for key in ('design','seal'):
        for f,h in read(DIR+key+'.json')['files'].items():
            if compact and f.startswith(('results/certified/','results/acquisition/certified/')) and not (ROOT/f).exists():continue
            assert sha(f)==h,f
    for key in ('files','tables'):
        for f,h in marker[key].items():assert sha(f)==h
    scores=check_agg(True,signcheck)
    result=dict(images=7179,methods=6,certificates=129222,minimum_covers=258444,**scores)
    record=dict(analysis=sha(DIR+'analysis.json'),program=sha('code/inspection_verify.py'),result=result)
    if write:
        assert signcheck and not compact
        path=ROOT/(DIR+'validated.json')
        data=json.dumps(record,ensure_ascii=False,indent=2)
        tmp=path.with_suffix('.part');tmp.write_text(data,encoding='utf8');tmp.replace(path)
    else:assert read(DIR+'validated.json')==record
    return result
if __name__=='__main__':print(run('--compact' in sys.argv,'--signs' in sys.argv,'--write' in sys.argv))
