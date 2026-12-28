"""Recheck 3x3 comparisons, path transitions, gains and the annotation-sensitivity analysis.
--compact requires Python and NumPy only. The full mode also independently integrates
all context effects and checks the exact maxima from archived utility arrays.
"""
from rater_stats import *
from rater_stats import run as tabulate
from functools import lru_cache
K=('id','seed','arm')
def key(r):return (r['id'],int(r['seed']),r['arm'])
def by(k):
    groups=defaultdict(list)
    for r in frame(k):groups[key(r)].append(r)
    return dict(groups)
def close(a,b):
    assert abs(float(a)-float(b))<1.e-10,(a,b)
def check(x,y):
    assert np.shape(x)==np.shape(y) and np.max(np.abs(np.asarray(x)-y),initial=0.)<1.e-10
def bound(compact):
    for f in ['maps_lock','score_lock','maps','scores','analysis','overlay']:
        for k,h in read(P+f+'.json')['files'].items():
            if compact and (k.endswith('/cube.npz') or k.endswith('/train.npz')):continue
            assert sha(k)==h,k
    assert read(P+'analysis.json')['helper']==sha('code/rater_stats.py')
    assert read(P+'analysis.json')['score']==sha(P+'scores.json')
    assert read(P+'scores.json')['lock']==sha(P+'score_lock.json')
    assert read(P+'maps.json')['lock']==sha(P+'maps_lock.json')
    d=read(P+'index.json')
    for k,h in d['source'].items():assert sha(k)==h
    primary={q['id']:q for q in read('data/index/manifest.json')}
    fold=read('results/audit/cross/splits.json')['fold']
    assert len({q['key'] for q in d['pairs']})==len({q['id'] for q in d['pairs']})==56
    for p in d['pairs']:
        uid=p['id']
        assert p['corr']>.98 and p['full_corr']>.94 and p['corr']-p['runnerup']>.05 and p['border']<1
        assert p['eligible']==(uid in primary)
        if p['eligible']:
            q=primary[uid]
            assert q['split']=='train' and q['ds']=='CRACK500' and q['group']==p['group'] and fold[uid]==p['fold']
    return d
def observations(r,paths,a,b,arrays,area):
    states=Counter()
    values=np.zeros((2,4))
    for j,p in enumerate(paths):
        neg=int(p['negative'])
        assert neg in (0,1) and int(p['route'])==j
        match=[]
        for k,txt in enumerate(('before_','restored_')):
            coverage=float(p[txt+'coverage'])
            c=int(float(p[txt+'link'])) and int(neg==1 or coverage>=.7)
            close(c,p[txt+'connected'])
            values[k,neg]+=c
            if not neg:
                values[k,2]+=coverage
                values[k,3]=max(values[k,3],float(p[txt+'gap']))
            match.append(c)
        assert 2*match[0]+match[1]==int(p['state'])
        states[('n' if neg else 'p')+str(match[0])+str(match[1])]+=1
        assert all(0<=int(p[key])<512**2 for key in ('start_flat','end_flat'))
    for k in state:assert states[k]==int(r[k])
    n,m=[sum(states[t] for t in state if t.startswith(prefix)) for prefix in 'pn']
    for i,(pred,tag) in enumerate(zip([a,b],['before_','restored_'],strict=True)):
        tp=int(arrays[i][r['mark']])
        fp=int(pred.sum())-tp
        fn=area-tp
        assert min(tp,fp,fn)>=0
        j=tp/(area+fp) if area+fp else 1.
        d=2*j/(1+j)
        c=values[i,0]/n if n else -1
        f=values[i,1]/m if m else -1
        cov=values[i,2]/n if n else -1
        u=.45*d+.15*j+.25*max(0,c)+.15*max(0,cov)-.2*max(0,f)
        for k,z in zip(('iou','dice','fp','fn','connected','false_link','covered','longest_gap','utility'),
                       (j,d,fp,fn,c,f,cov,values[i,3],u),strict=True):
            close(r[tag+k],z)
@lru_cache(16)
def truth_table(n):
    codes=np.arange(1<<n)
    x=((codes[:,None]>>(np.arange(n)))&1).astype('float64')
    k=x.sum(1)
    # Each derivative at .25 is the expectation with a centred score function.
    return x,(.25**k*.75**(n-k))[:,None],(x-.25)/(.25*.75)
def stats_from_u(u,n,i,j):
    x,w,z=truth_table(n)
    d=u-u[0]
    scale=w*d
    one=z.T@scale
    pair=(z.T[:,None,:]*scale.T[None,:,:]).reshape(n*3,len(u))@z
    two=pair.reshape(n,3,n)[i,:,j]
    return one,two
def pixel_component(row,n,area,indices):
    tp=np.array([[int(r[j]) for j in refs] for r in row])
    fg=np.array([int(r['area']) for r in row])
    sign=np.array([int(r['sign']) for r in row])
    bits=(np.asarray(indices)[:,None]>>np.arange(n))&1
    add=bits*sign[None,2:]
    hit=tp[0]+add@tp[2:]
    size=fg[0]+add@fg[2:]
    hit=np.vstack([tp[:2],hit]);size=np.r_[fg[:2],size]
    assert np.all((hit>=0)&(hit<=area)&(hit<=size[:,None]))
    j=hit/(size[:,None]+area-hit)
    return .45*2*j/(1+j)+.15*j
def actions(rows,choices,n,e,sets,pairs,u,records,area,overlay,ctr):
    ids=1<<np.arange(n)
    i,j=pairs.T
    edges=ids[i]|ids[j]
    assert len(edges)==e and np.array_equal(sets[:1+n+e],np.r_[0,ids,edges])
    assert len(set(sets))==len(sets) and all(0<=h<1<<n for h in sets)
    assert all(int(h).bit_count()>=3 for h in sets[1+n+e:])
    keys=[('restoration',-1)]+[('node' if k<=n else 'edge' if k<=n+e else 'joint',h) for k,h in enumerate(sets[1:],1)]
    split=len(keys)
    for k,sel in [('context_first',ids),('context_edge',edges),('context_linear',ids)]:keys.extend([(k,a) for a in sel])
    assert keys==[(t['kind'],int(t['bits'])) for t in rows]
    val=np.array([[float(t[k]) for k in refs] for t in rows])
    assert np.isfinite(val).all()
    before=np.array([float(t['before_utility']) for t in records])
    after=np.array([float(t['restored_utility']) for t in records])
    check(val[0],after-before)
    coef=val[split:]
    slope=coef[:n].copy()
    for v in (i,j):np.add.at(slope,v,-.25*coef[n:n+e])
    check(slope,coef[n+e:])
    overlap=pixel_component(overlay,n,area,sets[1:])
    pix=overlap[1:]-overlap[0]
    def modify(z):
        z[1+n:1+n+e]-=z[1+i]+z[1+j]
        return z
    modify(pix)
    # The action CSV already contains interactions. Add both singleton
    # gains back to recover the gain of each two-node mask.
    as_deltas=val[:split].copy()
    as_deltas[1+n:1+n+e]+=as_deltas[1+i]+as_deltas[1+j]
    if u is not None:
        assert u.shape==(1<<n,3)
        check(u[0],before)
        check(as_deltas[1:],u[sets[1:]]-u[0])
        first,second=stats_from_u(u,n,i,j)
        check(coef[:n],first);check(coef[n:n+e],second)
    assert len(choices)==6
    for t,(space,k) in zip(choices,product(('library','all'),refs),strict=True):
        assert space==t['space'] and t['mark']==k
        saved=int(t['bits']);c=refs.index(k)
        y=np.array([float(t[h]) for h in refs])
        assert 0<=saved<1<<n and y[c]>=0
        if space=='library':
            diff=np.vstack([np.zeros(3),as_deltas[1:]])
            assert saved in sets
            check(y,diff[np.flatnonzero(sets==saved)[0]])
            close(y[c],diff[:,c].max())
        if u is not None:
            ix=np.sort(sets) if space=='library' else np.arange(len(u))
            z=ix[np.argmax(u[ix,c])]
            assert saved==int(z)
            check(y,u[z]-u[0])
    ctr.update(actions=len(rows),library=split,subsets=1<<n,context=n+e)
    return val[:split],pix
def mechanisms(records,save):
    data=defaultdict(Counter);marked=defaultdict(set)
    for arm,group,kinds0,match,total,pix in records:
        for k in ['restoration','node','edge','joint']:
            keep=np.asarray(kinds0)==k
            if not keep.any():continue
            v=total[keep];x=pix[keep];rest=v-x
            for i,j in combinations(range(3),2):
                for tol in tols:
                    # A flip requires both values to exceed the same dead band.
                    def flip(end):return (v[:,i]*end<0)&(np.abs(end)>tol)&(np.abs(v[:,i])>tol)
                    both=flip(v[:,j])
                    px=flip(x[:,j]+rest[:,i])&both
                    path=flip(x[:,i]+rest[:,j])&both
                    paired=both&flip(v[:,3-i-j])
                    if not match[i,j]:assert not both.any()
                    key=(arm,k,refs[i],refs[j],tol)
                    if both.any():marked[key].add(group)
                    data[key].update(targets=len(v),changed=len(v)*int(match[i,j]),
                       flips=int(both.sum()),same_after_other=int(paired.sum()),
                       route_only=int((path&~px).sum()),overlap_only=int((px&~path).sum()),
                       either=int((px&path).sum()),jointly=int((both&~(px|path)).sum()))
    archive={(q['arm'],q['kind'],q['source'],q['target'],float(q['tol'])):q for q in rows(S+'signs.csv')}
    out=[]
    for k,v in sorted(data.items()):
        obj=archive[k]
        for item in ('targets','flips'):assert v[item]==int(obj[item]),k
        assert len(marked[k])==int(obj['groups_flip'])
        assert v['flips']==sum(v[x] for x in ('route_only','overlap_only','either','jointly'))
        out.append(dict(zip(['arm','kind','source','target','tol'],k))|dict(v))
    target=S+'mechanisms.csv'
    if save and not (ROOT/target).exists():
        with (ROOT/target).open('x',newline='',encoding='utf8') as f:
            w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
    for row,t in zip(out,rows(target),strict=True):assert {k:str(v) for k,v in row.items()}==t
    assert len(out)==108
    return sha(target)
def verify(compact=False,save=False):
    assert __debug__ and not (compact and save)
    d=bound(compact);proof=tabulate()
    ids,keys=counts()
    receipt=read(P+'scores.json')
    exact=Counter()
    marks={}
    for t in frame('agreement'):
        for k in ['source','target']:
            assert marks.setdefault((t['id'],t[k]),int(t['area_'+k]))==int(t['area_'+k])
        a,b=t['source'],t['target']
        left=receipt['source'][t['id']]['grid'][refs.index(a)]
        right=receipt['source'][t['id']]['grid'][refs.index(b)]
        assert (float(t['iou'])==1)==(left==right)
        if left==right:exact[a+'_'+b]+=1
    assert len(marks)==156
    if not compact:
        with np.load(ROOT/(P+'cube.npz')) as z:u=z['u'];offset=z['offset']
        assert offset.shape==(469,) and offset[0]==0 and offset[-1]==len(u)
        assert np.all(np.isfinite(u)) and u.size==receipt['totals']['utilities']
    ov=by('overlap');rx=by('routes');out=by('outcomes')
    acts=by('actions');opts=by('choices')
    ctr=Counter();ticks=[];seen=set()
    for s in seeds:
        with np.load(ROOT/(P+f'images_{s}.npz')) as z:d={k:z[k] for k in z.files}
        assert len(d['id'])==len(ids)*len(arms)
        for b,(name,arm) in enumerate(zip(d['id'],d['arm'],strict=True)):
            uid=str(name);arm=str(arm);k=(uid,s,arm)
            assert k not in seen and arm in arms
            seen.add(k)
            item=ids[uid]
            rows0=out.pop(k);options=opts.pop(k);a0=acts.pop(k);pair=ov.pop(k);routes=rx.pop(k,[])
            assert all(x['group']==item['group'] for xs in (rows0,options,a0,pair,routes) for x in xs)
            assert [r['mark'] for r in rows0]==refs
            n,e,l=[int(d[q][b]) for q in ('n','e','s')]
            idx=int(d['index'][b]);threshold=int(d['thr'][b])
            before,after,opr=(d[q][b] for q in ['a','b','regions'])
            assert int(opr.max())==n and np.all((before!=after)|(opr==0))
            assert [int(x['region']) for x in pair]==list(range(-1,n+1))
            sizes=np.bincount(opr.ravel(),minlength=n+1)
            assert int(pair[0]['area'])==before.sum() and int(pair[1]['area'])==after.sum()
            changes=np.bincount(opr.ravel(),weights=after.ravel(),minlength=n+1)
            for z in range(1,n+1):
                assert sizes[z]>0 and sizes[z]==int(pair[z+1]['area'])
                assert changes[z]==(int(pair[z+1]['sign'])==1)*sizes[z]
            src=-1 if arm=='full' else (item['fold']+int(arm=='seen'))%3
            for t in rows0:
                assert [int(t[q]) for q in ('index','source','threshold','nodes','edges','sets','n_all')]==[idx,src,threshold,n,e,l,1<<n]
                t0=[h for h in routes if h['mark']==t['mark']]
                observations(t,t0,before,after,pair,marks[uid,t['mark']])
                close(len(t0),sum(int(t[st]) for st in state))
                ctr['paths']+=len(t0)
            j=ctr['examples']
            subset=None if compact else u[offset[j]:offset[j+1]]
            base=np.array([marks[uid,m] for m in refs])
            v,p=actions(a0,options,n,e,d['sub'][b,:l].astype(int),d['pair'][b,:e].astype(int),subset,rows0,base,pair,ctr)
            digest=np.array(receipt['source'][uid]['grid'])
            neq=digest[None,:]!=digest[:,None]
            for i,r in combinations(range(3),2):
                if not neq[i,r]:
                    check(v[:,i],v[:,r]);check(p[:,i],p[:,r])
            ticks.append((arm,item['group'],[q['kind'] for q in a0[:l]],neq,v,p))
            ctr.update(examples=1,nodes=n,edges=e)
        print('certified',s,ctr['examples'],flush=True)
    assert not (ov or rx or out or acts or opts)
    assert ctr['examples']==468 and ctr['subsets']*3==receipt['totals']['utilities']
    assert ctr['actions']==receipt['tables']['actions'] and ctr['paths']==receipt['tables']['routes']
    assert ctr['library']*3==receipt['totals']['library']
    tables=mechanisms(ticks,save)
    record=dict(results=dict(ctr),paired_masks=dict(exact),tables=proof,helper=sha('code/rater_verify.py'),
                mechanism=tables,analysis=sha(P+'analysis.json'),overlay=sha(P+'overlay.json'))
    f=ROOT/(P+'verified.json')
    if save and not f.exists():f.write_text(json.dumps(record,indent=2)+'\n',encoding='utf8')
    assert record==read(P+'verified.json')
    print('Rechecked',dict(ctr),dict(exact))
if __name__=='__main__':verify('--compact' in sys.argv,'--write' in sys.argv)
