"""Before scoring the two new field collections, the scene screen produced only four linked LSU test groups.

Pre-specification
-----------------
Recompute the pooled effect of CrackPath relative to each of A and union on both
grids, over the three starts. For each of the 12 contrasts swap both methods on the
entire scene group, using the same swap for all frames and all training starts.
Compute the two-sided tail proportion over the complete set of swaps, including ties.
Recompute ratios after each swap. A zero opposing denominator renders the permutation
p-value unavailable. Use Holm across the 12 planned comparisons, including unavailable
ones as p=1 in the multiplicity count. Also show unweighted contrasts over eligible
groups, the individual groups, and pooled contrasts with each group removed.

The sharp-null symmetry assumption may fail for spatially adjacent observations.
Results are diagnostic. Frames, random seeds, source folders, and acquisition heights
do not increase the number of independent sites.
"""
from journal_verify import read,sha,rows,validate_files,ROOT,SEEDS,compare
from collections import Counter,defaultdict
import sys,math,csv
A='results/audit/'
T='results/stats/'
LOCK=A+'capture_groups_plan.json'
PROOF=A+'capture_groups_proof.json'
MEASURES=['micro_iou','connected','false_link']
STEPS={'acquisition':'LSU_test','capture_full':'LSU_whole'}
FOCAL='crackpath'
CONTROL=['bicubic','union']
def design():
    from journal_lock import bind
    from pathlib import Path
    if not Path(LOCK).exists():
        for root in ('acquisition','capture_full','optical'):
            assert not list(Path('results',root).rglob('complete.json'))
    print(bind(Path(LOCK),['code/capture_groups.py','code/journal_verify.py','code/capture_plan.json',
        A+'capture_design.json',A+'capture_index.json',A+'capture_screen.json'],
        'Additional small-group exact swaps with group omission before field scoring',True))
def metric_values(a):
    v={'micro_iou':(a['tp'],a['tp']+a['fp']+a['fn'])}
    for k in MEASURES[1:]:v[k]=(a[k],a[k+'_n'])
    return {k:x/y if y else None for k,(x,y) in v.items()}
def grouped(stage,lookup):
    data=defaultdict(Counter)
    for s in SEEDS:
        seen=set()
        for r in rows('results/'+stage+'/'+str(s)+'/images.csv.gz'):
            name=r['method'];uid=r['id']
            if name not in [FOCAL,*CONTROL] or uid not in lookup:continue
            assert (uid,name) not in seen and r['group']==lookup[uid]
            seen.add((uid,name))
            a=data[s,lookup[uid],name]
            for k in ('tp','fp','fn'):a[k]+=int(r[k])
            a['n']+=1
            for k,pref in [('connected','p'),('false_link','n')]:
                y=[int(r[pref+q]) for q in ('00','01','10','11')]
                if sum(y):
                    z=(y[1]+y[3])/sum(y)
                    compare(z,r[k]);a[k]+=z;a[k+'_n']+=1
                else:assert not r[k]
        assert len(seen)==3*len(lookup)
    return data
def estimate(data,groups,b,mask=0):
    result=defaultdict(list);frames=sum(data[SEEDS[0],q,b]['n'] for q in groups)
    for s in SEEDS:
        u,v=Counter(),Counter()
        for i,group in enumerate(groups):
            j,k=(b,FOCAL) if mask>>i&1 else (FOCAL,b)
            u.update(data[s,group,j]);v.update(data[s,group,k])
        assert u['n']==v['n']==frames
        x,y=metric_values(u),metric_values(v)
        for k in MEASURES:
            if x[k] is not None and y[k] is not None:result[k].append(x[k]-y[k])
    return {k:(math.fsum(result[k])/3 if len(result[k])==3 else None) for k in MEASURES}
def holm(table):
    current=0.
    for i,r in enumerate(sorted(table,key=lambda r:2. if r['p_two_sided'] is None else r['p_two_sided'])):
        value=r['p_two_sided']
        if value is None:r['p_holm']=None
        else:
            current=max(current,min(1.,(len(table)-i)*value))
            r['p_holm']=current
def audit():
    idx={r['id']:r['group'] for r in read(A+'capture_index.json') if r['ds']=='LSU'}
    size=Counter(idx.values());gr=sorted(size);ng=len(gr)
    assert ng==4
    exact=[];sets=[];swaps=[]
    base={(r['scope'],r['B']):r for r in rows(T+'capture_directions.csv') if r['A']==FOCAL}
    for stage,scope in STEPS.items():
        data=grouped(stage,idx)
        for b in CONTROL:
            head=dict(scope=scope,A=FOCAL,B=b)
            dist=[estimate(data,gr,b,i) for i in range(1<<ng)]
            for i,diff in enumerate(dist):
                swaps.append(dict(**head,index=i,exchanged='|'.join(q for j,q in enumerate(gr) if (i>>j)&1),**diff))
            units=[];leave=[]
            for g in gr:
                for key,sub,store in [('only',[g],units),('omit',[u for u in gr if u!=g],leave)]:
                    est=estimate(data,sub,b)
                    sets.append(dict(**head,definition=key,group=g,images=sum(size[x] for x in sub),**est));store.append(est)
            for k in MEASURES:
                theta=dist[0][k];values=[r[k] for r in dist];ref=base[scope,b]['delta_'+k]
                if theta is None:assert not ref
                else:compare(theta,ref)
                prob=None;tail=None
                if None not in values:
                    for i,value in enumerate(values):assert abs(value+values[~i])<1.e-12
                    tail=sum(abs(v)>=abs(theta)-1.e-12 for v in values)
                    assert 2<=tail<=1<<ng and tail%2==0
                    prob=tail/(1<<ng)
                valid=[x[k] for x in units if x[k] is not None]
                drop=[x[k] for x in leave if x[k] is not None]
                exact.append(dict(**head,metric=k,images=len(idx),groups=ng,defined_groups=len(valid),pooled_delta=theta,
                    group_mean=math.fsum(valid)/len(valid) if valid else None,positive_groups=sum(v>1e-12 for v in valid),
                    negative_groups=sum(v< -1e-12 for v in valid),omissions=len(drop),omit_min=min(drop,default=None),omit_max=max(drop,default=None),
                    permutations=len(values),tail=tail,p_two_sided=prob))
    assert len(exact)==12 and len(sets)==32 and len(swaps)==64
    holm(exact)
    return dict(exact=exact,subsets=sets,swaps=swaps)
def run(write=False):
    validate_files(read(LOCK)['files'],False)
    pieces=audit()
    if write:
        from common import write_json
    checks={}
    for tag,out in pieces.items():
        name=T+'capture_groups_'+tag+'.csv'
        if write:
            with (ROOT/name).open('w',encoding='utf-8',newline='') as file:
                tab=csv.DictWriter(file,fieldnames=list(out[0]),lineterminator='\n')
                tab.writeheader();tab.writerows(out)
        stored=list(rows(name));assert len(stored)==len(out)
        for r,x in zip(stored,out):
            assert r.keys()==x.keys()
            for k,v in x.items():
                if v is None:assert not r[k]
                elif isinstance(v,float):compare(r[k],v)
                else:assert str(v)==r[k]
        checks[name]=sha(name)
    record=dict(locked=sha(LOCK),before_scoring=sha(A+'capture_seal.json'),inputs=sha(A+'capture_audit.json'),outputs=checks)
    if write:write_json(PROOF,record)
    assert record==read(PROOF)
    return dict(tests=len(pieces['exact']),swaps=len(pieces['swaps']),subsets=len(pieces['subsets']),
        min_p=min((r['p_two_sided'] for r in pieces['exact'] if r['p_two_sided'] is not None),default=None))
def test():
    p={};groups=['a','b','c','d']
    for s in SEEDS:
        for j,g in enumerate(groups):
            for m in ['bicubic',FOCAL]:
                p[s,g,m]=Counter(n=1,tp=1+int(m==FOCAL),fp=j,fn=1+int(m!=FOCAL),connected=float(m==FOCAL),connected_n=1)
    trials=[estimate(p,groups,'bicubic',i) for i in range(16)]
    for k in ['connected','micro_iou']:
        assert sum(abs(r[k])>=abs(trials[0][k])-1e-12 for r in trials)==2
    assert all(v['false_link'] is None for v in trials)
    a=[{'p_two_sided':v} for v in (.03,.01,None,.7,.03)]
    holm(a);assert [x['p_holm'] for x in a]==[.12,.05,None,1.,.12]
    print('swaps, symmetry, missing endpoints and multiple tests passed')
if __name__=='__main__':
    if '--test' in sys.argv:test()
    elif '--plan' in sys.argv:design()
    else:print(run('--write' in sys.argv))
