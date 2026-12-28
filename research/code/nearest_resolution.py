"""Exact nearest-only ceiling when there is no entirely added 8-connected island
fitting in a 5x5 box. This script verifies explicit feasible masks and a local
exclusion proof. It does not trust an optimiser status. Requires NumPy, no solver.
"""
from negative_verify import sha,get,ROOT,source,scopes
from nearest_stats import D,LOC,REPORT,cases
from collections import defaultdict,Counter
import json,math,csv,sys
import numpy as np
N=512
OFF=sorted([(y,x) for y in range(-4,5) for x in range(-4,5) if y*y+x*x<=16],
           key=lambda v:(v[0]*v[0]+v[1]*v[1],v))
EL=[(y,x) for y in range(-2,3) for x in range(-2,3) if abs(y)<2 or not x]
def flatten(q):return q[0]*N+q[1]
def coords(p):return [int(p//N),int(p%N)]
def distance(x,y):return sum((a-b)**2 for a,b in zip(coords(x),coords(y)))
def adjacent(p,offset=OFF):
    y,x=coords(p)
    for v,u in offset:
        if 0<=y+v<N and 0<=x+u<N:yield (y+v)*N+x+u
def owners(mask):
    """Nonzero label of closest witness, ties by smaller row-major position."""
    fg=set(np.flatnonzero(mask).tolist())
    lab=np.zeros(mask.size,'i4');count=0
    while fg:
        v=min(fg);fg.remove(v)
        count+=1;lab[v]=count;stack=[v]
        while stack:
            for u in adjacent(stack.pop(),OFF[1:9]):
                if u in fg:
                    lab[u]=count;fg.remove(u);stack.append(u)
    buf=np.pad(lab.reshape(N,N),4)
    z=np.zeros((N,N),'i4')
    for y,x in reversed(OFF):
        window=buf[4+y:N+4+y,4+x:N+4+x]
        np.copyto(z,window,where=window!=0)
    return z.ravel()
def coverage(foreground,points):
    return sum(any(foreground[v] for v in adjacent(t,EL)) for t in points)
def check_feasible(a,lab,lines,decision):
    pos=decision['added']
    assert len(pos)==len(set(pos)) and all(0<=p<N*N and a[p]==0 for p in pos)
    m=a.copy();m[pos]=1
    result=owners(m)
    assert lab.max()==result.max()
    owner_map=np.zeros(int(result.max())+1,dtype=np.int32)
    # A match in the original foreground pairs every output component with its old one.
    owner_map[result[a>0]]=lab[a>0]
    assert np.array_equal(np.sort(owner_map),np.arange(len(owner_map)))
    assert np.array_equal(lab,owner_map[result])
    kept=[]
    for j,need,x in lines:
        actual=coverage(m,x)
        assert coverage(a,x)<need<=actual
        kept.append([j,need,int(actual)])
    assert kept==decision['coverage']
    return dict(positions=[coords(p) for p in pos],added=len(pos),coverage=kept)
def local_proof(a,lab,lines):
    # The closure contains every feasible pixel. A foreground pixel p forces
    # an anchor y to its component when every better allowed match of y would
    # be p itself or an 8-neighbour of p. This remains true after any deletions.
    assert len(lines)==1
    j,need,x=lines[0];assert (j,need,len(x))==(3,37,52)
    allowed=(lab.reshape(N,N)>0).copy()
    padded=np.pad(allowed,4,constant_values=True)
    for dy,dx in OFF:allowed&=padded[4+dy:N+4+dy,4+dx:N+4+dx]
    allowed=allowed.ravel()
    assert not (a&~allowed).any()
    assert coverage(a,x)==36 and coverage(allowed,x)==38
    samples={p:[coords(q) for q in adjacent(p,EL) if allowed[q]] for p in x if not any(a[q] for q in adjacent(p,EL))}
    proof=[]
    # Values are (row, column) with origin at top left.
    for pixel,first,last in [
          ((255,507),(255,505),(255,508)),
          ((256,506),(255,503),(255,506)),
          ((256,507),(256,505),(256,508)),
          ((254,507),(254,508),(255,505))]:
        p,u,v=map(flatten,(pixel,first,last))
        assert allowed[p] and not a[p] and distance(u,v)>=9 and distance(u,v)<=96**2
        assert lab[u] and lab[v] and lab[u]!=lab[v]
        evidence=[]
        for t in (u,v):
            preferred=[]
            for q in adjacent(t):
                if q==p:break
                if allowed[q]:preferred.append(q)
            else:raise AssertionError('Witness pixel outside eligible neighbourhood')
            assert all(distance(q,p)<=2 for q in preferred)
            evidence.append(dict(site=coords(t),old_label=int(lab[t]),better=[coords(q) for q in preferred]))
        allowed[p]=False
        proof.append(dict(excluded=coords(p),evidence=evidence,remaining=int(coverage(allowed,x))))
    assert coverage(allowed,x)==36<need
    return dict(samples=[dict(point=coords(p),candidates=q) for p,q in samples.items() if q],
             exclusion=proof,coverage=36,required=37)
def run(write=False):
    if not __debug__:raise ValueError('Requires enabled assertions')
    info=get(D+'verified.json')
    assert info['inventory']==sha(D+'inventory.json')
    assert info['verifier']==sha('code/nearest_verify.py')
    assert get(D+'inventory.json')['files'][D+'pack.npz']==sha(D+'pack.npz')
    additions=get(D+'additions.json');wanted=info['residuals']
    with np.load(ROOT/(D+'pack.npz')) as ar:
        masks=ar['masks'];path=ar['x']
    stream=source(D+'routes.csv.gz')
    addressed=set();unresolved=[];audit=[];base={};summary={}
    for tag,s,doc,v,index,dist,ends in cases():
        prev=int(v['near_start']);fill=int(v['near_union_certified'])
        assert not prev&~fill
        lines=[];left=[]
        for j in index:
            row=next(stream)
            assert int(row['route'])==j and row['id']==doc['id'] and int(row['seed'])==s
            if int(row['price'])!=0:
                assert not fill>>j&1
                continue
            case=row['case'];off=int(row['offset']);length=int(row['samples'])
            x=path[off:off+length].tolist()
            assert (x[0],x[-1])==ends[j]
            lines.append((j,int(row['need']),x))
            if not fill>>j&1:
                left.append(j);unresolved.append([tag,s,doc['id'],j])
        extra=blocked=0
        if left:
            assert case in additions and case not in addressed
            addressed.add(case)
            a=np.unpackbits(masks[int(case),0],axis=-1,bitorder='little').ravel()
            lab=owners(a)
            for j,need,x in lines:
                assert lab[x[0]]==lab[x[-1]]>0 and need==(7*len(x)+9)//10
            if 'added' in additions[case]:
                evidence=check_feasible(a,lab,lines,additions[case]);extra=len(left)
            else:
                assert len(lines)==len(left)==1 and (s,doc['id'])==(42,'Concrete400_B_image_125')
                evidence=local_proof(a,lab,lines);blocked=1
            audit.append(dict(case=int(case),seed=s,id=doc['id'],evidence=evidence))
        recovered=(fill^prev).bit_count()
        assert len(lines)==recovered+extra+blocked
        for scope in scopes(doc):
            summary.setdefault((scope,s),Counter()).update(dict(filtered=recovered,candidates=len(lines),
                       extra=extra,excluded=blocked,maximum=recovered+extra))
    assert next(stream,None) is None and set(additions)==addressed
    assert sorted(wanted)==sorted(unresolved) and len(unresolved)==6 and len(audit)==5
    for row in source(REPORT):
        k=row['scope'],int(row['seed'])
        assert int(row['no_small_island'])==summary[k]['candidates'] and int(row['filtered'])==summary[k]['filtered']
    assert len(summary)==45
    data='results/stats/nearest_resolution.csv'
    if write and not (ROOT/data).exists():
        with (ROOT/data).open('x',encoding='utf8',newline='') as f:
            w=csv.writer(f,lineterminator='\n');w.writerow(['scope','seed',*next(iter(summary.values()))])
            for (g,s),row in sorted(summary.items()):w.writerow([g,s,*row.values()])
    allrows=list(source(data))
    assert len(allrows)==len(summary)
    for r in allrows:
        pair=r.pop('scope'),int(r.pop('seed'))
        assert {k:int(v) for k,v in r.items()}==dict(summary[pair])
    def total(keys):return sum(r['maximum'] for (g,_),r in summary.items() if g in keys)
    result=dict(six=total({'ALL'}),all=total({'ALL','source_val','CFD','PaveCrack1300','Concrete400_train','Concrete400_validation','LSU_test'}),
                searched=5,added=sum(t['evidence'].get('added',0) for t in audit))
    assert result==dict(six=15,all=63,searched=5,added=18)
    refs=[D+f for f in ('verified.json','inventory.json','additions.json')]+[REPORT,data,LOC+'sharp.json',
                     'code/nearest_resolution.py','code/nearest_witness.py']
    doc=dict(files={f:sha(f) for f in refs},results=result,cases=audit,
             scope='Post hoc extremal results. Witnesses chosen with knowledge of the reference. The local exclusion uses neither a solver claim nor its assumptions.')
    f=D+'resolution.json'
    if write and not (ROOT/f).exists():(ROOT/f).write_text(json.dumps(doc,indent=2)+'\n',encoding='utf8')
    assert get(f)==doc
    return result
if __name__=='__main__':print(run('--write' in sys.argv))
