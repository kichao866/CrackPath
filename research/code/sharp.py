"""A posteriori sharpness check. Replays the last undecided common-component route.
Uses only Python's standard library. Coordinates in (row,column), starting at zero.
Use --compact for the smaller audit ZIP. --write is reserved for building the record.
"""
import argparse,csv,gzip,hashlib,math,json
from collections import Counter,defaultdict
from itertools import combinations
from negative_verify import ROOT,LOC,source,get,sha,scopes
from relay import reveal
DISC=tuple(sorted(((i,j) for i in range(-4,5) for j in range(-4,5) if i*i+j*j<=16),
                  key=lambda e:(e[0]**2+e[1]**2,e)))
N8=tuple(q for q in DISC if 0<q[0]**2+q[1]**2<=2)
H=tuple(q for q in DISC if (abs(q[0])<=1 and abs(q[1])<=2) or (abs(q[0])==2 and q[1]==0))
assert len(DISC)==49 and len(N8)==8 and len(H)==17
def dist(a,b):return (a[0]-b[0])**2+(a[1]-b[1])**2
def patch(t,order=DISC,size=512):
    y,x=t
    return [(y+i,x+j) for i,j in order if 0<=y+i<size and 0<=x+j<size]
def labels(mask):
    owner={};c=0
    for t in sorted(mask):
        if t in owner:continue
        c+=1
        todo=[t];owner[t]=c
        for p in todo:
            for z in patch(p,N8):
                if z in mask and z not in owner:
                    owner[z]=c;todo.append(z)
    return owner
def support(lab):
    groups=defaultdict(set)
    for x,k in lab.items():
        for z in patch(x):groups[z].add(k)
    return dict(groups)
def envelope(lab):
    supp=support(lab)
    # On this 512-square grid every point has a neighbour at distance 3.
    # A pixel outside supp cannot meet even that one necessary pair test.
    possible=set(lab)
    for t in set(supp)-set(lab):
        d=patch(t)
        if all(z in supp for z in d) and set.intersection(*(supp[z] for z in d)):
            possible.add(t)
        elif all(dist(y,z)<9 or not supp.get(y,set()).isdisjoint(supp.get(z,set())) for y,z in combinations(d,2)):
            possible.add(t)
    return possible
def checkerboard():
    # The common-component restriction cannot be omitted from the argument for Q.
    lattice={(r,c) for r in range(0,16,2) for c in range(0,16,2)}
    owners=defaultdict(list)
    for i in range(256):
        t=divmod(i,16)
        owners[next(p for p in patch(t,size=16) if p in lattice)].append(t)
    assert len(owners)==64 and set(map(len,owners.values()))=={4}
    assert max(dist(x,y) for block in owners.values() for x,y in combinations(block,2))==2
    # Empty input, no new nearest link at ranges >=3. The first point alone links the two anchors below.
    assert (0,0) in lattice and (0,3) in patch((0,0),size=16)
    return len(owners)
def inspect_case(c):
    a={divmod(t,512) for t in c['base']};old=labels(a)
    points=[divmod(t,512) for t in c['points']]
    ends=[divmod(t,512) for t in c['anchors']]
    assert len(points)==len(set(points))==138 and [points[0],points[-1]]==ends
    assert math.isclose(sum(math.sqrt(dist(x,y)) for x,y in zip(points,points[1:])),c['length'])
    assert len(a)==6970 and max(old.values())==12
    assert hashlib.blake2b(bytes(int(divmod(i,512) in a) for i in range(512*512)),digest_size=16).hexdigest()==c['digest']
    q=envelope(old);batch=labels(q)
    assert len(q)==7124
    # The case-specific unfiltered Q preserves common relations. Check both inclusions of each disc region.
    mapping={batch[t]:old[t] for t in a}
    assert set(mapping)==set(batch.values()) and all(mapping[batch[t]]==old[t] for t in a)
    assert len(set(mapping.values()))==len(mapping)
    assert support(old)==support({t:mapping[b] for t,b in batch.items()})
    # Any candidate connected to both endpoints belongs to this single component of Q.
    choices=[[t for t in patch(x) if t in q] for x in ends]
    assert [len(v) for v in choices]==[20,43]
    origin={batch[t] for candidates in choices for t in candidates}
    assert len(origin)==1
    label=origin.pop()
    component={t for t in q if batch[t]==label}
    before={t for t in a if old[t]==mapping[label]}
    def hit(mask):return {k for k in points if not mask.isdisjoint(patch(k,H))}
    needed=(7*len(points)+9)//10
    assert len(hit(before))==96 and len(hit(component))==needed==97
    unique=hit(component)-hit(before)
    assert unique=={(110,136)}
    anchor=unique.pop()
    forced=[x for x in patch(anchor,H) if x in component]
    assert set(forced)=={(110,138),(109,138)}
    # Losing either sample or both pixel options makes 97 covered samples unattainable.
    assert len(hit(component-set(forced)))==96
    # If either option belongs to the connecting component, t inevitably snaps to it.
    # In the tied case the two options are adjacent, so if both are present, both are in that component.
    t=(111,136)
    rank=[u for u in patch(t) if u in q]
    assert rank[:3]==[(110,138),(109,138),(113,134)]
    assert set(rank[:2])==set(forced) and dist(*forced)<=2
    assert [dist(x,t) for x in rank[:3]]==[5,8,8]
    old_match=lambda z:next((u for u in patch(z) if u in a),None)
    previous=old_match(t)
    assert previous==rank[2] and old[previous]!=mapping[label]
    # At least one output pixel w at distance <=4 from each end is in the connecting component.
    # That pixel matches itself in the output, creating a forbidden nearest pair (t,w).
    witnesses=[]
    for group in choices:
        assert all(9<=dist(t,w)<=96**2 and old[old_match(w)]==mapping[label] for w in group)
        witnesses.append(dict(n=len(group),min_d2=min(dist(t,w) for w in group),max_d2=max(dist(t,w) for w in group)))
    return dict(id=c['id'],route=c['route'],seed=c['seed'],base_pixels=len(a),envelope_pixels=len(q),
            route_samples=len(points),original_coverage=96,required=needed,only_new_sample=list(anchor),
            forced_pixels=[list(u) for u in rank[:2]],conflict=list(t),old_match=list(previous),end_discs=witnesses,
            attainable_common_alone=1,attainable_common_with_both=0)
def verify(compact=False,write=False):
    assert __debug__ and not (compact and write)
    c=get(LOC+'sharp_case.json')
    if not compact:
        for key,value in c['sha256'].items():assert sha(key)==value
    assert sha('code/sharp_build.py')==c['code']
    check=inspect_case(c)
    files={};count=Counter();six=Counter();per={};discrepancies=[]
    for phase in ['original','extra']:
        extra=phase=='extra'
        groups=[v for v in get('results/audit/capture_index.json' if extra else 'data/index/manifest.json') if v['split']!='train']
        endpoints=reveal(LOC+'relay_'+phase+'.csv.gz')
        for seed in [42,3407,2026]:
            f=LOC+phase+'_'+str(seed)+'.csv.gz'
            decisions='results/'+('acquisition' if extra else 'certified')+'/closing/'+str(seed)+'/decisions.csv.gz'
            for file in (f,decisions):files[file]=sha(file)
            for rec,r,m in zip(groups,source(f),source(decisions),strict=True):
                k=r['id'];assert k==m['id']==rec['id']
                pos=endpoints.get(k,[])
                assert len(pos)==int(r['P']) and all(dist(divmod(u,512),divmod(v,512))>=9 for u,v in pos)
                # All sampled endpoints are at least 3 pixels apart. The relay lemma covers the long ones.
                near=int(r['loose'])&int(r['near_contact'])
                common=int(r['common_ceiling'])
                for name,cap,tag in [('nearest',near,'near'),('common',common,'common')]:
                    start=int(m['bicubic_'+name+'_p'])
                    end=int(m['protect_fill_'+name+'_p'])
                    assert start==int(r[tag+'_start']) and end==int(r[tag+'_union_certified'])
                    assert not (start&~end or end&~cap)
                    assert int(m['protect_fill_'+name+'_n'])==int(m['bicubic_'+name+'_n'])
                    left=cap^end
                    if left:
                        assert name=='common' and left==1<<c['route'] and (k,seed)==(c['id'],c['seed'])
                        assert list(pos[c['route']])==c['anchors'] and start==end
                        discrepancies.append((k,seed))
                entry=Counter(instances=1,positive=len(pos),
                    near_missed=len(pos)-int(r['near_start']).bit_count(),common_missed=len(pos)-int(r['common_start']).bit_count(),
                    nearest_joint=(near^int(r['near_start'])).bit_count(),
                    common_joint=(int(r['common_union_certified'])^int(r['common_start'])).bit_count(),
                    common_only=(common^int(r['common_start'])).bit_count())
                count.update(entry)
                for scope in scopes(rec):
                    if scope=='ALL':six.update(entry)
                    per.setdefault((scope,seed),Counter()).update(entry)
    assert discrepancies==[(c['id'],c['seed'])]
    assert count==Counter(instances=21537,positive=427623,near_missed=303978,common_missed=303759,
                          nearest_joint=58,common_joint=59,common_only=60)
    assert six==Counter(instances=13506,positive=258729,near_missed=193606,common_missed=193446,
                        nearest_joint=15,common_joint=16,common_only=16)
    out='results/stats/sharp_seeds.csv'
    if write and not (ROOT/out).exists():
        with (ROOT/out).open('w',encoding='utf8',newline='') as fp:
            w=csv.writer(fp,lineterminator='\n');w.writerow(['scope','seed',*count])
            for (scope,s),row in sorted(per.items()):w.writerow([scope,s,*[row[k] for k in count]])
    for row in source(out):
        key=row.pop('scope'),int(row.pop('seed'))
        assert dict(per.pop(key))=={k:int(v) for k,v in row.items()}
    assert not per
    for file in (LOC+'relay.json',LOC+'sharp_case.json','code/sharp.py','code/sharp_build.py','code/relay.py','code/negative_verify.py',out):
        files[file]=sha(file)
    audit=dict(scope='Exploratory, conditional on simultaneous protection of all possible nearest and common links. '
                 'Counts include repeated observations across seeds. The common-only maximum also uses the envelope in one case.',
            files=files,six=dict(six),all=dict(count),case=check,checkerboard_components=checkerboard())
    path=LOC+'sharp.json'
    if write and not (ROOT/path).exists():(ROOT/path).write_text(json.dumps(audit,indent=2)+'\n',encoding='utf8')
    assert get(path)==audit
    return dict(six=dict(six),all=dict(count),case=check)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--write',action='store_true');p.add_argument('--compact',action='store_true')
    opt=p.parse_args()
    print(json.dumps(verify(opt.compact,opt.write),indent=2))
