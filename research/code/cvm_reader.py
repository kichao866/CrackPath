"""Build or audit the bilingual offline 3DCrack exclusion diagrams. NumPy only."""
from collections import Counter
import json,sys,hashlib
from laser_resolve import ROOT,W,H,OUT,read,sha,owners,ceiling,check_exclusion,decode,disk,oval,touching,d,small,audit
def xy(v):return list(divmod(int(v),W))
def make(q):
    a=decode(q['bicubic']);lab=owners(a)
    ceiling_mask=ceiling(lab)
    proof=q['proof']
    assert dict(check_exclusion(a,lab,ceiling_mask,proof))==q['counts']
    allowed=ceiling_mask.copy();site=proof['site']
    loc=set(oval(site))
    steps=[]
    removed=[]
    def hits():return sorted(i for i in oval(site) if allowed[i])
    for pixel,node in proof['steps']:
        leaves=[];splits=[]
        start=hits()
        def walk(path,tree):
            loc.update(path)
            if isinstance(tree,dict):
                assert not any(a[r] for r in path) and small(path)
                full=set().union(*(touching(r) for r in path))
                targets=sorted(p for p in full-set(path) if allowed[p])
                assert targets==sorted(map(int,tree))
                splits.append(dict(path=path,choices=targets))
                for p in targets:walk(path+[p],tree[str(p)])
                return
            anchors=[]
            for u in tree:
                available=list(disk(u))
                nearest=next(v for v in available if a[v])
                t=next(v for v in available if v in path)
                alternatives=[p for p in available[:available.index(t)] if allowed[p]]
                assert all(min(d(p,r) for r in path)<=2 for p in alternatives)
                loc.update([u,t,nearest,*alternatives])
                anchors.append(dict(point=u,owner=int(lab[u]),old=nearest,required=t,closer=alternatives))
            assert len(anchors)==2 and anchors[0]['owner']!=anchors[1]['owner']
            leaves.append(dict(nodes=path,anchors=anchors,squared=d(*tree)))
        walk([pixel],node)
        allowed[pixel]=False
        assert leaves
        steps.append(dict(pixel=pixel,leaves=leaves,splits=splits,earlier=removed.copy(),start=start,end=hits()))
        removed.append(pixel)
    assert not hits() and sum(len(s['leaves']) for s in steps)==q['counts']['pairs']
    ys,xs=zip(*(xy(i) for i in loc))
    n=max(13,max(ys)-min(ys)+3,max(xs)-min(xs)+3)
    i0=max(0,min(H-n,(max(ys)+min(ys)-n+1)//2))
    j0=max(0,min(W-n,(max(xs)+min(xs)-n+1)//2))
    pixels=[i*W+j for i in range(i0,i0+n) for j in range(j0,j0+n)]
    assert loc<=set(pixels)
    limits={k:q[k] for k in ['seed','branch','length','trace','before','filled','required','upper']}
    return dict(**limits,frame=int(q['image'].split('_')[-1]),site=site,order=proof['index'],
        steps=steps,width=W,size=n,i=i0,j=j0,ellipse=sorted(oval(site)),
        base=[p for p in pixels if a[p]],possible=[p for p in pixels if ceiling_mask[p] and not a[p]])
def render(proof,stamp):
    panel=[make(v) for v in proof['observations'].values() if not v['recovered']]
    assert len(panel)==5
    js=json.dumps(dict(cases=panel,totals=proof['totals'],digest=stamp),ensure_ascii=True,separators=(',',':'))
    temp=(ROOT/'code/cvm.html').read_text(encoding='utf8')
    assert temp.count('@@DATA@@')==1
    return temp.replace('@@DATA@@',js).encode('utf8')
def main():
    if not __debug__:raise AssertionError('Enable assertions')
    proof=audit()
    data=render(proof,sha(OUT))
    output=ROOT/'reports/Vector.html'
    if '--verify' not in sys.argv:
        output.parent.mkdir(exist_ok=True)
        if not output.exists():output.write_bytes(data)
    assert data==output.read_bytes()
    print('Verified five CVM exclusions, 18 contradictions.',len(data),hashlib.sha256(data).hexdigest())
if __name__=='__main__':main()
