"""Independent, standard-library enumeration for the nearest-owner unit counts.
Run without flags on either archive. --replay also runs the original unit and
raster checks with NumPy, OpenCV and SciPy. The frozen receipt is preserved.
"""
import argparse,csv,gzip,hashlib,json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
D='results/audit/negative/nearest/'
def read(f):
    return json.loads((ROOT/f).read_text(encoding='utf8'))
def sha(f):
    return hashlib.sha256((ROOT/f).read_bytes()).hexdigest()
def count(h,w):
    # All binary masks. Flood-fill 8-neighbours using an explicit stack.
    xy=[(i,j) for i in range(h) for j in range(w)]
    ids=range(len(xy))
    def squared(i,j):
        return (xy[i][0]-xy[j][0])**2+(xy[i][1]-xy[j][1])**2
    neighbours=[[j for j in ids if 0<squared(i,j)<=2] for i in ids]
    candidates=[sorted([j for j in ids if squared(i,j)<=16],key=lambda j:(squared(i,j),j)) for i in ids]
    pairs=[(i,j) for i in ids for j in range(i) if 9<=squared(i,j)<=96**2]
    states=[]
    for mask in range(1<<len(xy)):
        label={}
        for i in ids:
            if i in label or not (mask>>i)&1:continue
            label[i]=i
            stack=[i]
            while stack:
                for j in neighbours[stack.pop()]:
                    if (mask>>j)&1 and j not in label:
                        label[j]=i
                        stack.append(j)
        owner=[next((label[j] for j in row if j in label),None) for row in candidates]
        matches=sum(1<<i for i in ids if owner[i] is not None)
        links=sum(1<<k for k,(i,j) in enumerate(pairs) if owner[i] is not None and owner[i]==owner[j])
        states.append((links,matches))
    tested=valid=activated=0
    for pre,seen in states:
        for post,covered in states:
            tested+=1
            if post & ~pre:continue
            valid+=1
            activated+=bool(covered & ~seen)
    assert tested==4**(h*w)
    return dict(shape=[h,w],tested=tested,valid=valid,activated=activated)

def verify(write=False,replay=False):
    if not __debug__:raise RuntimeError('Run Python without -O')
    saved=read(D+'verified.json')
    inv=read(D+'inventory.json')
    assert sha(D+'inventory.json')==saved['inventory']
    assert sha('code/nearest_verify.py')==saved['verifier']=='cf83f60ac43a2359ba2ff98ef38a42f5d4e79d939d9b00fadf8cf5ec77cb0d13'
    assert sha(D+'algorithm.json')==inv['seal']
    for key,h in read(D+'algorithm.json')['files'].items():assert sha(key)==h,key
    for key,h in inv['files'].items():assert sha(key)==h,key
    assert sha(D+'verified.json')==read(D+'resolution.json')['files'][D+'verified.json']
    report=read(D+'tests.json')
    rows=[count(1,11),count(2,5)]
    assert rows==report['exhaustive']
    tested,valid,activated=(sum(r[k] for r in rows) for k in ('tested','valid','activated'))
    assert (tested,valid,activated)==(5242880,1713185,67359)
    # Reconstruct the final loop iteration separately. The original verifier
    # checks the right total at L71, then assigns n again at L90 and saves at L107.
    with gzip.open(ROOT/(D+'routes.csv.gz'),'rt',newline='',encoding='utf8') as f:
        routes=list(csv.DictReader(f))
    total=0
    for row in routes:
        assert int(row['offset'])==total
        total+=int(row['samples'])
    assert total==saved['verified_pixels']==478335
    assert len(routes)==saved['verified_candidates']==2853 and len(saved['residuals'])==6
    assert int(routes[-1]['samples'])==saved['exhaustive']==250
    if write:assert replay
    if replay:
        import nearest_unit,nearest_verify
        assert nearest_unit.unit()==report
        assert nearest_verify.verify(compact=True,scan=True)==dict(checked=1262,candidates=2853,samples=478335,raster=True,unsettled=6)
    names=['code/nearest_count.py','code/nearest_unit.py','code/nearest_verify.py']+[D+n for n in
           ('verified.json','inventory.json','tests.json','routes.csv.gz','resolution.json')]
    receipt=dict(files={k:sha(k) for k in names},
        correction='nearest_verify.py L70-71 validated the enumeration. L90 reused n for route length. L107 saved the last length as exhaustive. Only this field is superseded.',
        legacy=dict(exhaustive=saved['exhaustive'],last_route=routes[-1]),
        independent=rows,exhaustive=tested,valid=valid,activated=activated,
        routes=len(routes),samples=total,residuals=saved['residuals'])
    path=D+'count_note.json'
    if write and not (ROOT/path).exists():
        (ROOT/path).write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf8')
    assert read(path)==receipt
    return {k:receipt[k] for k in ('exhaustive','valid','activated','routes','samples')}

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replay',action='store_true')
    parser.add_argument('--write',action='store_true')
    args=parser.parse_args()
    print(verify(args.write,args.replay))
