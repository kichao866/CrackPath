"""Post hoc decomposition input. Store only per-set foreground counts, no reference bitmaps."""
from rater_score import marks,PLAN,D,MAN,archive,HEAD,REF,sha,read_json,write_json
import numpy as np,csv,gzip,sys,hashlib
def run(save=False):
    by={r['id']:r for r in read_json(MAN)}
    ix={t['id']:t for t in read_json(D/'index.json')['pairs'] if t['eligible']}
    recorded=read_json(D/'scores.json')['source']
    groups={}
    with archive() as z:
        for uid,row in ix.items():
            targets,n,h=marks(z,row,by[uid])
            assert recorded[uid]==dict(unb=h,polygons=n,grid=[hashlib.sha256(m.tobytes()).hexdigest() for m in targets])
            groups[uid]=targets
    entries=[]
    for s in PLAN['seeds']:
        path=D/f'images_{s}.npz'
        assert sha(path)==read_json(D/'maps.json')['files'][str(path)]
        with np.load(path) as q:d={k:q[k] for k in q.files}
        for i,uid in enumerate(d['id']):
            a,b,o=[d[k][i] for k in ('a','b','regions')]
            signals=[a,b]+[o==k for k in range(1,int(d['n'][i])+1)]
            for j,v in enumerate(signals,-1):
                nz=int(v.sum())
                addition=0 if j<=0 else (1 if b[v][0] else -1)
                if j>0:assert np.all(b[v]==(addition==1)) and np.all(a[v]!=b[v])
                entries.append((uid,ix[uid]['group'],s,d['arm'][i],j,addition,nz,*[int((y&v).sum()) for y in groups[uid]]))
    fields=HEAD.split()+['region','sign','area',*REF]
    p=D/'overlap.csv.gz'
    if save and not p.exists():
        with gzip.open(p,'xt',encoding='utf8',newline='') as g:
            w=csv.writer(g)
            w.writerow(fields);w.writerows(entries)
    with gzip.open(p,'rt',encoding='utf8',newline='') as g:
        view=csv.reader(g)
        assert next(view)==fields
        for row,expected in zip(view,entries,strict=True):assert row==list(map(str,expected))
    res=dict(rows=len(entries),files={str(f):sha(f) for f in [p,D/'scores.json',D/'analysis.json','code/rater_overlay.py']},
        status='Post hoc. Decompose the gain into overlap and route terms after observing the sign tables.',
        coding='region -1 means the entire reference input prediction (bicubic), 0 means the restored prediction, 1..n signed operations.')
    doc=D/'overlay.json'
    if save and not doc.exists():write_json(doc,res)
    assert read_json(doc)==res
    print(len(entries),'area and in-reference counts')
if __name__=='__main__':run('--write' in sys.argv)
