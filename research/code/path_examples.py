"""Verify five illustrated cases against archived masks and both path directions.
Create a small, browser-readable extract. Never sample the illustrative cases as a test set.
"""
from pathlib import Path
import base64,csv,gzip,io,json
from collections import defaultdict
import numpy as np
import cv2
from common import read_pair,read_json,select
from metrics import reference,skeleton
from raw import evaluate_rows,FIELDS,rounded
from predictions import Reader
from budgets import main_folder

DEST=Path('results/cases')
def bits(a):
    return base64.b64encode(np.packbits(np.asarray(a,dtype='uint8'),bitorder='little').tobytes()).decode('ascii')
def extract(p,ids):
    result=defaultdict(list)
    with gzip.open(p,'rt',newline='') as f:
        src=csv.reader(f)
        head=next(src)
        for row in src:
            if row[0] in ids:result[row[0]].append(dict(zip(head,row,strict=True)))
    assert set(result)==ids
    return result
def emit(p,db):
    with (DEST/p).open('w',newline='') as f:
        w=csv.DictWriter(f,next(iter(db.values()))[0].keys(),lineterminator='\n')
        w.writeheader()
        for rows in db.values():w.writerows(rows)
def make():
    cases=read_json(DEST/'explorer.json')['cases']
    assert len(cases)==5 and {c['seed'] for c in cases}=={3407}
    ids={c['id'] for c in cases}
    truth={r['id']:r for r in select(['test','external']) if r['id'] in ids}
    root=main_folder(3407)
    imgs,paths,alloc=[extract(root/(n+'.csv.gz'),ids) for n in ('images','paths','allocation')]
    entries={};total=0
    with Reader(root) as reader:
        for ex in cases:
            uid=ex['id'];row=truth[uid]
            assert row['ds']!='S2DS'
            rgb,gt=read_pair(row);ref=reference(gt)
            assert gt.shape==(512,512)
            table=imgs[uid]
            mapping={t['method']:t['path_key'] for t in table}
            assert len(mapping)==len(table)==16
            pred={m:reader.read(uid,m) for m in mapping}
            vals,txt,*_=evaluate_rows(row,rgb,gt,pred,'bicubic')
            for rec,stored in zip(vals,table,strict=True):
                for k in rec:assert str(rounded(rec[k],9))==stored[k],(uid,k,rec[k],stored[k])
            rows=list(csv.DictReader(io.StringIO(txt),fieldnames=FIELDS))
            assert rows==paths[uid],(uid,len(rows),len(paths[uid]))
            for a in alloc[uid]:
                assert a['chosen_path_key']==mapping[a['used_method']]
            n=ex['positive_paths'];neg=ex['negative_paths']
            coords=ref.coords()
            routes=[[int(a),int(b),float(d),int(t)] for a,b,d,t in ref.paths()]
            assert n==len(coords) and len(routes)==n+neg
            for i,line in enumerate(coords):
                assert {line[0],line[-1]}==set(routes[i][:2])
            maskpack={}
            for key in dict.fromkeys(mapping.values()):
                raw=[x for x in rows if x['direction']=='gt' and x['key']==key]
                assert len(raw)==n+neg
                check=[]
                d=cv2.dilate(pred[key],cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5))).ravel()
                for i,x in enumerate(raw):
                    vals=[float(x[k]) for k in FIELDS[8:]]
                    st,on,cov,_,_,same=vals[:6]
                    assert int(x['route'])==i and int(x['negative'])==int(i>=n)
                    assert on==st%2 and on==(same and (i>=n or cov>=.7))
                    if i<n:
                        covered=d[coords[i]]
                        assert abs(covered.mean()-cov)<1e-6
                        vals.append(bits(covered))
                    check.append(vals)
                maskpack[key]=dict(mask=bits(pred[key]),data=check)
            cp=maskpack[mapping['crackpath']]['data']
            pick={'connect':(False,1),'break':(False,2),'false':(True,1)}
            focus=next((j for j,v in enumerate(cp) if (j>=n,v[0])==pick.get(ex['key'])),None)
            if ex['key'] in pick:assert focus is not None
            if focus is None:
                focus=max(range(n),key=lambda j:(abs(cp[j][0]-1.5)<1,cp[j][3],routes[j][2]))
            total+=(n+neg)*len(mapping)
            entries[ex['key']]=dict(id=uid,seed=3407,ds=row['ds'],truth=bits(skeleton(gt)),
                routes=routes,coords=coords,positive=n,alias=mapping,masks=maskpack,focus=focus)
            print(ex['key'],n,neg,len(mapping),len(maskpack),'route',focus,'state',cp[focus][0])
    counts=dict(cases=len(cases),outputs=sum(map(len,imgs.values())),stored_both=sum(map(len,paths.values())),
                forward_expanded=total,allocation_rows=sum(map(len,alloc.values())))
    out=dict(counts=counts,columns=FIELDS[8:]+['coverage_bits'],cases=entries)
    (DEST/'path_examples.json').write_text(json.dumps(out,allow_nan=False,separators=(',',':'))+'\n')
    for name,db in [('images',imgs),('paths',paths),('allocation',alloc)]:
        emit('example_'+name+'.csv',db)
    print(counts)
if __name__=='__main__':make()
