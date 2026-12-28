"""Check the gap in covered grid sites for the twelve capped laser solves.
The measured masks and their scores are never replaced. Use --solve with
NumPy and OpenCV to solve from the recorded initial masks in either archive.
"""
from journal_verify import ROOT,SEEDS,sha,read,rows
from contextlib import nullcontext
from collections import Counter
import json,base64,zlib,hashlib,sys
import numpy as np
A='results/audit/laser/'
P=A+'uncapped.json'
def packed(x):return base64.b64encode(zlib.compress(np.packbits(x,bitorder='little').tobytes(),9)).decode('ascii')
def decode(b,h,w):
    y=zlib.decompress(base64.b64decode(b,validate=True))
    assert len(y)==(h*w+7)//8
    return np.unpackbits(np.frombuffer(y,'u1'),count=h*w,bitorder='little').reshape(h,w)
def score(a):
    h,w=a.shape;out=np.zeros_like(a)
    b=np.pad(a,2)
    for i in range(5):
        for j in (range(5) if 0<i<4 else [2]):out|=b[i:i+h,j:j+w]
    return int(out.sum())
def apply(a,x):
    assert x==sorted(set(x)) and all(0<=i<a.size and not a.flat[i] for i in x)
    b=a.copy()
    if x:b.ravel()[x]=1
    return b
def solve(build,raw,full):
    if raw:from predictions import Reader
    if full:from rooted_exact import maximise
    if build:assert full and raw and not (ROOT/P).exists()
    record=None if build else read(P)
    d=read(A+'index.json');proof=Counter()
    tests='results/audit/negative/nearest/rooted/completion/unit.json'
    refs=[A+'geometry.json',A+'resolution.json',A+'index.json','code/laser_exact.py','code/rooted_exact.py','code/rooted.py',tests]
    entries={}
    for grid in ['native','standard']:
        for s in SEEDS:
            folder=f'results/laser/{grid}/{s}/'
            f=folder+'decisions.csv.gz'
            refs.append(f)
            with (Reader(ROOT/folder) if raw else nullcontext()) as reader:
                for ix,t in enumerate(rows(f)):
                    frame=d[ix]
                    name=frame['id']
                    assert name==t['id']
                    proof['checked']+=1
                    if int(t['fill_exact']):
                        proof['certified_original']+=1
                        continue
                    tag=f'{grid}_{s}_{name}'
                    shape=(frame['height'],frame['width']) if grid=='native' else (512,512)
                    item=None if build else record['entries'][tag]
                    data=packed(reader.read(name,'bicubic')) if build else item['base']
                    a=decode(data,*shape)
                    mask=reader.read(name,'rooted') if raw else None
                    if raw:assert np.array_equal(a,reader.read(name,'bicubic')) and np.all(a<=mask)
                    old=np.flatnonzero(a^mask).tolist() if build else item['old']
                    cap=apply(a,old)
                    if raw:assert np.array_equal(cap,mask)
                    if full:
                        exact,stats=maximise(a)
                        new=np.flatnonzero(exact^a).tolist()
                        assert np.array_equal(exact,apply(a,new))
                    else:
                        new,stats=item['new'],item['statistics']
                        exact=apply(a,new)
                    x,y,z=map(score,(a,cap,exact))
                    assert x==int(t['fill_covered']) and y-x==int(t['fill_gain']) and len(old)==int(t['fill_added'])
                    assert z-x==stats['gain'] and len(new)==stats['added'] and z-x<=stats['possible']==int(t['fill_possible'])
                    assert (z,len(new),new[::-1])>=(y,len(old),old[::-1])
                    detail=dict(grid=grid,seed=s,image=name,base=data,old=old,new=new,statistics=stats,
                        unchanged=int(old==new),coverage_diff=z-y,additional_edits=len(new)-len(old))
                    entries[tag]=detail
                    proof.update(limited=1,identical=int(old==new),same_coverage=int(y==z),sites_recovered=z-y,states=stats['states'],
                                 old_gain=y-x,optimal_gain=z-x)
                    print(tag,len(old),len(new),y-x,z-x,stats['states'],flush=True)
    assert proof['limited']==len(entries)==12 and proof['certified_original']==2724 and proof['checked']==2736
    result=dict(statement='Post hoc gap check, area under 17-site coverage only. No changes to any evaluated mask or branch.',
        files={n:sha(n) for n in refs},entries=entries,summary=dict(proof))
    if not build:assert record==result
    print('Coverage optimality audit',dict(proof),flush=True)
    return result
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Enable assertions')
    write='--write' in sys.argv
    x=solve(write,write or '--raw' in sys.argv,write or '--solve' in sys.argv)
    if write:
        with (ROOT/P).open('x',encoding='utf8',newline='\n') as f:json.dump(x,f,indent=2,allow_nan=False)
