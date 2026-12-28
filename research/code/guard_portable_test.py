"""Cross-check the standalone implementation on edge cases and archived predictions.
--write is run once with native dependencies. Use --compact for portable replay.
"""
from pathlib import Path
from collections import Counter
import argparse,csv,gzip,hashlib,json,os
import numpy as np
from guard_mask import demo,apply,verify
ROOT=Path(__file__).resolve().parents[1]
AUD=ROOT/'results/audit'
FILE=AUD/'guard_portable.npz'
META=AUD/'guard_portable.json'
def sha(file):return hashlib.sha256(file.read_bytes()).hexdigest()
def inputs():
    from predictions import Reader
    for seed in (42,3407,2026):
        path=ROOT/'results/certified'/str(seed)
        with gzip.open(path/'images.csv.gz','rt') as f:
            rows=[d for d in csv.DictReader(f) if d['method']=='bicubic']
        with Reader(path) as reader:
            for ds in sorted({r['ds'] for r in rows}):
                ids=[r['id'] for r in rows if r['ds']==ds]
                for uid in [ids[0],ids[len(ids)//2],ids[-1]]:
                    yield str(seed)+'/'+uid,np.stack([reader.read(uid,k) for k in ('bicubic','crackpath','protect_cp','protect_fill')])
def trials():
    yield demo()
    rng=np.random.default_rng(60279)
    for shape in [(1,1),(1,23),(18,1),(5,7),(11,15),(15,20),(21,28),(37,82)]:
        for v in [0,.015,.11,.2,.45,.74,.85,1]:
            for p in [0,.19,.5,.81,1]:
                yield np.uint8(rng.random(shape)<v),np.uint8(rng.random(shape)<p)
def test(native=True,write=False):
    if not __debug__:raise RuntimeError('Run Python with assertions enabled')
    if write and not FILE.exists():
        names,w=zip(*inputs(),strict=True)
        assert len(names)==72 and len(set(names))==len(names)
        out=np.packbits(np.stack(w),axis=3,bitorder='little')
        assert out.shape==(72,4,512,64)
        np.savez_compressed(FILE,images=out,uid=np.asarray(names))
    with np.load(FILE,allow_pickle=False) as z:
        ids=z['uid'].tolist();v=np.unpackbits(z['images'],axis=3,bitorder='little')
    saved=iter(inputs()) if native else None
    count=Counter();digest=hashlib.sha256()
    sources={k:sha(ROOT/'code'/k) for k in ['guard_mask.py','guard_portable_test.py','certified.cpp','certified_build.py','certified_check.py']}
    def compare(a,b,label,target=None):
        m,r=apply(a,b,False)
        if native:
            ref,_=apply(a,b,True)
            assert np.array_equal(m,ref),(label,dict(count))
        if target is not None:assert np.array_equal(m,target),(label,dict(count))
        digest.update(m.tobytes())
        count[label]+=1
        count['pixels']+=int(m.size)
        for k in ('affected_anchors','accepted_add','accepted_remove'):count[k]+=r[k]
    for a,b in trials():compare(a,b,'constructed')
    for uid,record in zip(ids,v,strict=True):
        if native:
            n,x=next(saved)
            assert uid==n and np.array_equal(x,record)
        a,b,c,d=record
        compare(a,b,'from_model',c)
        compare(a,np.ones_like(a),'from_fill',d)
    assert count['constructed']==321 and count['from_model']==count['from_fill']==72
    # These changes violate at least one of the geometric conditions.
    a,b=demo()
    for z in [b,np.zeros_like(a),np.ones_like(a)]:
        try:verify(a,z)
        except AssertionError:count['invalid_rejected']+=1
    assert count['invalid_rejected']==3
    result=dict(programs=sources,fixtures_sha256=sha(FILE),prediction_digest=digest.hexdigest(),counts=dict(count))
    if write and not META.exists():META.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    assert result==json.loads(META.read_text(encoding='utf-8'))
    print(json.dumps(result['counts']),digest.hexdigest())
if __name__=='__main__':
    p=argparse.ArgumentParser();mode=p.add_mutually_exclusive_group()
    mode.add_argument('--compact',action='store_true');mode.add_argument('--write',action='store_true')
    cfg=p.parse_args();test(not cfg.compact,cfg.write)
