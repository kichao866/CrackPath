"""Rebuild the optional compact mask index from a completed endpoint-control run.
Original predictions, per-image and per-route scores are left unchanged. Verify
that every replayed output has the exact recorded equivalence class and counts.
"""
from common import *
import gap_evaluation as g
from predictions import Writer,compress
from contextlib import ExitStack
import pandas as pd,sys
from concurrent.futures import ProcessPoolExecutor
def one(r):
    x,y=read_pair(r)
    pred,info=g.predict(r,x)
    seen={};blocks=[];checks={}
    for name,m in pred.items():
        digest=hashlib.blake2b(m,digest_size=16).hexdigest()
        if digest not in seen:
            seen[digest]=name
            blocks.append((name,*m.shape,digest,compress(m)))
        tp=int((m&y).sum());fp=int(m.sum())-tp;fn=int(y.sum())-tp
        checks[name]=(seen[digest],tp,fp,fn)
    return r['id'],blocks,checks,info
def run(seed):
    root=g.ROOT_G/str(seed)
    meta=read_json(root/'complete.json')
    if 'stored_masks' in meta:
        assert (root/'mask_index.csv.gz').exists() and (root/'masks.zst').exists()
        return
    rows=select(['test','external'])
    data=pd.read_csv(root/'images.csv.gz',usecols=['id','method','path_key','tp','fp','fn'])
    ref={(r.id,r.method):(r.path_key,r.tp,r.fp,r.fn) for r in data.itertuples()}
    log=pd.read_csv(root/'decisions.csv.gz').set_index('id',drop=False).to_dict('index')
    assert len(log)==len(rows)
    count=0
    with ExitStack() as stack,ProcessPoolExecutor(4,initializer=g.boot,initargs=(seed,False)) as pool:
        store=Writer(root,stack)
        for uid,blocks,checks,info in pool.map(one,rows,chunksize=5):
            for m,c in checks.items():
                assert c==ref[uid,m],(uid,m)
                count+=1
            assert info==log[uid]
            store.add(uid,blocks)
        assert count==len(data)
    store.finish()
    (root/'mask_index.csv.gz.part').replace(root/'mask_index.csv.gz')
    meta.update(stored_masks=store.n,mask_encoding='zstd frames, little-endian packed bits',replayed_rows=count)
    write_json(root/'complete.json',meta)
    print('verified endpoint controls',seed,count,store.n,flush=True)
if __name__=='__main__':
    for a in sys.argv[1:]:
        if a=='batch':
            for s in [3407,42,2026]:
                while not (g.ROOT_G/str(s)/'complete.json').is_file():time.sleep(30)
                run(s)
        else:run(int(a))
