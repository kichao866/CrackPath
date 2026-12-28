"""Independent audit and single-image reconstruction without PyTorch, input photos or reference masks.
From the CrackPath folder:
python code/operation_review.py 3407
python code/operation_review.py 3407 --id IMAGE_ID --bits 5 --output masked.png
Use --id without --bits to recover the exact chosen plan.
"""
import argparse,json
import numpy as np
import zstandard as zstd
from pathlib import Path
from predictions import Reader
def read(folder):
    with np.load(folder/'candidates.npz',allow_pickle=False) as q:return dict(q)
def labels(f,offset,i):
    f.seek(int(offset[i]))
    block=f.read(int(offset[i+1]-offset[i]))
    raw=zstd.ZstdDecompressor().decompress(block,max_output_size=512**2)
    return np.frombuffer(raw,dtype=np.uint8).reshape(512,512)
def edited(base,regs,bits):
    vec=np.uint8([(bits>>i)&1 for i in range(14)])
    return base^np.r_[np.uint8(0),vec][regs]
def check_arrays(d):
    n,e,s=d['n'],d['e'],d['s']
    assert d['sub'].shape==(len(n),112) and d['state_pred'].shape==(len(n),14,2,4)
    assert np.all(d['sub'][:,0]==0) and len(d['id'])==len(set(d['id']))
    assert np.all((n>=0)&(n<=14)&(e>=0)&(e<=42)&(s<=112)&(s>=1+n+e))
    assert (d['plan']<(1<<n[:,None])).all()
    assert (d['sub']<(1<<n[:,None])).all()
    np.testing.assert_allclose(d['state_pred'].sum(-1),1.,atol=2.e-6)
    assert np.all(d['votes']>=0)
    for k,t in d.items():
        if k!='id':assert np.isfinite(t).all(),k
    i,j=np.where(np.arange(14)<n[:,None])
    assert np.array_equal(d['sub'][i,1+j],1<<j)
    rev=d['rewards']
    difference=rev[i,j+1,7:9]-rev[i,0,7:9]
    a=np.expm1(d['x'][i,j,1])
    np.testing.assert_allclose(abs(difference).sum(1),a,rtol=.00001,atol=.1)
    i,j=np.where(np.arange(42)<e[:,None])
    l,r=d['pair'][i,j].T
    assert np.all((0<=l)&(l<r)&(r<n[i]))
    assert np.array_equal(d['sub'][i,n[i]+1+j],(1<<l)|(1<<r))
    hidden=(np.arange(112)<s[:,None])&(np.arange(112)>(n+e)[:,None])
    pc=np.array([int(i).bit_count() for i in range(2**14)])
    assert (pc[d['sub'][hidden]]>=3).all()
    for k in range(3):
        match=(d['sub']==d['plan'][:,k,None])&(np.arange(112)<s[:,None])
        a,j=np.where(match)
        np.testing.assert_allclose(rev[a,j],d['deployed'][a,k],atol=.00001)
    return dict(images=int(len(n)),nodes=int(n.sum()),pairs=int(e.sum()),candidates=int(s.sum()),multi=int(hidden.sum()))
def verify(seed):
    root=Path('results/operations')/str(seed)
    data=read(root)
    stats=check_arrays(data)
    meta=json.loads((root/'complete.json').read_text())
    assert meta['seed']==seed and meta['images']==stats['images']
    assert meta['totals']==dict(zip(['n','e','s'],[stats['nodes'],stats['pairs'],stats['candidates']]))
    assert data['offset'][0]==0 and data['offset'][-1]==(root/'regions.zst').stat().st_size
    assert (np.diff(data['offset'])>0).all()
    with (root/'regions.zst').open('rb') as f,Reader(Path('results/main/segformer_x4_plain_real')/str(seed)) as masks:
        total=represented=edits=0
        for j,uid in enumerate(data['id']):
            ops=labels(f,data['offset'],j)
            a,b=masks.read(uid,'bicubic'),masks.read(uid,'real')
            n=data['n'][j]
            assert n==ops.max()
            v=ops>0
            assert (a[v]!=b[v]).all()
            n0=np.bincount(ops.ravel())[1:]
            np.testing.assert_allclose(np.expm1(data['x'][j,:n,1]),n0,rtol=.00001,atol=.1)
            if n:
                ids=ops[v]-1
                assert np.all(data['x'][j,ids,0]==b[v].astype(int)-a[v].astype(int))
            total+=int((a!=b).sum());represented+=int(v.sum())
            for k,(key,bits) in enumerate(zip(meta['plan_order'],data['plan'][j])):
                m=edited(a,ops,int(bits))
                assert np.array_equal(m,masks.read(uid,key)),(seed,uid,key)
                edits+=int((m!=a).sum()) if k==0 else 0
    stats.update(seed=seed,disagreements=total,represented=represented,edited_pixels=edits,plans_replayed=3*len(data['id']))
    print(stats,flush=True)
    return stats
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('seed',type=int);p.add_argument('--id')
    p.add_argument('--bits',type=int);p.add_argument('--output',type=Path)
    a=p.parse_args()
    if not a.id:verify(a.seed)
    else:
        root=Path('results/operations')/str(a.seed)
        with np.load(root/'candidates.npz') as d,(root/'regions.zst').open('rb') as stream,Reader(Path('results/main/segformer_x4_plain_real')/str(a.seed)) as masks:
            i=d['id'].tolist().index(a.id)
            ops=labels(stream,d['offset'],i)
            bits=a.bits if a.bits is not None else int(d['plan'][i,0])
            if not 0<=bits<(1<<int(ops.max())):raise ValueError('Invalid region bits')
            base=masks.read(a.id,'bicubic');m=edited(base,ops,bits)
            print('nodes',int(ops.max()),'bits',bits,'changed pixels',int((m!=base).sum()))
            if bits==int(d['plan'][i,0]):assert np.array_equal(m,masks.read(a.id,'crackpath'))
            if a.output:
                from PIL import Image
                if a.output.exists():raise FileExistsError(str(a.output))
                Image.fromarray(255*m).save(a.output,format='PNG')
