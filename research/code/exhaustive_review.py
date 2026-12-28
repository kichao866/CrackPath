"""Replay exact subset utilities from delivered tables without GPU, PyTorch or original photographs."""
import argparse,sys,numpy as np,pandas as pd,zstandard as zstd
from pathlib import Path
def recover(f,index,row,n):
    f.seek(int(index[row]))
    data=f.read(int(index[row+1]-index[row]))
    raw=zstd.ZstdDecompressor().decompress(data,max_output_size=4*(1<<n))
    assert len(raw)==4*(1<<n)
    a=np.frombuffer(raw,np.uint8).reshape(4,-1).T.copy().view('<f4').ravel()
    assert len(a)==1<<n and np.isfinite(a).all()
    return a
def load(root):
    rows=pd.read_csv(root/'decisions.csv.gz')
    with np.load(root/'utility_index.npz') as data:
        ids=data['id'];idx=data['offset']
    assert rows.id.tolist()==ids.tolist() and rows.id.is_unique
    assert idx[0]==0 and np.all(np.diff(idx)>0) and idx[-1]==(root/'utility.zst').stat().st_size
    return rows,idx
def audit(root,operations):
    rows,idx=load(root)
    with np.load(operations/'candidates.npz') as source:
        names=source['id'].tolist()
        k=source['s'];sub=source['sub'];rev=source['rewards'][:,:,0]
        n=source['n']
    loc={v:j for j,v in enumerate(names)}
    valid=[v[5:] for v in rows if v.startswith('bits_')]
    info=pd.read_csv(root/'images.csv.gz',usecols=['id','method','utility']).pivot(index='id',columns='method',values='utility')
    assert set(info.columns)==set(valid)
    values=info.loc[rows.id,valid].to_numpy()
    np.testing.assert_allclose(rows[['utility_'+v for v in valid]],values,atol=2.e-8,rtol=1.e-9)
    bitsets=rows[['bits_'+v for v in valid]].to_numpy()
    ctr=0;cross=0
    with (root/'utility.zst').open('rb') as f:
        for i,row in enumerate(rows.itertuples(index=False)):
            j=loc[row.id]
            assert row.n==n[j] and row.s==k[j] and row.subsets==1<<row.n
            a=recover(f,idx,i,row.n)
            assert (bitsets[i]>=0).all() and (bitsets[i]<len(a)).all()
            np.testing.assert_allclose(a[bitsets[i]],values[i],atol=8.e-8,rtol=1.e-7)
            assert abs(float(a.max())-row.best_utility)<8.e-8
            assert abs(row.utility_ideal_full-row.best_utility)<2.e-12
            assert row.utility_ideal_library-row.best_utility<2.e-12
            np.testing.assert_allclose(a[sub[j,:row.s]],rev[j,:row.s],atol=1.e-7,rtol=1.e-7)
            assert abs(float(a[sub[j,:row.s]].max())-row.utility_ideal_library)<8.e-8
            assert abs(row.final_vs_independent-row.selection_linear-row.selection_pair-row.selection_other)<2.e-10
            ctr+=row.subsets;cross+=row.s
    return dict(images=len(rows),methods=len(valid),enumerated=ctr,matched_library=cross,checked_choices=len(valid)*len(rows),
                exact_slow_checks=int(rows.expanded_checks.sum()),max_component_error=float(rows.largest_error.max()))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('seed',type=int)
    p.add_argument('--id')
    p.add_argument('--bits',type=int,default=None)
    args=p.parse_args()
    root=Path('results/exhaustive')/str(args.seed)
    if not args.id:
        print(audit(root,Path('results/operations')/str(args.seed)))
    else:
        r,index=load(root)
        i=r.index[r.id.eq(args.id)].item()
        with (root/'utility.zst').open('rb') as f:a=recover(f,index,i,int(r.n[i]))
        chosen=int(r.bits_crackpath[i]) if args.bits is None else args.bits
        assert 0<=chosen<len(a)
        print(dict(id=args.id,total=len(a),mask=chosen,measured_U=float(a[chosen]),initial_U=float(a[0]),
                    max_over_all=float(a.max()),one_float32_argmax=int(np.argmax(a))))
