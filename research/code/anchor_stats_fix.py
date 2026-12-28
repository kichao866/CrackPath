"""One-line correction to the locked reporting script. The NumPy indices and
axis arguments in its first take_along_axis call were reversed. Retain the
original signed file. Assert this function differs only in the argument order.
Neither the models nor any candidate decision is recomputed here.
"""
import anchor_stats as frozen
from anchor_stats import *
import inspect
OLD='np.take_along_axis(ref,1,1+n[:,None]+np.arange(p.shape[1])[None])'
NEW='np.take_along_axis(ref,1+n[:,None]+np.arange(p.shape[1])[None],1)'
def node_metrics(s):
    root=TEST/str(s)
    with np.load(root/'predicted.npz') as f:data=dict(f)
    with np.load(Path('results/operations')/str(s)/'candidates.npz') as v:
        assert np.array_equal(data['id'],v['id'])
        n=v['n'].astype(int);e=v['e'].astype(int);assert np.array_equal(n,data['n']) and np.array_equal(e,data['e'])
        size=np.rint(np.expm1(v['x'][...,1])).astype(int)
        ref=v['rewards'][:,:,0].astype(np.float64);p=v['pair'].astype(int)
    n_valid=np.arange(size.shape[1])[None]<n[:,None]
    e_valid=np.arange(p.shape[1])[None]<e[:,None]
    singles=ref[:,1:1+size.shape[1]]-ref[:,:1]
    pairs=np.take_along_axis(ref,1+n[:,None]+np.arange(p.shape[1])[None],1)
    interactions=pairs-ref[:,:1]-np.take_along_axis(singles,p[...,0],1)-np.take_along_axis(singles,p[...,1],1)
    truth=data['truth'][:,2:]/np.maximum(1,size)
    assert np.all((truth>=0)&(truth<=1))
    records=select(['test','external'])
    df=pd.DataFrame([{k:v[k] for k in ['id','ds','split','group']} for v in records])
    assert df.id.tolist()==data['id'].tolist()
    nodes=(data['contact'][...,:2]>0).any(-1)
    edges=(abs(data['effects'][...,12:14])>1.e-4).any(-1)
    for scope,g in scopes(df):
        z=df.index.isin(g.index)[:,None]
        for m in ARMS:
            for tag,valid,targets,est in [('ownership',n_valid,truth,data[m+'_ownership']),
                                    ('nodes',n_valid,singles,data[m+'_node']),
                                    ('pairs',e_valid,interactions,data[m+'_interaction'])]:
                for level,filter in [('all',valid),('anchor_change',valid&(edges if tag=='pairs' else nodes))]:
                    flag=filter&z
                    a=targets[flag];b=est[flag]
                    if not len(a):continue
                    sel=abs(a)>1.e-5
                    yield dict(seed=s,scope=scope,method=m,head=tag,subset=level,count=len(a),mae=np.mean(abs(a-b)),bias=(b-a).mean(),
                               rho=spearmanr(a,b).statistic if np.ptp(a)>0 and np.ptp(b)>0 else np.nan,
                               sign_acc=np.mean(np.sign(a[sel])==np.sign(b[sel])) if sel.any() and tag!='ownership' else np.nan)
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def verify():
    text=inspect.getsource(frozen.node_metrics)
    assert text.count(OLD)==1 and text.replace(OLD,NEW).strip()==inspect.getsource(node_metrics).strip()
    lock=read_json('runs/observed/seal.json')
    assert sha('code/anchor_stats.py')==lock['stats']
    audit=dict(original=lock['stats'],amendment=sha(__file__),from_call=OLD,to_call=NEW,verified_edges={})
    for s in ORDER:
        with np.load(Path('results/operations')/str(s)/'candidates.npz') as v:
            n=v['n'].astype(int);e=v['e'].astype(int);ref=v['rewards'][:,:,0].astype(float)
            p=v['pair'].astype(int);sub=v['sub'];incidence=v['s']
        row,j=np.where(np.arange(p.shape[1])[None,:]<e[:,None])
        start=n[row]+j+1
        assert np.all(start<incidence[row])
        a,b=p[row,j].T
        assert np.array_equal(sub[row,start],(1<<a)|(1<<b))
        chosen=np.take_along_axis(ref,1+n[:,None]+np.arange(p.shape[1])[None],1)
        assert np.array_equal(chosen[row,j],ref[row,start])
        single=ref[:,1:15]-ref[:,:1]
        formula=chosen[row,j]-ref[row,0]-single[row,a]-single[row,b]
        direct=ref[row,start]-ref[row,a+1]-ref[row,b+1]+ref[row,0]
        np.testing.assert_allclose(formula,direct,rtol=0,atol=1.e-12)
        audit['verified_edges'][s]=int(len(row))
    print('argument order corrected',audit['verified_edges'],flush=True)
    return audit
if __name__=='__main__':
    status=verify()
    frozen.node_metrics=node_metrics
    frozen.run()
    write_json('results/audit/anchor_stats_fix.json',status)
