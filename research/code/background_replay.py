"""Independent all-mask argmax verification using an explicit square-free monomial matrix.
Usage: python code/background_replay.py [--trial|--main] [--write]
"""
from journal_verify import ROOT,sha,read,rows,SEEDS
from pathlib import Path
import numpy as np
import sys,json
A='results/audit/background/'
def check(folder):
    prefix=folder+'/'
    info=read(prefix+'complete.json')
    assert info['units']==1<<40 and info['polynomials']==sha(prefix+'polynomials.npz')
    decisions=list(rows(prefix+'decisions.csv.gz'))
    with np.load(ROOT/(prefix+'polynomials.npz')) as z:
        assert [a['id'] for a in decisions]==z['id'].tolist()
        k=z['fixed']
        ij=z['pair'].astype('int64')
    assert k.shape==(len(decisions),3,56) and ij.shape==(len(decisions),42,2)
    assert k.dtype==np.int64 and np.max(np.abs(k))<4*(1<<40)
    plan=read('code/background_plan.json')
    totals=0;multiple=0
    n0=np.array([int(x['n']) for x in decisions])
    assert np.all((0<=n0)&(n0<=14))
    for n in range(15):
        work=np.flatnonzero(n0==n)
        if not len(work):continue
        mask=np.arange(1<<n,dtype=np.int64)
        x=((mask[:,None]>>np.arange(n))%2).astype(float)
        l,r=np.triu_indices(n,k=1)
        order=np.empty((n,n),np.int64)
        order[l,r]=order[r,l]=np.arange(len(l))
        bound=(4*14+4*42)*4*(1<<40)
        assert bound<2**53  # all partial sums are exactly representable integers
        for j,(arm,p) in enumerate(plan['arms'].items()):
            basis=np.column_stack([4*x,4*x[:,l]*x[:,r]-int(4*p)*(x[:,l]+x[:,r])])
            assert basis.shape==(1<<n,n+len(l))
            for offset in range(0,len(work),64):
                ids=work[offset:offset+64]
                coef=np.zeros((len(ids),basis.shape[1]))
                targets=np.empty((len(ids),3),np.int64)
                for pos,i in enumerate(ids):
                    z=decisions[i];m=int(z['e'])
                    a=k[i,j,:n]
                    u,v=ij[i,:m].T
                    assert np.all((u<n)&(v<n)&(u!=v)) and len(np.unique(order[u,v]))==m
                    assert m<=42 and not k[i,j,n:14].any() and not k[i,j,14+m:].any()
                    coef[pos,:n]=a
                    coef[pos,n+order[u,v]]=k[i,j,14:14+m]
                    assert int(z['bits_'+arm+'_linear'])==int(np.sum((1<<np.arange(n))[a>0]))
                    targets[pos]=[int(z[x+arm+y]) for x,y in [('bits_','_pair'),('best_',''),('ties_','')]]
                val=coef@basis.T
                mx=val.max(1)
                actual=np.column_stack([val.argmax(1),mx,(val==mx[:,None]).sum(1)])
                assert np.array_equal(actual,targets),(folder,arm,n,offset)
                multiple+=int((targets[:,-1]>1).sum())
                totals+=len(ids)*(1<<n)
    return dict(folder=folder,polynomials=info['polynomials'],decisions=sha(prefix+'decisions.csv.gz'),
        images=len(decisions),models=3,pair_scores_checked=totals,linear_winners=3*len(decisions),
        pair_winners=3*len(decisions),multiple_optima=multiple)
def run(flags):
    if '--trial' in flags:
        print(check('tmp/background_try0/42'))
        print(check('tmp/background_try1/42'))
        return
    tasks=['results/background']
    if '--main' not in flags:tasks+=['results/acquisition/background']
    out=[]
    for key in tasks:
        for seed in SEEDS:
            item=check(key+'/'+str(seed))
            out.append(item)
            print(seed,key,item['pair_scores_checked'],flush=True)
    if len(tasks)==2:
        result=dict(program=sha('code/background_replay.py'),items=out)
        path=ROOT/(A+'replay.json')
        if '--write' in flags and not path.exists():path.write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
        else:assert result==read(A+'replay.json')
    return out
if __name__=='__main__':run(sys.argv[1:])
