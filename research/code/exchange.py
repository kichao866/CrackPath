"""Supplementary post-hoc decision on the fixed GINE graph. No access to annotations.
Energy units are thousandths of a pixel, and integer subset ordering is deterministic.
"""
import numpy as np,time,torch
from functools import lru_cache
from _exchange import admissible
from operations import apply
from examples import inputs_from_arrays
from policy import choose,to_inputs,score_candidates
UNIT=1000
@lru_cache(16)
def codes(n):
    ix=np.arange(1<<n,dtype=np.int32)
    size=np.asarray([b.bit_count() for b in range(len(ix))],dtype=np.int32)
    return ix,size
def totals(amount):
    assert amount.ndim==1
    result=np.zeros(1<<len(amount),dtype=np.int64)
    for i,v in enumerate(amount):
        k=1<<i
        result[k:k*2]=result[:k]+v
    return result
def rank(b,d,allow,degree,balance=True):
    value=b-np.abs(d) if balance else b
    c=np.flatnonzero((value>0)&allow)
    if not len(c):return np.array([],np.int32)
    return c[np.lexsort((c,degree[c],-b[c],-value[c]))]
def best(b,d,allow,degree,balance=True):
    value=b-np.abs(d) if balance else b
    c=np.flatnonzero((value>0)&allow)
    if not len(c):return 0
    for k in (value,b,-degree):
        h=k[c];c=c[h==h.max()]
        if len(c)==1:break
    return int(c[0])
def units(sign,area,impact,p0,p1):
    signed=area*sign*UNIT
    net=np.rint(area.astype('float64')*np.tanh(impact.astype('float64'))*UNIT).astype('int64')
    prob=np.rint((p0.astype('float64')+p1.astype('float64')-1)*signed).astype('int64')
    return signed,net,prob
def head(net,p,q,f,h,x,thr):
    graph,regions,a,r=inputs_from_arrays(p,q,f,h,x,thr)
    d=to_inputs([graph])
    z=net.encode(**{k:d[k] for k in ('x','edge','pair','n','e')})
    signs=graph['nodes'][:,0].astype('int64')
    n=len(signs)
    area=np.bincount(regions.ravel(),minlength=n+1)[1:].astype('int64')
    assert len(area)==n and np.all(area>0)
    impact=z['impact'][0,:n,0].detach().numpy()
    assert np.isfinite(impact).all()
    u=units(signs,area,impact,*graph['nodes'][:,10:12].T)
    return d,z,a,r,regions,u
def constraints(a,regions,unit):
    n=len(unit[0])
    index,degree=codes(n)
    d=totals(unit[0]);b=totals(unit[1])
    keep=admissible(a,regions,n).astype(bool)
    return d,b,degree,keep
@torch.inference_mode()
def deploy(net,p,q,f,h,x,thr):
    """The fixed exchange rule. All graph computations on one sample, CPU."""
    _,_,a,_,regions,u=head(net,p,q,f,h,x,thr)
    d,b,degree,keep=constraints(a,regions,u)
    bits=best(b,d,keep,degree)
    return apply(a,regions,bits),dict(bits=bits,n_nodes=len(u[0]),signed_area=int(d[bits])//UNIT,
        predicted_error_reduction=float(b[bits])/UNIT,predicted_margin=float(b[bits]-abs(d[bits]))/UNIT,
        preserving_subsets=int(keep.sum()),alternatives=len(keep))
@torch.inference_mode()
def evaluate(net,settings,p,q,f,h,x,thr):
    t0=time.perf_counter()
    batch,z,a,r,regions,u=head(net,p,q,f,h,x,thr)
    t1=time.perf_counter()
    d,b,degree,keep=constraints(a,regions,u)
    action=best(b,d,keep,degree)
    t2=time.perf_counter()
    cp=int(choose(net,batch,settings,z,style='multi')[0].item())
    margin=b-np.abs(d)
    prop=rank(b,d,keep,degree)
    assert int(action)==(int(prop[0]) if len(prop) else 0)
    bits=torch.as_tensor(sorted([0,*map(int,prop[:64])]),dtype=torch.long)[None]
    val=score_candidates(net,z,bits,**settings)[0]
    assert torch.isfinite(val).all() and abs(val[0].item())<1.e-10
    re=int(bits[0,val.argmax()].item())
    v=dict(crackpath=cp,
           filter=cp if keep[cp] and margin[cp]>0 else 0,
           probability=best(totals(u[2]),d,keep,degree),
           no_balance=best(b,d,keep,degree,balance=False),
           no_partition=best(b,d,np.ones_like(keep),degree),
           exchange=action,rerank=re)
    masks=dict(bicubic=a,real=r,union=a|r)
    rec=dict(n_nodes=len(u[0]),enumerated=len(d),partition_count=int(keep.sum()),
            estimated_count=int((margin>0).sum()),both_count=len(prop),
            graph_ms=1e3*(t1-t0),select_ms=1e3*(t2-t1),rerank_score=float(val.max().item()))
    for label,vec in zip(('signed','gain','prob'),u,strict=True):rec[label]=' '.join(map(str,vec))
    for name,index in v.items():
        masks[name]=apply(a,regions,index)
        rec['bits_'+name]=index
        rec[name+'_B']=int(b[index])
        rec[name+'_D']=int(d[index])
        rec[name+'_relation']=int(keep[index])
    return masks,rec,regions
