"""Training-time threshold loss and score-level route trajectories.
Only the gathers of network probabilities have gradients. Sorting and labelling
select a linear piece. At a tie use the piece with row-major priority.
"""
from metrics import reference
from _integral import sweep
import numpy as np
import torch
def routes(ref):
    all_pairs=ref.paths()
    paths=ref.coords()
    cut=len(paths)
    for j,(a,b,_,neg) in enumerate(all_pairs):
        if j<cut:assert not neg and paths[j][0]==a and paths[j][-1]==b
        else:
            assert neg
            paths.append([int(a),int(b)])
    return paths,cut
def trace(p,paths,cut,radius=4):
    # Integral of the Boolean state over thresholds in (0,1] for each route.
    raw=np.asarray(sweep(p,paths,cut,radius),dtype=np.int32).reshape(-1,3)
    j,i,d=raw.T
    value=np.bincount(j,p.ravel()[i].astype('float64')*d,minlength=len(paths))
    assert len(paths)==len(value) and np.all((value>=-1.e-9)&(value<=1+1.e-9))
    assert np.all(np.bincount(j,d,minlength=len(paths))==1)
    return raw,value
def one(arg):
    p,y,base,radius=arg
    ref=reference(y);path,cut=routes(ref);n=len(path)
    assert n<=36
    jumps,value=trace(p,path,cut,radius)
    # Correct on the pre-restoration prediction means a present positive link or absent negative link.
    true=np.arange(n)<cut
    if base is None:
        previous=np.full(n,-1,'i1')
        weight=np.ones(n,float)
    else:
        previous=np.array([int(v[0]) for v in ref.quick(base)[1]],dtype='i1')
        weight=np.where(previous==true,4./3,2./3)
    scale=.5*weight/np.where(true,max(1,cut),max(1,n-cut))
    r,at,sign=jumps.T
    coeff=scale[r]*np.where(true[r],-sign,sign)
    intercept=float(scale[:cut].sum())
    measure=scale@np.where(true,1.-value,value)
    assert abs(measure-(intercept+coeff@p.ravel()[at]))<1.e-7
    flips=np.bincount(r,minlength=n)
    if radius==0:assert np.all(flips==1)
    row=dict(classes=np.array([cut,n-cut],dtype='u1'),area=np.full(36,-1,'f4'),
             moves=np.zeros(36,dtype='<u2'),pre=np.full(36,-1,'i1'),loss=np.float32(measure))
    row['area'][:n]=value
    row['moves'][:n]=flips
    row['pre'][:n]=previous
    return intercept,at,coeff,row
def term(logits,labels,base,arm,pool,temperature=2.):
    assert logits.ndim==4 and logits.shape[1]==1 and logits.shape==labels.shape
    assert arm in ('centre','nearest','transition') and (base is not None)==(arm=='transition')
    prob=(logits[:,0].float()/temperature).sigmoid()
    host=prob.detach().cpu().numpy()
    y=labels[:,0].detach().cpu().numpy().astype('uint8')
    n=len(host)
    inputs=[(host[i],y[i],None if base is None else base[i],0 if arm=='centre' else 4) for i in range(n)]
    data=list(pool.map(one,inputs)) if pool is not None else list(map(one,inputs))
    alpha,points,values,records=zip(*data)
    loc=np.concatenate([ix.astype('int64')+j*host[0].size for j,ix in enumerate(points)])
    weight=torch.as_tensor(np.concatenate(values),dtype=prob.dtype,device=logits.device)
    q=prob.flatten().index_select(0,torch.as_tensor(loc,device=prob.device))
    loss=(sum(alpha)+torch.dot(weight,q))/n
    return loss,records
def levels(p,paths,cut,radius=4):
    """Exact 8-bit trajectories. Collapse a plateau before testing state changes."""
    assert p.dtype==np.uint8
    moves=np.asarray(sweep(p.astype('f4'),paths,cut,radius),np.int32).reshape(-1,3)
    delta=np.zeros((len(paths),256),np.int16)
    j,k,d=moves.T
    np.add.at(delta,(j,p.ravel()[k]),d)
    st=np.cumsum(delta[:,::-1],axis=1)[:,::-1]
    assert np.all(st[:,0]==1) and np.all((st==0)|(st==1))
    return np.uint8(st)
