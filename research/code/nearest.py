"""Lower bounds on the additions and components required to repair a route without
creating any new eligible nearest-owner link. The actual proposal supplies two
budgets only. The proposal is not presumed feasible. No reference enters a model.
"""
import csv,math,sys,os,json,gzip,time
from collections import defaultdict
from pathlib import Path
import numpy as np
import cv2
cv2.setNumThreads(1)
DISC=np.uint8(np.sum((np.indices((9,9))-4)**2,axis=0)<=16)
EL=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5))
def neighbours(points,shape,kernel):
    """Clipped offset lists. Outside entries are -1."""
    h,w=shape
    v,u=np.divmod(np.asarray(points).reshape(-1,1).astype('i4'),w)
    i,j=np.where(kernel)
    y=v+i-kernel.shape[0]//2
    x=u+j-kernel.shape[1]//2
    return np.where((y<0)|(x<0)|(y>=h)|(x>=w),-1,y*w+x)
def regions(a):
    absent=1-cv2.dilate(a,DISC)
    n,labels=cv2.connectedComponents(absent,connectivity=4)
    classes=np.stack([np.bincount(labels[i::3,j::3].ravel(),minlength=n) for i in range(3) for j in range(3)],axis=1)
    classes[0]=0
    assert classes.shape==(n,9) and int(classes.sum())==int(absent.sum())
    return labels,classes
def pay(p,labels,classes):
    """Cost the union of the affected unmatched regions, counting each region once."""
    y,x=np.divmod(p,labels.shape[1])
    i,j=np.where(DISC)
    near=np.pad(labels,4)[y[:,None]+i,x[:,None]+j]
    near.sort(axis=1)
    i,j=np.where((near>0)&(near!=np.roll(near,1,axis=1)))
    repeated=np.where((near[:,0]>0)&(near[:,0]==near[:,-1]))[0]
    i=np.r_[i,repeated];j=np.r_[j,np.zeros(len(repeated),int)]
    total=np.zeros((len(p),9),dtype=np.int64)
    np.add.at(total,i,classes[near[i,j]])
    answer=total.max(1);area=total.sum(1)
    assert (area<=9*answer).all() and (area<=labels.size).all()
    return np.column_stack((answer,(area+8)//9))
def cost(a,x):
    lab,counts=regions(a)
    opts=neighbours(x,a.shape,EL)
    fg,rev=np.unique(opts,return_inverse=True)
    ignore=bool(fg[0]==-1)
    w=np.full((len(fg),2),a.size+1,dtype=np.int64)
    w[int(ignore):]=pay(fg[int(ignore):],lab,counts)
    c=w[rev.reshape(opts.shape)].min(1)
    assert c.shape==(len(x),2) and (c[:,1]<=c[:,0]).all()
    assert np.all(c<=(math.ceil(a.shape[0]/3)*math.ceil(a.shape[1]/3)))
    assert np.array_equal(c[:,0]==0,c[:,1]==0)
    closed=cv2.erode(cv2.dilate(a,DISC),DISC)
    assert np.array_equal(c[:,0]==0,cv2.dilate(closed,EL).ravel()[x].astype(bool))
    return c
def get_case(a,b,paths,bits,z):
    assert a.shape==b.shape==(512,512)
    old=int(a.sum());add=int((a<b).sum())
    assert old==int(z['base_area']) and add==int(z['cp_added'])
    m0=cv2.connectedComponents(a,connectivity=8)[0]-1
    m1=cv2.connectedComponents(b,connectivity=8)[0]-1
    coords=[np.asarray(line,dtype=np.int32) for i,line in enumerate(paths) if bits>>i&1]
    x=np.concatenate(coords)
    paid=cost(a,x)
    covered=cv2.dilate(a,EL).ravel()
    assert np.max(paid)<=29241
    rows=[];start=0
    for i,line in enumerate(paths):
        if not bits>>i&1:continue
        n=len(line);req=(7*n+9)//10
        ia,ib=line[0],line[-1]
        v,u=divmod(ia,512);r,t=divmod(ib,512);d2=(v-r)**2+(u-t)**2
        assert d2>=9
        s=paid[start:start+n];start+=n
        price,area=map(int,np.partition(s,req-1,axis=0)[req-1])
        got=int(covered[line].sum());extra=int((s[:,0]==0).sum())
        assert got<req and (price==0)==(extra>=req)
        assert price>0 or extra>got
        assert not ((int(z['near_union_certified'])>>i)&1) or not price
        rows.append(dict(route=i,distance2=d2,samples=n,need=req,covered=got,closed=extra,
                         price=price,area_price=area,final_components=price+int(d2>=36),
                         anchored_components=int(d2>=36),baseline_area=old,cp_added=add,components_a=m0,components_cp=m1))
    assert start==len(x)
    return rows,x,paid
def run(write):
    from nearest_lock import freeze,HERE,PARENT,series,INDEX
    from common import select,read_json,read_pair,space
    from negative_verify import source
    from relay import reveal
    from predictions import Reader
    from metrics import reference
    from nearest_stats import build
    from nearest_unit import unit
    from journal_lock import sha
    if not __debug__:raise ValueError('Use assertions')
    lock=freeze()
    path=HERE/'pack.npz'
    proofs=[HERE/k for k in ['tests.json','inventory.json','routes.csv.gz']]
    if write and any(f.exists() for f in [path,*proofs]):raise FileExistsError('Existing nearest-only products')
    if write:space(11)
    fixtures=unit()
    print('Tests',fixtures,flush=True)
    rows=[];items=[];all_masks=[];pix=[];cash=[];offset=0
    for name,seed,root in series():
        sample=select(['val','dev','test','external']) if name=='original' else read_json(INDEX)
        endpoints=reveal(str(PARENT/f'relay_{name}.csv.gz'))
        with Reader(root) as reader:
            matched=0
            for src,d in zip(sample,source(str(PARENT/f'{name}_{seed}.csv.gz')),strict=True):
                k=d['id']
                assert k==src['id']
                mask=int(d['near_contact'])&~int(d['near_start'])
                if not mask:continue
                a=reader.read(k,'bicubic');b=reader.read(k,'crackpath')
                ref=reference(read_pair(src)[1])
                paths=ref.coords()
                assert len(paths)==int(d['P'])
                assert [(line[0],line[-1]) for line in paths]==endpoints[k]
                check=ref.quick(a)[1]
                assert all(int(v[0])==(int(d['near_start'])>>j&1) and int(v[4])==(int(d['near_contact'])>>j&1)
                           for j,v in enumerate(check[:len(paths)]))
                details,x,payment=get_case(a,b,paths,mask,d)
                all_masks.append(np.packbits(np.stack((a,b)),axis=2,bitorder='little'))
                for row in details:
                    rows.append(dict(panel=name,seed=seed,id=k,case=len(items),offset=offset,**row))
                    offset+=row['samples']
                pix.append(x);cash.append(payment)
                items.append(k);matched+=1
        print(name,seed,matched,len(rows),flush=True)
    arrays=dict(x=np.concatenate(pix),cost=np.concatenate(cash).astype('<u2'),masks=np.stack(all_masks),id=items)
    if write:
        np.savez_compressed(path,**arrays)
        with gzip.open(proofs[2],'wt',encoding='utf8',newline='') as f:
            c=csv.DictWriter(f,list(rows[0]));c.writeheader();c.writerows(rows)
        proofs[0].write_text(json.dumps(fixtures,indent=2)+'\n',encoding='utf8')
    with np.load(path) as x:
        for k,v in arrays.items():np.testing.assert_array_equal(v,x[k])
    assert read_json(proofs[0])==fixtures
    for expected,seen in zip(rows,source(proofs[2]),strict=True):assert seen=={k:str(v) for k,v in expected.items()}
    table,totals=build(write)
    receipt=dict(seal=lock,counts=totals,files={str(f):sha(f) for f in [path,proofs[0],proofs[2],table]})
    if write:proofs[1].write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf8')
    assert read_json(proofs[1])==receipt
    print('Nearest-only',totals)
if __name__=='__main__':run('--write' in sys.argv)
