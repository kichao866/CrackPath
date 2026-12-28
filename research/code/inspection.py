"""Locate a minimum set of blocks for inspecting changes to a binary prediction.

  python code/inspection.py run/base_mask.png run/mask.png review
  python code/inspection.py --demo review_demo

The output is an exception map on the full frame. An unmarked block can have a
changed relation with a marked one. Outside the marked region, pairs of distinct
locations retain the same shared nearest-component status and coverage never
falls. These statements apply to the original digital rule. They do not certify
physical cracks or common-component matching. Python 3.11+, NumPy, OpenCV.
"""
from pathlib import Path
from functools import lru_cache
import argparse,csv,hashlib,json,tempfile,time
import numpy as np
import cv2
cv2.setNumThreads(1)
DISC=np.uint8(np.sum((np.indices((9,9))-4)**2,axis=0)<=16)
EL=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5))
OFFSETS=sorted((i*i+j*j,i,j) for i in range(-4,5) for j in range(-4,5) if i*i+j*j<=16)
def bits(x):
    x=int(x)
    while x:
        a=x&-x
        yield a.bit_length()-1
        x-=a
def minimum(graph,must):
    """Exact vertex cover with self-loops and forced sites. Ties by unsigned bit mask."""
    g=list(map(int,graph))
    n=len(g)
    must=int(must)
    assert 0<=must<1<<n
    for i,s in enumerate(g):
        if s>>i&1:must|=1<<i
    @lru_cache(None)
    def optimum(mask):
        active=[i for i in bits(mask) if g[i]&mask]
        if not active:return 0
        reduced=sum(1<<i for i in active)
        if mask!=reduced:return optimum(reduced)
        # Decompose a disconnected graph before branching.
        v=max(active,key=lambda i:(g[i]&mask).bit_count())
        done=0;q=1<<v
        while q:
            a=q&-q
            done|=a
            q=((q^a)|g[a.bit_length()-1])&mask&~done
        if done!=mask:return optimum(done)|optimum(mask^done)
        # Every cover either contains v or contains all of its neighbours.
        x=1<<v;y=g[v]&mask
        a=x|optimum(mask^x)
        b=y|optimum(mask&~(x|y))
        return min(a,b,key=lambda s:(s.bit_count(),s))
    ans=must|optimum(((1<<n)-1)^must)
    optimum.cache_clear()
    assert all((ans>>i&1) or not s&~ans for i,s in enumerate(g))
    return ans
def board(shape,rows=8,cols=8):
    h,w=shape
    assert rows>=1 and cols>=1 and rows*cols<=64 and h*w>0
    return np.int32((np.arange(h)*rows//h)[:,None]*cols+np.arange(w)*cols//w)
def cells(labels):return sum(1<<int(x) for x in np.unique(labels))
def raster(a):
    n,label=cv2.connectedComponents(a,connectivity=8)
    anchor=label.ravel().copy()
    pos=np.flatnonzero(cv2.dilate(a,DISC)&(1-a))
    src=np.pad(label,4).ravel()
    w=a.shape[1];y,x=np.divmod(pos,w);at=(y+4)*(w+8)+x+4
    for _,i,j in OFFSETS[1:]:
        if not len(pos):break
        values=src[at+i*(w+8)+j]
        active=values==0
        anchor[pos]=values
        at=at[active];pos=pos[active]
    assert not len(pos)
    return anchor,cv2.dilate(a,EL)
def conflicts(left,right,grid,n):
    """A link under left is absent under right. Track labels, with zero treated as unmatched."""
    out=[0]*n
    ix=np.flatnonzero(left)
    if not len(ix):return out
    radix=int(right.max())+1
    k=(left[ix].astype(np.int64)*radix+right[ix])*n+grid.ravel()[ix]
    keys,count=np.unique(k,return_counts=True)
    current=-1;prev=-1;other=this=0
    for key,num in zip(keys.tolist(),count.tolist(),strict=True):
        z,i=divmod(key,n)
        a,b=divmod(z,radix)
        if a!=current:
            current=a;prev=-1;other=this=0
        if prev!=b or b==0:
            other|=this;this=0;prev=b
        hit=1<<i
        if b==0 and num>1:out[i]|=hit
        out[i]|=other
        for j in bits(other):out[j]|=hit
        this|=hit
    return out
def difference(a,m,grid,n):
    before,old=raster(a);after,new=raster(m)
    plus=conflicts(after,before,grid,n);minus=conflicts(before,after,grid,n)
    return (plus,minus,cells(grid[old>new]),cells(grid[m!=a]),cells(grid[cv2.dilate(m^a,DISC)>0]))
def failures(graph,loss,cover):
    return bool(loss&~cover or any(s&~cover for j,s in enumerate(graph) if not (cover>>j&1)))
def decision(values):
    plus,minus,loss,changed,margin=values
    g=[int(x)|int(y) for x,y in zip(plus,minus,strict=True)]
    forced=int(loss)|sum((v>>i&1)<<i for i,v in enumerate(g))
    selected=minimum(g,forced)
    links=minimum(plus,0)
    assert links.bit_count()<=selected.bit_count() and not failures(g,loss,selected)
    return dict(selected=selected,links=links,forced=forced,loss=int(loss),changed=int(changed),margin=int(margin),
                naive_fails=int(failures(g,loss,changed)),margin_fails=int(failures(g,loss,margin)))
def inspect(a,m,rows=8,cols=8,native=False):
    assert a.shape==m.shape and a.ndim==2 and min(a.shape)>0 and rows>0 and cols>0 and rows*cols<=64
    assert a.dtype==m.dtype==np.uint8 and max(a.max(),m.max())<=1
    if native:
        from _inspection import compare
        values=compare(a,m,rows,cols)
    else:values=difference(a,m,board(a.shape,rows,cols),rows*cols)
    return decision(values),values
def png(path,a):
    ok,buf=cv2.imencode('.png',a)
    if not ok:raise RuntimeError('PNG encoding failed')
    path.write_bytes(buf.tobytes())
def show(folder,a,m,answer,values):
    grid=board(a.shape)
    # Render binary layers only, with separate loss and cross-block referrals.
    def layer(x):
        return np.uint8([(x>>i)&1 for i in range(64)])[grid]
    v=layer(answer['selected'])
    png(folder/'region.png',v*255)
    png(folder/'new_links.png',layer(answer['links'])*255)
    png(folder/'before.png',a*255)
    png(folder/'after.png',m*255)
    visual=np.full((*a.shape,3),251,np.uint8)
    visual[v>0]=(206,226,247)
    visual[layer(answer['forced'])>0]=(174,210,248)
    visual[np.diff(grid,axis=1,prepend=grid[:,:1])!=0]=(205,200,193)
    visual[np.diff(grid,axis=0,prepend=grid[:1,:])!=0]=(205,200,193)
    visual[(a&m)>0]=(69,55,35)
    visual[m>a]=(142,122,0)
    visual[a>m]=(42,78,188)
    png(folder/'changes.png',visual)
    plus,minus,*_=values
    with (folder/'blocks.csv').open('w',encoding='utf-8',newline='') as stream:
        f=csv.writer(stream);f.writerow(['block','row','column','review','forced','lost_coverage','new_link_to','lost_link_to'])
        for i in range(64):
            f.writerow([i,i//8,i%8,*[(answer[k]>>i)&1 for k in ('selected','forced','loss')],
                       *[' '.join(map(str,bits(g[i]))) for g in (plus,minus)]])
def read(name):
    im=cv2.imdecode(np.fromfile(name,np.uint8),cv2.IMREAD_UNCHANGED)
    if im is None or im.ndim!=2 or im.dtype!=np.uint8 or not (np.isin(im,[0,1]).all() or np.isin(im,[0,255]).all()):
        raise ValueError('Expected binary 8-bit masks, encoded with 0/1 or 0/255')
    return np.uint8(im>0)
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('base',type=Path,nargs='?');p.add_argument('proposed',type=Path,nargs='?')
    p.add_argument('output',type=Path)
    p.add_argument('--native',action='store_true');p.add_argument('--demo',action='store_true')
    args=p.parse_args()
    target=args.output
    if target.exists():raise FileExistsError(target)
    if args.demo:
        if args.base or args.proposed:p.error('demo takes only a new output directory')
        a=np.zeros((512,512),np.uint8)
        a[241:245,13:251]=a[241:245,259:488]=1
        a[51:453,57:61]=1
        m=a.copy();m[241:245,251:259]=1;m[144:156,57:61]=0
    else:
        if not args.base or not args.proposed:p.error('two mask files required')
        a,m=read(args.base),read(args.proposed)
    t=time.perf_counter()
    answer,values=inspect(a,m,native=args.native)
    seconds=time.perf_counter()-t
    report=dict(shape=list(a.shape),seconds=seconds,required=answer['selected'].bit_count(),
        grid='8 x 8. Index = floor(8*y/height)*8 + floor(8*x/width), origin top left',
        objective='Cover all changed nearest links between distinct anchors, plus all losses of sample coverage',
        interpretation='View both endpoints in the full frame. This is a referral map and does not assess physical continuity.',
        colours='Warm background marks selected blocks, darker for forced. Dark lines retained, teal added, red deleted.',
        masks={k:hashlib.sha256(x.tobytes()).hexdigest() for k,x in [('base',a),('proposed',m)]},
        sets={k:list(bits(x)) for k,x in answer.items() if not k.endswith('fails')},
        naive_fails=bool(answer['naive_fails']),margin_fails=bool(answer['margin_fails']))
    target.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent,prefix='inspection_') as d:
        folder=Path(d)/'out';folder.mkdir()
        show(folder,a,m,answer,values)
        (folder/'review.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
        if target.exists():raise FileExistsError(target)
        folder.rename(target)
    print('Blocks for review',report['required'],'/ 64')
if __name__=='__main__':main()
