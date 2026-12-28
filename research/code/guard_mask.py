"""Filter a proposed mask on the grid on which its geometric claim is to hold.

Requires Python 3.11+, NumPy and OpenCV. No GPU or model weights are needed.
Examples
    python code/guard_mask.py run/base_mask.png out --proposed run/mask.png
    python code/guard_mask.py run/base_mask.png out_fill --fill
    python code/guard_mask.py --demo demo
The portable version follows the same ordering as certified.cpp. Pass --native
after building that extension to use the Linux benchmark implementation.
Guarantees apply to the two specified digital route tests on this exact grid.
There is no guarantee about physical continuity, true crack presence or IoU.
"""
from pathlib import Path
from collections import deque
import argparse,hashlib,json,os,tempfile,time
import numpy as np
import cv2
cv2.setNumThreads(1)
ELLIPSE=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5))
DISC=np.uint8(np.sum((np.indices((9,9))-4)**2,axis=0)<=16)
ORDER=sorted((u*u+v*v,u,v) for u in range(-4,5) for v in range(-4,5) if u*u+v*v<=16)
DIRECTIONS=[(y,x) for _,y,x in ORDER]
N8=[(y,x) for y,x in DIRECTIONS if 0<y*y+x*x<=2]
OPPOSITE=np.array([DIRECTIONS.index((-y,-x)) for y,x in DIRECTIONS],np.uint8)
SMALL=np.array([bool(abs(y)<=2 and abs(x)<=2 and ELLIPSE[y+2,x+2]) for y,x in DIRECTIONS])
assert SMALL.sum()==ELLIPSE.sum() and len(DIRECTIONS)==49 and len(N8)==8
def chunks(v,n=3072):
    for i in range(0,len(v),n):yield v[i:i+n]
def shifts(w):
    return np.asarray([y*(w+8)+x for y,x in DIRECTIONS],np.int64)
def centres(records,w):
    y,x=np.divmod(records,w)
    return (y+4)*(w+8)+x+4
def read_first(block):
    j=(block>0).argmax(axis=1)
    return block[np.arange(len(j)),j],j
def portable(a,request):
    """Independent array implementation. All proposals are relative to the same input."""
    h,w=a.shape
    _,old=cv2.connectedComponents(a,connectivity=8)
    d=shifts(w);pad=np.pad(old,4).ravel()
    near=cv2.dilate(a,DISC)
    # Ignore samples outside the finite image. -1 is the boundary, 0 means no match.
    home=np.pad(old,4,constant_values=-1).ravel()
    rank=np.zeros(pad.shape,np.uint8)
    for pix in chunks(np.flatnonzero(near^a)):
        key=centres(pix,w)
        home[key],rank[key]=read_first(pad[key[:,None]+d])
    total=cv2.erode(near,DISC,borderType=cv2.BORDER_CONSTANT,borderValue=1)
    can_add=np.zeros_like(a,dtype=bool)
    for pix in chunks(np.flatnonzero((total^a)&request)):
        key=centres(pix,w)
        adj=key[:,None]+d
        # Test all affected anchors whose current nearest owner differs.
        lab=home[key];op=home[adj]
        bad=((op>=0)&(op!=lab[:,None]))
        cleared=~(bad&((op==0)|(OPPOSITE<rank[adj]))).any(axis=1)
        i,j=np.where(bad&cleared[:,None])
        for z in chunks(np.arange(len(i))):
            other=pad[adj[i[z],j[z],None]+d]
            lacks=~(other==lab[i[z],None]).any(axis=1)
            cleared[i[z][lacks]]=False
        can_add.flat[pix]=cleared
    own=home.reshape(h+8,w+8)[4:-4,4:-4]
    live=old.copy()
    def local(y,x):
        return [(y+i,x+j) for i,j in N8 if 0<=y+i<h and 0<=x+j<w]
    todo=deque()
    for y,x in zip(*np.nonzero(can_add),strict=True):
        v=own[y,x]
        if any(old[pos]==v for pos in local(y,x)):
            todo.append((y,x));can_add[y,x]=False
    while todo:
        y,x=todo.popleft()
        neighbours=local(y,x);v=own[y,x]
        if any(live[p] and live[p]!=v for p in neighbours):continue
        live[y,x]=v
        for p in neighbours:
            if can_add[p] and own[p]==v:
                todo.append(p);can_add[p]=False
    # An original pixel may be removed only when local connectivity, membership,
    # priority and coverage still hold after removing it.
    canvas=np.pad(live,4).ravel()
    for j in np.flatnonzero(a&(1-request)):
        v=old.flat[j];q=int(centres(j,w))
        patch=(canvas[q+np.asarray([u*(w+8)+t for u in (-1,0,1) for t in (-1,0,1)])]>0).reshape(3,3).astype(np.uint8)
        patch[1,1]=0
        if cv2.connectedComponents(patch,connectivity=8)[0]!=2:continue
        canvas[q]=0
        valid=home[q+d]>=0
        ix=q+d[valid]
        ring=canvas[ix[:,None]+d]
        same=ring==v
        nearest,_=read_first(ring)
        if not (np.array_equal(nearest,home[ix]) and same.any(axis=1).all() and
                same[SMALL[valid]][:,SMALL].any(axis=1).all()):
            canvas[q]=v
    return np.ascontiguousarray(canvas.reshape(h+8,w+8)[4:-4,4:-4]>0,dtype=np.uint8)
def verify(a,m):
    """Audit the finished image. Checks do not rely on the edit trajectory."""
    assert __debug__
    h,w=a.shape
    k,l=cv2.connectedComponents(a,connectivity=8)
    b,r=cv2.connectedComponents(m,connectivity=8)
    assert k==b
    changed=np.flatnonzero(cv2.dilate(a^m,DISC))
    old=np.pad(l,4).ravel()
    delta=shifts(w)
    # Recover the component bijection from one output grid and the original winner.
    label=np.zeros(k,np.int32)
    for f in chunks(np.flatnonzero(m),8192):
        prev=l.ravel()[f]
        missing=prev==0
        if missing.any():
            prev[missing]=read_first(old[centres(f[missing],w)[:,None]+delta])[0]
        now=r.ravel()[f]
        assert (prev>0).all() and ((label[now]==0)|(label[now]==prev)).all()
        label[now]=prev
        assert np.array_equal(label[now],prev)
    assert np.array_equal(np.sort(label),np.arange(k))
    out=np.pad(label[r],4).ravel()
    # Every centre outside this set sees exactly the same local label map.
    for s in chunks(changed,2048):
        ix=centres(s,w)[:,None]+delta
        left,right=old[ix],out[ix]
        assert np.array_equal(read_first(left)[0],read_first(right)[0])
        row_id=(np.arange(len(s),dtype=np.int64)*k)[:,None]
        def labels(arr):
            z=np.unique(row_id+arr)
            return z[z%k!=0]
        assert np.array_equal(labels(left),labels(right))
        assert not np.setdiff1d(labels(left[:,SMALL]),labels(right[:,SMALL]),assume_unique=True).size
    return dict(components=k-1,affected_anchors=len(changed),unchanged_neighbourhoods=a.size-len(changed),
                bijection=True,nearest_owner=True,disc_membership=True,nondecreasing_support=True)
def demo():
    a=np.zeros((64,96),np.uint8)
    a[6:28,7:38]=1;a[12:16,16:20]=0
    a[7:27,43:74]=1
    a[39:49,7:80]=1;a[49:54,38:42]=1
    b=a.copy();b[12:16,16:20]=1;b[18:21,38:43]=1
    b[41:45,14:17]=0;b[39:49,58:62]=0
    return a,b
def apply(a,b,native):
    if not __debug__:raise RuntimeError('Run Python with assertions enabled')
    if not (a.ndim==b.ndim==2 and a.shape==b.shape and max(a.shape)<=16384 and min(a.shape)>0):
        raise ValueError('Use aligned 2-D binary masks up to 16384 per axis')
    if a.dtype!=np.uint8 or b.dtype!=np.uint8 or max(a.max(),b.max())>1:
        raise ValueError('Expected uint8 0/1 arrays')
    start=time.perf_counter()
    if native:
        from _certified import protect
        m=protect(a,b[None],[0])[0]
    else:m=portable(a,b)
    end=time.perf_counter()
    assert not np.any((m^a)&(m^b))
    report=verify(a,m)
    report.update(implementation='certified.cpp' if native else 'portable',shape=list(a.shape),
                  filter_seconds=end-start,check_seconds=time.perf_counter()-end)
    for key,v in [('proposed',b),('accepted',m)]:
        report[key+'_add']=int((v&(1-a)).sum())
        report[key+'_remove']=int(((1-v)&a).sum())
    return m,report
def read(p):
    raw=cv2.imdecode(np.frombuffer(p.read_bytes(),np.uint8),cv2.IMREAD_UNCHANGED)
    if raw is None or raw.ndim!=2 or raw.dtype!=np.uint8 or not (raw.max()<=1 or ((raw==0)|(raw==255)).all()):
        raise ValueError('Use single-channel 8-bit binary images containing 0/1 or 0/255. Threshold scores first.')
    return np.uint8(raw>0)
def run():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('base',type=Path,nargs='?');p.add_argument('output',type=Path)
    group=p.add_mutually_exclusive_group(required=True)
    group.add_argument('--proposed',type=Path);group.add_argument('--fill',action='store_true')
    group.add_argument('--demo',action='store_true');p.add_argument('--native',action='store_true')
    opt=p.parse_args()
    if opt.output.exists():raise FileExistsError('Choose a new output directory')
    if opt.demo:
        if opt.base:p.error('The demo only takes an output directory.')
        a,b=demo()
    else:
        if not opt.base:p.error('Supply the original predicted mask.')
        a=read(opt.base)
        b=np.ones_like(a) if opt.fill else read(opt.proposed)
    m,r=apply(a,b,opt.native)
    if opt.demo:assert m[13,17] and not m[19,41] and np.any(a!=m) and np.any(m!=b)
    name=opt.output
    name.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=name.parent,prefix='guard-') as folder:
        root=Path(folder)/'result';root.mkdir()
        assets={}
        # Reject map is in proposal coordinates. 255 denotes an addition, 127 a deletion.
        for key,v in [('base',a*255),('proposed',b*255),('mask',m*255),
                      ('accepted',(1-a)*m*255+a*(1-m)*127),('rejected',(1-m)*b*255+m*(1-b)*127)]:
            ok,z=cv2.imencode('.png',v);assert ok
            q=root/(key+'.png');q.write_bytes(z.tobytes())
            assets[q.name]=hashlib.sha256(q.read_bytes()).hexdigest()
        r.update(sha256=assets,mode='demo' if opt.demo else 'fill' if opt.fill else 'proposal',
            maps='255 addition, 127 deletion, 0 otherwise',
            scope='Only the specified digital grid and matching rules. No guarantee for physical cracks or pixel accuracy.')
        (root/'check.json').write_text(json.dumps(r,indent=2)+'\n',encoding='utf-8')
        if name.exists():raise FileExistsError(name)
        root.rename(name)
    print(json.dumps(r))
if __name__=='__main__':run()
