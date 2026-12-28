"""Post-freeze measurement sensitivity on fixed predicted masks, never a training or selection step.

Independently find the nearest filled pixels in a 6 px disk, label predicted components
at both adjacencies and count reference hits under 0/1/2/3 px dilations. The original
operating point must agree with every positive and negative archived reference record.
Rows have 36 route slots and padding beyond the last valid route is unused.
"""
from common import *
import argparse,csv,gzip,cv2,sys
from concurrent.futures import ProcessPoolExecutor
from predictions import Reader,decode
from metrics import reference
from budgets import main_folder
from raw import rounded
import pandas as pd

DIR=Path('results/audit/path_tolerance')
METHODS='bicubic real union closing geometry learned_fusion direct_lr crackpath pair independent no_state no_I matched no_graph plain separate'.split()
N=len(METHODS)
WIDTH=512
MAX=36
R=6
H=W=WIDTH
DIL=[cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*i+1,2*i+1)) for i in (1,2,3)]
DY,DX=np.nonzero(np.ones((2*R+1,2*R+1),bool));DY-=R;DX-=R
D2=DY*DY+DX*DX
ORDER=np.argsort(D2,kind='stable')
ORDER=ORDER[D2[ORDER]<=R*R]
DY,DX,D2=DY[ORDER],DX[ORDER],D2[ORDER].astype('uint8')
def init():
    global HANDLE
    cv2.setNumThreads(0)
    HANDLE=(ROOT/BASE/'masks.zst').open('rb')
def collect(r):
    uid=r['id'];_,gt=read_pair(r)
    ref=reference(gt)
    assert gt.shape==(H,W)
    paths=np.asarray(ref.paths(),dtype='float64').reshape(-1,4)
    line=ref.coords();p=len(line);total=paths.shape[0]
    assert p<=24 and 0<=total-p<=12
    size=np.zeros(MAX,np.uint32)
    ends=np.zeros((MAX,2),np.int32)
    length=np.zeros(MAX,np.float64)
    size[:p]=list(map(len,line))
    ends[:total]=paths[:,:2]
    length[:total]=paths[:,2]
    assert np.array_equal(paths[:,3],np.arange(total)>=p)
    raw=np.zeros((N,MAX,3),np.uint8)
    hits=np.zeros((N,MAX,4),np.uint32)
    alias=np.array([METHODS.index(MAPPING[uid,k]) for k in METHODS],np.uint8)
    if not total:return uid,p,total,ends,size,length,raw,hits,alias
    coordinates=np.concatenate(line).astype('int32') if p else np.array([],np.int32)
    start=np.cumsum([0]+[len(q) for q in line[:-1]],dtype=np.int32)
    ix,inv=np.unique(ends[:total].reshape(-1),return_inverse=True)
    inv=inv.reshape(total,2)
    yy=ix[:,None]//W+DY;xx=ix[:,None]%W+DX
    valid=(yy>=0)&(yy<H)&(xx>=0)&(xx<W)
    offsets=np.where(valid,yy*W+xx,0)
    for j in np.unique(alias):
        row=INDEX[uid,METHODS[j]]
        HANDLE.seek(row.offset)
        mask=decode(HANDLE.read(row.bytes),H,W,row.blake2b_128)
        filled=(mask.ravel()[offsets]>0)&valid
        first=filled.argmax(axis=1);matched=filled.any(axis=1)
        q=offsets[np.arange(ix.size),first]
        # Exact ties use increasing linear pixel index. Missing matches have distance^2=255.
        dist=np.where(matched,D2[first],255)
        raw[j,:total,:2]=dist[inv]
        sides=matched[inv].all(axis=1)
        raw[j,:total,2]=4*(sides&(q[inv[:,0]]==q[inv[:,1]]))
        for adj,flag in [(8,1),(4,2)]:
            _,cc=cv2.connectedComponents(mask,connectivity=adj,ltype=cv2.CV_32S)
            cv=cc.reshape(-1)[q][inv]
            raw[j,:total,2]|=np.where(sides&(cv[:,0]==cv[:,1]),flag,0).astype('uint8')
        if p:
            for dil in range(4):
                m=cv2.dilate(mask,DIL[dil-1]) if dil else mask
                hits[j,:p,dil]=np.add.reduceat(m.reshape(-1)[coordinates],start,dtype='uint32')
    return uid,p,total,ends,size,length,raw[alias],hits[alias],alias
def decision(values,*,snap=4,wide=2,fraction=.7,adjacency=8,minsep=0,different=False):
    m=values['raw']
    pos=np.arange(MAX)<values['positive'][:,None]
    neg=(np.arange(MAX)<values['total'][:,None])&~pos&(values['length']>minsep)
    ismatch=(m[:,:,:,0]<=snap*snap)&(m[:,:,:,1]<=snap*snap)
    same=ismatch&((m[:,:,:,2]&(1 if adjacency==8 else 2))>0)
    if different:same&=(m[:,:,:,2]&4)==0
    n=values['size'][:,None,:].astype(float)
    coverage=1.-(n-values['hits'][:,:,:,wide])/np.maximum(n,1.)
    coverage=np.where(pos[:,None,:],coverage,0.)
    connected=same&((coverage>=fraction)|neg[:,None,:])
    return pos,neg,same,coverage,connected
def audit(q,archive,trial):
    pos,neg,same,coverage,connected=decision(q)
    ids={s:i for i,s in enumerate(q['id'])};methods={k:j for j,k in enumerate(METHODS)}
    seen=np.zeros_like(connected)
    state=2*connected[:,0:1]+connected
    assert np.all((q['raw'][:,:,:,2]&2==0)|(q['raw'][:,:,:,2]&1==1))
    expected=((pos|neg)[:,None,:]&(q['alias'][:,:,None]==np.arange(N)[None,:,None]))
    left=int(expected.sum())
    with gzip.open(archive/'paths.csv.gz','rt',newline='') as f:
        rd=csv.reader(f);next(rd)
        for z in rd:
            if z[2]!='gt' or z[0] not in ids:continue
            i=ids[z[0]];j=methods[z[1]];r=int(z[3]);u=(i,j,r)
            assert expected[u] and not seen[u],z[:8]
            seen[u]=True
            assert tuple(q['ends'][i,r])==(int(z[4]),int(z[5]))
            assert rounded(q['length'][i,r])==z[6] and int(neg[i,r])==int(z[7])
            assert int(state[u])==int(z[8]) and int(connected[u])==int(z[9]),z
            assert rounded(coverage[u])==z[10] and int(same[u])==int(z[13]),z
            left-=1
            if trial and left<=0:break
    assert np.array_equal(expected,seen)
    return dict(unique_records=int(seen.sum()),method_records=int((pos|neg).sum())*N,
        positive=int(pos.sum()),negative=int(neg.sum()),exact=True)
def run(seed,workers,trial=False):
    global INDEX,MAPPING,BASE
    base=main_folder(seed);BASE=base
    output=(Path('tmp/tolerance') if trial else DIR)
    output.mkdir(parents=True,exist_ok=True)
    fn=output/(str(seed)+'.npz')
    dest=fn.with_suffix('.json')
    if not trial and dest.exists():
        assert read_json(dest)['sha256']==hashlib.sha256(fn.read_bytes()).hexdigest()
        print('checked',dest);return
    t=time.monotonic()
    with Reader(base) as reader:INDEX=reader.index;MAPPING=reader.mapping
    items=select(['test','external'])
    if trial:items=items[:128]
    else:assert len(items)==5801
    space(10.5)
    values=[]
    import multiprocessing as mp
    with ProcessPoolExecutor(workers,mp_context=mp.get_context('fork'),initializer=init) as pool:
        for i,v in enumerate(pool.map(collect,items,chunksize=5),1):
            values.append(v)
            if i%1000==0:print(seed,i,round(time.monotonic()-t,1),round(space(10.5),1),flush=True)
    q={k:np.stack(col) for k,col in zip(['id','positive','total','ends','size','length','raw','hits','alias'],zip(*values))}
    for k in ('ds','split','group'):q[k]=np.array([v[k] for v in items])
    q['methods']=np.array(METHODS)
    assert q['id'].tolist()==[r['id'] for r in items]
    del values
    info=audit(q,base,trial)
    np.savez_compressed(fn,**q)
    info.update(seed=seed,images=len(items),methods=METHODS,sha256=hashlib.sha256(fn.read_bytes()).hexdigest(),runtime=time.monotonic()-t)
    write_json(dest,info);print('checked',info,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workers',default=6,type=int);p.add_argument('--trial',action='store_true')
    opt=p.parse_args()
    for seed in (SEEDS[:1] if opt.trial else SEEDS):run(seed,opt.workers,opt.trial)
