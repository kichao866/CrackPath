"""Check the minimum inspection regions and compare them against every archived reference route.
No route data enter either deployment algorithm. Run --test, or --trial, or no arguments.
"""
from inspection_lock import *
from inspection import inspect,minimum,bits,cells,board,EL
from predictions import Reader
from metrics import reference
from concurrent.futures import ProcessPoolExecutor
import cv2,time
cv2.setNumThreads(0)
def brute(a,b,nr,nc):
    # Independent all-pairs distance calculation and enumeration of every block subset.
    rc=np.array(list(np.ndindex(a.shape)))
    d=np.sum((rc[:,None,:]-rc[None,:,:])**2,-1)
    def calc(m):
        fg=np.flatnonzero(m)
        near=np.zeros(m.size,dtype=int)
        if len(fg):
            ix=fg[np.argmin(d[:,fg],axis=1)]
            on=d[np.arange(len(ix)),ix]<=16
            near[on]=cv2.connectedComponents(m,connectivity=8)[1].ravel()[ix[on]]
        rel=(near[:,None]==near)&(near>0)
        np.fill_diagonal(rel,False)
        return rel,cv2.dilate(m,EL).ravel()
    x,y=calc(a);u,v=calc(b)
    g=board(a.shape,nr,nc).ravel()
    def graph(v):
        r=[0]*(nr*nc)
        for k,j in np.argwhere(v):r[int(g[k])]|=1<<int(g[j])
        return r
    def solve(diff,extra):
        q=sorted(range(1<<(nr*nc)),key=lambda z:(z.bit_count(),z))
        for i in q:
            free=(i>>g&1)==0
            if not extra[free].any() and not (diff[free][:,free]).any():return i
        raise AssertionError()
    plus=u&~x;minus=x&~u;lost=y>v
    return (graph(plus),graph(minus),cells(g[lost]),cells(g[(a!=b).ravel()]),cells(g[d[:,(a!=b).ravel()].min(axis=1,initial=17)<=16])),solve(x^u,lost),solve(plus,np.zeros_like(lost))
def unit():
    rng=np.random.default_rng(100271)
    def verify(a,b,rows,cols):
        ans,g=inspect(a,b,rows,cols,True)
        assert (ans,g)==inspect(a,b,rows,cols,False)
        ref,both,one=brute(a,b,rows,cols)
        assert ref==g and ans['selected']==both and ans['links']==one
    count=0
    for h,w in [(1,5),(2,3)]:
        vals=np.uint8((np.arange(1<<(h*w))[:,None]>>np.arange(h*w))&1).reshape(-1,h,w)
        for x in vals:
            for y in vals:verify(x,y,h,w);count+=1
    for _ in range(192):
        h,w=map(int,rng.integers(2,19,2))
        xs=[np.uint8(rng.random((h,w))<rng.choice([0,.02,.1,.24,.37,.63,1.])) for z in range(2)]
        verify(*xs,2,3)
    for k in range(320):
        n=int(rng.integers(2,13))
        u=np.triu(rng.uniform(size=(n,n))<rng.uniform(),k=1)
        g=[cells(np.flatnonzero(z)) for z in u|u.T]
        seed=cells(np.flatnonzero(rng.uniform(size=n)<.12))
        q=min((z for z in range(1<<n) if not seed&~z and all(not g[i]&~z for i in range(n) if not z>>i&1)),key=lambda z:(z.bit_count(),z))
        assert minimum(g,seed)==q
    # Two unchanged far ends join via a bridge. Alerts confined to the edit miss this pair.
    a=np.zeros((512,512),np.uint8);a[260,6:250]=1;a[260,261:500]=1
    b=a.copy();b[260,250:261]=1
    same=inspect(a,b)
    assert same==inspect(a,b,native=True) and same[0]['margin_fails']
    return dict(all_mask_pairs=count,random=192,solver_graphs=320,bridge={k:list(bits(v)) for k,v in same[0].items() if k in ('selected','margin')})
def init(folder):
    global SRC
    SRC=Reader(folder)
SHAPE=(512,512)
BOARD=board(SHAPE).ravel()
NAMES='selected links forced loss changed margin naive_fails margin_fails'.split()
def one(r):
    uid=r['id']
    base=SRC.read(uid,'bicubic')
    assert base.shape==SHAPE
    g=np.empty((len(METHODS),2,64),dtype='<u8')
    f=np.empty((len(METHODS),len(NAMES)),dtype='<u8')
    times=np.empty((len(METHODS),2),dtype='<u8')
    for j,method in enumerate(METHODS):
        mask=SRC.read(uid,method)
        t0=time.perf_counter_ns()
        ans,values=inspect(base,mask,native=True)
        t1=time.perf_counter_ns()
        replay=inspect(base,mask)
        t2=time.perf_counter_ns()
        assert (ans,values)==replay,(uid,method)
        if method=='protect_cp':assert ans['selected']==0
        times[j]=t1-t0,t2-t1
        g[j]=values[:2];f[j]=[ans[k] for k in NAMES]
    # The reference is first read after all predictions and regions are immutable.
    y=read_pair(r)[1]
    ref=reference(y)
    paths=ref.paths();coords=ref.coords();total=len(coords)
    sites=np.zeros(36,dtype='<u8')
    for k,(a,b,l,n) in enumerate(paths):
        u,v=int(a),int(b)
        assert u!=v
        if n:
            sites[24+k-total]=cells(BOARD[[u,v]])
        else:
            assert (u,v)==(coords[k][0],coords[k][-1])
            sites[k]=cells(BOARD[coords[k]])
    return f,g,times,sites
def run(ext,seed,folder,stamp,trial):
    dest=AUDIT/(ext+'_'+str(seed)+'.npz')
    meta=dest.with_suffix('.json')
    if meta.exists() and not trial:
        m=read_json(meta)
        assert sha(dest)==m['archive'] and stamp==m['seal']
        return
    rows=read_json(INDEX) if ext=='acquisition' else select(['val','dev','test','external'])
    assert len(rows)==(852 if ext=='acquisition' else 6327)
    with np.load(folder/'routes.npz',allow_pickle=False) as data:
        assert data['id'].tolist()==[r['id'] for r in rows]
        assert data['method'][:7].tolist()==['bicubic']+METHODS
        routes=data['state'][:,:7,:2]
    if trial:rows=rows[:24];routes=routes[:24]
    space(11.4);start=time.monotonic();out=[]
    with ProcessPoolExecutor(2 if trial else 8,initializer=init,initargs=(folder,)) as pool:
        for i,arrays in enumerate(pool.map(one,rows,chunksize=6),1):
            out.append(arrays)
            if i%1000==0:print(ext,seed,i,len(rows),round(time.monotonic()-start,1),round(space(11),2),flush=True)
    values,graph,times,sites=(np.stack(z) for z in zip(*out))
    for k in (0,1):
        kind=sites[:,:24] if k==0 else sites[:,24:]
        for j in range(len(rows)):
            permitted=(1<<int((kind[j]!=0).sum()))-1
            assert not int(np.bitwise_or.reduce(routes[j,:,k]))&~permitted
            b=int(routes[j,0,k])
            for m in range(len(METHODS)):
                v=int(routes[j,m+1,k])
                alert=int(values[j,m,0])
                for u in bits((b^v) if k else (b&~v)):
                    assert int(kind[j,u])&alert
                if k:
                    for u in bits(v&~b):assert int(kind[j,u])&int(values[j,m,1])
    if not trial:
        args={k:np.array([r.get(k,r["split"]) for r in rows]) for k in ['id','group','ds','split','original_split']}
        np.savez_compressed(dest,**args,values=values,names=NAMES,methods=METHODS,graph=graph,ns=times,sites=sites,state=routes)
        write_json(meta,dict(seal=stamp,seed=seed,source=str(folder),rows=len(rows),archive=sha(dest),
                  elapsed=time.monotonic()-start,workers=8,identical=len(rows)*len(METHODS)))
    print('checked',ext,seed,len(rows),round(time.monotonic()-start,2),flush=True)
if __name__=='__main__':
    trial='--trial' in sys.argv
    if '--test' in sys.argv:print(unit())
    else:
        stamp='trial' if trial else seal()
        if not trial:write_json(AUDIT/'tests.json',unit())
        for ext,s,folder in sources():
            if not trial or s==42:run(ext,s,folder,stamp,trial)
