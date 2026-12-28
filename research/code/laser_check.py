"""Pixel-level auxiliary checks independent of the endpoint and coverage routines in laser_vectors.
Requires original images, masks, CVM annotations and full prediction stores.
"""
from laser_lock import *
from laser_eval import freeze
from collections import Counter
from scipy.ndimage import label
from metrics import reference
from predictions import Reader
from concurrent.futures import ProcessPoolExecutor
import csv,gzip,cv2
cv2.setNumThreads(0)
DISK=np.uint8(np.add.outer(np.arange(-4,5)**2,np.arange(-4,5)**2)<=16)
ELL=np.uint8(np.ones((5,5)));ELL[[0,4]]=np.uint8([0,0,1,0,0])
CLOSE=np.ones((7,7),'u1')
CLOSE[0]=CLOSE[6]=[0,0,0,1,0,0,0];CLOSE[1]=CLOSE[5]=[0,1,1,1,1,1,0]
def local(ix,shape,kernel):
    rad=kernel.shape[0]//2;h,w=shape
    dy,dx=np.where(kernel);dy-=rad;dx-=rad
    perm=np.argsort(dy*dy+dx*dx,kind='stable')
    row,col=np.divmod(np.asarray(ix,dtype='int64').reshape(-1,1),w)
    return (row+dy[perm]+4)*(w+8)+col+dx[perm]+4
def lead(tab):
    row=np.arange(len(tab))
    return tab[row,np.argmax(tab>0,axis=1)]
def rooted_check(old,new,stats):
    a,n=label(old,structure=np.ones((3,3)));b,m=label(new,structure=np.ones((3,3)))
    assert n==m and np.all(old<=new)
    keep=(old!=0)
    lut=np.zeros(m+1,np.int32);lut[b[keep]]=a[keep]
    assert np.array_equal(np.sort(lut),np.arange(m+1))
    assert np.array_equal(lut[b[keep]],a[keep])
    A=np.pad(a,4).ravel();B=np.pad(lut[b],4).ravel()
    # Only discs hitting changed foreground could have had a change of nearest component.
    focus=np.flatnonzero(cv2.dilate(old^new,DISK))
    for j in range(0,len(focus),16384):
        i=local(focus[j:j+16384],old.shape,DISK)
        assert np.array_equal(lead(A[i]),lead(B[i]))
    extra=cv2.morphologyEx(old,cv2.MORPH_CLOSE,DISK)
    assert np.all(new<=extra)
    filled=cv2.dilate(extra,ELL)
    cov0=int(cv2.dilate(old,ELL).sum());cov1=int(cv2.dilate(new,ELL).sum())
    assert cov0==int(stats['fill_covered']) and cov1-cov0==int(stats['fill_gain'])
    assert int((new^old).sum())==int(stats['fill_added'])
    return filled.ravel(),len(focus)
def digit(points):return int(sum(1<<k for k,x in enumerate(points) if x))
def sets(y,masks,cap,meta):
    graph=reference(y)
    paths=graph.paths();positive=graph.coords();k=len(positive)
    a,b=zip(*[(int(p[0]),int(p[1])) for p in paths]) if paths else ([],[])
    left=local(a,y.shape,DISK);right=local(b,y.shape,DISK)
    segments=[local(route,y.shape,ELL) for route in positive]
    okay=[];possible=[]
    for j,t in enumerate(positive):
        i,u=divmod(a[j],y.shape[1]);v,w=divmod(b[j],y.shape[1])
        okay.append((i-v)**2+(u-w)**2>=9)
        possible.append(10*int(cap[t].sum())>=7*len(t))
    p,n,elig,old,upper=map(int,meta[0])
    assert p==k and n==len(paths)-k and digit(okay)==elig
    for j,name in enumerate(masks):
        flat=np.pad(label(masks[name],structure=np.ones((3,3)))[0],4).ravel()
        aa,bb=flat[left],flat[right];u=lead(aa);v=lead(bb)
        nearest=(u>0)&(u==v)
        if j==0:assert old==digit(nearest[:k]) and upper==(old&digit(possible)&elig)
        joint=[(set(t)&set(q))-{0} for t,q in zip(aa,bb,strict=True)]
        pooled=[];common=[]
        for z,w in enumerate(segments):
            branch=flat[w]
            threshold=(7*len(w)+9)//10
            pooled.append((branch>0).any(1).sum()>=threshold)
            common.append(any((branch==q).any(1).sum()>=threshold for q in joint[z]))
        expect=[digit(nearest[:k])&digit(pooled),digit(nearest[k:]),digit(common),digit(joint[k:])]
        assert expect==meta[1][j].tolist(),(name,expect,meta[1][j])
    return k,len(paths)-k
def branches(r,index,masks,cap,vec,pos):
    raw=read_json(r['cvm'])['features']
    ids=np.flatnonzero(vec['trace'][:,0]==index)
    assert len(raw)==len(ids)
    shape=masks['bicubic'].shape
    layers=[np.pad(label(mask,structure=np.ones((3,3)))[0],4).ravel() for mask in masks.values()]
    total=np.zeros((2,5),np.int64);hits=np.zeros((len(layers),2,2,5),np.int64);joint=np.zeros((5,5),np.int64)
    for j,(u,record) in enumerate(zip(ids,raw,strict=True)):
        coord=record['geometry']['coordinates'];prop=record['properties']
        flats=np.ravel_multi_index(tuple(zip(*coord)),shape)
        first,last=flats[0],flats[-1]
        eligible=math.dist(coord[0],coord[-1])>=3
        supported=int(cap[flats].sum());n=len(coord)
        endpoints=local([first,last],shape,DISK)
        area=local(flats,shape,ELL)
        # Re-bin each supplied estimate with explicit comparisons, zeros in column zero.
        wa,wb=[np.asarray(prop[w],float) for w in ('width_mm_rangeimg','width_mm')]
        cats=[sum((x>cut).astype(int) for cut in (0,4,8,16)) for x in (wa,wb)]
        for i,b in enumerate(cats):np.add.at(total[i],b,1)
        np.add.at(joint,tuple(cats),1)
        for z,image in enumerate(layers):
            aa,bb=lead(image[endpoints]);linked=bool(aa==bb and aa)
            if z==0:
                wanted=[index,j,first,last,n,int(eligible),int(linked),supported,int(eligible and linked and supported*10>=7*n)]
                assert wanted==vec['trace'][u].tolist()
            pool=image[area]
            direct=pool[:,0]>0
            cover=(pool>0).any(1)
            hit=int(cover.sum())
            assert [int(linked),hit,int(eligible and linked and hit*10>=7*n)]==vec['routes'][u,z].tolist()
            for i,b in enumerate(cats):
                np.add.at(hits[z,0,i],b,direct);np.add.at(hits[z,1,i],b,cover)
    assert int(vec['index'][pos])==index
    assert np.array_equal(hits,vec['hits'][pos])
    assert np.array_equal(total,vec['total'][pos])
    assert np.array_equal(joint,vec['width_joint'][pos])
    return len(raw),int(joint.sum())

def readcsv(d,k):
    with gzip.open(d/(k+'.csv.gz'),'rt',newline='') as f:return list(csv.DictReader(f))
def check(args):
    trial,seed,grid,signature=args
    docs=read_json(TMP/'trial.json' if trial else INDEX)
    folder=(TMP/'rehearsal' if trial else RAW)/grid/str(seed)
    cfg=read_json(folder/'complete.json')
    assert cfg['frozen']==signature and cfg['trial']==trial
    choices=readcsv(folder,'decisions')
    tile=readcsv(folder,'tiles')
    assert len(tile)==cfg['tiles']
    names=METHODS[grid];native=grid=='native'
    with np.load(folder/'links.npz') as inp:
        flags=inp['flags'];states=inp['states']
        assert inp['id'].tolist()==[v['id'] for v in docs] and inp['methods'].tolist()==names
    if native:
        with np.load(folder/'vectors.npz') as inputs:vec={k:inputs[k] for k in inputs.files}
    stats=Counter(images=0,tiles=0,branches=0,vertices=0,masks=0,nearby=0,sites=0,positive=0,negative=0,exact=0)
    it=iter(tile);ntrace=0
    def positions(length):return sorted(set(range(0,length-128,112))|{length-128})
    with Reader(folder) as pred:
        for i,(r,choice) in enumerate(zip(docs,choices,strict=True)):
            assert all(r[k]==choice[k] for k in ['id','ds','sample','group'])
            _,y=read_pair(r,native)
            h,w=y.shape if native else (128,128)
            loc=[(a,b) for a in positions(h) for b in positions(w)]
            quota=(len(loc)+1)//2
            priority=[];selected=[]
            for j,(row,col) in enumerate(loc):
                t=next(it);priority.append(float(t['priority']))
                assert t['id']==r['id'] and (int(t['tile']),int(t['y']),int(t['x']))==(j,row,col)
                assert int(t['selected50']) in [0,1] and int(t['bits'])>=0
                if int(t['selected50']):selected.append(j)
            assert selected==sorted(sorted(range(len(loc)),key=lambda k:-priority[k])[:quota])
            assert int(choice['tiles'])==len(loc) and int(choice['selected50'])==quota and np.isfinite(priority).all()
            m={k:pred.read(r['id'],k) for k in names}
            old=m['bicubic'];combined=old|m['real']
            assert np.all(combined<=m['union'])
            assert np.array_equal(combined,m['binary_union' if native else 'union'])
            assert np.array_equal(m['closing'],cv2.morphologyEx(old,cv2.MORPH_CLOSE,CLOSE))
            cap,visited=rooted_check(old,m['rooted'],choice)
            p,n=sets(y,m,cap,(flags[i],states[i]))
            stats.update(images=1,tiles=len(loc),masks=len(m),nearby=visited,sites=y.size,positive=p,negative=n,exact=int(choice['fill_exact']))
            if native and r.get('cvm'):
                branches_n,vertices=branches(r,i,m,cap,vec,ntrace)
                stats.update(branches=branches_n,vertices=vertices)
                ntrace+=1
            if i%100==0:print('raster',seed,grid,i,flush=True)
    assert next(it,None) is None
    if native:assert stats['branches']==len(vec['trace']) and ntrace==len(vec['index'])
    return dict(stats)
def go(trial=False):
    mark='trial' if trial else freeze()
    tasks={g+'_'+str(s):(trial,s,g,mark) for g in GRIDS for s in (SEEDS[:1] if trial else SEEDS)}
    with ProcessPoolExecutor(min(6,len(tasks))) as pool:
        details=dict(zip(tasks,pool.map(check,tasks.values()),strict=True))
    totals={k:sum(r[k] for r in details.values()) for k in next(iter(details.values()))}
    print('Independent laser geometry audit',totals,flush=True)
    if not trial:write_json(AUD/'geometry.json',dict(frozen=mark,details=details,**totals))
if __name__=='__main__':go('--trial' in sys.argv)
