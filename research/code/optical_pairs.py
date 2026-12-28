"""Cross-camera registration at different nominal heights. Image-only decisions, fixed before model scoring."""
from common import *
from optical_lock import STORE,GEOM,geometry as geometry_lock,INDEX,AUD,sha
from optical_images import gray,coarse_to_dense,size,shift,affine,scale,project,geometry,project_dense
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import cv2,sys,networkx as nx
cv2.setNumThreads(0)

R=24
PATCH=48
def quad(n):
    return np.array([(x,y) for y in (-n,n) for x in (-n,n)],dtype=np.float64)
OUT=quad(90)
IN=quad(32)
def delta(l,m,r):
    d=l-2.*m+r
    return float(.5*(l-r)/d) if d< -1.e-10 else 0.
def locate(base,warp,x,y):
    left=int(x)-PATCH//2;top=int(y)-PATCH//2
    p=base[top:top+PATCH,left:left+PATCH]
    q=warp[top-R:top+PATCH+R,left-R:left+PATCH+R]
    assert p.shape==(PATCH,PATCH) and q.shape==(2*R+PATCH,2*R+PATCH)
    if p.std()<1.e-6:return None
    corr=cv2.matchTemplate(q,p,cv2.TM_CCOEFF_NORMED)
    _,score,_,(u,v)=cv2.minMaxLoc(corr)
    if not (0<u<2*R and 0<v<2*R and score>=.40):return None
    dx=delta(corr[v,u-1],score,corr[v,u+1]);dy=delta(corr[v-1,u],score,corr[v+1,u])
    if not (abs(dx)<=.501 and abs(dy)<=.501):return None
    return [u-R+dx,v-R+dy,score]
def fit(observed):
    # Least-squares translation + scale + rotation for four external patches.
    avg=observed.mean(0);d=float((OUT**2).sum())
    v=float((OUT*observed).sum()/d)
    w=float((OUT[:,0]*observed[:,1]-OUT[:,1]*observed[:,0]).sum()/d)
    V=np.array([[v,-w],[w,v]])
    return avg,V
def tile_match(c,d,rectified,T,x,y):
    cen=np.array([x+64,y+64])
    center=cen-.5
    extent=R+PATCH//2+90
    if (cen<extent).any() or (cen+extent>np.array(c.shape[::-1])).any():return 'border'
    corners=project(T,center+quad(extent))
    if (corners<3).any() or (corners>np.array(d.shape[::-1])-4).any():return 'overlap'
    flank=[]
    for p in OUT:
        res=locate(c,rectified,*(p+cen))
        if res is None:return 'outer_match'
        flank.append(res)
    flank=np.array(flank)
    offset,V=fit(flank[:,:2])
    err=np.linalg.norm(flank[:,:2]-offset-OUT@V.T,axis=1)
    if np.linalg.norm(V[:,0])>.045 or err.max()>1.5:return 'outer_fit'
    # None of these four intensity templates takes part in fitting.
    inside=[]
    for p in IN:
        res=locate(c,rectified,*(p+cen))
        if res is None:return 'inner_match'
        inside.append(res)
    inside=np.array(inside)
    held=np.linalg.norm(inside[:,:2]-offset-IN@V.T,axis=1)
    if held.max()>1.25:return 'held_out'
    local=shift(*center)@affine(np.c_[np.eye(2)+V,offset])@shift(*(-center))
    eff=T@local
    if size(eff)<1.25:return 'refined_scale'
    projected=geometry(x,y,eff)
    return dict(x=x,y=y,to_dense=projected[:2].tolist(),measured_scale=size(eff),offset=offset.tolist(),V=V.tolist(),
        outer=flank.tolist(),inner=inside.tolist(),outer_max=float(err.max()),inner_max=float(held.max()),
        inner_corr=float(inside[:,2].min()),tight=bool(held.max()<=.5))
def starts(n):
    # 64px of unused margin plus a complete context check in tile_match.
    return list(range(64,n-191,128))
def match(job):
    meta,a,b,T=job
    if meta['sampling_ratio']<1.25:return dict(**meta,reason='scale',accepted=[],counts={})
    c=gray(a);d=gray(b)
    z=cv2.GaussianBlur(d,(0,0),max(.01,.45*size(T)))
    rectified=cv2.warpAffine(z,T[:2],c.shape[::-1],flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)
    counts=Counter();accept=[]
    for y in starts(c.shape[0]):
        for x in starts(c.shape[1]):
            result=tile_match(c,d,rectified,T,x,y)
            if type(result)==str:counts[result]+=1
            else:
                counts['accepted']+=1
                accept.append(result)
    assert sum(counts.values())==len(starts(c.shape[0]))*len(starts(c.shape[1]))
    return dict(**meta,reason='eligible' if accept else 'alignment',counts=dict(counts),accepted=accept)
def jobs():
    images={x['id']:x for x in read_json(INDEX) if x['ds']=='LSU' and x['acquisition']['uav_height_m']}
    links=read_json(AUD/'capture_screen.json')['links'];seen=set()
    for i,q in enumerate(links):
        if not (q['a'] in images and q['b'] in images) or q.get('flip',0) or q.get('duplicate',False):continue
        a,b=(images[q[k]] for k in ('a','b'))
        h=lambda r:float(r['acquisition']['uav_height_m'])
        if h(a)==h(b):continue
        low,high,T=coarse_to_dense(a,b,q['matrix'])
        uid=(low['id'],high['id'])
        assert uid not in seen
        seen.add(uid);assert low['group']==high['group']
        item=dict(pair='P%04d'%i,coarse=uid[0],dense=uid[1],group=low['group'],coarse_height=h(low),
            dense_height=h(high),sampling_ratio=size(T),transform=T.tolist(),
            height_reversal=bool(h(low)<h(high)),initial_corr=q['corr'])
        yield item,low,high,T
def cover(tiles):
    if len(tiles)<=32:return list(range(len(tiles)))
    xy=np.array([[q['x'],q['y']] for q in tiles])
    indices=set(range(len(tiles)))
    far=np.full(len(tiles),np.inf)
    chosen=[]
    while len(chosen)<32:
        j=max(indices,key=lambda i:(far[i],tiles[i]['inner_corr'],-i))
        chosen.append(j);indices.remove(j)
        far=np.minimum(far,np.sum((xy-xy[j])**2,1))
    return sorted(chosen)
def allocate(data):
    G=nx.Graph()
    for i,r in enumerate(data):
        hits=r['accepted']
        if not hits:continue
        avg=np.mean([q['inner_corr'] for q in hits])
        # Among maximum-cardinality matchings, prioritize total usable tile count. Flag ties by pair order.
        w=min(32,len(hits))*10**10+int(round(avg*10000))*1000+len(data)-i
        G.add_edge(r['coarse'],r['dense'],weight=w,k=i)
    matching=nx.max_weight_matching(G,maxcardinality=True,weight='weight')
    use=sorted(G[a][b]['k'] for a,b in matching)
    chosen=[]
    for i,r in enumerate(data):
        r['selected']=i in use
        r['indices']=cover(r['accepted']) if r['selected'] else []
        for j in r['indices']:
            chosen.append(dict(pair=r['pair'],id='Optical_'+r['pair']+'_'+str(j).zfill(4),group=r['group'],
                coarse=r['coarse'],dense=r['dense'],**r['accepted'][j]))
    return chosen
def test():
    # Known shift, unequal resolution and analytic pixel-centre map checks.
    g=np.random.default_rng(48913)
    x=cv2.GaussianBlur(g.integers(0,256,(512,512),dtype=np.uint8),(5,5),1.)
    T=scale(2.)
    d=cv2.resize(x,(1024,1024),interpolation=cv2.INTER_CUBIC)
    rect=cv2.warpAffine(d,(T@shift(5,-3))[:2],(512,512),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)
    r=tile_match(x,d,rect,T@shift(5,-3),192,192)
    assert isinstance(r,dict) and r['inner_max']<.1 and np.max(abs(np.array(r['offset'])-[-5,3]))<.05
    M=geometry(192,192,T)
    ref=cv2.resize(d[384:640,384:640],(512,512),interpolation=cv2.INTER_NEAREST)
    assert np.array_equal(ref,project_dense(d,M,True))
    for _ in range(100):
        f=float(g.uniform(1.25,4));v=scale(f)@shift(*g.normal(size=2))
        src={'width':3840,'height':2160};dst={'width':8064,'height':4536}
        a=scale(560/3840);b=scale(560/8064)
        for u,t,z in [(src,dst,b@v@np.linalg.inv(a)),(dst,src,a@np.linalg.inv(v)@np.linalg.inv(b))]:
            p,q,k=coarse_to_dense(u,t,z)
            assert p==src and q==dst and np.max(abs(k-v))<1.e-10
        d=g.uniform(-10,10,size=2);B=g.uniform(-.01,.01,size=2)
        W=np.array([[B[0],-B[1]],[B[1],B[0]]])
        u,z=fit(OUT@W.T+d)
        assert np.max(abs(u-d))<1.e-9 and np.max(abs(z-W))<1.e-9
    print('analytic mapping, shifts, scale and nearest-neighbour checks passed',flush=True)
def run():
    h=geometry_lock()
    if GEOM.exists():
        assert read_json(GEOM)['geometry_lock']==h
        return
    test()
    parts=list(jobs())
    with ProcessPoolExecutor(4) as pool:
        data=[]
        for r in pool.map(match,parts):
            data.append(r)
            if len(data)%10==0:print(len(data),len(parts),sum(len(q['accepted']) for q in data),flush=True)
    chosen=allocate(data)
    summary=dict(geometry_lock=h,candidate_pairs=len(parts),qualifying_pairs=sum(bool(q['accepted']) for q in data),
        eligible_windows=sum(len(q['accepted']) for q in data),pairs=sum(q['selected'] for q in data),
        selected_windows=len(chosen),tight=sum(q['tight'] for q in chosen))
    print(summary,flush=True)
    write_json(GEOM,dict(**summary,candidates=data,images=chosen,opencv=cv2.__version__,networkx=nx.__version__))
if __name__=='__main__':test() if '--test' in sys.argv else run()
