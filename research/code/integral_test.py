"""Verify threshold curves by rescanning all masks. No trained weights required."""
from integral_loss import trace,term,routes,levels,reference,sweep
import cv2,numpy as np,torch,itertools,sys,time
cv2.setNumThreads(1);torch.set_num_threads(1)
EL=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5))
def direct(mask,seq,cut,radius):
    h,w=mask.shape
    _,c=cv2.connectedComponents(mask,connectivity=8);c=c.ravel()
    pos=np.flatnonzero(c)
    def match(z):
        if len(pos)==0:return 0
        d=(z%w-pos%w)**2+(z//w-pos//w)**2
        j=np.argmin(d)
        return int(c[pos[j]]) if d[j]<=radius*radius else 0
    wide=cv2.dilate(mask,EL).ravel()
    states=[]
    for j,route in enumerate(seq):
        a,b=match(route[0]),match(route[-1])
        states.append(int(a!=0 and b==a and (j>=cut or 1.-int((1-wide[route]).sum())/len(route)>=.7)))
    return np.array(states)
def verify(x,seq,cut,radius):
    moves,value=trace(x,seq,cut,radius)
    want=np.zeros(len(seq));previous=0.
    for v in np.unique(x):
        target=direct(np.uint8(x>=v),seq,cut,radius)
        want+=(float(v)-previous)*target;previous=float(v)
        j,i,s=moves[x.ravel()[moves[:,1]]>=v].T
        assert np.array_equal(np.bincount(j,s,minlength=len(seq)),target)
    np.testing.assert_allclose(value,want,atol=1.e-8,rtol=0.)
def varied():
    cases=0;rasters=0;events=0
    for vals in itertools.permutations(range(1,7)):
        x=np.array(vals,'f4').reshape(2,3)/7.
        for r in (0,4):
            verify(x,[[0,1,2],[0,4,5],[0,5],[1,3]],2,r);cases+=1
    rng=np.random.default_rng(293610)
    for k in range(128):
        h,w=map(int,rng.integers(7,23,2));v=rng.integers(0,8,size=(h,w),dtype=np.uint8)
        q=[rng.choice(h*w,10,replace=False).tolist() for _ in range(4)]
        q+=[rng.choice(h*w,2,replace=False).tolist() for _ in range(2)]
        for r in (0,4):
            verify(v.astype('f4')/7.,q,4,r);cases+=1
    for z in range(10):
        y=np.zeros((36,40),np.uint8);y[4+z,3:38]=1;y[19:35,7+z]=1;y[22:29,22:36]=1
        ref=reference(y);seq,cut=routes(ref)
        x=rng.integers(256,size=y.shape,dtype=np.uint8)
        flags=levels(x,seq,cut)
        for k in range(256):
            target=[int(v[0]) for v in ref.quick(np.uint8(x>=k))[1]]
            assert np.array_equal(flags[:,k],target);rasters+=1;events+=len(target)
    return dict(exact=cases,thresholds=rasters,event_labels=events)
def example():
    p=np.zeros((20,40),'u1')
    p[5,9:31]=220;p[9,9]=163;p[6:9,9]=51
    q=levels(p,[[9*40+9,9*40+30]],0)[0]
    assert np.array_equal(np.flatnonzero(q),np.r_[0:52,164:221])
    assert not np.any(levels(p,[[9*40+9,9*40+30]],0,0)[0,1:])
    u,v=trace(p.astype('f4')/255,[[9*40+9,9*40+30]],0)
    assert u[:,2].tolist()==[1,-1,1] and abs(v[0]-108/255)<1.e-7
    return dict(width=40,height=20,activations=[220,163,51],signs=[1,-1,1],connected_positive_thresholds=108)
def gradients():
    y=torch.zeros((2,1,12,15));y[0,0,1,1:14]=1;y[0,0,9,1:14]=1
    initial=np.uint8(y.numpy()[:,0])
    initial[0,1:10,8]=1
    initial[0,1,6:10]=0
    start=torch.linspace(-1.5,1.5,y.numel())[torch.randperm(y.numel(),generator=torch.Generator().manual_seed(123))].reshape(y.shape)
    checks=0
    for arm in ('transition','centre','nearest'):
        x=start.clone().requires_grad_()
        def f(x):
            t,records=term(x,y,initial if arm=='transition' else None,arm,None)
            assert abs(t.item()-np.mean([r['loss'] for r in records]))<1.e-6
            return t
        t=f(x);t.backward()
        grad=x.grad.flatten()
        pts=torch.nonzero(grad).ravel().tolist()
        assert pts and torch.isfinite(grad).all()
        pts+=[0,11,143,274]
        for k in pts:
            diff=torch.zeros_like(x);diff.view(-1)[k]=.0012
            numerical=(f(start+diff)-f(start-diff))/.0024
            assert abs(float(grad[k]-numerical))<5.e-5,(k,float(grad[k]),float(numerical))
            checks+=1
        # Gradients on a tied plateau correspond to the declared adjacent linear piece.
        flat=torch.zeros_like(x,requires_grad=True);f(flat).backward()
        assert torch.isfinite(flat.grad).all()
        expected=(flat.grad.flatten()@(-torch.arange(x.numel()).float())).item()
        direction=-torch.arange(x.numel()).reshape(x.shape).float()
        finite=(f(direction*1.e-5).item()-f(torch.zeros_like(x)).item())/1.e-5
        assert abs(expected-finite)<.012,(expected,finite)
    return checks
def sampled():
    from common import read_pair,select
    rng=np.random.default_rng(10911)
    n=checks=0;tic=time.perf_counter()
    for i in (0,101,1108,2067,2430):
        rgb,y=read_pair(select('train')[i])
        ref=reference(y);seq,cut=routes(ref)
        a=rng.integers(0,256,y.shape,dtype=np.uint8)
        if i%2==0:a=np.uint8((a//2)+y*128)
        flags=levels(a,seq,cut);n+=len(seq)
        for k in (0,1,35,77,113,140,162,165,178,200,246,255):
            assert [int(z[0]) for z in ref.quick(np.uint8(a>=k))[1]]==flags[:,k].tolist()
            checks+=len(seq)
    print('elapsed',round(time.perf_counter()-tic,3))
    return dict(source_paths=n,source_checks=checks)
def run(source=False):
    out=dict(**varied(),nonmonotone=example(),gradients=gradients())
    if source:out.update(sampled())
    return out
if __name__=='__main__':
    v=run('--source' in sys.argv)
    if '--write' in sys.argv:
        from integral_lock import DIR,write_json
        assert '--source' in sys.argv
        write_json(DIR/'test.json',v)
    print(v)
