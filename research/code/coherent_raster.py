"""Independent pixel-space path witnesses. Does not use contracted components or region search."""
import cv2,numpy as np
cv2.setNumThreads(0)
KERNEL=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5))
class Raster:
    def __init__(self,shape,paths,coords):
        discs={}
        H,W=shape
        def disc(k):
            if k not in discs:
                y,x=divmod(k,W)
                tab=[]
                for a in range(max(0,y-4),min(H,y+5)):
                    for b in range(max(0,x-4),min(W,x+5)):
                        d=(a-y)**2+(b-x)**2
                        if d<=16:tab.append((d,a*W+b))
                discs[k]=np.array([j for _,j in sorted(tab)],dtype=np.int64)
            return discs[k]
        self.routes=[];self.far=0
        self.n=self.p=0
        for i,(a,b,length,is_neg) in enumerate(paths):
            if is_neg:
                bit=1<<self.n;self.n+=1
                if length>8:self.far|=bit
                trace=None
            else:
                bit=1<<self.p;self.p+=1
                trace=np.asarray(coords[i],np.int64);assert len(trace)
            self.routes.append((int(a),int(b),bit,trace))
            disc(int(a));disc(int(b))
        self.discs=discs
    def evaluate(self,mask):
        _,lbl=cv2.connectedComponents(mask,connectivity=8)
        cover=cv2.dilate(mask,KERNEL).ravel()
        table=lbl.ravel()
        near={};touch={}
        for k,d in self.discs.items():
            a=table[d];a=a[a>0]
            near[k]=a[0] if len(a) else 0
            touch[k]=set(a)
        local={}
        pos=neg=loose=common=bad=0
        for a,b,bit,ix in self.routes:
            both=touch[a]&touch[b]
            if not both:continue
            close=bool(near[a]) and near[a]==near[b]
            if ix is None:
                if close:neg|=bit
                bad|=bit
                continue
            if 10*np.count_nonzero(cover[ix])<7*len(ix):continue
            loose|=bit
            if close:pos|=bit
            for label in both:
                if label not in local:
                    local[label]=cv2.dilate((lbl==label).astype(np.uint8),KERNEL).ravel()
                if 10*np.count_nonzero(local[label][ix])>=7*len(ix):
                    common|=bit;break
        assert not (pos&~loose or common&~loose or neg&~bad)
        return pos,neg,loose,common,bad
def test():
    """Constructive counterexamples to nearest-link monotonicity and pooled support."""
    from _coherent import links
    from metrics import reference
    from operation_review import edited
    from operations import choose_ops,skeleton_fields
    y=np.zeros((37,48),np.uint8)
    y[15,4:44]=1
    p=[[15*48+4,15*48+43,39.,0]]
    t=[np.flatnonzero(y.ravel()).tolist()]
    ref=Raster(y.shape,p,t)
    a=np.roll(y,2,axis=0);b=a.copy();b[15,4]=1
    assert ref.evaluate(a)==(1,0,1,1,0) and ref.evaluate(b)==(0,0,1,1,0)
    assert links(a,b^a,y,p,t,1)[:,0].tolist()==[1,1]
    # An intact U-shaped prediction meets both ends. A separate line beyond the
    # dilation of the U supports the middle of the route in the pooled score.
    c=np.zeros_like(a);c[15:30,[4,43]]=1;c[29,4:44]=1;c[15,10:38]=1
    assert ref.evaluate(c)==(1,0,1,0,0)
    assert int(links(c,c*0,y,p,t,0)[0,0])==0
    rng=np.random.default_rng(181923)
    checks=routes=edges=0
    for i in range(96):
        hw=tuple(map(int,rng.integers(19,57,2)))
        def draw():
            m=np.zeros(hw,np.uint8)
            for u,v in rng.integers([0,0],hw[::-1],size=(int(rng.integers(0,7)),2,2)):
                cv2.line(m,u,v,1,int(rng.integers(1,4)))
            return m
        y,a,b=draw(),draw(),draw()
        rr=reference(y);oracle=Raster(hw,rr.paths(),rr.coords())
        mov,_=choose_ops(a,b,skeleton_fields(a),skeleton_fields(b));mov[mov>7]=0
        n=int(mov.max());out=links(a,mov,y,rr.paths(),rr.coords(),n)
        edges+=n*(1<<n)//2
        for k in range(1<<n):
            m=edited(a,mov,k)
            q=oracle.evaluate(m)
            assert q[3:]==tuple(out[k])
            _,table=rr.quick(m)
            values=tuple(sum(int(a[0])<<j for j,a in enumerate(g)) for g in (table[:oracle.p],table[oracle.p:]))
            assert values==q[:2]
            checks+=1;routes+=len(table)
    return dict(constructed=2,random=96,random_sets=checks,random_routes=routes,random_covers=edges)
if __name__=='__main__':print(test())
