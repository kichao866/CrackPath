"""Verify observable signatures without contracting the image graph."""
from anchor_data import *
from operations import apply
import collections
def expand(a,regions,bits):
    fixed=np.where(regions==0,a,0).astype(np.uint8)
    ns,base=cv2.connectedComponents(fixed,connectivity=8)
    px=np.bincount(base.ravel(),minlength=ns)
    ids=np.flatnonzero(px[1:]>=4)+1
    p=np.array([np.flatnonzero(base.ravel()==i)[0] for i in ids],dtype=int)
    mass=px[ids]
    def calc(act):
        y=apply(a,regions,act)
        n,lab=cv2.connectedComponents(y,connectivity=8)
        count=np.bincount(lab.ravel(),minlength=n)[1:]
        return lab.ravel()[p],n-1,count.max(initial=0),int(count@count)
    bg,u0,c0,w0=calc(0)
    out=[]
    for bit in bits:
        hg,u1,c1,w1=calc(int(bit))
        gain=loss=nadd=ncut=0
        for i in range(len(p)):
            for j in range(i+1,len(p)):
                r,s=bg[i]==bg[j],hg[i]==hg[j]
                if s and not r:gain+=mass[i]*mass[j];nadd+=1
                if r and not s:loss+=mass[i]*mass[j];ncut+=1
        parts=len(set(zip(bg,hg)))
        out.append([np.log1p(gain),np.log1p(loss),np.log1p(nadd),np.log1p(ncut),
             np.sqrt(gain)/max(1,mass.sum()),np.sqrt(loss)/max(1,mass.sum()),parts-len(set(hg)),parts-len(set(bg)),u1-u0,
             np.arcsinh((c1-c0)/30.),np.arcsinh((w1-w0)/3000.),np.arcsinh((w1-w0)/max(100,w0))])
    return np.array(out)
def main():
    rng=np.random.default_rng(42)
    checked=joined=cut=0
    for i in range(180):
        h,w=rng.integers(5,25,2)
        a=(rng.random((h,w))<rng.uniform(.05,.7)).astype(np.uint8)
        if i<3:a.fill(1 if i==1 else 0)
        n=0;ops=np.zeros_like(a,np.int32)
        for sign in (0,1):
            sel=((rng.random((h,w))<.18)&(a==sign)).astype(np.uint8)
            if i==2:sel.fill(0)
            k,labels=cv2.connectedComponents(sel,connectivity=8)
            for j in range(1,min(k,5)):
                n+=1;ops[labels==j]=n
        bits=np.arange(1<<n,dtype=np.int32)
        got=signatures(a,ops,bits,n)
        true=expand(a,ops,bits)
        np.testing.assert_allclose(got,true,rtol=2e-6,atol=1.e-7)
        joined+=int((got[:,0]>0).sum());cut+=int((got[:,1]>0).sum())
        checked+=len(got)
    assert joined>0 and cut>0
    info=dict(images=180,subsets=checked,with_merges=joined,with_splits=cut,columns=12)
    print(info)
    write_json('results/audit/anchor_links.json',info)
if __name__=='__main__':main()
