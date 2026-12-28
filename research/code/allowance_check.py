"""Independent integer programme and full raster verification for the per-frame caps."""
from allowance_lock import *
from allowance_eval import sample,TRIAL
from allowance import bits
from inspection_verify import complement
from inspection import difference,board,cells
from metrics import reference
from predictions import Reader
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from scipy.optimize import milp,LinearConstraint,Bounds
from scipy.sparse import coo_matrix
import cv2,warnings
cv2.setNumThreads(0)
GRID=board((512,512))
def optimum(w,rules,cap,total,claimed):
    # Independent binary model. Keep one Boolean per zone and one per marked block.
    n=len(w)
    if total==sum(w):return 'all_pixels'
    if cap==0:
        assert total==sum(x for x,(f,e) in zip(w,rules,strict=True) if not f and not e)
        return 'no_blocks'
    r=[];c=[];v=[];rhs=[]
    for j,(f,edges) in enumerate(rules):
        for pair in [(k,) for k in bits(f)]+edges:
            row=len(rhs)
            for i in pair:r.append(row);c.append(n+i);v.append(-1.)
            r.append(row);c.append(j);v.append(1.);rhs.append(0.)
    for i in range(64):r.append(len(rhs));c.append(n+i);v.append(1.)
    rhs.append(cap)
    mat=coo_matrix((v,(r,c)),shape=(len(rhs),n+64)).tocsc()
    obj=np.r_[-65.*np.asarray(w,float),np.ones(64)]
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',message='Unrecognized options.*',category=RuntimeWarning)
        z=milp(obj,integrality=np.ones(n+64),bounds=Bounds(0,1),constraints=LinearConstraint(mat,-np.inf,rhs),
               options=dict(presolve=True,threads=1,mip_rel_gap=0.))
    expect=int(claimed).bit_count()-65*total
    assert z.success and abs(float(z.fun)-expect)<1e-5 and z.mip_dual_bound>expect-1+1.e-4,(z.message,z.fun,expect)
    x=np.rint(z.x).astype('i8')
    assert np.isin(x,[0,1]).all() and np.all(mat@x<=rhs) and int(obj@x)==expect
    return 'integer_programs'
def collapsed(f,edges):
    return f,frozenset((min(i,j),max(i,j)) for i,j in edges if not ((f>>i|f>>j)&1))
def solve_raster(old,m):
    plus,minus,loss,_,_=difference(old,m,GRID,64)
    g=tuple(int(x)|int(y) for x,y in zip(plus,minus))
    must=int(loss)|sum(1<<i for i,row in enumerate(g) if row>>i&1)
    mask=complement(g,int(loss))
    return mask,collapsed(must,[(i,j) for i,row in enumerate(g) for j in bits(row) if i<j])
def job(req):
    ext,s,src,trial,offset,stride=req
    path=(TRIAL if trial else RAW)/ext/str(s)
    rows=sample(ext,trial)
    with np.load(path/'facts.npz') as z:
        ix=z['index'];force=z['forced'];blocks=z['blocks'];benefit=z['benefit'];chg=z['changed']
        pts=z['selected'];edges=z['edge'];measure=z['measures'];fields=z['columns'].tolist()
    totals=Counter(images=0,checked=0,unique=0,integer_programs=0,no_blocks=0,all_pixels=0,broken=0,false=0,removed=0)
    with Reader(src) as previous,Reader(path) as predictions:
        for i in range(offset,len(rows),stride):
            r=rows[i];uid=r['id'];a=previous.read(uid,'bicubic')
            assert np.array_equal(a,predictions.read(uid,'bicubic'))
            y=read_pair(r)[1]
            ref=reference(y)
            paths=ref.paths();trace=ref.coords();n=len(trace)
            loc=[cells(GRID.ravel()[t]) for t in trace]+[cells(GRID.ravel()[[int(u),int(v)]]) for u,v,_,_ in paths[n:]]
            def flags(mask):return [bool(t[0]) for t in ref.quick(mask)[1]]
            orig=flags(a)
            totals['images']+=1
            solved={}
            for j,name in enumerate(MODELS):
                start,stop=map(int,ix[3*i+j:3*i+j+2])
                range0,range1=np.searchsorted(edges[:,0],[start,stop])
                rules=[(int(force[b]),[]) for b in range(start,stop)]
                for b,h,l in edges[range0:range1]:rules[int(b)-start][1].append((int(h),int(l)))
                w=chg[start:stop].tolist()
                original=previous.read(uid,name)
                assert int((original^a).sum())==sum(w)
                for c,cap in enumerate(CAPS):
                    method=name+'_'+str(cap)
                    actual=predictions.read(uid,method)
                    val=int(benefit[i,j,c,0]);mark=int(blocks[i,j,c])
                    assert np.all((actual^a)<=(a^original)) and int((actual^a).sum())==val
                    total=optimum(w,rules,cap,val,mark)
                    totals[total]+=1
                    active=np.flatnonzero((pts[start:stop]>>c)&1)
                    fixed=0;links=[]
                    for k in active:fixed|=rules[k][0];links.extend(rules[k][1])
                    key=predictions.mapping[uid,method]
                    if key not in solved:
                        solved[key]=(solve_raster(a,actual),flags(actual));totals['unique']+=1
                    (best,pairs),new=solved[key]
                    assert mark==best and pairs==collapsed(fixed,links),(uid,method,mark,best)
                    count=[0,0,0]
                    for b,(pre,post) in enumerate(zip(orig,new,strict=True)):
                        if pre==post:continue
                        if b<n and not pre:continue
                        assert int(loc[b])&mark
                        count[0 if b<n else 1 if post else 2]+=1
                    assert count==[measure[i,NAMES.index(method),fields.index(q)] for q in ('p10','n01','n10')]
                    totals.update(checked=1,broken=count[0],false=count[1],removed=count[2])
            if (i//stride+1)%1000==0:print('raster',ext,s,i,len(rows),flush=True)
    return totals
def run(trial=False):
    sig='trial' if trial else seal()
    jobs=[]
    for area,s,path in sources():
        copies=2 if not trial and area=='original' else 1
        for j in range(copies):jobs.append((area,s,path,trial,j,copies))
    with ProcessPoolExecutor(3 if trial else 6) as pool:blocks=list(pool.map(job,jobs))
    totals=Counter()
    for b in blocks:totals.update(b)
    assert totals['images']*21==totals['checked']==totals['integer_programs']+totals['no_blocks']+totals['all_pixels']
    if not trial:write_json(AUD/'checked.json',dict(seal=sig,**totals))
    print('allowance geometry',dict(totals),flush=True)
if __name__=='__main__':run('--trial' in sys.argv)
