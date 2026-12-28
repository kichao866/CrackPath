"""Upper bounds on recovered routes under a universal prohibition of new potential links."""
from common import *
from negative_lock import DIR,freeze,sha
from _negative import upper
from certified_lock import OLD,NEW,AUD,ALL,ARMS,INDEX
from certified_check import DISC
from envelope import envelope
from coherent_raster import Raster
from predictions import Reader
from metrics import reference
import cv2,pandas as pd,sys
from concurrent.futures import ProcessPoolExecutor
cv2.setNumThreads(0)
def setup_matrix(shape):
    co=np.asarray(list(np.ndindex(shape)),np.int32)
    d=((co[:,None]-co[None,:])**2).sum(axis=-1)
    return d<=16,(d>=9)&(d<=96**2)
def brute(a,ball,eligible):
    k,labels=cv2.connectedComponents(a,connectivity=8)
    touch=np.zeros_like(eligible)
    for j in range(1,k):
        seen=ball[:,labels.ravel()==j].any(axis=1)
        touch|=seen[:,None]&seen[None,:]
    possible=np.array([not np.any((eligible&~touch)[i][:,i]) for i in ball],np.uint8).reshape(a.shape)
    return possible,touch&eligible
def unit():
    rng=np.random.default_rng(749139)
    random=count=0
    example=None
    for shape in [(1,1),(2,3),(2,5),(1,29),(8,4),(8,8),(12,16),(21,17)]:
        g=setup_matrix(shape)
        for d in [0,.02,.08,.15,.25,.55,.75,.95,1]:
            for _ in range(2):
                a=np.uint8(rng.random(shape)<d)
                q=upper(a);correct,old=brute(a,*g)
                if not np.array_equal(a,q) and (brute(q,*g)[1]&~old).any():
                    count+=1
                    if example is None:example=dict(a=a.tolist(),q=q.tolist())
                assert np.array_equal(q,correct)
                assert (q[a>0]>0).all()
                assert not np.any((envelope(a)[1]>0)&(q==0))
                random+=1
    results=[]
    for shape in [(1,11),(2,5)]:
        total=math.prod(shape);n=1<<total
        g=setup_matrix(shape)
        grid=((np.arange(n,dtype=np.int64)[:,None]>>np.arange(total))&1).astype(np.uint8).reshape(-1,*shape)
        flags=[];bits=[]
        for a in grid:
            ref,relation=brute(a,*g)
            q=upper(a)
            assert np.array_equal(ref,q)
            bits.append(int(q.ravel().astype(np.int64)@(1<<np.arange(total))))
            flags.append(int(relation[np.triu(g[1])].astype(np.int64)@(1<<np.arange(int(np.triu(g[1]).sum())))))
        flags=np.array(flags,dtype=np.int64);bits=np.asarray(bits)
        bad=int(((flags[bits]&~flags)!=0).sum());valid=0
        for i in range(n):
            ok=flags&~flags[i]==0
            valid+=int(ok.sum())
            assert not (np.flatnonzero(ok)&~bits[i]).any()
        results.append(dict(shape=shape,ordered_pairs=n*n,valid=valid,infeasible_envelopes=bad))
    return dict(random_cases=random,exhaustive=results,random_infeasible=count,example=example)
def init(folder,tag):
    global SOURCE,REPLAY,ROUTES
    SOURCE=Reader(folder)
    REPLAY=pd.read_csv(AUD/(tag+'.csv.gz')).to_dict('records')
    with np.load(folder/'routes.npz') as z:
        ROUTES=z['state']
        assert list(z['id'])==[r['id'] for r in REPLAY]
def one(data):
    i,r=data
    uid=r['id'];z=REPLAY[i];assert z['id']==uid
    a=SOURCE.read(uid,'bicubic')
    c=SOURCE.read(uid,'crackpath')
    disk=cv2.morphologyEx(a,cv2.MORPH_CLOSE,DISC)
    q=upper(a)
    ids,ek=envelope(a)
    assert not np.any((ek!=0)&(q==0))
    assert int((ek>0).sum()-a.sum())==z['extra_area']
    result={k:z[k] for k in ('id','ds','group','split','P','N','near_start','common_start','near_bound','common_bound','base_area','extra_area')}
    result['q_added']=int((q^a).sum())
    for name,m in [('cp',c),('disc',disk)]:
        result[name+'_added']=int(((1-a)&m).sum())
        result[name+'_forbidden']=int(((1-q)&m).sum())
    # Annotations are used only to ask which sampled true routes could fit inside Q.
    ref=reference(read_pair(r)[1]);ras=Raster(a.shape,ref.paths(),ref.coords())
    assert ras.p==result['P']
    _,_,loose,common,_=ras.evaluate(q)
    assert not (common&~loose)
    gate=0
    for s,t,b,path in ras.routes:
        if path is None:continue
        y,x=divmod(s,a.shape[1]);v,u=divmod(t,a.shape[1])
        if 9<=(y-v)**2+(x-u)**2<=96*96:gate|=b
    result.update(gate=gate,loose=loose,common_q=common,near_contact=z['near_eligible'],common_contact=z['common_eligible'])
    result['common_ceiling']=common&(z['common_eligible']|~gate)
    result['near_ceiling']=loose&(z['near_eligible']|~gate)
    result['near_common_only']=loose&(z['common_eligible']|~gate)
    for name,j in [('near',0),('common',3)]:
        cap=result[name+'_ceiling'];old=result[name+'_start']
        assert not old&~cap
        joined=0
        for method in ARMS:
            v=int(ROUTES[i,ALL.index(method),j])
            assert not (v&~cap or old&~v)
            joined|=v
        result[name+'_union_certified']=joined
    return result
def run(s,fresh,sig):
    tag=('extra' if fresh else 'original')+'_'+str(s)
    f=DIR/(tag+'.csv.gz');p=DIR/(tag+'.json')
    path=(NEW if fresh else OLD)/str(s)
    if p.is_file():
        rec=read_json(p)
        assert rec['seal']==sig and rec['table']==sha(f)
        return
    files={str(src):sha(src) for src in [path/'complete.json',path/'routes.npz',path/'masks.zst',path/'mask_index.csv.gz',
            path/'images.csv.gz',AUD/(tag+'.csv.gz')]}
    items=read_json(INDEX) if fresh else select(['val','dev','test','external'])
    assert len(items)==(852 if fresh else 6327)
    space(11)
    tic=time.monotonic()
    with ProcessPoolExecutor(5,initializer=init,initargs=(path,tag)) as pool:
        values=[]
        for j,row in enumerate(pool.map(one,enumerate(items),chunksize=5),1):
            values.append(row)
            if j%1000==0:print(tag,j,len(items),round(time.monotonic()-tic,1),flush=True)
    v=pd.DataFrame(values);assert v.id.is_unique and len(v)==len(items)
    v.to_csv(f,index=False,compression={'method':'gzip','mtime':1})
    write_json(p,dict(seed=s,seal=sig,table=sha(f),sources=files,images=len(v),seconds=time.monotonic()-tic))
    print('done',tag,len(v),flush=True)
if __name__=='__main__':
    mode=sys.argv[1];assert mode in ('test','main','extra')
    if mode=='test':print(unit())
    else:
        sig=freeze()
        check=unit()
        if not (DIR/'unit.json').exists():write_json(DIR/'unit.json',check)
        assert json.loads(json.dumps(check))==read_json(DIR/'unit.json')
        for s in SEEDS:run(s,mode=='extra',sig)
