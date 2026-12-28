"""Equal-FP analysis on post-study programs. No external test settings go into training or inference.
A frozen plan's active pixels switch to the post-branch probability. Replaying a
different threshold neither rebuilds the local graph nor reapplies topology guards.
"""
from common import *
from raw import Output,evaluate_rows,histogram
from predictions import Writer,Reader
from paired import cachekey,unpack,directory
from budgets import main_folder
from fp_extension import calibration,source_hist,ISO,check_rows
from confirm_fetch import fingerprint
from concurrent.futures import ProcessPoolExecutor
from protocol import PROTOCOL
import cv2,sys,torch,pandas as pd
import multi_graph as mg,complement_pairs as cp
GROUPS=['guard','native','multi','complement']
SCALE=['bicubic','real','union','geometry','transferred','adapted','expanded','expanded_no_graph']
PROTECT=read_json('code/guard_plan.json')['modes'][4:]
BRANCH=[k+'_'+op for k in cp.ARMS for op in ['real','union','transferred']]+['adapted']
def folder(k,s):return Path('results/extended_fp')/k/str(s)
def source(k,s,stage='test'):
    if k=='guard':return Path('results/guard_'+stage)/str(s)
    if k=='complement':return cp.root(stage,s)
    return Path('results/multiscale_'+stage)/k/str(s)
def names(k):
    if k=='guard':return {m:m for m in PROTECT}
    if k=='complement':return {'comp_'+m:m for m in BRANCH}
    return {k+'_'+m:m for m in SCALE}
def prepare(k,s):
    if (folder(k,s)/'complete.json').exists():return
    assert all((source(k,s,step)/'complete.json').exists() for step in ('dev','test'))
    if k in ['native','multi']:mg.build_pairs(k,s,'test')
    if k=='complement':cp.generate(s,'test')
def retire(k,s):
    assert (folder(k,s)/'complete.json').exists()
    if k=='complement':cp.clean(s,'test')
    if k in ['native','multi']:
        d=mg.cache_path(k,s)
        assert d.resolve()==(ROOT/'cache/multiscale'/k/str(s)).resolve()
        for r in select(['test','external']):
            f=d/cachekey(r)
            assert f.resolve().parent==d.resolve() and not f.is_symlink()
            f.unlink(missing_ok=True)
def init(k,s,cal):
    global REF,MODEL,MAP,MODE,SEED,PRE,CFG,CUT,CHOICE
    cv2.setNumThreads(0);torch.set_num_threads(1)
    SEED=s;MODE=k;CFG=cal;MAP=names(k)
    REF=Reader(main_folder(s))
    MODEL=[Reader(source(k,s,st)) for st in ['test','dev']]
    PRE=directory('segformer',s)
    CUT=read_json(PRE/'meta.json')['thr'] if k=='guard' else read_json(source(k,s)/'complete.json')['threshold']
    CHOICE=cp.selected() if k=='complement' else None
def fields(r,ref):
    uid=r['id'];key=cachekey(r);m=MODEL[int(r['split'] in ['val','dev'])]
    if MODE in ['multi','native']:
        p,q,*_=unpack(mg.cache_path(MODE,SEED)/key)
        a=(p>=CUT).astype('uint8')
    elif MODE=='guard':
        p,q,*_=unpack(PRE/key);a=ref
    else:
        p,_,*_=unpack(PRE/key)
        post={name:unpack(cp.data(name,SEED)/key)[1] for name in cp.ARMS}
        a=ref
    assert np.array_equal(p>=CUT,a) and np.array_equal(a,m.read(uid,'bicubic'))
    for local,method in MAP.items():
        mask=m.read(uid,method)
        if MODE=='complement':
            arm=CHOICE if method=='adapted' else method.split('_')[0]
            q=post[arm]
            op=method.split('_')[-1]
        else:op=method
        if op=='bicubic':z=p
        elif op=='real':z=q
        elif op=='union':z=np.maximum(p,q)
        elif op=='geometry':z=np.where(mask!=a,np.uint8(CUT),p)
        else:z=np.where(mask!=a,q,p)
        assert z.dtype==np.uint8 and np.array_equal(z>=CUT,mask),(MODE,uid,method)
        yield local,z
def bins(r):
    _,y=read_pair(r)
    a=REF.read(r['id'],'bicubic')
    return r['ds'],r['split'],{k:histogram(v,y) for k,v in fields(r,a)}
def guard_hist(s,root):
    fn=root/'guard_hist.npz'
    if not fn.is_file():
        h={}
        with ProcessPoolExecutor(4,initializer=init,initargs=('guard',s,None)) as pool:
            for i,(ds,split,parts) in enumerate(pool.map(bins,select(['val','test','external']),chunksize=5),1):
                for k,v in parts.items():
                    h.setdefault((ds,split,k),np.zeros_like(v))
                    h[ds,split,k]+=v
                if i%1000==0:print('guard hist',s,i,flush=True)
        np.savez_compressed(fn.with_name('guard_hist.part.npz'),keys=np.array(list(h)),counts=np.stack(list(h.values())))
        fn.with_name('guard_hist.part.npz').replace(fn)
    with np.load(fn) as z:return {tuple(name):v for name,v in zip(z['keys'],z['counts'])}
def distribution(k,s,where):
    if k=='guard':return guard_hist(s,where)
    aliases={v:m for m,v in names(k).items()}
    h={}
    for stage in ['dev','test']:
        z=source_hist(source(k,s,stage),aliases.keys())
        for (ds,g,m),v in z.items():
            if g=='dev':continue
            h[ds,g,aliases[m]]=v
    return h
def sample(r):
    rgb,y=read_pair(r)
    a=REF.read(r['id'],'bicubic')
    masks={'bicubic':a}
    verify={}
    for k,z in fields(r,a):
        verify[k]=histogram(z,y)
        for cut in ISO:masks[k+'_'+cut]=(z>=CFG[r['ds'],k][cut]).astype(np.uint8)
    return evaluate_rows(r,rgb,y,masks,'bicubic'),verify
def score(k,s,trial=False):
    where=(Path('tmp/extended_fp')/k/str(s)) if trial else folder(k,s)
    where.mkdir(exist_ok=True,parents=True)
    if not trial and (where/'complete.json').exists():return
    start=time.monotonic();space(11)
    methods=list(names(k))
    h=distribution(k,s,folder(k,s) if k=='guard' else where)
    ref=int(read_json(main_folder(s)/'complete.json')['threshold'])
    cuts=calibration(h,methods,s,ref)
    cuts.to_csv(where/'calibration.csv',index=False)
    cfg={(r.ds,r.method):r._asdict() for r in cuts.itertuples(index=False)}
    records=select(['test','external'])
    if trial:records=[r for d in DOMAINS+EXTERNAL for r in select(['test','external'],d)[:12]]
    hist={};totals=[]
    with Output(where) as out,ProcessPoolExecutor(5,initializer=init,initargs=(k,s,cfg)) as pool:
        if out.masks is None:out.masks=Writer(where,out.stack)
        for i,(values,bins) in enumerate(pool.map(sample,records,chunksize=3)):
            out.write(values)
            r=records[i];assert r['id']==values[0][0]['id']
            totals.extend((v['ds'],v['method'],v['tp'],v['fp']) for v in values[0])
            for method,array in bins.items():
                t=(r['ds'],r['split'],method)
                hist.setdefault(t,np.zeros_like(array))
                hist[t]+=array
            if i%500==499:print('paired-fp',k,s,i+1,len(records),round(time.monotonic()-start,1),round(space(10.),2),flush=True)
        if not trial:
            assert len(records)==out.count==5801 and len(hist)==7*len(methods)
            for t,v in hist.items():np.testing.assert_array_equal(v,h[t],err_msg=str(t))
            check_rows(pd.DataFrame(totals,columns=['ds','method','tp','fp']),cuts)
        out.finish(dict(seed=s,family=k,trial=trial,methods=methods,seconds=time.monotonic()-start,
            verified_maps=len(records)*len(methods),verified_bins=0 if trial else len(hist),
            origin={st:fingerprint(source(k,s,st)/'complete.json') for st in ['test','dev']},
            reference=fingerprint(main_folder(s)/'complete.json'),calibration=fingerprint(where/'calibration.csv')))
    if not trial:retire(k,s)
    print('extended_fp',k,s,'ok',len(records),len(methods),flush=True)
if __name__=='__main__':
    cmd,k,num=sys.argv[1:4];s=int(num)
    assert k in GROUPS and s in SEEDS and PROTOCOL==2
    if cmd=='prepare':prepare(k,s)
    elif cmd=='retire':retire(k,s)
    elif cmd in ['trial','score']:
        folder(k,s).mkdir(parents=True,exist_ok=True)
        score(k,s,cmd=='trial')
    else:raise ValueError(cmd)
