"""Evaluate three locked families on the exact same x4 observations.
Never uses a site label in feature extraction, policy scoring or a mask decision.
Trial uses only previously scored images, and checks previously archived outputs.
"""
from common import *
from dam_lock import INDEX,SCREEN,HOME,PLAN,DESIGN,SEAL,lock,utc,fingerprint
import multi_graph as multi
import complement_pairs as cp
from protocol import PROTOCOL,search_file
from paired import encode,pack,unpack,cachekey,checkpoint,batch_restore,restore_model
from branch_data import transfer_lut
from learn import load_heads,load_direct
from support_rules import pre_only,extension,eligible
from _guard import apply as guard,verify
from operations import make_graph,budget_inputs,apply
from policy import policy_scores,to_inputs,choose
from predictions import Writer,Reader
from raw import Output,evaluate_rows
from concurrent.futures import ThreadPoolExecutor,ProcessPoolExecutor
import sys,cv2,torch
FAMILY=DESIGN['families']
METHODS=DESIGN['methods']
ORDER=DESIGN['seeds']
def items(trial=False):
    if trial:
        rows=read_json(HOME/'confirmation.json')
        # Two contiguous groups of eight tiles to retain original batch indices.
        return rows[16:48]+rows[160:192]
    return read_json(INDEX)
def address(family,s,trial=False):
    return (Path('tmp/dam_trial/eval') if trial else Path('results/dam'))/family/str(s)
def paired(family,s,trial=False):
    return (Path('tmp/dam_trial/cache') if trial else Path('cache/dam'))/family/str(s)
def lock_final():
    first=lock()
    assert PROTOCOL==2 and set(ORDER)==set(SEEDS)
    cp_seal=cp.seal()
    assert cp_seal==fingerprint(cp.CP/'seal.json')
    assert read_json(SCREEN)['design']==first and read_json(SCREEN)['index']==fingerprint(INDEX)
    fixed=[PLAN,INDEX,SCREEN,HOME/'dam_archive.json',HOME/'dam_annotation.json','runs/complement/seal.json',
           'runs/complement/choice.json','runs/guard/seal.json','runs/multiscale/seal.json','runs/crackpath2/release.json',
           'runs/crackpath2/gate.json',search_file(),'runs/support/selected.json','weights/realesr-general-x4v3.pth']
    fixed.extend(Path('code')/f for f in [
        'dam_extract.py','dam_screen.py','dam_eval.py','dam_stats.py','dam_run.py',
        'common.py','restore.py','networks.py','paired.py','branch_data.py','policy.py','guard.cpp','support_rules.py',
        'budgets.py','analysis_tables.py','learn.py','metrics.py','paths.cpp','raw.py','operations.py',
        'examples.py','predictions.py','crackpath.py','multi_graph.py','complement_pairs.py'])
    for s in ORDER:
        for d in [multi.folder('multi_bi',s),multi.folder('multi_sr',s),cp.folder(cp.selected(),s),Path('runs/segformer')/str(s)]:
            fixed.append(d/'best.pt')
        for d in [Path('runs/crackpath2')/str(s)/'full',multi.data_folder('multi',s),cp.dest(cp.selected(),s)]:
            fixed.extend([d/'joint.pt',d/'direct.pt'])
    obj=dict(hashes={str(f):fingerprint(f) for f in fixed},family=FAMILY,methods=METHODS,seeds=ORDER,images=len(items()))
    if SEAL.is_file():
        d=read_json(SEAL);d.pop('locked_utc');assert d==obj
    else:
        assert not any(Path('results/dam').glob('*/*/complete.json'))
        assert not any(Path('cache/dam').glob('*/*/*.zst'))
        write_json(SEAL,dict(locked_utc=utc(),**obj))
    return fingerprint(SEAL)
def unlabelled_input(r):
    im=cv2.imread(r['img'],cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
    assert min(im.shape[:2])>=512
    x=cv2.cvtColor(cv2.resize(im,(512,512),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2RGB)
    a=degrade(x,r['id'])
    return a,up(a),hashlib.sha256(a).hexdigest()
def verify_inputs(t):
    r,(lr,bi,ref)=t
    # Compare against the protocol's image transformation with labels accessed only by this check.
    x,_=read_pair(r)
    assert hashlib.sha256(degrade(x,r['id'])).hexdigest()==ref
def aux(path,s):
    m,b=checkpoint('segformer',s,run=path)
    return m.to(memory_format=torch.channels_last),int(b['thr'])
def updated(trial):
    return not trial or (cp.CP/'seal.json').exists()
@torch.inference_mode()
def generate(s,trial=False):
    tag='trial' if trial else lock_final()
    rows=items(trial)
    left=[k for k in FAMILY if trial or not (address(k,s)/'complete.json').exists()]
    if not left:return
    torch_setup(s,.19)
    base,cfg=checkpoint('segformer',s)
    first=int(cfg['thr'])
    pre,second=aux(multi.folder('multi_bi',s),s)
    post,post_cut=aux(multi.folder('multi_sr',s),s)
    arm=cp.selected() if updated(trial) else 'regular'
    other,third=aux(cp.folder(arm,s),s)
    luts={'primary':np.arange(256,dtype=np.uint8),'multi':transfer_lut(second,post_cut),'complement':transfer_lut(first,third)}
    for key in left:
        f=paired(key,s,trial);f.mkdir(parents=True,exist_ok=True)
        meta=dict(seed=s,seal=tag,family=key,threshold=second if key=='multi' else first,
                  arm=arm if key=='complement' else key,mapping=luts[key].tolist(),batch=8)
        if (f/'meta.json').exists() and not trial:assert read_json(f/'meta.json')==meta
        else:write_json(f/'meta.json',meta)
    t0=time.monotonic()
    model=restore_model('real')
    ordered=hashlib.sha256()
    with ThreadPoolExecutor(3) as readers,ThreadPoolExecutor(3) as writers:
        tasks=[]
        for i in range(0,len(rows),128):
            block=rows[i:i+128]
            space(11.)
            raw=iter(readers.map(unlabelled_input,block))
            for j in range(0,len(block),8):
                group=block[j:j+8]
                sample=[next(raw) for r in group]
                if trial:
                    for t in zip(group,sample):verify_inputs(t)
                lr,bi,hashes=zip(*sample)
                for v in hashes:ordered.update(v.encode())
                if not trial and all((paired(k,s)/cachekey(r)).is_file() for k in left for r in group):continue
                lr=torch.as_tensor(np.stack(lr),device='cuda')
                x=torch.as_tensor(np.stack(bi),device='cuda')
                sr=batch_restore(model,'real',lr)
                def run(net,pixels):
                    a,b=encode(net,pixels)
                    return a.cpu().numpy(),b.half().cpu().numpy()
                a=run(base,x) if any(k in left for k in ['primary','complement']) else None
                for k in left:
                    p,f=run(pre,x) if k=='multi' else a
                    q,h=run({'primary':base,'multi':post,'complement':other}[k],sr)
                    q=luts[k][q]
                    for n,r in enumerate(group):
                        tasks.append(writers.submit(pack,paired(k,s,trial)/cachekey(r),p[n],q[n],f[n],h[n]))
                        if len(tasks)>20:tasks.pop(0).result()
            if i%512==0:print('dam-pairs',s,i+len(block),len(rows),round(time.monotonic()-t0,1),round(space(),1),flush=True)
        for task in tasks:task.result()
    for k in left:
        path=paired(k,s,trial)
        assert all((path/cachekey(r)).is_file() for r in rows)
        write_json(path/'observed.json',dict(lr_digest=ordered.hexdigest(),count=len(rows)))
    print('dam-pairs done',s,len(rows),round(time.monotonic()-t0,1),round(torch.cuda.max_memory_allocated()/2**20,1),flush=True)
def init(family,s,trial):
    global HEADS,CUT,STORE,SEED,SEARCH,MODE,RULE,CHECK
    cv2.setNumThreads(0);torch.set_num_threads(1)
    STORE=paired(family,s,trial)
    CUT=read_json(STORE/'meta.json')['threshold']
    SEED=s;MODE=family
    if family=='multi':HEADS=multi.load('multi',s)
    elif family=='complement' and updated(trial):HEADS=cp.load(s)
    else:HEADS=(*load_heads(s),load_direct(s))
    SEARCH=read_json(search_file());RULE=read_json('runs/support/selected.json')['selected']
    CHECK=[]
    if trial:
        def checked(root,keys):CHECK.append((Reader(Path('results')/root/str(s)),keys))
        if family=='primary':
            checked('confirmatory',{'bicubic':'bicubic','real':'real','union':'union','graph':'crackpath','expanded':'expanded'})
            checked('guard_confirm',{'guarded':'guard_expand'})
        elif family=='multi':
            checked('multiscale_confirm/multi',{'bicubic':'bicubic','real':'real','union':'union','graph':'adapted','expanded':'expanded'})
        elif updated(trial) and (cp.root('confirm',s)/'complete.json').is_file():
            a=cp.selected()
            checked('complement_confirm',{'bicubic':'bicubic','real':a+'_real','union':a+'_union','graph':'adapted'})
@torch.inference_mode()
def predict(uid,lr):
    p,q,f,h=unpack(STORE/(uid+'.zst'))
    px,raw=budget_inputs(lr,p,f,CUT)
    pre={'pre':torch.from_numpy(px[None]),'raw':torch.from_numpy(raw[None])}
    scores=policy_scores(HEADS[1],HEADS[2],pre)
    _,w,area=pre_only(p,f,lr,CUT)
    trigger=eligible(w,area,RULE)
    record=dict(random=digest(str(SEED)+'|'+uid)/2**32,width=w,pre_area=area,trigger=int(trigger))
    record.update({k:float(v.item()) for k,v in scores.items()})
    g,ops,a,b=make_graph(p,q,f,h,lr,CUT)
    g.update(pre=px,global_x=raw)
    flag,estimate=choose(HEADS[0],to_inputs([g]),SEARCH)
    bits=int(flag.item())
    assert 0<=bits<1<<len(g['nodes'])
    record.update(n_nodes=len(g['nodes']),n_edges=len(g['edges']),n_sets=len(g['sets']),bits=bits,estimated=estimate.item())
    c=apply(a,ops,bits)
    e=(c|extension(p,q,CUT,RULE['alpha'])) if trigger else c.copy()
    u=guard(c,e,p,q,'guard') if trigger else c.copy()
    assert not np.any(c&~u) and not np.any(u&~e) and not np.any(e&~(a|b))
    m=dict(bicubic=a,real=b,union=a|b,graph=c,expanded=e,guarded=u)
    assert list(m)==METHODS
    hist=dict(bicubic=p,real=q,union=np.maximum(p,q))
    for key in METHODS[3:]:hist[key]=np.where(m[key]!=a,q,p)
    for reader,keys in CHECK:
        for key,method in keys.items():assert np.array_equal(m[key],reader.read(uid,method)),(MODE,uid,key)
    return m,hist,record
def item(r):
    x,y=read_pair(r)
    masks,scores,dec=predict(r['id'],degrade(x,r['id']))
    info={k:r[k] for k in ['id','group','ds','split']}
    info.update(dec)
    return evaluate_rows(r,x,y,masks,'bicubic',meta=info,probs=scores,thresholds={k:CUT for k in METHODS})
def evaluate(s,trial=False):
    stamp='trial' if trial else lock_final()
    rows=items(trial)
    for k in FAMILY:
        target=address(k,s,trial)
        if not trial and (target/'complete.json').exists():
            assert read_json(target/'complete.json')['seal']==stamp
            continue
        src=paired(k,s,trial)
        meta=read_json(src/'meta.json');observed=read_json(src/'observed.json')
        assert meta['seal']==stamp and observed['count']==len(rows)
        t0=time.monotonic();space(10.5)
        with Output(target) as out,ProcessPoolExecutor(5,initializer=init,initargs=(k,s,trial)) as pool:
            if out.masks is None:out.masks=Writer(target,out.stack)
            for i,one in enumerate(pool.map(item,rows,chunksize=4),1):
                out.write(one)
                if i%1000==0:print('dam score',k,s,i,len(rows),round(time.monotonic()-t0,1),round(space(10.2),2),flush=True)
            assert out.nrows==len(rows)*len(METHODS)
            out.finish(dict(**meta,methods=METHODS,trial=trial,protocol=PROTOCOL,lr_digest=observed['lr_digest'],seconds=time.monotonic()-t0))
        assert src.resolve().parent.parent==(ROOT/('tmp/dam_trial/cache' if trial else 'cache/dam')).resolve()
        for r in rows:(src/cachekey(r)).unlink()
        print('dam complete',k,s,len(rows),flush=True)
if __name__=='__main__':
    opt=sys.argv[1]
    if opt=='seal':print(lock_final())
    else:
        s=int(sys.argv[2]);assert s in ORDER and opt in ['pairs','eval']
        (generate if opt=='pairs' else evaluate)(s,'--trial' in sys.argv)
