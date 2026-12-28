"""Reconstruct the exact training choices before reading the second reference masks."""
from rater_index import D,PLAN,MAN,FOLDS,sha
from journal_lock import bind
from common import *
from cross_lock import data,seg,fit
from examples import inputs,collate_one
from paired import encode,pack,prepare,directory,cachekey
from networks import checkpoint
from runtime_suite import counters
import cv2,torch,sys,tempfile,gc
from concurrent.futures import ThreadPoolExecutor
def setup(save=False):
    fit()
    names=[D/'index.json',FOLDS,'results/audit/cross/fit.json','code/rater_cases.py','code/rater_plan.json',
        'code/rater_index.py','code/operations.py','code/examples.py','code/paired.py','code/metrics.py',
        'code/subset_paths.cpp','code/paths.cpp','code/background_algebra.py']
    for s in SEEDS:
        for a in PLAN['arms']:
            p=data(s,a)
            names.extend([p/'done.json',p/'train.npz',p/'facts.npz'])
    if not (D/'maps_lock.json').exists():assert not list(D.glob('images_*.npz'))
    return bind(D/'maps_lock.json',names,'Reconstruct archived training operations on image-only joins',save)
def included():
    d=read_json(D/'index.json')
    for f,h in d['source'].items():assert sha(f)==h
    rows={r['id']:r for r in select('train')}
    ids=[q for q in d['pairs'] if q['eligible']]
    return [rows[q['id']] for q in ids],{q['id']:q['fold'] for q in ids}
@torch.inference_mode()
def generate(seed,records,folds,tmp):
    for arm in ('held','seen'):(tmp/arm).mkdir()
    for f in range(3):
        source=seg(f,seed)
        net,b=checkpoint('segformer',seed,run=source)
        idx=sha(source/'best.pt')
        for arm in ('held','seen'):
            info=read_json(data(seed,arm)/'done.json')['networks'][str(f)]
            assert info['model']==idx and info['threshold']==b['thr']
            group=[r for r in records if (folds[r['id']]+int(arm=='seen'))%3==f]
            for i in range(0,len(group),8):
                part=group[i:i+8]
                x,_,y=zip(*[prepare(r,4,'plain','real') for r in part])
                def run(v):return encode(net,torch.as_tensor(np.stack(v+(v[-1],)*(8-len(v))),device='cuda'))
                p,h=run(x);q,g=run(y)
                for r,*v in zip(part,*[a[:len(part)].cpu().numpy() for a in (p,q,h,g)],strict=True):
                    pack(tmp/arm/cachekey(r),*v)
        del net,b
        gc.collect()
        torch.cuda.empty_cache()
def confirm(s,arm,records,folds,tmp):
    root=data(s,arm);cache=directory('segformer',s) if arm=='full' else tmp/arm
    facts=read_json(root/'done.json')['networks']
    bank=[]
    with np.load(root/'facts.npz') as q,np.load(root/'train.npz') as t:
        order={k:i for i,k in enumerate(q['id'])}
        assert np.array_equal(t['id'],q['id'])
        features={k:t[k] for k in ['n','e','s','sub','pair','x','edge','raw','pre']}
        for r in records:
            uid=r['id'];i=order[uid]
            f=int(q['source'][i]);cut=int(q['thr'][i])
            assert f==(-1 if arm=='full' else (folds[uid]+int(arm=='seen'))%3)
            assert cut==facts[str(f)]['threshold']
            (graph,ops,a,b),_=inputs(r,cache,dict(thr=cut,mode='plain',scale=4))
            saved=collate_one(graph,False)
            for k,x in features.items():assert np.array_equal(saved[k],x[i]),(s,arm,uid,k)
            assert int(ops.max())==saved['n'] and not ((ops>0)&(a==b)).any()
            bank.append(dict(id=uid,arm=arm,source=f,thr=cut,index=i,a=a,b=b,regions=ops.astype('uint8'),
                **{k:saved[k] for k in ['n','e','s','pair','sub']}))
    return bank
def run(gpu,check=False):
    mark=setup(not check)
    records,folds=included()
    paths={}
    assert len(records)==52
    for s in SEEDS:
        torch_setup(s,.17)
        while counters(gpu)['free_mib']<5100:time.sleep(15)
        space(11.4)
        with tempfile.TemporaryDirectory(dir='tmp',prefix='rater_') as v:
            root=Path(v)
            generate(s,records,folds,root)
            rows=sum([confirm(s,h,records,folds,root) for h in PLAN['arms']],[])
            path=D/f'images_{s}.npz'
            table={k:np.stack([t[k] for t in rows]) for k in rows[0]}
            if not check and not path.exists():
                out=root/'maps.npz'
                np.savez_compressed(out,**table);out.replace(path)
            with np.load(path) as z:
                assert set(z.files)==set(table)
                for k,x in table.items():assert np.array_equal(z[k],x)
            paths[str(path)]=sha(path)
            print(s,'exact',len(rows),'nodes',table['n'].sum(),'edges',table['e'].sum(),flush=True)
    info=dict(lock=mark,files=paths,matches=3*len(records)*3)
    if not check and not (D/'maps.json').exists():write_json(D/'maps.json',info)
    assert info==read_json(D/'maps.json')
if __name__=='__main__':run(int(sys.argv[1]),'--verify' in sys.argv)
