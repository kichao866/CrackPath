"""Secondary development experiment. Local mixture of the frozen two-layer GINE score
and a physically informed verifier. All tuning is restricted to source validation and CFD.
The engineering runs and the original study are unaffected.
"""
from common import *
from context_model import BASE,REPORT,forest,estimate,SCALE,FEATURES
from operations import MAX_N,make_graph,budget_inputs,apply
from paired import unpack,cachekey,directory
from metrics import reference
from policy import choose,to_inputs,score_candidates,adjust_node
from learn import load_heads,load_data,minibatch
from concurrent.futures import ProcessPoolExecutor
import torch,pandas as pd,itertools,sys,cv2
# No test images or scores are used for selecting the rule.
GRID=[dict(blend=a,risk=b) for a,b in itertools.product([.25,.5,.75],[0.,.08,.25,.60])]
PLAN=dict(grid=GRID,requirements=dict(val_iou=-.0005,dev_iou=0.,val_false=.010,dev_false=.010,val_connect=0.,dev_connect=0.),
    maximand='0.7 source + 0.3 CFD of 0.65 dU + 0.25 dIoU + 0.10 dDice, minus 0.2 across-seed SD.',
    tie='First minimize sum of deficits on six development constraints. Next maximize objective, then smaller grid index.',
    status='Exploratory post-freeze extension. No changes to the previously frozen study.')
def digest_file(f):
    with Path(f).open('rb') as b:return hashlib.file_digest(b,'sha256').hexdigest()
def freeze():
    assert not (BASE/'selected.json').exists()
    assert not any(Path('results/context').glob('*/complete.json'))
    path=BASE/'plan.json'
    key={k:digest_file('code/'+k) for k in ('context_model.py','context_search.py')}
    if path.exists():
        v=read_json(path);assert v['definition']==PLAN and v['code']==key
    else:write_json(path,dict(definition=PLAN,code=key,utc=time.strftime('%F %T',time.gmtime())))
    print(read_json(path)['utc'])
def forest_scores(model,features,n):
    valid=np.arange(MAX_N)[None,:]<np.array(n)[:,None]
    data=np.zeros((len(n),MAX_N,len(SCALE)),float)
    if valid.any():data[valid]=estimate(model,features[valid])/SCALE
    du=.5*data[...,0]+.002*np.sinh(np.clip(data[...,8],-5,5))
    di=.5*data[...,1]+.002*np.sinh(np.clip(data[...,7],-5,5))
    value=.65*du+.25*di+.10*data[...,2]
    risk=data[...,9]+.5*data[...,10]
    return torch.tensor(value,dtype=torch.float32),torch.tensor(risk,dtype=torch.float32),data
def columns(b):return {k:b[k] for k in ('x','edge','pair','n','e')}
@torch.inference_mode()
def search(net,z,b,value,hazard,params,blend,risk):
    # Additive correction is applied once to the composite score, including combinations.
    original=adjust_node(z)
    delta=blend*value-risk*hazard
    n=(1-blend)*original+delta
    bits=1<<torch.arange(MAX_N)
    independent=((n>0).long()*bits).sum(1)
    if blend==1.:
        return independent,n.clamp_min(0).sum(1)
    valid=(1<<b['n'].long())-1
    prefixes=bits[n.argsort(1,descending=True)].cumsum(-1)&valid[:,None]
    start=torch.cat([b['sub'].long(),independent[:,None],prefixes],1)
    def pick(candidates):
        affine=torch.bmm(((candidates[...,None]&bits)>0).float(),delta[...,None]).squeeze(-1)
        score=(1-blend)*score_candidates(net,z,candidates,**params)+affine
        vals,idx=torch.topk(score-(candidates>0)*1.e-8,4,dim=1)
        return candidates.gather(1,idx),vals
    best,vals=pick(start)
    for _ in range(3):
        changes=(best[:,:,None]^bits).flatten(1)&valid[:,None]
        best,vals=pick(torch.cat([best,changes],1))
    return best[:,0],vals[:,0]
def development_inputs(d):
    return {k:d[k] for k in ('x','edge','pair','n','e','sub')}
def actions(inp):
    r,folder,cut,tests=inp
    assert r['split'] in ('val','dev')
    p,q,f,g=unpack(folder/cachekey(r))
    rgb,y=read_pair(r)
    graph,ops,base,_=make_graph(p,q,f,g,degrade(rgb,r['id']),cut)
    ref=reference(y)
    unique,inv=np.unique(tests,return_inverse=True)
    assert unique[0]==0 and unique[-1]<(1<<len(graph['nodes']))
    return np.float64(ref.actions(base,ops,unique.astype(np.int32)))[inv]
@torch.inference_mode()
def development(seed,split):
    assert split in ('val','dev')
    net,_=load_heads(seed)
    params=read_json('runs/crackpath2/search.json')
    data=development_inputs(load_data(seed,split,'cpu'))
    dest=BASE/str(seed)
    rows=select(split)
    with np.load(dest/f'context_{split}.npz') as ctx:
        assert ctx['id'].tolist()==[r['id'] for r in rows]
        tree=forest(seed)
        v,h,aux=forest_scores(tree,ctx['x'],data['n'].numpy())
    result=[]
    for i in range(0,len(rows),32):
        sli=slice(i,i+32);b=minibatch(data,sli)
        z=net.encode(**columns(b))
        full=choose(net,b,params,z)[0]
        identical=search(net,z,b,v[sli],h[sli],params,0.,0.)[0]
        assert torch.equal(full,identical)
        sets=[torch.zeros_like(full),full,search(net,z,b,v[sli],h[sli],params,1.,0.)[0]]
        for cfg in GRID:sets.append(search(net,z,b,v[sli],h[sli],params,**cfg)[0])
        result.append(torch.stack(sets,1).numpy())
    bits=np.concatenate(result)
    folder=directory('segformer',seed);cut=read_json(folder/'meta.json')['thr']
    with ProcessPoolExecutor(4) as pool:
        outcome=np.stack(list(pool.map(actions,[(r,folder,cut,t) for r,t in zip(rows,bits)],chunksize=6)))
    base=outcome[:,0]
    with np.load(f'runs/crackpath2/{seed}/cal_{split}.npz') as original:
        assert np.array_equal(original['choices'][:,0],bits[:,1])
        np.testing.assert_allclose(outcome[:,1,:5],original['actions'][:,1,:5],atol=1.e-6)
    np.savez_compressed(dest/f'outcomes_{split}.npz',id=[r['id'] for r in rows],bits=bits,outcome=outcome,estimate=aux)
    result=[]
    for j,config in enumerate([dict(blend=0.,risk=0.),dict(blend=1.,risk=0.)]+GRID):
        k=j+1;d=outcome[:,k]-base
        score=.65*d[:,0]+.25*d[:,1]+.1*d[:,2]
        result.append(dict(seed=seed,split=split,key=j-2,**config,du=d[:,0].mean(),iou=d[:,1].mean(),dice=d[:,2].mean(),
           connect=d[base[:,3]>=0,3].mean(),false=d[base[:,4]>=0,4].mean(),score=score.mean(),edited=(bits[:,k]!=0).mean()))
    print('evaluated',seed,split,len(rows),flush=True)
    return result
def select_method():
    assert not (BASE/'selected.json').exists()
    assert read_json(BASE/'plan.json')['definition']==PLAN
    torch.set_num_threads(1);cv2.setNumThreads(0)
    results=[]
    for seed in SEEDS:
        for split in ('val','dev'):results.extend(development(seed,split))
    df=pd.DataFrame(results)
    df.to_csv(REPORT/'context_development.csv',index=False)
    by=[]
    for k,g in df.groupby('key'):
        if k<0:continue
        s=g.pivot(index='seed',columns='split',values='score')
        obj=.7*s['val']+.3*s['dev']
        s=g.groupby('split').mean(numeric_only=True)
        m={name:float(s.loc[name.split('_')[0],name.split('_')[1]]) for name in PLAN['requirements']}
        deficit=sum(max(0,(v-m[name])*(-1 if name.endswith('false') else 1)) for name,v in PLAN['requirements'].items())
        by.append(dict(key=int(k),score=float(obj.mean()-.2*obj.std()),deficit=deficit,**GRID[k],**m))
    by.sort(key=lambda r:(r['deficit'],-r['score'],r['key']))
    pd.DataFrame(by).to_csv(REPORT/'context_selection.csv',index=False)
    assert not any(Path('results/context').glob('*/complete.json'))
    record=dict(utc=time.strftime('%F %T',time.gmtime()),selected=by[0],params=GRID[by[0]['key']],
                feasible=by[0]['deficit']<=1.e-12,weights={str(s):digest_file(BASE/str(s)/'trees.npz') for s in SEEDS},
                plan=digest_file(BASE/'plan.json'))
    write_json(BASE/'selected.json',record)
    print(record,flush=True)
if __name__=='__main__':
    freeze()
    if '--plan' not in sys.argv:select_method()
