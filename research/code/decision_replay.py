"""One development-only refinement of budget decisions using returns under the deployed search.
Search weights are fixed before this comparison. The segmentation network and the graph stay fixed.
"""
from common import *
from protocol import PROTOCOL,RUN_ROOT,search_file
from learn import stage,load_data,load_heads,load_direct,modeldir,replay_enabled
from gate_selection import calibrate
from calibrate import choose_all,evaluate_one
from paired import directory
from concurrent.futures import ProcessPoolExecutor
import pandas as pd,torch,sys
REPLAYS=('full','no_state','no_graph','plain')
def replay_returns(seed,split,graph,params):
    ds=load_data(seed,split,'cpu')
    action=choose_all(graph,ds,[params]).reshape(-1)
    ids=select(split)
    terms=ds['sub'].numpy();n=ds['s'].numpy()
    hit=(terms==action[:,None])&(np.arange(terms.shape[1])<n[:,None])
    assert np.all(hit.sum(1)<=1)
    rows=np.arange(len(n));rr=ds['rewards'].numpy();values=rr[rows,hit.argmax(1)].copy()
    missing=rows[~hit.any(1)]
    folder=directory('segformer',seed);meta=read_json(folder/'meta.json')
    # Local bit-flips and score-ranked prefixes may produce a plan outside the
    # stored supervision library. Execute those plans before fitting the readout.
    if len(missing):
        jobs=[(ids[k],folder,meta,[int(action[k])]) for k in missing]
        with ProcessPoolExecutor(6) as pool:
            for k,(output,sr) in zip(missing,pool.map(evaluate_one,jobs,chunksize=4)):
                np.testing.assert_allclose(output[0],rr[k,0],rtol=2.e-6,atol=1.e-5)
                values[k]=output[1]
    deltas=values-rr[:,0]
    assert np.isfinite(deltas).all()
    return dict(id=np.asarray([r['id'] for r in ids]),action=action,delta=deltas,original_candidate=hit.any(1))
def refine(seed,variant='full'):
    assert PROTOCOL==2 and variant in REPLAYS
    cfg=read_json(search_file())
    folder=modeldir(seed)/variant/'replay'
    if (folder/'done.json').exists():
        assert read_json(folder/'config.json')['search']==cfg
        return
    folder.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1)
    graph,gate=load_heads(seed,variant,replay=False)
    data={}
    for split in ['train','val']:
        y=replay_returns(seed,split,graph,cfg)
        if variant=='full' and split=='val':
            with np.load(modeldir(seed)/'cal_val.npz') as c:
                index=read_json(RUN_ROOT/'grid.json')[0]['key']
                assert np.array_equal(y['action'],c['choices'][:,index])
                np.testing.assert_allclose(y['delta'][:,0],c['actions'][:,index+1,0]-c['actions'][:,0,0],atol=5.e-7)
        np.savez_compressed(folder/(split+'.npz'),**y)
        data[split]=y
        print('replayed',seed,variant,split,len(y['id']),int((~y['original_candidate']).sum()),float(y['delta'][:,0].mean()),flush=True)
    torch_setup(seed,.13)
    train=load_data(seed,'train');val=load_data(seed,'val')
    for d,t in [(train,'train'),(val,'val')]:
        d['gain']=torch.from_numpy(data[t]['delta'][:,0].copy()).to('cuda')
    config=dict(seed=seed,variant=variant,epochs=5,lr=7.5e-5,optimizer='AdamW',batch_size=4,accumulation=4,
             precision='AMP-bfloat16',search=cfg,n=len(train['n']),val=len(val['n']),
             target='realized utility difference under fixed search',tuned='budget net, direct control if full')
    write_json(folder/'config.json',config)
    stage('budget',graph,gate.cuda(),train,val,folder,5,lr=7.5e-5)
    if variant=='full':
        direct=load_direct(seed,device='cuda',replay=False)
        stage('direct',graph,direct,train,val,folder,5,lr=7.5e-5)
    write_json(folder/'done.json',dict(ok=True))
def choice():
    assert PROTOCOL==2
    assert not (RUN_ROOT/'release.json').exists()
    dest=Path('results/development_report');dest.mkdir(exist_ok=True,parents=True)
    modes={};detail=[]
    for name,replay in [('joint',False),('replay',True)]:
        frame,ranked=calibrate(replay=replay,persist=False)
        frame['fit']=name;detail.append(frame)
        modes[name]=ranked[0]
        write_json(dest/('candidate_'+name+'.json'),ranked)
    pd.concat(detail,ignore_index=True).to_csv(dest/'policy_refinement.csv',index=False)
    best=modes['replay'];orig=modes['joint']
    # One joint decision for all seeds. Avoid adopting a change that harms either development domain.
    keep=best['score']>orig['score']+1.e-5 and best['source_val']>=orig['source_val'] and best['cfd_dev']>=orig['cfd_dev']
    record=dict(candidates=modes,minimum_delta=.00001,non_decreasing_both_domains=True,adopt=bool(keep),
                evaluation='joint source-val/CFD metric, three seeds at 25/50/75%, no held-out data')
    path=RUN_ROOT/'replay_choice.json'
    if path.exists():assert read_json(path)==record
    write_json(path,record)
    print(json.dumps(record,indent=2),flush=True)
def controls(seed):
    if replay_enabled():
        for v in REPLAYS[1:]:refine(seed,v)
if __name__=='__main__':
    assert PROTOCOL==2
    for k in sys.argv[1:]:
        if k=='select':choice()
        elif k.startswith('controls_'):controls(int(k.split('_')[1]))
        else:refine(int(k))
